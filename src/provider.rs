//! [`BedrockConverseProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! over brokered AWS `SigV4` ([`AwsSigningBroker`]) or brokered Bedrock Bearer Token
//! ([`HttpCredentialBroker`]) transport (RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! Runtime resilience features:
//! - Automatic single credential cache invalidation + retry on HTTP 401/403 in dynamic `SigV4` mode
//! - Automatic single prefix-binding recovery retry on HTTP 400 thinking-block mismatch
//!   (stripping `reasoningContent` unless `BedrockPrefixMismatchBehavior::Error`)
//! - Shared pre-delta transient retries (`408/424/429/500/502/503/504/529`, retryable pre-delta
//!   in-stream exceptions, pre-response connection drops, and benign empty completions) via
//!   [`oms_provider_support::retry::run_pre_delta_turn`] with `Retry-After` & bounded jittered
//!   backoff, turn-start epoch snapshotting, and immediate deduplicated `RequestAcknowledged`
//! - AWS secret scrubbing and size limits on every surfaced HTTP and in-stream error.

use std::sync::Arc;

use async_trait::async_trait;
use oms_contracts::{
    ContentBlock, CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions,
    ProjectionConstraints, ProviderEvent, ProviderRequestEnvelope, ProviderRequestPlan,
    ProviderTurnResult, ReplayMode,
};
use oms_provider_support::{
    ProjectionOutline,
    media::ImagePayloadResolver,
    retry::{
        EventGate, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError, RetryPolicy,
        RetryableHttpOutcome, TokioRetrySleeper, TurnAckTracker, classify_http_response,
        classify_turn_completion, is_retryable_sdk_error, parse_retry_after_headers,
        run_pre_delta_turn,
    },
};
use oms_sdk::{CancelSignal, HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use serde_json::Value;
use tokio::sync::{Mutex as AsyncMutex, mpsc};

use crate::{
    config::{
        BedrockAuthMode, BedrockConfig, BedrockPrefixMismatchBehavior, Clock, EpochProvider,
        EpochSnapshot, LogicalCallIdAllocator, PROVIDER_MODULE_ID, StaticEpochProvider,
        SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedConverseRequest, ImageBlobResolver,
        encode_converse_request_with_options, strip_reasoning_content_from_body,
    },
    error::{BedrockError, scrub_error_label, scrub_error_message, upstream_body_excerpt},
    parse::{ParseContext, ParseOptions, UpstreamScrub, parse_converse_stream_receiver_gated},
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
    sigv4::{AwsSignedHttpRequest, AwsSigningBroker, BEDROCK_SERVICE_NAME},
};

const MAX_HTTP_RECOVERY_ITERATIONS: usize = 3;

struct TurnRecoveryState {
    encoded: Arc<EncodedConverseRequest>,
    auth_refreshed: bool,
    prefix_binding_retried: bool,
}

enum TransportBroker {
    SigV4(Arc<dyn AwsSigningBroker>),
    Bearer(Arc<dyn HttpCredentialBroker>),
}

/// Amazon Bedrock Converse Stream provider (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an opaque [`oms_contracts::SecretHandleId`] inside [`BedrockConfig`].
/// - NEVER holds, inspects, or logs raw AWS secret keys, session tokens, or bearer tokens.
/// - Enforces [`oms_contracts::RedirectPolicy::DenyAll`] (default) through the broker.
pub struct BedrockConverseProvider {
    config: BedrockConfig,
    broker: TransportBroker,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImageBlobResolver>>,
    image_payload_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    logical_call_ids: LogicalCallIdAllocator,
}

impl BedrockConverseProvider {
    /// Construct a [`BedrockConverseProvider`] authenticated via brokered AWS `SigV4`.
    pub fn new_with_sigv4(
        config: BedrockConfig,
        aws_broker: Arc<dyn AwsSigningBroker>,
    ) -> Result<Self, BedrockError> {
        config.validate()?;
        if !matches!(config.auth, BedrockAuthMode::SigV4 { .. }) {
            return Err(BedrockError::InvalidConfig(
                "new_with_sigv4 requires BedrockAuthMode::SigV4".to_owned(),
            ));
        }
        Ok(Self {
            config,
            broker: TransportBroker::SigV4(aws_broker),
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            image_resolver: None,
            image_payload_resolver: None,
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    /// Construct a [`BedrockConverseProvider`] authenticated via brokered
    /// `AWS_BEARER_TOKEN_BEDROCK` (`Authorization: Bearer <secret>`).
    pub fn new_with_bearer(
        config: BedrockConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, BedrockError> {
        config.validate()?;
        if !matches!(config.auth, BedrockAuthMode::BearerToken { .. }) {
            return Err(BedrockError::InvalidConfig(
                "new_with_bearer requires BedrockAuthMode::BearerToken".to_owned(),
            ));
        }
        Ok(Self {
            config,
            broker: TransportBroker::Bearer(http_broker),
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            image_resolver: None,
            image_payload_resolver: None,
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImageBlobResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Attach a bounded [`ImagePayloadResolver`] for native Bedrock Converse multimodal image
    /// wire encoding (`{"image": {"format": ..., "source": {"bytes": "<base64>"}}}`).
    pub fn with_image_payload_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_payload_resolver = Some(resolver);
        self
    }

    /// Override the bounded pre-delta [`RetryPolicy`] used for transient HTTP/stream and
    /// empty-completion retries.
    pub fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config = self.config.with_retry_policy(retry_policy);
        self
    }

    /// Return the effective bounded pre-delta [`RetryPolicy`].
    pub fn retry_policy(&self) -> RetryPolicy {
        self.config.effective_retry_policy()
    }

    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = store;
        self
    }

    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    pub fn config(&self) -> &BedrockConfig {
        &self.config
    }

    pub fn replay_store(&self) -> &Arc<dyn ReplayPayloadStore> {
        &self.replay_store
    }

    fn credential_scope(&self) -> CredentialScope {
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: self.config.account_affinity.clone(),
        }
    }

    /// Build the brokered [`AwsSignedHttpRequest`] for `SigV4` mode.
    pub fn build_sigv4_request(
        &self,
        encoded: &EncodedConverseRequest,
    ) -> Result<AwsSignedHttpRequest, BedrockError> {
        Ok(self.build_sigv4_request_with_epochs(encoded, self.epoch_provider.current_epochs()))
    }

    fn build_sigv4_request_with_epochs(
        &self,
        encoded: &EncodedConverseRequest,
        epochs: EpochSnapshot,
    ) -> AwsSignedHttpRequest {
        let mut headers = self.config.sanitized_custom_headers();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            "application/vnd.amazon.eventstream".to_owned(),
        );

        AwsSignedHttpRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers,
            body: encoded.body_bytes.clone(),
            secret_handle: self.config.auth.secret_handle().clone(),
            credential_scope: Some(self.credential_scope()),
            region: self.config.region.clone(),
            service: BEDROCK_SERVICE_NAME.to_owned(),
            timestamp_unix_secs: self.clock.now_unix_secs(),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        }
    }

    /// Build the brokered [`HttpBrokerRequest`] for Bedrock Bearer Token mode.
    pub fn build_bearer_http_request(
        &self,
        encoded: &EncodedConverseRequest,
    ) -> Result<HttpBrokerRequest, BedrockError> {
        Ok(self
            .build_bearer_http_request_with_epochs(encoded, self.epoch_provider.current_epochs()))
    }

    fn build_bearer_http_request_with_epochs(
        &self,
        encoded: &EncodedConverseRequest,
        epochs: EpochSnapshot,
    ) -> HttpBrokerRequest {
        let mut headers = self.config.sanitized_custom_headers();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            "application/vnd.amazon.eventstream".to_owned(),
        );

        HttpBrokerRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers,
            body: encoded.body_bytes.clone(),
            secret_handle: Some(self.config.auth.secret_handle().clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(self.credential_scope()),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        }
    }

    /// Remove the active AWS credentials from upstream error text. A bearer token is matched by
    /// pattern later, because [`HttpCredentialBroker`] does not reveal it.
    fn scrub_upstream_text(&self, text: &str) -> String {
        match &self.broker {
            TransportBroker::SigV4(aws_broker) => aws_broker.scrub_upstream_text(text),
            TransportBroker::Bearer(_) => text.to_owned(),
        }
    }

    async fn execute_encoded_stream(
        &self,
        encoded: &EncodedConverseRequest,
        epochs: EpochSnapshot,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        match &self.broker {
            TransportBroker::SigV4(aws_broker) => {
                let req = self.build_sigv4_request_with_epochs(encoded, epochs);
                aws_broker.sign_and_execute_stream(req).await
            }
            TransportBroker::Bearer(http_broker) => {
                let req = self.build_bearer_http_request_with_epochs(encoded, epochs);
                http_broker.execute_http_stream(req).await
            }
        }
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(toolUse, toolResult)` exchange groups, signed reasoning spans, and cache boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let mut outline = ProjectionOutline::new(&plan.messages);
        outline.protect_attachments(plan.replay_attachments.iter().filter(|att| {
            att.owner.as_str() == PROVIDER_MODULE_ID && att.replay_mode == ReplayMode::SignedBlock
        }));
        if let Some(last_index) = plan.messages.len().checked_sub(1) {
            outline.mark_cache_position(last_index);
        }
        outline.into_constraints(
            &[
                "preserve_atomic_tool_use_result_pairs",
                "preserve_verbatim_signed_reasoning_content",
                "require_unique_non_empty_tool_use_ids",
            ],
            estimate_input_tokens(plan),
        )
    }

    /// Execute a streaming Bedrock Converse turn returning strongly typed [`BedrockError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, BedrockError> {
        self.stream_turn_typed_with_options(plan, ModelRequestOptions::default(), event_tx)
            .await
    }

    /// Execute a streaming Bedrock Converse turn from a [`ProviderRequestEnvelope`] returning
    /// strongly typed [`BedrockError`].
    pub async fn stream_envelope_typed(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, BedrockError> {
        self.stream_turn_typed_with_options(envelope.plan, envelope.options, event_tx)
            .await
    }

    /// Execute a streaming Bedrock Converse turn with additive [`ModelRequestOptions`]
    /// (`ServiceTier`, `CacheRetention`, `SamplingParams`) returning strongly typed
    /// [`BedrockError`].
    pub async fn stream_turn_typed_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, BedrockError> {
        options.validate()?;

        let mut encode_opts = EncodeOptions::new()
            .with_replay_store(self.replay_store.as_ref())
            .with_request_options(&options);
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(ref img_resolver) = self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(img_resolver.as_ref());
        }
        if let Some(ref payload_resolver) = self.image_payload_resolver {
            encode_opts = encode_opts.with_image_payload_resolver(payload_resolver.as_ref());
        }

        let encoded = encode_converse_request_with_options(&self.config, &plan, &encode_opts)?;
        let parse_options = ParseOptions {
            sentinel_injected: encoded.sentinel_injected,
        };
        let policy = self.config.effective_retry_policy();
        let cancel = CancelSignal::never();
        let turn_id = plan.turn_id;
        // Snapshot epochs ONCE at turn start so policy/lease changes during backoff fail closed
        // with StaleEpoch at the broker instead of silently re-authorizing a retry (RFC-0001 §4.3).
        let epochs = self.epoch_provider.current_epochs();

        let recovery = AsyncMutex::new(TurnRecoveryState {
            encoded: Arc::new(encoded),
            auth_refreshed: false,
            prefix_binding_retried: false,
        });

        run_pre_delta_turn(
            &policy,
            &cancel,
            self.clock.as_ref(),
            &TokioRetrySleeper,
            &event_tx,
            |retry_err| match retry_err {
                PreDeltaRetryError::Cancelled => BedrockError::Broker(SdkError::Cancelled(
                    "Bedrock pre-delta retry cancelled".to_owned(),
                )),
                PreDeltaRetryError::Attempt(err) => err,
            },
            BedrockError::from,
            |_attempt, ack_tracker| {
                let recovery_ref = &recovery;
                let event_tx_ref = &event_tx;
                let parse_options_ref = &parse_options;
                async move {
                    self.execute_single_attempt(
                        turn_id,
                        epochs,
                        recovery_ref,
                        parse_options_ref,
                        event_tx_ref,
                        ack_tracker,
                    )
                    .await
                }
            },
        )
        .await
    }

    async fn execute_single_attempt(
        &self,
        turn_id: oms_contracts::TurnId,
        epochs: EpochSnapshot,
        recovery: &AsyncMutex<TurnRecoveryState>,
        parse_options: &ParseOptions,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, BedrockError> {
        let scrub = |text: &str| self.scrub_upstream_text(text);

        for _ in 0..MAX_HTTP_RECOVERY_ITERATIONS {
            let current_encoded = {
                let guard = recovery.lock().await;
                Arc::clone(&guard.encoded)
            };

            let mut http_stream = match self.execute_encoded_stream(&current_encoded, epochs).await
            {
                Ok(stream) => stream,
                Err(sdk_err) => return classify_broker_error(sdk_err),
            };

            if !(200..300).contains(&http_stream.status) {
                let mut err_body = Vec::new();
                while let Some(chunk_res) = http_stream.chunks.recv().await {
                    if let Ok(chunk) = chunk_res {
                        let remaining = (64 * 1024usize).saturating_sub(err_body.len());
                        if remaining == 0 {
                            break;
                        }
                        err_body.extend(chunk.iter().take(remaining).copied());
                    }
                }
                let (provider_code, body_excerpt) = parse_http_error_excerpt(&err_body, &scrub);
                let http_outcome = classify_http_response(
                    http_stream.status,
                    &http_stream.headers,
                    self.clock.now_unix_ms(),
                );
                let context_overflow = crate::error::is_bedrock_context_overflow(
                    http_stream.status,
                    provider_code.as_deref(),
                    &body_excerpt,
                );
                let retryable = http_outcome.is_retryable() && !context_overflow;
                let err = BedrockError::HttpStatus {
                    status: http_stream.status,
                    provider_code,
                    body_excerpt,
                    retryable,
                    retry_after: http_outcome.retry_after(),
                };

                // 1. Dynamic AWS credential refresh on 401/403 (single transparent retry).
                if matches!(http_stream.status, 401 | 403) {
                    let should_try_refresh = {
                        let guard = recovery.lock().await;
                        !guard.auth_refreshed
                    };
                    if should_try_refresh {
                        if let TransportBroker::SigV4(ref aws_broker) = self.broker {
                            if aws_broker
                                .invalidate_credentials(
                                    self.config.auth.secret_handle(),
                                    &self.config.region,
                                )
                                .await
                            {
                                let mut guard = recovery.lock().await;
                                guard.auth_refreshed = true;
                                continue;
                            }
                        }
                    }
                }

                // 2. Anthropic thinking prefix-binding mismatch recovery (single transparent retry).
                if self.config.prefix_mismatch_behavior
                    != Some(BedrockPrefixMismatchBehavior::Error)
                    && err.is_thinking_prefix_binding_error()
                {
                    let mut guard = recovery.lock().await;
                    if !guard.prefix_binding_retried {
                        let (stripped_body, removed_any) =
                            strip_reasoning_content_from_body(&guard.encoded.body);
                        if removed_any {
                            match serde_json::to_vec(&stripped_body) {
                                Ok(bytes) => {
                                    let mut updated = (*guard.encoded).clone();
                                    updated.body_bytes = bytes;
                                    updated.body = stripped_body;
                                    guard.encoded = Arc::new(updated);
                                    guard.prefix_binding_retried = true;
                                    continue;
                                }
                                Err(json_err) => {
                                    return PreDeltaAttemptOutcome::FatalError(BedrockError::Json(
                                        json_err.to_string(),
                                    ));
                                }
                            }
                        }
                    }
                }

                // 3. Classify transient HTTP failure for shared pre-delta retry executor.
                if !retryable {
                    return PreDeltaAttemptOutcome::FatalError(err);
                }
                return match http_outcome {
                    RetryableHttpOutcome::Retryable { retry_after, .. } => {
                        PreDeltaAttemptOutcome::RetryableError {
                            error: err,
                            emitted_any_delta: false,
                            retry_after,
                        }
                    }
                    RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                        PreDeltaAttemptOutcome::FatalError(err)
                    }
                };
            }

            let response_id = http_stream
                .headers
                .get("x-amzn-requestid")
                .or_else(|| http_stream.headers.get("x-amzn-request-id"))
                .cloned();

            let parse_ctx = ParseContext {
                turn_id,
                covered_entries: current_encoded.covered_entries.clone(),
                base_projection_digest: current_encoded.next_projection_digest.clone(),
                compatibility_key: current_encoded.compatibility_key.clone(),
                now_unix_ms: self.clock.now_unix_ms(),
                response_id,
            };

            let mut gate = EventGate::pre_delta_with_ack(event_tx, ack_tracker.clone());
            return match parse_converse_stream_receiver_gated(
                http_stream.chunks,
                &parse_ctx,
                parse_options,
                &self.logical_call_ids,
                Some(self.replay_store.as_ref()),
                event_tx,
                &mut gate,
                &scrub,
            )
            .await
            {
                Ok(parsed) => classify_turn_completion(parsed.turn_result, gate),
                Err(err)
                    if !gate.emitted_any_delta()
                        && matches!(
                            err,
                            BedrockError::StreamException {
                                retryable: true,
                                ..
                            } | BedrockError::IncompleteStream(_)
                        ) =>
                {
                    let retry_after =
                        parse_retry_after_headers(&http_stream.headers, self.clock.now_unix_ms());
                    PreDeltaAttemptOutcome::RetryableError {
                        error: err,
                        emitted_any_delta: false,
                        retry_after,
                    }
                }
                Err(err) => PreDeltaAttemptOutcome::FatalError(err),
            };
        }

        PreDeltaAttemptOutcome::FatalError(BedrockError::MalformedResponse(
            "Bedrock HTTP recovery iteration cap exceeded".to_owned(),
        ))
    }
}

#[async_trait]
impl Provider for BedrockConverseProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_MODULE_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_envelope_typed(envelope, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

fn estimate_input_tokens(plan: &ProviderRequestPlan) -> u64 {
    let mut chars = 0usize;
    for msg in &plan.messages {
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } | ContentBlock::Reasoning { text, .. } => {
                    chars = chars.saturating_add(text.len());
                }
                ContentBlock::ToolCall(spec) => {
                    chars = chars
                        .saturating_add(spec.tool_name.len())
                        .saturating_add(spec.arguments_json.to_string().len());
                }
                ContentBlock::ToolResult(res) => {
                    chars = chars.saturating_add(res.tool_name.len() + 32);
                }
                _ => {}
            }
        }
    }
    ((chars / 4) as u64).max(1)
}

fn classify_broker_error(
    sdk_err: SdkError,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, BedrockError> {
    if !is_retryable_sdk_error(&sdk_err) {
        return PreDeltaAttemptOutcome::FatalError(BedrockError::Broker(sdk_err));
    }

    let retry_after = match &sdk_err {
        SdkError::ProviderRejected { retry_after, .. } => *retry_after,
        _ => None,
    };
    PreDeltaAttemptOutcome::RetryableError {
        error: BedrockError::Broker(sdk_err),
        emitted_any_delta: false,
        retry_after,
    }
}

fn parse_http_error_excerpt(body: &[u8], scrub: UpstreamScrub<'_>) -> (Option<String>, String) {
    if let Ok(val) = serde_json::from_slice::<Value>(body) {
        let code = val
            .get("__type")
            .or_else(|| val.get("code"))
            .and_then(Value::as_str)
            .map(|raw_code| scrub_error_label(&scrub(raw_code)));
        if let Some(msg) = val
            .get("message")
            .or_else(|| val.get("Message"))
            .and_then(Value::as_str)
        {
            return (code, scrub_error_message(&scrub(msg)));
        }
    }
    let text = scrub(&String::from_utf8_lossy(body));
    (None, upstream_body_excerpt(text.as_bytes(), &[]))
}
