//! [`BedrockConverseProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! over brokered AWS `SigV4` ([`AwsSigningBroker`]) or brokered Bedrock Bearer Token
//! ([`HttpCredentialBroker`]) transport (RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! Runtime resilience features:
//! - Automatic single credential cache invalidation + retry on HTTP 401/403 in dynamic `SigV4` mode
//! - Automatic single prefix-binding recovery retry on HTTP 400 thinking-block mismatch
//!   (stripping `reasoningContent` unless `BedrockPrefixMismatchBehavior::Error`)
//! - Optional pre-delta transient retries (`408/424/429/500/502/503/504`, retryable in-stream
//!   exceptions, and premature EOF before any delta) with `Retry-After` & exponential backoff
//! - AWS secret scrubbing and size limits on every surfaced HTTP and in-stream error.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ContentBlock, ExecutionOwner, HttpBrokerRequest, LogicalCallId, MessageRole,
    ProjectionConstraints, ProviderEvent, ProviderRequestPlan, ProviderTurnResult, ReplayMode,
    SpanRange,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::{
    config::{
        BedrockAuthMode, BedrockConfig, BedrockPrefixMismatchBehavior, Clock, EpochProvider,
        LogicalCallIdAllocator, PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedConverseRequest, ImageBlobResolver,
        encode_converse_request_with_options, strip_reasoning_content_from_body,
    },
    error::{
        BedrockError, is_retryable_status, scrub_error_label, scrub_error_message,
        upstream_body_excerpt,
    },
    parse::{ParseContext, ParseOptions, UpstreamScrub, parse_converse_stream_receiver_scrubbed},
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
    sigv4::{AwsSignedHttpRequest, AwsSigningBroker, BEDROCK_SERVICE_NAME},
};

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

    /// Build the brokered [`AwsSignedHttpRequest`] for `SigV4` mode.
    pub fn build_sigv4_request(
        &self,
        encoded: &EncodedConverseRequest,
    ) -> Result<AwsSignedHttpRequest, BedrockError> {
        let mut headers = self.config.sanitized_custom_headers();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            "application/vnd.amazon.eventstream".to_owned(),
        );
        let epochs = self.epoch_provider.current_epochs();

        Ok(AwsSignedHttpRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers,
            body: encoded.body_bytes.clone(),
            secret_handle: self.config.auth.secret_handle().clone(),
            region: self.config.region.clone(),
            service: BEDROCK_SERVICE_NAME.to_owned(),
            timestamp_unix_secs: self.clock.now_unix_secs(),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Build the brokered [`HttpBrokerRequest`] for Bedrock Bearer Token mode.
    pub fn build_bearer_http_request(
        &self,
        encoded: &EncodedConverseRequest,
    ) -> Result<HttpBrokerRequest, BedrockError> {
        let mut headers = self.config.sanitized_custom_headers();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            "application/vnd.amazon.eventstream".to_owned(),
        );
        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers,
            body: encoded.body_bytes.clone(),
            secret_handle: Some(self.config.auth.secret_handle().clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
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
    ) -> Result<HttpBrokerStreamResponse, BedrockError> {
        match &self.broker {
            TransportBroker::SigV4(aws_broker) => {
                let req = self.build_sigv4_request(encoded)?;
                aws_broker
                    .sign_and_execute_stream(req)
                    .await
                    .map_err(BedrockError::Broker)
            }
            TransportBroker::Bearer(http_broker) => {
                let req = self.build_bearer_http_request(encoded)?;
                http_broker
                    .execute_http_stream(req)
                    .await
                    .map_err(BedrockError::Broker)
            }
        }
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(toolUse, toolResult)` exchange groups, signed reasoning spans, and cache boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let messages = &plan.messages;
        let mut atomic_exchange_groups: Vec<Vec<u64>> = Vec::new();
        let mut entry_to_group_idx: HashMap<u64, usize> = HashMap::new();
        let mut call_logical_to_group: HashMap<LogicalCallId, usize> = HashMap::new();
        let mut call_native_to_group: HashMap<String, usize> = HashMap::new();

        for msg in messages {
            if msg.role == MessageRole::Assistant {
                let host_calls: Vec<_> = msg
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::ToolCall(spec)
                            if spec.execution_owner == ExecutionOwner::Host =>
                        {
                            Some(spec)
                        }
                        _ => None,
                    })
                    .collect();

                if !host_calls.is_empty() {
                    let group_idx = atomic_exchange_groups.len();
                    atomic_exchange_groups.push(vec![msg.entry_id]);
                    entry_to_group_idx.insert(msg.entry_id, group_idx);
                    for spec in host_calls {
                        call_logical_to_group.insert(spec.logical_call_id, group_idx);
                        if let Some(ref pid) = spec.provider_call_id {
                            call_native_to_group.insert(pid.as_str().to_owned(), group_idx);
                        }
                    }
                }
            } else {
                let mut matched_groups: BTreeSet<usize> = BTreeSet::new();
                for block in &msg.content {
                    if let ContentBlock::ToolResult(res) = block {
                        if let Some(&g_idx) = call_logical_to_group.get(&res.logical_call_id) {
                            matched_groups.insert(g_idx);
                        } else if let Some(ref pid) = res.provider_call_id {
                            if let Some(&g_idx) = call_native_to_group.get(pid.as_str()) {
                                matched_groups.insert(g_idx);
                            }
                        }
                    }
                }
                for g_idx in matched_groups {
                    if let Some(group) = atomic_exchange_groups.get_mut(g_idx) {
                        if !group.contains(&msg.entry_id) {
                            group.push(msg.entry_id);
                        }
                        entry_to_group_idx.insert(msg.entry_id, g_idx);
                    }
                }
            }
        }

        let mut protected_spans: Vec<SpanRange> = Vec::new();
        let mut protected_indices: HashSet<usize> = HashSet::new();

        // Protect leading system/developer prefix.
        let mut leading_sys_end: Option<usize> = None;
        for (idx, msg) in messages.iter().enumerate() {
            if matches!(msg.role, MessageRole::System | MessageRole::Developer) {
                leading_sys_end = Some(idx);
                protected_indices.insert(idx);
            } else {
                break;
            }
        }
        if let (Some(first), Some(last)) = (
            messages.first(),
            leading_sys_end.and_then(|end_idx| messages.get(end_idx)),
        ) {
            protected_spans.push(SpanRange {
                start_entry: first.entry_id,
                end_entry: last.entry_id,
            });
        }

        // Protect any messages covered by compatible signed reasoning attachments.
        let entry_to_index: HashMap<u64, usize> = messages
            .iter()
            .enumerate()
            .map(|(index, message)| (message.entry_id, index))
            .collect();
        for att in &plan.replay_attachments {
            if att.owner.as_str() == PROVIDER_MODULE_ID
                && att.replay_mode == ReplayMode::SignedBlock
            {
                if let (Some(&first), Some(&last)) =
                    (att.covered_entries.first(), att.covered_entries.last())
                {
                    let span = SpanRange {
                        start_entry: first,
                        end_entry: last,
                    };
                    if !protected_spans.contains(&span) {
                        protected_spans.push(span);
                    }
                    for entry_id in &att.covered_entries {
                        if let Some(&idx) = entry_to_index.get(entry_id) {
                            protected_indices.insert(idx);
                        }
                    }
                }
            }
        }

        // Protect active tail entry or atomic group.
        if let Some(last_msg) = messages.last() {
            if let Some(&g_idx) = entry_to_group_idx.get(&last_msg.entry_id) {
                if let Some(group) = atomic_exchange_groups.get(g_idx) {
                    if let (Some(&first), Some(&last)) = (group.first(), group.last()) {
                        let span = SpanRange {
                            start_entry: first,
                            end_entry: last,
                        };
                        if !protected_spans.contains(&span) {
                            protected_spans.push(span);
                        }
                        for entry_id in group {
                            if let Some(&idx) = entry_to_index.get(entry_id) {
                                protected_indices.insert(idx);
                            }
                        }
                    }
                }
            } else {
                let last_idx = messages.len() - 1;
                if !protected_indices.contains(&last_idx) {
                    protected_indices.insert(last_idx);
                    protected_spans.push(SpanRange {
                        start_entry: last_msg.entry_id,
                        end_entry: last_msg.entry_id,
                    });
                }
            }
        }

        let mut warm_boundaries = BTreeSet::new();
        let mut cacheable_positions = BTreeSet::new();
        if let Some(end_idx) = leading_sys_end {
            let pos = u32::try_from(end_idx).unwrap_or(u32::MAX);
            warm_boundaries.insert(pos);
            cacheable_positions.insert(pos);
        }
        if !messages.is_empty() {
            let tail = u32::try_from(messages.len() - 1).unwrap_or(u32::MAX);
            warm_boundaries.insert(tail);
            cacheable_positions.insert(tail);
        }

        let mut permitted_rewrite_regions = Vec::new();
        let mut region_start: Option<u64> = None;
        let mut region_end: Option<u64> = None;
        for (idx, msg) in messages.iter().enumerate() {
            if protected_indices.contains(&idx) {
                if let (Some(start_entry), Some(end_entry)) =
                    (region_start.take(), region_end.take())
                {
                    permitted_rewrite_regions.push(SpanRange {
                        start_entry,
                        end_entry,
                    });
                }
            } else {
                if region_start.is_none() {
                    region_start = Some(msg.entry_id);
                }
                region_end = Some(msg.entry_id);
            }
        }
        if let (Some(start_entry), Some(end_entry)) = (region_start, region_end) {
            permitted_rewrite_regions.push(SpanRange {
                start_entry,
                end_entry,
            });
        }

        ProjectionConstraints {
            protected_spans,
            atomic_exchange_groups,
            cacheable_block_positions: cacheable_positions.into_iter().collect(),
            warm_prefix_boundaries: warm_boundaries.into_iter().collect(),
            permitted_rewrite_regions,
            native_replay_requirements: vec![
                "preserve_atomic_tool_use_result_pairs".to_owned(),
                "preserve_verbatim_signed_reasoning_content".to_owned(),
                "require_unique_non_empty_tool_use_ids".to_owned(),
            ],
            estimated_input_cost: estimate_input_tokens(plan),
        }
    }

    /// Execute a streaming Bedrock Converse turn returning strongly typed [`BedrockError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, BedrockError> {
        let mut encode_opts = EncodeOptions::new().with_replay_store(self.replay_store.as_ref());
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(ref img_resolver) = self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(img_resolver.as_ref());
        }

        let mut encoded = encode_converse_request_with_options(&self.config, &plan, &encode_opts)?;
        let parse_options = ParseOptions {
            sentinel_injected: encoded.sentinel_injected,
        };

        let scrub = |text: &str| self.scrub_upstream_text(text);
        let mut auth_refreshed = false;
        let mut prefix_binding_retried = false;
        let mut transient_retries = 0u32;

        loop {
            let mut http_stream = self.execute_encoded_stream(&encoded).await?;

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
                let err = BedrockError::HttpStatus {
                    status: http_stream.status,
                    provider_code,
                    body_excerpt,
                    retryable: is_retryable_status(http_stream.status),
                };

                // 1. Dynamic AWS credential refresh on 401/403 (single transparent retry).
                if matches!(http_stream.status, 401 | 403) && !auth_refreshed {
                    if let TransportBroker::SigV4(ref aws_broker) = self.broker {
                        if aws_broker
                            .invalidate_credentials(
                                self.config.auth.secret_handle(),
                                &self.config.region,
                            )
                            .await
                        {
                            auth_refreshed = true;
                            continue;
                        }
                    }
                }

                // 2. Anthropic thinking prefix-binding mismatch recovery (single transparent retry).
                if !prefix_binding_retried
                    && self.config.prefix_mismatch_behavior
                        != Some(BedrockPrefixMismatchBehavior::Error)
                    && err.is_thinking_prefix_binding_error()
                {
                    let (stripped_body, removed_any) =
                        strip_reasoning_content_from_body(&encoded.body);
                    if removed_any {
                        encoded.body_bytes = serde_json::to_vec(&stripped_body)
                            .map_err(|error| BedrockError::Json(error.to_string()))?;
                        encoded.body = stripped_body;
                        prefix_binding_retried = true;
                        continue;
                    }
                }

                // 3. Transient retryable HTTP status with Retry-After / bounded backoff.
                if err.is_retryable() && transient_retries < self.config.max_retries {
                    let delay = compute_retry_delay_ms(
                        &http_stream.headers,
                        self.config.retry_base_delay_ms,
                        transient_retries,
                    );
                    transient_retries += 1;
                    if delay > 0 {
                        tokio::time::sleep(Duration::from_millis(delay)).await;
                    }
                    continue;
                }

                return Err(err);
            }

            let response_id = http_stream
                .headers
                .get("x-amzn-requestid")
                .or_else(|| http_stream.headers.get("x-amzn-request-id"))
                .cloned();

            let parse_ctx = ParseContext {
                turn_id: plan.turn_id,
                covered_entries: encoded.covered_entries.clone(),
                base_projection_digest: encoded.next_projection_digest.clone(),
                compatibility_key: encoded.compatibility_key.clone(),
                now_unix_ms: self.clock.now_unix_ms(),
                response_id,
            };

            let mut emitted_any_observable = false;
            match parse_converse_stream_receiver_scrubbed(
                http_stream.chunks,
                &parse_ctx,
                &parse_options,
                &self.logical_call_ids,
                Some(self.replay_store.as_ref()),
                &event_tx,
                &mut emitted_any_observable,
                &scrub,
            )
            .await
            {
                Ok(outcome) => return Ok(outcome.turn_result),
                Err(err)
                    if !emitted_any_observable
                        && err.is_retryable()
                        && transient_retries < self.config.max_retries =>
                {
                    let delay = compute_retry_delay_ms(
                        &http_stream.headers,
                        self.config.retry_base_delay_ms,
                        transient_retries,
                    );
                    transient_retries += 1;
                    if delay > 0 {
                        tokio::time::sleep(Duration::from_millis(delay)).await;
                    }
                }
                Err(err) => return Err(err),
            }
        }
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
}

fn compute_retry_delay_ms(
    headers: &std::collections::BTreeMap<String, String>,
    base_delay_ms: u64,
    attempt: u32,
) -> u64 {
    if let Some(ra) = headers.get("retry-after") {
        if let Ok(secs) = ra.trim().parse::<u64>() {
            return secs.min(30).saturating_mul(1_000);
        }
    }
    let mult = 1u64.checked_shl(attempt.min(10)).unwrap_or(1_024);
    base_delay_ms.saturating_mul(mult).min(10_000)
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
