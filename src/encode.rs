//! Amazon Bedrock Converse Stream request encoder (RFC-0001 v5 §4.4 Slot 1, R9–R11, B4).
//!
//! Encodes a frozen [`ProviderRequestPlan`] into a Bedrock Converse JSON body:
//! - `system`: text blocks + optional `{ "cachePoint": { "type": "default" } }`. Prompt
//!   contributions of the `SystemInstructions` region are here. Text of
//!   the current turn (`TurnLocalRecall`, `VolatileTail`) follows the last user message, so that
//!   the history before it stays the same. All other regions are in the first user message
//! - `messages`: strictly alternating `user`/`assistant` Converse turns (merging consecutive
//!   `user` turns automatically), `text`, multimodal `image` blocks, `toolUse`, merged
//!   `toolResult` (ordered canonically by `toolUseId`, enforcing non-empty content on error
//!   statuses, and hoisting images out of error/unsupported `toolResult`s), verbatim
//!   signed/redacted `reasoningContent` replayed only from compatible [`oms_contracts::ReplayAttachment`]s
//!   with dual-form redacted-over-summary preference, and prioritized cache checkpoints
//! - `toolConfig`: `{ "tools": [...], "toolChoice"?: ... }` plus per-request `__no_tools__`
//!   sentinel injection when history contains tools but the current turn disables tools
//! - `guardrailConfig`: optional Amazon Bedrock Guardrails (`guardrailIdentifier`, `guardrailVersion`, `trace`)
//! - `requestMetadata`: AWS-sanitized key-value metadata (max 16 entries, <=256 chars)
//! - `inferenceConfig`: `maxTokens`, `temperature`, `topP`
//! - `additionalModelRequestFields` & `additionalModelResponseFieldPaths`: Anthropic adaptive /
//!   fixed-budget / prefix-binding thinking, interleaved beta, and OpenAI/Ergo `reasoning.effort`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use base64::Engine as _;
use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId,
    MessageRole, ProviderCallId, ProviderRequestPlan, ReplayCompatibilityKey, ReplayMode,
    ToolDescriptor, ToolOutcome, ToolResultBlock, TurnId,
};
use oms_provider_support::{full_history_call_ids, resolve_request_contributions};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};
use serde_json::{Map, Value, json};

use crate::{
    config::{
        BEDROCK_INTERLEAVED_THINKING_BETA, BEDROCK_NO_TOOLS_SENTINEL, BedrockConfig,
        BedrockPrefixMismatchBehavior, BedrockPromptCacheTtl, BedrockThinkingConfig,
        BedrockToolChoice, PROVIDER_MODULE_ID, sanitize_request_metadata,
    },
    error::{BedrockError, MalformedCorrelationKind, scrub_error_label},
    replay::{
        BedrockReasoningBlockKind, BedrockSignedReasoningPayload, ReplayPayloadStore,
        load_verified_payload,
    },
};

/// Optional resolver loading raw image bytes for [`ContentBlock::ImageRef`] attachments.
pub trait ImageBlobResolver: Send + Sync {
    fn resolve_image(&self, blob_ref: &BlobRef, media_type: &str) -> Option<Vec<u8>>;
}

/// Simple in-memory [`ImageBlobResolver`] keyed by [`BlobRef`].
#[derive(Debug, Default, Clone)]
pub struct InMemoryImageBlobResolver {
    blobs: BTreeMap<BlobRef, Vec<u8>>,
}

impl InMemoryImageBlobResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, blob_ref: BlobRef, bytes: Vec<u8>) {
        self.blobs.insert(blob_ref, bytes);
    }
}

impl ImageBlobResolver for InMemoryImageBlobResolver {
    fn resolve_image(&self, blob_ref: &BlobRef, _media_type: &str) -> Option<Vec<u8>> {
        self.blobs.get(blob_ref).cloned()
    }
}

/// Options controlling Bedrock Converse request encoding.
#[derive(Default)]
pub struct EncodeOptions<'a> {
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    pub replay_store: Option<&'a dyn ReplayPayloadStore>,
    pub image_resolver: Option<&'a dyn ImageBlobResolver>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new() -> Self {
        Self {
            contribution_resolver: None,
            replay_store: None,
            image_resolver: None,
        }
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    pub const fn with_replay_store(mut self, store: &'a dyn ReplayPayloadStore) -> Self {
        self.replay_store = Some(store);
        self
    }

    pub const fn with_image_resolver(mut self, resolver: &'a dyn ImageBlobResolver) -> Self {
        self.image_resolver = Some(resolver);
        self
    }
}

/// Result of encoding a [`ProviderRequestPlan`] for Bedrock Converse Stream.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedConverseRequest {
    /// Resolved Bedrock Converse Stream endpoint URL for the effective model.
    pub endpoint_url: String,
    /// Effective model identifier used in the endpoint path.
    pub model: String,
    /// Structured Converse request JSON body.
    pub body: Value,
    /// UTF-8 serialized JSON bytes sent to the HTTP/SigV4 broker.
    pub body_bytes: Vec<u8>,
    /// Projection digest covering all messages in `plan.messages`.
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection and replay attachments.
    pub compatibility_key: ReplayCompatibilityKey,
    /// Number of foreign or compatibility-mismatched replay attachments safely ignored.
    pub stripped_foreign_attachments: usize,
    /// `true` when `__no_tools__` placeholder `toolConfig` was injected for tool-bearing history.
    pub sentinel_injected: bool,
    /// `true` when Anthropic thinking prefix-binding controls were attached to this request.
    pub thinking_prefix_binding_active: bool,
}

/// Resolve effective Bedrock model identifier (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(config: &'a BedrockConfig, plan: &'a ProviderRequestPlan) -> &'a str {
    let trimmed = plan.model.trim();
    if trimmed.is_empty() {
        config.model.as_str()
    } else {
        trimmed
    }
}

/// Map a MIME media type to a Bedrock Converse `image.format` string.
pub fn bedrock_image_format(media_type: &str) -> Option<&'static str> {
    let normalized = media_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match normalized.as_str() {
        "image/jpeg" | "image/jpg" => Some("jpeg"),
        "image/png" => Some("png"),
        "image/gif" => Some("gif"),
        "image/webp" => Some("webp"),
        _ => None,
    }
}

fn encode_image_block(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: Option<&dyn ImageBlobResolver>,
) -> Option<Value> {
    let format = bedrock_image_format(media_type)?;
    let bytes = resolver?.resolve_image(blob_ref, media_type)?;
    if bytes.is_empty() {
        return None;
    }
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    Some(json!({
        "image": {
            "format": format,
            "source": {
                "bytes": encoded
            }
        }
    }))
}

/// Compute a deterministic projection digest covering canonical messages and tools.
pub fn compute_projection_digest(
    config: &BedrockConfig,
    plan: &ProviderRequestPlan,
) -> Result<ContentDigest, BedrockError> {
    let digest_input = json!({
        "provider": PROVIDER_MODULE_ID,
        "region": config.region,
        "model": effective_model(config, plan),
        "messages": plan.messages,
        "tools": plan.tools.iter().map(|tool| &tool.tool_id).collect::<Vec<_>>(),
    });
    let bytes =
        serde_json::to_vec(&digest_input).map_err(|error| BedrockError::Json(error.to_string()))?;
    Ok(ContentDigest::sha256_of(&bytes))
}

/// Encode a canonical [`ToolDescriptor`] into Bedrock Converse `toolSpec`.
///
/// Omits `description` when empty because Bedrock rejects empty descriptions (`minLength: 1`).
pub fn encode_tool_spec(desc: &ToolDescriptor) -> Value {
    let mut spec = Map::new();
    spec.insert("name".to_owned(), Value::String(desc.tool_id.clone()));
    if !desc.description.trim().is_empty() {
        spec.insert(
            "description".to_owned(),
            Value::String(desc.description.clone()),
        );
    }
    let schema = if desc.input_schema_json.is_object() {
        desc.input_schema_json.clone()
    } else {
        json!({ "type": "object", "properties": {} })
    };
    spec.insert("inputSchema".to_owned(), json!({ "json": schema }));
    json!({ "toolSpec": Value::Object(spec) })
}

/// Encode a canonical [`ToolOutcome`] into `(content_text, is_error)` enforcing the
/// non-empty text invariant whenever `status == "error"`.
pub fn encode_tool_outcome(outcome: &ToolOutcome) -> (String, bool) {
    let (text, _images, is_error) = encode_tool_outcome_multimodal(outcome, None);
    (text, is_error)
}

fn encode_tool_outcome_multimodal(
    outcome: &ToolOutcome,
    image_resolver: Option<&dyn ImageBlobResolver>,
) -> (String, Vec<Value>, bool) {
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut parts = Vec::new();
            let mut images = Vec::new();
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } if !text.is_empty() => parts.push(text.clone()),
                    ContentBlock::ImageRef {
                        blob_ref,
                        media_type,
                    } => {
                        if let Some(img) = encode_image_block(blob_ref, media_type, image_resolver)
                        {
                            images.push(img);
                        } else {
                            parts.push(format!("[image: {media_type} ({blob_ref})]"));
                        }
                    }
                    ContentBlock::ArtifactRef {
                        blob_ref,
                        media_type,
                        label,
                    } => {
                        let lbl = label.as_deref().unwrap_or("artifact");
                        parts.push(format!("[{lbl}: {media_type} ({blob_ref})]"));
                    }
                    ContentBlock::Redacted { reason, .. } => {
                        parts.push(format!("[redacted: {reason}]"));
                    }
                    _ => {}
                }
            }
            let joined = parts.join("\n");
            if output.is_error {
                let text = if joined.trim().is_empty() {
                    if images.is_empty() {
                        "Tool execution returned an error.".to_owned()
                    } else {
                        "(see attached image)".to_owned()
                    }
                } else {
                    joined
                };
                (text, images, true)
            } else {
                let text = if joined.is_empty() {
                    if images.is_empty() {
                        "(ok)".to_owned()
                    } else {
                        "(see attached image)".to_owned()
                    }
                } else {
                    joined
                };
                (text, images, false)
            }
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => {
            let detail = if message.trim().is_empty() {
                format!("Tool failed with code `{error_code}` (retryable={retryable}).")
            } else {
                format!("Tool failed [{error_code}] (retryable={retryable}): {message}")
            };
            (detail, Vec::new(), true)
        }
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => {
            let detail = if reason.trim().is_empty() {
                format!("Tool execution denied (hard_denial={hard_denial}).")
            } else {
                format!("Tool execution denied (hard_denial={hard_denial}): {reason}")
            };
            (detail, Vec::new(), true)
        }
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => {
            let detail = if reason.trim().is_empty() {
                format!("Tool execution cancelled (non_execution_proven={non_execution_proven}).")
            } else {
                format!(
                    "Tool execution cancelled (non_execution_proven={non_execution_proven}): {reason}"
                )
            };
            (detail, Vec::new(), true)
        }
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => {
            let detail = if reason.trim().is_empty() {
                format!(
                    "Tool execution outcome unknown (last_observed_state={last_observed_state:?})."
                )
            } else {
                format!(
                    "Tool execution outcome unknown (last_observed_state={last_observed_state:?}): {reason}"
                )
            };
            (detail, Vec::new(), true)
        }
    }
}

fn cache_point_block(ttl: Option<BedrockPromptCacheTtl>) -> Value {
    let mut cp = Map::new();
    cp.insert("type".to_owned(), Value::String("default".to_owned()));
    if let Some(wire_ttl) = ttl.and_then(BedrockPromptCacheTtl::wire_ttl) {
        cp.insert("ttl".to_owned(), Value::String(wire_ttl.to_owned()));
    }
    json!({ "cachePoint": Value::Object(cp) })
}

fn text_blocks(texts: Vec<String>) -> Vec<Value> {
    texts
        .into_iter()
        .map(|text| json!({ "text": text }))
        .collect()
}

/// Index of the last wire message and the number of its blocks, if it is a user message.
fn end_of_last_user_message(wire_messages: &[Value]) -> Option<(usize, usize)> {
    let last = wire_messages.last()?;
    if last.get("role").and_then(Value::as_str) != Some("user") {
        return None;
    }
    let block_count = last.get("content")?.as_array()?.len();
    Some((wire_messages.len().checked_sub(1)?, block_count))
}

fn push_or_merge_user_message(wire_messages: &mut Vec<Value>, mut content: Vec<Value>) {
    if content.is_empty() {
        return;
    }
    if let Some(last) = wire_messages.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some("user") {
            if let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut) {
                arr.append(&mut content);
                return;
            }
        }
    }
    wire_messages.push(json!({ "role": "user", "content": content }));
}

fn build_additional_model_request_fields(
    thinking: Option<&BedrockThinkingConfig>,
    prefix_mismatch: Option<BedrockPrefixMismatchBehavior>,
    supports_output_config_effort: bool,
) -> (Option<Value>, bool) {
    let Some(thinking) = thinking else {
        return (None, false);
    };
    match thinking {
        BedrockThinkingConfig::Disabled => {
            let mut fields = Map::new();
            fields.insert("thinking".to_owned(), json!({ "type": "disabled" }));
            if supports_output_config_effort {
                fields.insert("output_config".to_owned(), json!({ "effort": "low" }));
            }
            (Some(Value::Object(fields)), false)
        }
        BedrockThinkingConfig::Enabled {
            budget_tokens,
            display,
            interleaved,
        } => {
            let mut thinking_obj = Map::new();
            thinking_obj.insert("type".to_owned(), Value::String("enabled".to_owned()));
            thinking_obj.insert("budget_tokens".to_owned(), json!(budget_tokens));
            if let Some(mode) = display {
                thinking_obj.insert(
                    "display".to_owned(),
                    Value::String(mode.as_str().to_owned()),
                );
            }
            let prefix_binding = if let Some(behavior) = prefix_mismatch {
                thinking_obj.insert(
                    "block_binding".to_owned(),
                    json!({ "prefix_mismatch_behavior": behavior.as_str() }),
                );
                true
            } else {
                false
            };
            let mut fields = Map::new();
            fields.insert("thinking".to_owned(), Value::Object(thinking_obj));
            if *interleaved {
                fields.insert(
                    "anthropic_beta".to_owned(),
                    json!([BEDROCK_INTERLEAVED_THINKING_BETA]),
                );
            }
            (Some(Value::Object(fields)), prefix_binding)
        }
        BedrockThinkingConfig::Adaptive { effort, display } => {
            let mut thinking_obj = Map::new();
            thinking_obj.insert("type".to_owned(), Value::String("adaptive".to_owned()));
            if let Some(mode) = display {
                thinking_obj.insert(
                    "display".to_owned(),
                    Value::String(mode.as_str().to_owned()),
                );
            }
            let prefix_binding = if let Some(behavior) = prefix_mismatch {
                thinking_obj.insert(
                    "block_binding".to_owned(),
                    json!({ "prefix_mismatch_behavior": behavior.as_str() }),
                );
                true
            } else {
                false
            };
            (
                Some(json!({
                    "thinking": Value::Object(thinking_obj),
                    "output_config": { "effort": effort.as_str() }
                })),
                prefix_binding,
            )
        }
        BedrockThinkingConfig::ReasoningEffort { effort, summary } => {
            let mut reasoning = Map::new();
            reasoning.insert("effort".to_owned(), Value::String(effort.clone()));
            if let Some(sum) = summary {
                reasoning.insert("summary".to_owned(), Value::String(sum.as_str().to_owned()));
            }
            (
                Some(json!({ "reasoning": Value::Object(reasoning) })),
                false,
            )
        }
    }
}

fn wire_messages_contain_tools(wire_messages: &[Value]) -> bool {
    wire_messages.iter().any(|msg| {
        msg.get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().any(|block| {
                    block.get("toolUse").is_some() || block.get("toolResult").is_some()
                })
            })
    })
}

fn encode_tool_choice(choice: &BedrockToolChoice) -> Option<Value> {
    match choice {
        BedrockToolChoice::Auto => Some(json!({ "auto": {} })),
        BedrockToolChoice::Any => Some(json!({ "any": {} })),
        BedrockToolChoice::None => None,
        BedrockToolChoice::Tool { name } => Some(json!({ "tool": { "name": name } })),
    }
}

/// Strip every `reasoningContent` block from a serialized Bedrock Converse request body
/// (used for a single recovery retry when Bedrock rejects historical thinking prefix bindings).
///
/// Returns `(stripped_body, removed_any)`. If removing `reasoningContent` would leave a
/// message's `content` array empty, inserts a minimal placeholder text block so Bedrock's
/// strict alternating turn validation remains satisfied.
pub fn strip_reasoning_content_from_body(body: &Value) -> (Value, bool) {
    let mut cloned = body.clone();
    let mut removed_any = false;
    if let Some(messages) = cloned.get_mut("messages").and_then(Value::as_array_mut) {
        for msg in messages.iter_mut() {
            if let Some(content) = msg.get_mut("content").and_then(Value::as_array_mut) {
                let before = content.len();
                content.retain(|block| block.get("reasoningContent").is_none());
                if content.len() < before {
                    removed_any = true;
                    if content.is_empty() {
                        content.push(json!({ "text": "(reasoning omitted)" }));
                    }
                }
            }
        }
    }
    (cloned, removed_any)
}

/// Encode a frozen [`ProviderRequestPlan`] into a Bedrock Converse Stream request.
pub fn encode_converse_request(
    config: &BedrockConfig,
    plan: &ProviderRequestPlan,
) -> Result<EncodedConverseRequest, BedrockError> {
    encode_converse_request_with_options(config, plan, &EncodeOptions::default())
}

/// Encode a frozen [`ProviderRequestPlan`] into a Bedrock Converse Stream request with
/// optional contribution resolution, image blob resolution, and durable [`ReplayPayloadStore`] lookup.
pub fn encode_converse_request_with_options(
    config: &BedrockConfig,
    plan: &ProviderRequestPlan,
    opts: &EncodeOptions<'_>,
) -> Result<EncodedConverseRequest, BedrockError> {
    config.validate()?;
    let model = effective_model(config, plan).to_owned();
    let endpoint_url = config.endpoint_url_for_model(&model)?;
    let compat_key = config.compatibility_key_for_model(&model);

    // Load compatible signed/redacted reasoning ReplayAttachments indexed by TurnId -> block_index.
    let mut signed_by_turn: HashMap<TurnId, BTreeMap<usize, Vec<BedrockReasoningBlockKind>>> =
        HashMap::new();
    let mut stripped_foreign_attachments = 0usize;
    for att in &plan.replay_attachments {
        if att.owner.as_str() != PROVIDER_MODULE_ID || att.compatibility_key != compat_key {
            stripped_foreign_attachments += 1;
            continue;
        }
        if att.replay_mode == ReplayMode::SignedBlock {
            if let Some(store) = opts.replay_store {
                if let Some(bytes) = load_verified_payload(store, &att.payload_ref)? {
                    let payload: BedrockSignedReasoningPayload = serde_json::from_slice(&bytes)
                        .map_err(|error| {
                            BedrockError::ReplayIntegrityError(format!(
                                "invalid BedrockSignedReasoningPayload in {}: {error}",
                                att.payload_ref
                            ))
                        })?;
                    let by_idx = signed_by_turn.entry(payload.turn_id).or_default();
                    for rec in payload.blocks {
                        by_idx.entry(rec.block_index).or_default().push(rec.kind);
                    }
                }
            }
        }
    }

    // Build top-level `system` blocks from override, rendered contributions, and system/developer turns.
    let mut system_blocks: Vec<Value> = Vec::new();
    if let Some(ref sys) = config.system_override {
        if !sys.trim().is_empty() {
            system_blocks.push(json!({ "text": sys }));
        }
    }
    let embedded_injection_ids: HashSet<&str> = plan
        .messages
        .iter()
        .flat_map(|msg| &msg.injection_receipts)
        .map(|receipt| receipt.injection_id.as_str())
        .collect();
    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        opts.contribution_resolver,
        None,
    )?;
    system_blocks.extend(text_blocks(contributions.system));

    // toolUseId of every host call in the history. A call of a provider without native IDs gets
    // one that is derived for this request only, so that a session can switch to Bedrock.
    let call_id_by_logical = full_history_call_ids(&plan.messages)?;
    // Track canonical call order per assistant turn so parallel toolResult blocks stay ordered.
    let mut last_assistant_call_order: Vec<String> = Vec::new();

    let mut wire_messages: Vec<Value> = Vec::new();
    push_or_merge_user_message(&mut wire_messages, text_blocks(contributions.prefix));
    let mut turn_blocks = text_blocks(contributions.turn_local);
    let last_user_idx = plan
        .messages
        .iter()
        .rposition(|msg| msg.role == MessageRole::User);
    // Wire message and block where the text of the current turn starts.
    let mut turn_text_start: Option<(usize, usize)> = None;
    let mut covered_entries: Vec<u64> = Vec::with_capacity(plan.messages.len());

    let mut idx = 0usize;
    while let Some(msg) = plan.messages.get(idx) {
        covered_entries.push(msg.entry_id);

        match msg.role {
            MessageRole::System | MessageRole::Developer => {
                for block in &msg.content {
                    if let ContentBlock::Text { text } = block {
                        if !text.trim().is_empty() {
                            system_blocks.push(json!({ "text": text }));
                        }
                    }
                }
                idx += 1;
            }
            MessageRole::User => {
                let mut content = Vec::new();
                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.trim().is_empty() => {
                            content.push(json!({ "text": text }));
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            if let Some(img) =
                                encode_image_block(blob_ref, media_type, opts.image_resolver)
                            {
                                content.push(img);
                            } else {
                                content.push(json!({
                                    "text": format!("[image: {media_type} ({blob_ref})]")
                                }));
                            }
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            content.push(json!({ "text": format!("[redacted: {reason}]") }));
                        }
                        _ => {}
                    }
                }
                push_or_merge_user_message(&mut wire_messages, content);
                if Some(idx) == last_user_idx && !turn_blocks.is_empty() {
                    turn_text_start = end_of_last_user_message(&wire_messages);
                    push_or_merge_user_message(
                        &mut wire_messages,
                        std::mem::take(&mut turn_blocks),
                    );
                }
                idx += 1;
            }
            MessageRole::Assistant => {
                let mut content = Vec::new();
                last_assistant_call_order.clear();

                // Build ordered per-block_index canonical wire reasoning payloads from
                // durable ReplayAttachments (preferring canonical `redactedContent` over
                // any sibling summary on the same block_index).
                let mut att_redacted: VecDeque<Value> = VecDeque::new();
                let mut att_signed: VecDeque<Value> = VecDeque::new();
                if let Some(by_idx) = signed_by_turn.remove(&msg.turn_id) {
                    for (_b_idx, kinds) in by_idx {
                        let has_redacted = kinds.iter().any(|kind| {
                            matches!(kind, BedrockReasoningBlockKind::Redacted { redacted_content } if !redacted_content.is_empty())
                        });
                        for rb in kinds {
                            match rb {
                                BedrockReasoningBlockKind::Redacted { redacted_content }
                                    if !redacted_content.is_empty() =>
                                {
                                    att_redacted.push_back(json!({
                                        "reasoningContent": {
                                            "redactedContent": redacted_content
                                        }
                                    }));
                                }
                                BedrockReasoningBlockKind::SignedText { text, signature }
                                    if !has_redacted =>
                                {
                                    att_signed.push_back(json!({
                                        "reasoningContent": {
                                            "reasoningText": {
                                                "text": text,
                                                "signature": signature
                                            }
                                        }
                                    }));
                                }
                                _ => {}
                            }
                        }
                    }
                }

                // Walk `msg.content` in original order so interleaved reasoning, text,
                // and toolUse blocks preserve their exact stream sequence.
                let mut skip_next_unsigned_reasoning_sibling = false;
                for block in &msg.content {
                    match block {
                        ContentBlock::Redacted { reason, .. }
                            if reason == "bedrock_redacted_reasoning" =>
                        {
                            if let Some(redacted_wire) = att_redacted.pop_front() {
                                content.push(redacted_wire);
                                // Suppress any immediately following unsigned summary sibling
                                // emitted on the same dual-form contentBlockIndex.
                                skip_next_unsigned_reasoning_sibling = true;
                            }
                        }
                        ContentBlock::Reasoning { text, signature } => {
                            let is_unsigned = signature.as_deref().is_none_or(str::is_empty);
                            if skip_next_unsigned_reasoning_sibling && is_unsigned {
                                skip_next_unsigned_reasoning_sibling = false;
                                continue;
                            }
                            skip_next_unsigned_reasoning_sibling = false;

                            if let Some(signed_wire) = att_signed.pop_front() {
                                content.push(signed_wire);
                                continue;
                            }
                            // A signature without a compatible attachment belongs to another
                            // provider, account or model, or its text was changed since.
                            if !is_unsigned {
                                continue;
                            }
                            // Unsigned reasoning cannot be replayed as reasoningContent on models
                            // like Nova; demote to plain text (matches upstream amazon-bedrock.ts).
                            if !text.trim().is_empty() {
                                content.push(json!({ "text": text }));
                            }
                        }
                        ContentBlock::Text { text } => {
                            skip_next_unsigned_reasoning_sibling = false;
                            if !text.trim().is_empty() {
                                content.push(json!({ "text": text }));
                            }
                        }
                        ContentBlock::ToolCall(spec) => {
                            skip_next_unsigned_reasoning_sibling = false;
                            if spec.execution_owner != ExecutionOwner::Host {
                                continue;
                            }
                            let native_id = require_tool_use_id(
                                call_id_by_logical
                                    .get(&spec.logical_call_id)
                                    .or(spec.provider_call_id.as_ref()),
                                &spec.tool_name,
                                spec.logical_call_id,
                            )?
                            .to_owned();
                            last_assistant_call_order.push(native_id.clone());
                            let input = if spec.arguments_json.is_object() {
                                spec.arguments_json.clone()
                            } else {
                                json!({})
                            };
                            content.push(json!({
                                "toolUse": {
                                    "toolUseId": native_id,
                                    "name": spec.tool_name,
                                    "input": input
                                }
                            }));
                        }
                        _ => {
                            skip_next_unsigned_reasoning_sibling = false;
                        }
                    }
                }

                // Fallback for plans whose `msg.content` stripped reasoning/redacted blocks
                // while retaining the durable ReplayAttachment: prepend any unconsumed records.
                if !att_redacted.is_empty() || !att_signed.is_empty() {
                    let mut prefix =
                        Vec::with_capacity(att_redacted.len() + att_signed.len() + content.len());
                    prefix.extend(att_signed);
                    prefix.extend(att_redacted);
                    prefix.extend(content);
                    content = prefix;
                }

                if !content.is_empty() {
                    wire_messages.push(json!({ "role": "assistant", "content": content }));
                }
                idx += 1;
            }
            MessageRole::Tool => {
                // Merge all consecutive Tool messages into one Bedrock `user` message.
                let mut tool_results: Vec<(String, Value)> = Vec::new();
                let mut hoisted_images: Vec<Value> = Vec::new();
                collect_tool_results_from_msg(
                    msg,
                    &call_id_by_logical,
                    opts.image_resolver,
                    config.requires_tool_result_image_hoisting,
                    &mut tool_results,
                    &mut hoisted_images,
                )?;
                let mut next = idx + 1;
                while let Some(tool_msg) = plan
                    .messages
                    .get(next)
                    .filter(|candidate| candidate.role == MessageRole::Tool)
                {
                    covered_entries.push(tool_msg.entry_id);
                    collect_tool_results_from_msg(
                        tool_msg,
                        &call_id_by_logical,
                        opts.image_resolver,
                        config.requires_tool_result_image_hoisting,
                        &mut tool_results,
                        &mut hoisted_images,
                    )?;
                    next += 1;
                }

                // Order toolResult blocks strictly in canonical toolUse call order when known.
                if !last_assistant_call_order.is_empty() {
                    let order_map: HashMap<&str, usize> = last_assistant_call_order
                        .iter()
                        .enumerate()
                        .map(|(pos, id)| (id.as_str(), pos))
                        .collect();
                    tool_results.sort_by_key(|(id, _)| {
                        order_map.get(id.as_str()).copied().unwrap_or(usize::MAX)
                    });
                }

                let mut content: Vec<Value> =
                    tool_results.into_iter().map(|(_, block)| block).collect();
                content.extend(hoisted_images);
                push_or_merge_user_message(&mut wire_messages, content);
                idx = next;
            }
        }
    }

    // A plan without a user message still sends the text of the current turn.
    push_or_merge_user_message(&mut wire_messages, turn_blocks);

    // Apply prompt cache checkpoints, capped by budget: the final user message, the end of the
    // history that the next turn repeats, then system.
    let caching_enabled = config.enable_prompt_caching || config.force_prompt_caching;
    let mut cache_budget = if config.force_prompt_caching && config.max_cache_checkpoints == 0 {
        2
    } else {
        config.max_cache_checkpoints
    };
    if caching_enabled && cache_budget > 0 {
        if let Some(last_msg) = wire_messages.last_mut() {
            if last_msg.get("role").and_then(Value::as_str) == Some("user") {
                if let Some(arr) = last_msg.get_mut("content").and_then(Value::as_array_mut) {
                    arr.push(cache_point_block(config.cache_ttl));
                    cache_budget = cache_budget.saturating_sub(1);
                }
            }
        }
        if cache_budget > 0 {
            if let Some((message_idx, block_idx)) = turn_text_start {
                if let Some(blocks) = wire_messages
                    .get_mut(message_idx)
                    .and_then(|msg| msg.get_mut("content"))
                    .and_then(Value::as_array_mut)
                {
                    blocks.insert(block_idx, cache_point_block(config.cache_ttl));
                    cache_budget = cache_budget.saturating_sub(1);
                }
            }
        }
        if cache_budget > 0 && !system_blocks.is_empty() {
            system_blocks.push(cache_point_block(config.cache_ttl));
        }
    }

    // Resolve toolChoice + thinking conflicts & `__no_tools__` sentinel injection.
    let history_has_tools = wire_messages_contain_tools(&wire_messages);
    let mut effective_thinking = config.thinking.clone();
    let mut effective_tool_choice = config.tool_choice.clone();
    let tools_disabled_for_turn =
        plan.tools.is_empty() || matches!(effective_tool_choice, Some(BedrockToolChoice::None));

    let mut sentinel_injected = false;
    let tool_config_val = if tools_disabled_for_turn {
        if history_has_tools {
            sentinel_injected = true;
            Some(json!({
                "tools": [{
                    "toolSpec": {
                        "name": BEDROCK_NO_TOOLS_SENTINEL,
                        "description": "Placeholder schema required for tool-bearing conversation history; do not invoke.",
                        "inputSchema": {
                            "json": {
                                "type": "object",
                                "properties": {}
                            }
                        }
                    }
                }]
            }))
        } else {
            None
        }
    } else {
        if effective_tool_choice
            .as_ref()
            .is_some_and(BedrockToolChoice::is_forced)
        {
            let thinking_active = matches!(
                effective_thinking,
                Some(
                    BedrockThinkingConfig::Enabled { .. }
                        | BedrockThinkingConfig::Adaptive { .. }
                        | BedrockThinkingConfig::ReasoningEffort { .. }
                )
            );
            let prefix_binding_configured = config.prefix_mismatch_behavior.is_some();
            if !config.supports_forced_tool_choice || (thinking_active && prefix_binding_configured)
            {
                effective_tool_choice = Some(BedrockToolChoice::Auto);
            } else if thinking_active {
                effective_thinking = None;
            }
        }

        let tools: Vec<Value> = plan.tools.iter().map(encode_tool_spec).collect();
        let mut tc = Map::new();
        tc.insert("tools".to_owned(), Value::Array(tools));
        if let Some(choice_val) = effective_tool_choice.as_ref().and_then(encode_tool_choice) {
            tc.insert("toolChoice".to_owned(), choice_val);
        }
        Some(Value::Object(tc))
    };

    let mut root = Map::new();
    root.insert("messages".to_owned(), Value::Array(wire_messages));
    if !system_blocks.is_empty() {
        root.insert("system".to_owned(), Value::Array(system_blocks));
    }

    let mut inference = Map::new();
    if let Some(max_tokens) = config.max_tokens {
        inference.insert("maxTokens".to_owned(), json!(max_tokens));
    }
    if let Some(temp) = config.temperature {
        inference.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(top_p) = config.top_p {
        inference.insert("topP".to_owned(), json!(top_p));
    }
    if !inference.is_empty() {
        root.insert("inferenceConfig".to_owned(), Value::Object(inference));
    }

    if let Some(tc) = tool_config_val {
        root.insert("toolConfig".to_owned(), tc);
    }

    if let Some(ref guardrail) = config.guardrail {
        let mut gc = Map::new();
        gc.insert(
            "guardrailIdentifier".to_owned(),
            Value::String(guardrail.guardrail_identifier.clone()),
        );
        gc.insert(
            "guardrailVersion".to_owned(),
            Value::String(guardrail.guardrail_version.clone()),
        );
        if let Some(trace) = guardrail.trace {
            gc.insert("trace".to_owned(), Value::String(trace.as_str().to_owned()));
        }
        root.insert("guardrailConfig".to_owned(), Value::Object(gc));
    }

    let sanitized_meta = sanitize_request_metadata(&config.request_metadata);
    if !sanitized_meta.is_empty() {
        let meta_obj: Map<String, Value> = sanitized_meta
            .into_iter()
            .map(|(key, value)| (key, Value::String(value)))
            .collect();
        root.insert("requestMetadata".to_owned(), Value::Object(meta_obj));
    }

    let (extra_fields, thinking_prefix_binding_active) = build_additional_model_request_fields(
        effective_thinking.as_ref(),
        config.prefix_mismatch_behavior,
        config.supports_output_config_effort,
    );
    if let Some(extra) = extra_fields {
        root.insert("additionalModelRequestFields".to_owned(), extra);
    }
    if thinking_prefix_binding_active {
        root.insert(
            "additionalModelResponseFieldPaths".to_owned(),
            json!(["/input_transformations"]),
        );
    }

    let body = Value::Object(root);
    let body_bytes =
        serde_json::to_vec(&body).map_err(|error| BedrockError::Json(error.to_string()))?;
    let next_projection_digest = compute_projection_digest(config, plan)?;

    Ok(EncodedConverseRequest {
        endpoint_url,
        model,
        body,
        body_bytes,
        next_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
        stripped_foreign_attachments,
        sentinel_injected,
        thinking_prefix_binding_active,
    })
}

/// `toolUseId` of a call or a result. A result without a call has none (RFC-0001 B4).
fn require_tool_use_id<'a>(
    call_id: Option<&'a ProviderCallId>,
    tool_name: &str,
    logical_call_id: LogicalCallId,
) -> Result<&'a str, BedrockError> {
    call_id
        .map(ProviderCallId::as_str)
        .filter(|id| !id.trim().is_empty())
        .ok_or_else(|| BedrockError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
            logical_call_ids: vec![logical_call_id],
            native_call_id: None,
            detail: format!(
                "cannot replay a call or result of `{}` ({logical_call_id}) without a toolUseId",
                scrub_error_label(tool_name)
            ),
        })
}

fn collect_tool_results_from_msg(
    msg: &CanonicalMessage,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    image_resolver: Option<&dyn ImageBlobResolver>,
    force_hoist_images: bool,
    out: &mut Vec<(String, Value)>,
    hoisted_images: &mut Vec<Value>,
) -> Result<(), BedrockError> {
    for block in &msg.content {
        if let ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id,
            provider_call_id,
            tool_name,
            outcome,
            ..
        }) = block
        {
            let tool_use_id = require_tool_use_id(
                call_id_by_logical
                    .get(logical_call_id)
                    .or(provider_call_id.as_ref()),
                tool_name,
                *logical_call_id,
            )?
            .to_owned();
            let (text, images, is_error) = encode_tool_outcome_multimodal(outcome, image_resolver);
            let status = if is_error { "error" } else { "success" };

            let mut content_blocks = vec![json!({ "text": text })];
            if !images.is_empty() {
                if is_error || force_hoist_images {
                    // Bedrock rejects or mishandles images embedded inside error toolResults
                    // (and non-Claude models reject images in all toolResults): hoist them to
                    // sibling user message blocks.
                    hoisted_images.extend(images);
                } else {
                    content_blocks.extend(images);
                }
            }

            out.push((
                tool_use_id.clone(),
                json!({
                    "toolResult": {
                        "toolUseId": tool_use_id,
                        "content": content_blocks,
                        "status": status
                    }
                }),
            ));
        }
    }
    Ok(())
}
