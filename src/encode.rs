//! Amazon Bedrock Converse Stream request encoder (RFC-0001 v5 §4.4 Slot 1, R9–R11, B4).
//!
//! Encodes a frozen [`ProviderRequestPlan`] into a Bedrock Converse JSON body:
//! - `system`: text blocks + optional `{ "cachePoint": { "type": "default" } }`
//! - `messages`: alternating `user`/`assistant` Converse turns with `text`, `toolUse`,
//!   merged `toolResult` (ordered canonically by `toolUseId`, enforcing non-empty content
//!   on error statuses), verbatim signed/redacted `reasoningContent` replayed from
//!   compatible [`oms_contracts::ReplayAttachment`]s, and optional final-user `cachePoint`
//! - `toolConfig`: `{ "tools": [{ "toolSpec": { "name", "description", "inputSchema": { "json" } } }] }`
//! - `inferenceConfig`: `maxTokens`, `temperature`, `topP`
//! - `additionalModelRequestFields`: Anthropic adaptive thinking / fixed-budget thinking
//!   and `interleaved-thinking-2025-05-14` beta when configured.

use crate::config::{
    BedrockConfig, BedrockPromptCacheTtl, BedrockThinkingConfig, BEDROCK_INTERLEAVED_THINKING_BETA,
    PROVIDER_MODULE_ID,
};
use crate::error::BedrockError;
use crate::replay::{
    load_verified_payload, BedrockReasoningBlockKind, BedrockSignedReasoningPayload,
    ReplayPayloadStore,
};
use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, ContentDigest, ExecutionOwner, InjectionReceipt,
    LogicalCallId, MessageRole, PromptRegion, ProviderRequestPlan, ReplayCompatibilityKey,
    ReplayMode, ToolDescriptor, ToolOutcome, ToolResultBlock, TurnId,
};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};

/// Optional resolver for frozen [`InjectionReceipt`] payloads stored outside `messages`.
pub trait ContributionResolver: Send + Sync {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String>;
}

/// Simple in-memory [`ContributionResolver`] keyed by [`BlobRef`].
#[derive(Debug, Default, Clone)]
pub struct InMemoryContributionResolver {
    blobs: BTreeMap<BlobRef, String>,
}

impl InMemoryContributionResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, blob_ref: BlobRef, rendered_text: impl Into<String>) {
        self.blobs.insert(blob_ref, rendered_text.into());
    }
}

impl ContributionResolver for InMemoryContributionResolver {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String> {
        self.blobs.get(&receipt.rendered_content_ref).cloned()
    }
}

/// Options controlling Bedrock Converse request encoding.
#[derive(Default)]
pub struct EncodeOptions<'a> {
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    pub replay_store: Option<&'a dyn ReplayPayloadStore>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new() -> Self {
        Self {
            contribution_resolver: None,
            replay_store: None,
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
        "tools": plan.tools.iter().map(|t| &t.tool_id).collect::<Vec<_>>(),
    });
    let bytes = serde_json::to_vec(&digest_input).map_err(|e| BedrockError::Json(e.to_string()))?;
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
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut parts = Vec::new();
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } if !text.is_empty() => parts.push(text.clone()),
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
                    "Tool execution returned an error.".to_owned()
                } else {
                    joined
                };
                (text, true)
            } else {
                let text = if joined.is_empty() {
                    "(ok)".to_owned()
                } else {
                    joined
                };
                (text, false)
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
            (detail, true)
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
            (detail, true)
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
            (detail, true)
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
            (detail, true)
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

fn build_additional_model_request_fields(config: &BedrockConfig) -> Option<Value> {
    let thinking = config.thinking.as_ref()?;
    match thinking {
        BedrockThinkingConfig::Disabled => Some(json!({
            "thinking": { "type": "disabled" },
            "output_config": { "effort": "low" }
        })),
        BedrockThinkingConfig::Enabled {
            budget_tokens,
            display,
            interleaved,
        } => {
            let mut thinking_obj = Map::new();
            thinking_obj.insert("type".to_owned(), Value::String("enabled".to_owned()));
            thinking_obj.insert("budget_tokens".to_owned(), json!(budget_tokens));
            if let Some(d) = display {
                thinking_obj.insert("display".to_owned(), Value::String(d.as_str().to_owned()));
            }
            let mut fields = Map::new();
            fields.insert("thinking".to_owned(), Value::Object(thinking_obj));
            if *interleaved {
                fields.insert(
                    "anthropic_beta".to_owned(),
                    json!([BEDROCK_INTERLEAVED_THINKING_BETA]),
                );
            }
            Some(Value::Object(fields))
        }
        BedrockThinkingConfig::Adaptive { effort, display } => {
            let mut thinking_obj = Map::new();
            thinking_obj.insert("type".to_owned(), Value::String("adaptive".to_owned()));
            if let Some(d) = display {
                thinking_obj.insert("display".to_owned(), Value::String(d.as_str().to_owned()));
            }
            Some(json!({
                "thinking": Value::Object(thinking_obj),
                "output_config": { "effort": effort.as_str() }
            }))
        }
    }
}

/// Encode a frozen [`ProviderRequestPlan`] into a Bedrock Converse Stream request.
pub fn encode_converse_request(
    config: &BedrockConfig,
    plan: &ProviderRequestPlan,
) -> Result<EncodedConverseRequest, BedrockError> {
    encode_converse_request_with_options(config, plan, &EncodeOptions::default())
}

/// Encode a frozen [`ProviderRequestPlan`] into a Bedrock Converse Stream request with
/// optional contribution resolution and durable [`ReplayPayloadStore`] lookup.
pub fn encode_converse_request_with_options(
    config: &BedrockConfig,
    plan: &ProviderRequestPlan,
    opts: &EncodeOptions<'_>,
) -> Result<EncodedConverseRequest, BedrockError> {
    config.validate()?;
    let model = effective_model(config, plan).to_owned();
    let endpoint_url = config.endpoint_url_for_model(&model)?;
    let mut compat_key = config.compatibility_key();
    compat_key.endpoint = endpoint_url.clone();

    // Load compatible signed reasoning ReplayAttachments indexed by TurnId.
    let mut signed_by_turn: HashMap<TurnId, Vec<BedrockReasoningBlockKind>> = HashMap::new();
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
                        .map_err(|e| {
                            BedrockError::ReplayIntegrityError(format!(
                                "invalid BedrockSignedReasoningPayload in {}: {e}",
                                att.payload_ref
                            ))
                        })?;
                    let blocks: Vec<BedrockReasoningBlockKind> =
                        payload.blocks.into_iter().map(|b| b.kind).collect();
                    signed_by_turn
                        .entry(payload.turn_id)
                        .or_default()
                        .extend(blocks);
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
    if let Some(resolver) = opts.contribution_resolver {
        for receipt in &plan.rendered_contributions {
            if matches!(
                receipt.placement,
                PromptRegion::SystemInstructions
                    | PromptRegion::SessionStartMemory
                    | PromptRegion::CompactionEpoch
            ) {
                if let Some(text) = resolver.resolve_contribution(receipt) {
                    if !text.trim().is_empty() {
                        system_blocks.push(json!({ "text": text }));
                    }
                }
            }
        }
    }

    // Track LogicalCallId -> native toolUseId from assistant messages so toolResult blocks correlate.
    let mut logical_to_native_id: HashMap<LogicalCallId, String> = HashMap::new();
    // Track canonical call order per assistant turn so parallel toolResult blocks stay ordered.
    let mut last_assistant_call_order: Vec<String> = Vec::new();

    let mut wire_messages: Vec<Value> = Vec::new();
    let mut covered_entries: Vec<u64> = Vec::with_capacity(plan.messages.len());

    let mut idx = 0usize;
    while idx < plan.messages.len() {
        let msg = &plan.messages[idx];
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
                        ContentBlock::Redacted { reason, .. } => {
                            content.push(json!({ "text": format!("[redacted: {reason}]") }));
                        }
                        _ => {}
                    }
                }
                if !content.is_empty() {
                    wire_messages.push(json!({ "role": "user", "content": content }));
                }
                idx += 1;
            }
            MessageRole::Assistant => {
                let mut content = Vec::new();
                last_assistant_call_order.clear();

                // Replay verbatim signed/redacted reasoning blocks from durable ReplayAttachment first.
                let mut replayed_from_attachment = false;
                if let Some(att_blocks) = signed_by_turn.remove(&msg.turn_id) {
                    replayed_from_attachment = !att_blocks.is_empty();
                    for rb in att_blocks {
                        match rb {
                            BedrockReasoningBlockKind::SignedText { text, signature } => {
                                content.push(json!({
                                    "reasoningContent": {
                                        "reasoningText": {
                                            "text": text,
                                            "signature": signature
                                        }
                                    }
                                }));
                            }
                            BedrockReasoningBlockKind::Redacted { redacted_content } => {
                                content.push(json!({
                                    "reasoningContent": {
                                        "redactedContent": redacted_content
                                    }
                                }));
                            }
                        }
                    }
                }

                for block in &msg.content {
                    match block {
                        ContentBlock::Reasoning { text, signature } => {
                            if replayed_from_attachment {
                                // Already replayed verbatim from ReplayAttachment without mutation.
                                continue;
                            }
                            if let Some(sig) = signature {
                                if !sig.is_empty() {
                                    content.push(json!({
                                        "reasoningContent": {
                                            "reasoningText": {
                                                "text": text,
                                                "signature": sig
                                            }
                                        }
                                    }));
                                    continue;
                                }
                            }
                            // Unsigned reasoning cannot be replayed as reasoningContent on models
                            // like Nova; demote to plain text (matches upstream amazon-bedrock.ts).
                            if !text.trim().is_empty() {
                                content.push(json!({ "text": text }));
                            }
                        }
                        ContentBlock::Text { text } => {
                            if !text.trim().is_empty() {
                                content.push(json!({ "text": text }));
                            }
                        }
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner != ExecutionOwner::Host {
                                continue;
                            }
                            let native_id = spec
                                .provider_call_id
                                .as_ref()
                                .map(|id| id.as_str().to_owned())
                                .unwrap_or_else(|| format!("call_{}", spec.logical_call_id.as_u64()));
                            logical_to_native_id.insert(spec.logical_call_id, native_id.clone());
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
                        _ => {}
                    }
                }

                if !content.is_empty() {
                    wire_messages.push(json!({ "role": "assistant", "content": content }));
                }
                idx += 1;
            }
            MessageRole::Tool => {
                // Merge all consecutive Tool messages into one Bedrock `user` message.
                let mut tool_results: Vec<(String, Value)> = Vec::new();
                collect_tool_results_from_msg(msg, &logical_to_native_id, &mut tool_results);
                let mut next = idx + 1;
                while next < plan.messages.len() && plan.messages[next].role == MessageRole::Tool {
                    covered_entries.push(plan.messages[next].entry_id);
                    collect_tool_results_from_msg(
                        &plan.messages[next],
                        &logical_to_native_id,
                        &mut tool_results,
                    );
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

                let content: Vec<Value> = tool_results.into_iter().map(|(_, v)| v).collect();
                if !content.is_empty() {
                    wire_messages.push(json!({ "role": "user", "content": content }));
                }
                idx = next;
            }
        }
    }

    // Apply prompt cache checkpoints (final user message first, then system).
    if config.enable_prompt_caching {
        if let Some(last_msg) = wire_messages.last_mut() {
            if last_msg.get("role").and_then(Value::as_str) == Some("user") {
                if let Some(arr) = last_msg.get_mut("content").and_then(Value::as_array_mut) {
                    arr.push(cache_point_block(config.cache_ttl));
                }
            }
        }
        if !system_blocks.is_empty() {
            system_blocks.push(cache_point_block(config.cache_ttl));
        }
    }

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

    if !plan.tools.is_empty() {
        let tools: Vec<Value> = plan.tools.iter().map(encode_tool_spec).collect();
        root.insert("toolConfig".to_owned(), json!({ "tools": tools }));
    }

    if let Some(extra) = build_additional_model_request_fields(config) {
        root.insert("additionalModelRequestFields".to_owned(), extra);
    }

    let body = Value::Object(root);
    let body_bytes = serde_json::to_vec(&body).map_err(|e| BedrockError::Json(e.to_string()))?;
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
    })
}

fn collect_tool_results_from_msg(
    msg: &CanonicalMessage,
    logical_to_native_id: &HashMap<LogicalCallId, String>,
    out: &mut Vec<(String, Value)>,
) {
    for block in &msg.content {
        if let ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id,
            provider_call_id,
            outcome,
            ..
        }) = block
        {
            let tool_use_id = provider_call_id
                .as_ref()
                .map(|id| id.as_str().to_owned())
                .or_else(|| logical_to_native_id.get(logical_call_id).cloned())
                .unwrap_or_else(|| format!("call_{}", logical_call_id.as_u64()));
            let (text, is_error) = encode_tool_outcome(outcome);
            let status = if is_error { "error" } else { "success" };
            out.push((
                tool_use_id.clone(),
                json!({
                    "toolResult": {
                        "toolUseId": tool_use_id,
                        "content": [{ "text": text }],
                        "status": status
                    }
                }),
            ));
        }
    }
}
