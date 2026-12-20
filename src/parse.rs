//! Amazon Bedrock Converse Stream binary eventstream response parser
//! (RFC-0001 v5 §4.4 Slot 1, R9–R11, B4).
//!
//! Decodes binary `application/vnd.amazon.eventstream` frames via [`EventStreamDecoder`],
//! maps in-stream `:message-type = "exception"` / `"error"` frames using
//! [`bedrock_stream_exception_status`], enforces RFC-0001 B4 `toolUseId` uniqueness
//! BEFORE emitting `ToolCallProposed` or `Completed`, and persists verbatim signed
//! `reasoningContent` (`signature` / `redactedContent`) into durable `ReplayAttachment`s.

use crate::config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID};
use crate::error::{
    bedrock_stream_exception_status, is_retryable_status, BedrockError, MalformedCorrelationKind,
};
use crate::eventstream::{EventStreamDecoder, EventStreamMessage};
use crate::replay::{
    store_verified_payload, BedrockCallCorrelation, BedrockCorrelationPayload,
    BedrockReasoningBlockKind, BedrockReasoningBlockRecord, BedrockSignedReasoningPayload,
    ReplayPayloadStore,
};
use base64::Engine as _;
use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId, ProviderCallId,
    ProviderEvent, ProviderFinishReason, ReplayAttachment, ReplayCompatibilityKey, ReplayMode,
    TokenUsage, ToolCallSpec, TurnId, PROVIDER_ATTACHMENT_VERSION,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use tokio::sync::mpsc;

/// Contextual metadata needed while parsing a Bedrock Converse Stream response.
#[derive(Debug, Clone)]
pub struct ParseContext {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    pub now_unix_ms: u64,
    pub response_id: Option<String>,
}

enum InProgressBlock {
    Text {
        text: String,
    },
    Reasoning {
        text: String,
        signature: String,
        redacted_chunks: Vec<String>,
    },
    ToolUse {
        tool_use_id: String,
        name: String,
        input_json_buf: String,
    },
}

/// Parse a complete binary `application/vnd.amazon.eventstream` response body into
/// streaming [`ProviderEvent`]s and a terminal [`oms_contracts::ProviderTurnResult`].
pub async fn parse_converse_stream_bytes(
    body: &[u8],
    ctx: &ParseContext,
    call_ids: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<oms_contracts::ProviderTurnResult, BedrockError> {
    parse_converse_stream_chunks(std::iter::once(body), ctx, call_ids, replay_store, event_tx).await
}

/// Incrementally parse arbitrary chunk splits of a binary `application/vnd.amazon.eventstream`
/// Converse Stream response.
pub async fn parse_converse_stream_chunks<'a, I>(
    chunks: I,
    ctx: &ParseContext,
    call_ids: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<oms_contracts::ProviderTurnResult, BedrockError>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut decoder = EventStreamDecoder::new();
    let mut state = ConverseStreamState::default();

    for chunk in chunks {
        let frames = decoder.push(chunk)?;
        for frame in frames {
            state.handle_frame(frame, ctx, event_tx).await?;
        }
    }
    decoder.finish()?;

    state.finalize(ctx, call_ids, replay_store, event_tx).await
}

#[derive(Default)]
struct ConverseStreamState {
    acknowledged: bool,
    saw_message_stop: bool,
    stop_reason: Option<String>,
    blocks: BTreeMap<usize, InProgressBlock>,
    usage: TokenUsage,
}

impl ConverseStreamState {
    async fn handle_frame(
        &mut self,
        frame: EventStreamMessage,
        ctx: &ParseContext,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<(), BedrockError> {
        let message_type = frame.message_type().unwrap_or("");

        if message_type == "exception" {
            let code = frame.exception_type().unwrap_or("Exception").to_owned();
            let status = bedrock_stream_exception_status(&code);
            let message = extract_exception_message(&frame.payload);
            return Err(BedrockError::StreamException {
                code,
                status,
                message,
                retryable: is_retryable_status(status),
            });
        }

        if message_type == "error" {
            let code = frame.error_code().unwrap_or("UnknownError").to_owned();
            let status = bedrock_stream_exception_status(&code);
            let message = frame
                .error_message()
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| extract_exception_message(&frame.payload));
            return Err(BedrockError::StreamException {
                code,
                status,
                message,
                retryable: is_retryable_status(status),
            });
        }

        if message_type != "event" {
            return Ok(());
        }

        let event_type = frame.event_type().unwrap_or("");
        let payload: Value = if frame.payload.is_empty() {
            Value::Object(serde_json::Map::new())
        } else {
            serde_json::from_slice(&frame.payload).map_err(|e| {
                BedrockError::MalformedResponse(format!(
                    "invalid JSON payload for Bedrock event `{event_type}`: {e}"
                ))
            })?
        };

        match event_type {
            "messageStart" => {
                if let Some(role) = payload.get("role").and_then(Value::as_str) {
                    if role != "assistant" {
                        return Err(BedrockError::MalformedResponse(format!(
                            "unexpected messageStart role `{role}`; expected `assistant`"
                        )));
                    }
                }
                if !self.acknowledged {
                    self.acknowledged = true;
                    send_event(
                        event_tx,
                        ProviderEvent::RequestAcknowledged {
                            response_id: ctx.response_id.clone(),
                            acknowledged_at_unix_ms: ctx.now_unix_ms,
                        },
                    )
                    .await?;
                }
            }
            "contentBlockStart" => {
                let block_idx = payload
                    .get("contentBlockIndex")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        BedrockError::MalformedResponse(
                            "contentBlockStart missing contentBlockIndex".to_owned(),
                        )
                    })? as usize;
                if let Some(tool_use) = payload
                    .get("start")
                    .and_then(|s| s.get("toolUse"))
                    .and_then(Value::as_object)
                {
                    let tool_use_id = tool_use
                        .get("toolUseId")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let name = tool_use
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    self.blocks.insert(
                        block_idx,
                        InProgressBlock::ToolUse {
                            tool_use_id,
                            name,
                            input_json_buf: String::new(),
                        },
                    );
                }
            }
            "contentBlockDelta" => {
                let block_idx = payload
                    .get("contentBlockIndex")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        BedrockError::MalformedResponse(
                            "contentBlockDelta missing contentBlockIndex".to_owned(),
                        )
                    })? as usize;
                let Some(delta) = payload.get("delta").and_then(Value::as_object) else {
                    return Ok(());
                };

                if let Some(text) = delta.get("text").and_then(Value::as_str) {
                    let entry = self
                        .blocks
                        .entry(block_idx)
                        .or_insert_with(|| InProgressBlock::Text {
                            text: String::new(),
                        });
                    if let InProgressBlock::Text { text: buf } = entry {
                        buf.push_str(text);
                    }
                    if !text.is_empty() {
                        send_event(
                            event_tx,
                            ProviderEvent::TextDelta {
                                delta: text.to_owned(),
                            },
                        )
                        .await?;
                    }
                } else if let Some(tu) = delta.get("toolUse").and_then(Value::as_object) {
                    if let Some(input_chunk) = tu.get("input").and_then(Value::as_str) {
                        if let Some(InProgressBlock::ToolUse { input_json_buf, .. }) =
                            self.blocks.get_mut(&block_idx)
                        {
                            input_json_buf.push_str(input_chunk);
                        } else {
                            return Err(BedrockError::MalformedResponse(format!(
                                "received toolUse delta for unstarted contentBlockIndex {block_idx}"
                            )));
                        }
                    }
                } else if let Some(rc) = delta.get("reasoningContent").and_then(Value::as_object) {
                    let entry = self.blocks.entry(block_idx).or_insert_with(|| {
                        InProgressBlock::Reasoning {
                            text: String::new(),
                            signature: String::new(),
                            redacted_chunks: Vec::new(),
                        }
                    });
                    if let InProgressBlock::Reasoning {
                        text,
                        signature,
                        redacted_chunks,
                    } = entry
                    {
                        if let Some(t) = rc.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                            if !t.is_empty() {
                                send_event(
                                    event_tx,
                                    ProviderEvent::ReasoningDelta {
                                        delta: t.to_owned(),
                                    },
                                )
                                .await?;
                            }
                        }
                        if let Some(sig) = rc.get("signature").and_then(Value::as_str) {
                            signature.push_str(sig);
                        }
                        if let Some(redacted) = rc.get("redactedContent").and_then(Value::as_str) {
                            redacted_chunks.push(redacted.to_owned());
                        }
                    }
                }
            }
            "contentBlockStop" => {
                // Validated and finalized in order during `finalize`.
            }
            "messageStop" => {
                self.saw_message_stop = true;
                self.stop_reason = payload
                    .get("stopReason")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
            }
            "metadata" => {
                if let Some(usage) = payload.get("usage").and_then(Value::as_object) {
                    self.usage.input_tokens = usage
                        .get("inputTokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.usage.input_tokens);
                    self.usage.output_tokens = usage
                        .get("outputTokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.usage.output_tokens);
                    self.usage.cached_input_tokens = usage
                        .get("cacheReadInputTokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.usage.cached_input_tokens);
                    send_event(event_tx, ProviderEvent::UsageUpdate(self.usage)).await?;
                }
            }
            _ => {
                // Forward-compatible: ignore unknown Converse event types.
            }
        }

        Ok(())
    }

    async fn finalize(
        self,
        ctx: &ParseContext,
        call_ids: &LogicalCallIdAllocator,
        replay_store: Option<&dyn ReplayPayloadStore>,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<oms_contracts::ProviderTurnResult, BedrockError> {
        if !self.saw_message_stop {
            return Err(BedrockError::MalformedResponse(
                "Bedrock stream closed before a terminal messageStop event was received".to_owned(),
            ));
        }

        let finish_reason = map_stop_reason(self.stop_reason.as_deref());
        if finish_reason == ProviderFinishReason::ContentFilter {
            let reason = self.stop_reason.as_deref().unwrap_or("content_filtered");
            send_event(
                event_tx,
                ProviderEvent::RefusalDiagnostic {
                    message: format!("Amazon Bedrock filtered or blocked response ({reason})"),
                    provider_code: Some(reason.to_owned()),
                },
            )
            .await?;
        }

        let mut assistant_content: Vec<ContentBlock> = Vec::new();
        let mut signed_reasoning_records: Vec<BedrockReasoningBlockRecord> = Vec::new();
        let mut pending_tool_calls: Vec<(ToolCallSpec, String)> = Vec::new();
        let mut seen_native_tool_ids: HashMap<String, LogicalCallId> = HashMap::new();

        // Phase 1: Validate all blocks & enforce RFC-0001 B4 BEFORE emitting any ToolCallProposed!
        for (block_idx, block) in self.blocks {
            match block {
                InProgressBlock::Text { text } => {
                    if !text.is_empty() {
                        assistant_content.push(ContentBlock::Text { text });
                    }
                }
                InProgressBlock::Reasoning {
                    text,
                    signature,
                    redacted_chunks,
                } => {
                    if !redacted_chunks.is_empty() {
                        let joined_b64 = join_redacted_base64_chunks(&redacted_chunks)?;
                        signed_reasoning_records.push(BedrockReasoningBlockRecord {
                            block_index: block_idx,
                            kind: BedrockReasoningBlockKind::Redacted {
                                redacted_content: joined_b64.clone(),
                            },
                        });
                        assistant_content.push(ContentBlock::Redacted {
                            reason: "bedrock_redacted_reasoning".to_owned(),
                            digest: Some(ContentDigest::sha256_of(joined_b64.as_bytes())),
                        });
                    }
                    if !text.is_empty() || !signature.is_empty() {
                        let sig_opt = if signature.is_empty() {
                            None
                        } else {
                            signed_reasoning_records.push(BedrockReasoningBlockRecord {
                                block_index: block_idx,
                                kind: BedrockReasoningBlockKind::SignedText {
                                    text: text.clone(),
                                    signature: signature.clone(),
                                },
                            });
                            Some(signature)
                        };
                        assistant_content.push(ContentBlock::Reasoning {
                            text,
                            signature: sig_opt,
                        });
                    }
                }
                InProgressBlock::ToolUse {
                    tool_use_id,
                    name,
                    input_json_buf,
                } => {
                    let logical_call_id = call_ids.allocate()?;

                    if name.trim().is_empty() {
                        return Err(BedrockError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingToolName,
                            logical_call_ids: vec![logical_call_id],
                            native_call_id: if tool_use_id.trim().is_empty() {
                                None
                            } else {
                                Some(tool_use_id)
                            },
                            detail: format!(
                                "Bedrock toolUse at contentBlockIndex {block_idx} omitted tool name"
                            ),
                        });
                    }

                    // RFC-0001 B4: Reject empty/whitespace toolUseId fail-closed.
                    if tool_use_id.trim().is_empty() {
                        return Err(BedrockError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
                            logical_call_ids: vec![logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "Bedrock toolUse `{name}` at contentBlockIndex {block_idx} has missing or empty toolUseId"
                            ),
                        });
                    }

                    // RFC-0001 B4: Reject duplicate toolUseId within the batch fail-closed.
                    if let Some(&first_logical_id) = seen_native_tool_ids.get(&tool_use_id) {
                        return Err(BedrockError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::DuplicateToolUseId,
                            logical_call_ids: vec![first_logical_id, logical_call_id],
                            native_call_id: Some(tool_use_id.clone()),
                            detail: format!(
                                "Bedrock toolUse batch contained duplicate toolUseId `{tool_use_id}`"
                            ),
                        });
                    }
                    seen_native_tool_ids.insert(tool_use_id.clone(), logical_call_id);

                    let provider_call_id = ProviderCallId::new(tool_use_id)?;
                    let (arguments_json, raw_args) = if input_json_buf.trim().is_empty() {
                        (Value::Object(serde_json::Map::new()), "{}".to_owned())
                    } else {
                        let parsed: Value =
                            serde_json::from_str(&input_json_buf).map_err(|e| {
                                BedrockError::MalformedResponse(format!(
                                    "invalid JSON toolUse.input for `{name}`: {e}"
                                ))
                            })?;
                        if !parsed.is_object() {
                            return Err(BedrockError::MalformedResponse(format!(
                                "toolUse.input for `{name}` must decode to a JSON object"
                            )));
                        }
                        (parsed, input_json_buf)
                    };

                    let spec = ToolCallSpec {
                        logical_call_id,
                        provider_call_id: Some(provider_call_id),
                        provider_item_id: None,
                        execution_owner: ExecutionOwner::Host,
                        tool_name: name,
                        arguments_json,
                    };
                    assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                    pending_tool_calls.push((spec, raw_args));
                }
            }
        }

        // Phase 2: All B4 checks succeeded — emit ToolCallProposed + ToolCallArgumentsDelta.
        let mut tool_calls = Vec::with_capacity(pending_tool_calls.len());
        let mut correlations = Vec::with_capacity(pending_tool_calls.len());
        for (spec, raw_args) in pending_tool_calls {
            let logical_id = spec.logical_call_id;
            if let Some(ref pid) = spec.provider_call_id {
                correlations.push(BedrockCallCorrelation {
                    logical_call_id: logical_id,
                    provider_call_id: pid.clone(),
                    execution_owner: spec.execution_owner,
                    tool_name: spec.tool_name.clone(),
                });
            }
            send_event(event_tx, ProviderEvent::ToolCallProposed(spec.clone())).await?;
            send_event(
                event_tx,
                ProviderEvent::ToolCallArgumentsDelta {
                    logical_call_id: logical_id,
                    delta_json: raw_args,
                },
            )
            .await?;
            tool_calls.push(spec);
        }

        // Phase 3: Persist durable ReplayAttachments (signed reasoning + tool call correlations).
        let mut replay_attachments = Vec::new();
        let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
        let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
            .map_err(|e| BedrockError::MalformedResponse(e.to_string()))?;

        if !signed_reasoning_records.is_empty() {
            let payload = BedrockSignedReasoningPayload {
                response_id: ctx.response_id.clone(),
                turn_id: ctx.turn_id,
                covered_entries: ctx.covered_entries.clone(),
                blocks: signed_reasoning_records,
            };
            let bytes =
                serde_json::to_vec(&payload).map_err(|e| BedrockError::Json(e.to_string()))?;
            let payload_ref = store_verified_payload(replay_store, bytes)?;
            let attachment = ReplayAttachment {
                owner: owner.clone(),
                format_version: format_version.clone(),
                scope: format!("turn:{}", ctx.turn_id.as_u64()),
                covered_entries: ctx.covered_entries.clone(),
                base_projection_digest: ctx.base_projection_digest.clone(),
                compatibility_key: ctx.compatibility_key.clone(),
                payload_ref,
                replay_mode: ReplayMode::SignedBlock,
            };
            send_event(
                event_tx,
                ProviderEvent::ReplayAttachmentProduced(attachment.clone()),
            )
            .await?;
            replay_attachments.push(attachment);
        }

        if !correlations.is_empty() {
            let payload = BedrockCorrelationPayload {
                response_id: ctx.response_id.clone(),
                turn_id: ctx.turn_id,
                covered_entries: ctx.covered_entries.clone(),
                correlations,
            };
            let bytes =
                serde_json::to_vec(&payload).map_err(|e| BedrockError::Json(e.to_string()))?;
            let payload_ref = store_verified_payload(replay_store, bytes)?;
            let attachment = ReplayAttachment {
                owner,
                format_version,
                scope: format!("turn:{}:correlations", ctx.turn_id.as_u64()),
                covered_entries: ctx.covered_entries.clone(),
                base_projection_digest: ctx.base_projection_digest.clone(),
                compatibility_key: ctx.compatibility_key.clone(),
                payload_ref,
                replay_mode: ReplayMode::CorrelationMetadata,
            };
            send_event(
                event_tx,
                ProviderEvent::ReplayAttachmentProduced(attachment.clone()),
            )
            .await?;
            replay_attachments.push(attachment);
        }

        let effective_finish = if finish_reason == ProviderFinishReason::Stop && !tool_calls.is_empty()
        {
            ProviderFinishReason::ToolCalls
        } else {
            finish_reason
        };

        let result = oms_contracts::ProviderTurnResult {
            response_id: ctx.response_id.clone(),
            assistant_content,
            tool_calls,
            finish_reason: effective_finish,
            usage: self.usage,
            replay_attachments,
            continuation: None,
        };

        send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
        Ok(result)
    }
}

fn map_stop_reason(reason: Option<&str>) -> ProviderFinishReason {
    match reason {
        Some("end_turn") | Some("stop_sequence") => ProviderFinishReason::Stop,
        Some("tool_use") => ProviderFinishReason::ToolCalls,
        Some("max_tokens") | Some("model_context_window_exceeded") => ProviderFinishReason::Length,
        Some("guardrail_intervened") | Some("content_filtered") => {
            ProviderFinishReason::ContentFilter
        }
        _ => ProviderFinishReason::Error,
    }
}

fn extract_exception_message(payload: &[u8]) -> String {
    if let Ok(val) = serde_json::from_slice::<Value>(payload) {
        if let Some(msg) = val
            .get("message")
            .or_else(|| val.get("Message"))
            .and_then(Value::as_str)
        {
            return msg.to_owned();
        }
    }
    String::from_utf8_lossy(payload).trim().to_owned()
}

fn join_redacted_base64_chunks(chunks: &[String]) -> Result<String, BedrockError> {
    let mut raw = Vec::new();
    for chunk in chunks {
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(chunk.trim())
            .map_err(|e| {
                BedrockError::MalformedResponse(format!(
                    "invalid base64 in Bedrock redactedContent delta: {e}"
                ))
            })?;
        raw.extend_from_slice(&decoded);
    }
    Ok(base64::engine::general_purpose::STANDARD.encode(&raw))
}

async fn send_event(
    tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), BedrockError> {
    tx.send(event)
        .await
        .map_err(|_| BedrockError::StreamReceiverClosed)
}
