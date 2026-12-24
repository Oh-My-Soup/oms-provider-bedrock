//! Amazon Bedrock Converse Stream binary eventstream response parser
//! (RFC-0001 v5 §4.4 Slot 1, R9–R11, B4).
//!
//! Decodes binary `application/vnd.amazon.eventstream` frames incrementally via
//! [`EventStreamDecoder`], maps in-stream `:message-type = "exception"` / `"error"` frames
//! using [`crate::bedrock_stream_exception_status`], enforces RFC-0001 B4 `toolUseId` uniqueness
//! BEFORE emitting `ToolCallProposed` or `Completed`, tracks `contentBlockStop` so truncated
//! `max_tokens` tool calls never fail with bogus JSON errors or fabricate empty `{}` proposals,
//! returns no content for refusals and guardrail stops, defers `RequestAcknowledged` until the
//! first committed frame so retries never duplicate acknowledgments, suppresses `__no_tools__` sentinel tool calls when injected, supports
//! dual-form summary+redacted reasoning, parses `input_transformations`, tracks
//! `cacheWriteInputTokens`, and persists verbatim signed `reasoningContent` into durable
//! `ReplayAttachment`s.

mod helpers;

use std::collections::{BTreeMap, HashMap};

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage, ToolCallSpec, TurnId,
};
use oms_provider_support::retry::has_visible_assistant_content;
use oms_sdk::SdkError;
use serde_json::Value;
use tokio::sync::mpsc;

use self::helpers::{
    extract_exception_message, join_redacted_base64_chunks, map_stop_reason, send_event,
    stream_exception, to_block_index,
};
use crate::{
    config::{BEDROCK_NO_TOOLS_SENTINEL, LogicalCallIdAllocator, PROVIDER_MODULE_ID},
    error::{BedrockError, MalformedCorrelationKind, scrub_error_label, scrub_error_message},
    eventstream::{EventStreamDecoder, EventStreamMessage},
    replay::{
        BedrockCallCorrelation, BedrockCorrelationPayload, BedrockReasoningBlockKind,
        BedrockReasoningBlockRecord, BedrockSignedReasoningPayload, ReplayPayloadStore,
        store_verified_payload,
    },
};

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

/// Optional per-request stream parsing knobs (backwards-compatible with [`ParseContext`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParseOptions {
    /// `true` when the encoder injected the `__no_tools__` placeholder `toolConfig`.
    pub sentinel_injected: bool,
}

/// Detailed parse output pairing the canonical [`oms_contracts::ProviderTurnResult`] with
/// Bedrock-specific telemetry (`cache_write_input_tokens`, `input_transformations`, and
/// whether any externally observable event had been forwarded downstream).
#[derive(Debug, Clone)]
pub struct ParseStreamOutcome {
    pub turn_result: oms_contracts::ProviderTurnResult,
    pub cache_write_input_tokens: u64,
    pub input_transformations: Option<Value>,
    pub emitted_any_delta: bool,
}

/// Removes the active credentials from upstream error text before it is truncated.
pub(crate) type UpstreamScrub<'a> = &'a (dyn Fn(&str) -> String + Send + Sync);

/// Internal parse outcome pairing [`ParseStreamOutcome`] with any terminal events deferred so
/// benign empty-completion retries never emit duplicate `RequestAcknowledged`/`UsageUpdate`/`Completed`.
pub(crate) struct ParsedStreamInternal {
    pub outcome: ParseStreamOutcome,
    pub deferred_events: Vec<ProviderEvent>,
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
        stopped: bool,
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
    parse_converse_stream_bytes_with_options(
        body,
        ctx,
        &ParseOptions::default(),
        call_ids,
        replay_store,
        event_tx,
    )
    .await
    .map(|outcome| outcome.turn_result)
}

/// Parse a complete binary `application/vnd.amazon.eventstream` response body with explicit
/// [`ParseOptions`], returning full [`ParseStreamOutcome`] telemetry.
pub async fn parse_converse_stream_bytes_with_options(
    body: &[u8],
    ctx: &ParseContext,
    options: &ParseOptions,
    call_ids: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ParseStreamOutcome, BedrockError> {
    parse_converse_stream_chunks_with_options(
        std::iter::once(body),
        ctx,
        options,
        call_ids,
        replay_store,
        event_tx,
    )
    .await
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
    parse_converse_stream_chunks_with_options(
        chunks,
        ctx,
        &ParseOptions::default(),
        call_ids,
        replay_store,
        event_tx,
    )
    .await
    .map(|outcome| outcome.turn_result)
}

/// Incrementally parse arbitrary chunk splits with explicit [`ParseOptions`].
pub async fn parse_converse_stream_chunks_with_options<'a, I>(
    chunks: I,
    ctx: &ParseContext,
    options: &ParseOptions,
    call_ids: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ParseStreamOutcome, BedrockError>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut decoder = EventStreamDecoder::new();
    let mut state = ConverseStreamState::default();
    for chunk in chunks {
        for frame in decoder.push(chunk)? {
            state
                .handle_frame(frame, ctx, event_tx, &str::to_owned)
                .await?;
        }
    }
    check_stream_end(&mut decoder)?;
    state
        .finalize(ctx, options, call_ids, replay_store, event_tx, false)
        .await
        .map(|parsed| parsed.outcome)
}

/// Incrementally parse live HTTP response chunks arriving from an async
/// [`tokio::sync::mpsc::Receiver`] directly into persistent [`EventStreamDecoder`] state,
/// forwarding deltas as soon as each binary `EventStream` frame completes.
pub async fn parse_converse_stream_receiver(
    chunks: mpsc::Receiver<Result<Vec<u8>, SdkError>>,
    ctx: &ParseContext,
    options: &ParseOptions,
    call_ids: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
    emitted_any_observable: &mut bool,
) -> Result<ParseStreamOutcome, BedrockError> {
    parse_converse_stream_receiver_internal(
        chunks,
        ctx,
        options,
        call_ids,
        replay_store,
        event_tx,
        emitted_any_observable,
        false,
        &str::to_owned,
    )
    .await
    .map(|parsed| parsed.outcome)
}

/// [`parse_converse_stream_receiver`] with upstream error scrubbing and optional deferral of
/// terminal events on benign empty completions so pre-delta retries emit zero duplicates.
#[expect(
    clippy::too_many_arguments,
    reason = "the public signature of `parse_converse_stream_receiver` plus deferral and scrubber hooks"
)]
pub(crate) async fn parse_converse_stream_receiver_internal(
    mut chunks: mpsc::Receiver<Result<Vec<u8>, SdkError>>,
    ctx: &ParseContext,
    options: &ParseOptions,
    call_ids: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
    emitted_any_observable: &mut bool,
    defer_empty_completion_events: bool,
    scrub: UpstreamScrub<'_>,
) -> Result<ParsedStreamInternal, BedrockError> {
    let mut decoder = EventStreamDecoder::new();
    let mut state = ConverseStreamState::default();

    while let Some(chunk_res) = chunks.recv().await {
        let chunk = chunk_res.map_err(BedrockError::Broker)?;
        let frames = decoder.push(&chunk)?;
        for frame in frames {
            let res = state.handle_frame(frame, ctx, event_tx, scrub).await;
            *emitted_any_observable = state.emitted_any_observable;
            res?;
        }
    }
    check_stream_end(&mut decoder)?;

    let parsed = state
        .finalize(
            ctx,
            options,
            call_ids,
            replay_store,
            event_tx,
            defer_empty_completion_events,
        )
        .await;
    if let Ok(done) = &parsed {
        *emitted_any_observable = done.outcome.emitted_any_delta;
    }
    parsed
}

/// Report a stream that was cut off inside a frame like one that was cut off between two frames.
fn check_stream_end(decoder: &mut EventStreamDecoder) -> Result<(), BedrockError> {
    decoder
        .finish()
        .map_err(|error| BedrockError::IncompleteStream(error.to_string()))
}

#[derive(Default)]
struct ConverseStreamState {
    acknowledged: bool,
    /// Buffered `RequestAcknowledged` held until the first committed content/usage/stop
    /// event so a `messageStart` immediately followed by a retryable exception or benign empty
    /// completion never emits duplicate acknowledgments across retries.
    pending_ack: Option<ProviderEvent>,
    /// Buffered `UsageUpdate` held until output commits when no deltas have been emitted yet.
    pending_usage: Option<TokenUsage>,
    /// `true` once ANY externally observable [`ProviderEvent`] has been sent to `event_tx`.
    emitted_any_observable: bool,
    saw_message_stop: bool,
    stop_reason: Option<String>,
    input_transformations: Option<Value>,
    guardrail_trace_note: Option<String>,
    blocks: BTreeMap<usize, InProgressBlock>,
    usage: TokenUsage,
    /// `inputTokens`, which leaves out what was read from or written to the prompt cache.
    uncached_input_tokens: u64,
    cache_write_input_tokens: u64,
}

impl ConverseStreamState {
    async fn flush_pending_ack(
        &mut self,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<(), BedrockError> {
        if let Some(ack) = self.pending_ack.take() {
            self.emitted_any_observable = true;
            send_event(event_tx, ack).await?;
        }
        Ok(())
    }

    async fn flush_pending_ack_and_usage(
        &mut self,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<(), BedrockError> {
        self.flush_pending_ack(event_tx).await?;
        if let Some(usage) = self.pending_usage.take() {
            self.emitted_any_observable = true;
            send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
        }
        Ok(())
    }

    async fn emit_observable(
        &mut self,
        event_tx: &mpsc::Sender<ProviderEvent>,
        event: ProviderEvent,
    ) -> Result<(), BedrockError> {
        self.flush_pending_ack(event_tx).await?;
        self.emitted_any_observable = true;
        send_event(event_tx, event).await
    }

    async fn handle_frame(
        &mut self,
        frame: EventStreamMessage,
        ctx: &ParseContext,
        event_tx: &mpsc::Sender<ProviderEvent>,
        scrub: UpstreamScrub<'_>,
    ) -> Result<(), BedrockError> {
        let message_type = frame.message_type().unwrap_or("");

        if message_type == "exception" {
            return Err(stream_exception(
                frame.exception_type().unwrap_or("Exception"),
                &extract_exception_message(&frame.payload),
                scrub,
            ));
        }

        if message_type == "error" {
            let message = frame.error_message().map_or_else(
                || extract_exception_message(&frame.payload),
                ToOwned::to_owned,
            );
            return Err(stream_exception(
                frame.error_code().unwrap_or("UnknownError"),
                &message,
                scrub,
            ));
        }

        if message_type != "event" {
            return Ok(());
        }

        let event_type = frame.event_type().unwrap_or("");
        let payload: Value = if frame.payload.is_empty() {
            Value::Object(serde_json::Map::new())
        } else {
            serde_json::from_slice(&frame.payload).map_err(|error| {
                BedrockError::MalformedResponse(format!(
                    "invalid JSON payload for Bedrock event `{}`: {error}",
                    scrub_error_label(&scrub(event_type))
                ))
            })?
        };

        match event_type {
            "messageStart" => {
                if let Some(role) = payload.get("role").and_then(Value::as_str) {
                    if role != "assistant" {
                        return Err(BedrockError::MalformedResponse(format!(
                            "unexpected messageStart role `{}`; expected `assistant`",
                            scrub_error_label(&scrub(role))
                        )));
                    }
                }
                if !self.acknowledged {
                    self.acknowledged = true;
                    self.pending_ack = Some(ProviderEvent::RequestAcknowledged {
                        response_id: ctx.response_id.clone(),
                        acknowledged_at_unix_ms: ctx.now_unix_ms,
                    });
                }
            }
            "contentBlockStart" => {
                let raw_idx = payload
                    .get("contentBlockIndex")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        BedrockError::MalformedResponse(
                            "contentBlockStart missing contentBlockIndex".to_owned(),
                        )
                    })?;
                let block_idx = to_block_index(raw_idx)?;
                if let Some(tool_use) = payload
                    .get("start")
                    .and_then(|start| start.get("toolUse"))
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
                            stopped: false,
                        },
                    );
                }
            }
            "contentBlockDelta" => {
                let raw_idx = payload
                    .get("contentBlockIndex")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        BedrockError::MalformedResponse(
                            "contentBlockDelta missing contentBlockIndex".to_owned(),
                        )
                    })?;
                let block_idx = to_block_index(raw_idx)?;
                let Some(delta) = payload.get("delta").and_then(Value::as_object) else {
                    return Ok(());
                };

                if let Some(text) = delta.get("text").and_then(Value::as_str) {
                    let entry =
                        self.blocks
                            .entry(block_idx)
                            .or_insert_with(|| InProgressBlock::Text {
                                text: String::new(),
                            });
                    if let InProgressBlock::Text { text: buf } = entry {
                        buf.push_str(text);
                    }
                    if !text.is_empty() {
                        self.emit_observable(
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
                    let mut reasoning_delta_to_emit: Option<String> = None;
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
                        if let Some(chunk) = rc.get("text").and_then(Value::as_str) {
                            text.push_str(chunk);
                            if !chunk.is_empty() {
                                reasoning_delta_to_emit = Some(chunk.to_owned());
                            }
                        }
                        if let Some(sig) = rc.get("signature").and_then(Value::as_str) {
                            signature.push_str(sig);
                        }
                        if let Some(redacted) = rc.get("redactedContent").and_then(Value::as_str) {
                            redacted_chunks.push(redacted.to_owned());
                        }
                    }
                    if let Some(delta_text) = reasoning_delta_to_emit {
                        self.emit_observable(
                            event_tx,
                            ProviderEvent::ReasoningDelta { delta: delta_text },
                        )
                        .await?;
                    }
                }
            }
            "contentBlockStop" => {
                if let Some(raw_idx) = payload.get("contentBlockIndex").and_then(Value::as_u64) {
                    let block_idx = to_block_index(raw_idx)?;
                    if let Some(InProgressBlock::ToolUse { stopped, .. }) =
                        self.blocks.get_mut(&block_idx)
                    {
                        *stopped = true;
                    }
                }
            }
            "messageStop" => {
                self.saw_message_stop = true;
                self.stop_reason = payload
                    .get("stopReason")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                if let Some(transforms) = payload
                    .get("additionalModelResponseFields")
                    .and_then(|fields| fields.get("input_transformations"))
                {
                    self.input_transformations = Some(transforms.clone());
                }
            }
            "metadata" => {
                if let Some(usage) = payload.get("usage").and_then(Value::as_object) {
                    if let Some(uncached) = usage.get("inputTokens").and_then(Value::as_u64) {
                        self.uncached_input_tokens = uncached;
                    }
                    self.usage.output_tokens = usage
                        .get("outputTokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.usage.output_tokens);
                    self.usage.cached_input_tokens = usage
                        .get("cacheReadInputTokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.usage.cached_input_tokens);
                    if let Some(cw) = usage.get("cacheWriteInputTokens").and_then(Value::as_u64) {
                        self.cache_write_input_tokens = cw;
                    }
                    self.usage.input_tokens = self
                        .uncached_input_tokens
                        .saturating_add(self.usage.cached_input_tokens)
                        .saturating_add(self.cache_write_input_tokens);
                    if self.emitted_any_observable {
                        self.emit_observable(event_tx, ProviderEvent::UsageUpdate(self.usage))
                            .await?;
                    } else {
                        self.pending_usage = Some(self.usage);
                    }
                }
                if let Some(g_trace) = payload
                    .get("trace")
                    .and_then(|trace| trace.get("guardrail"))
                {
                    if let Some(action) = g_trace
                        .get("actionReason")
                        .and_then(Value::as_str)
                        .filter(|reason| !reason.trim().is_empty())
                    {
                        self.guardrail_trace_note = Some(scrub_error_message(&scrub(action)));
                    }
                }
            }
            _ => {
                // Forward-compatible: ignore unknown Converse event types.
            }
        }

        Ok(())
    }

    async fn finalize(
        mut self,
        ctx: &ParseContext,
        options: &ParseOptions,
        call_ids: &LogicalCallIdAllocator,
        replay_store: Option<&dyn ReplayPayloadStore>,
        event_tx: &mpsc::Sender<ProviderEvent>,
        defer_empty_completion_events: bool,
    ) -> Result<ParsedStreamInternal, BedrockError> {
        if !self.saw_message_stop {
            return Err(BedrockError::IncompleteStream(
                "Bedrock stream closed before a terminal messageStop event was received".to_owned(),
            ));
        }

        let finish_reason = map_stop_reason(self.stop_reason.as_deref());
        if matches!(
            finish_reason,
            ProviderFinishReason::ContentFilter | ProviderFinishReason::Refusal
        ) {
            self.flush_pending_ack_and_usage(event_tx).await?;
            let reason = self.stop_reason.as_deref().unwrap_or("content_filtered");
            let summary = if finish_reason == ProviderFinishReason::Refusal {
                "The model refused to answer"
            } else {
                "Amazon Bedrock filtered or blocked response"
            };
            let detail = match self.guardrail_trace_note.as_deref() {
                Some(note) => format!("{summary} ({reason}): {note}"),
                None => format!("{summary} ({reason})"),
            };
            self.emit_observable(
                event_tx,
                ProviderEvent::RefusalDiagnostic {
                    message: detail,
                    provider_code: Some(reason.to_owned()),
                },
            )
            .await?;

            // Blocked or refused output never becomes an assistant turn, so it is not replayed
            // (RFC-0001 §4.4, refusals).
            let result = oms_contracts::ProviderTurnResult {
                response_id: ctx.response_id.clone(),
                assistant_content: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason,
                usage: self.usage,
                replay_attachments: Vec::new(),
                continuation: None,
            };
            send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
            return Ok(ParsedStreamInternal {
                outcome: ParseStreamOutcome {
                    turn_result: result,
                    cache_write_input_tokens: self.cache_write_input_tokens,
                    input_transformations: self.input_transformations,
                    emitted_any_delta: true,
                },
                deferred_events: Vec::new(),
            });
        }

        // Only emit executable tool proposals when the model finished naturally (`ToolCalls`/`Stop`).
        // On `Length` (`max_tokens` / `model_context_window_exceeded`), tool generation may be
        // truncated mid-JSON or partial across a batch — do NOT fail with a malformed-JSON error
        // and do NOT fabricate empty `{}` arguments or partial proposals.
        let allow_tool_proposals = matches!(
            finish_reason,
            ProviderFinishReason::ToolCalls | ProviderFinishReason::Stop
        );

        let mut assistant_content: Vec<ContentBlock> = Vec::new();
        let mut signed_reasoning_records: Vec<BedrockReasoningBlockRecord> = Vec::new();
        let mut pending_tool_calls: Vec<(ToolCallSpec, String)> = Vec::new();
        let mut seen_native_tool_ids: HashMap<String, LogicalCallId> = HashMap::new();
        let mut suppressed_sentinel_tool = false;

        // Phase 1: Validate all blocks & enforce RFC-0001 B4 BEFORE emitting any ToolCallProposed!
        for (block_idx, block) in std::mem::take(&mut self.blocks) {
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
                    let has_redacted = !redacted_chunks.is_empty();
                    if has_redacted {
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
                            if !has_redacted {
                                signed_reasoning_records.push(BedrockReasoningBlockRecord {
                                    block_index: block_idx,
                                    kind: BedrockReasoningBlockKind::SignedText {
                                        text: text.clone(),
                                        signature: signature.clone(),
                                    },
                                });
                            }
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
                    stopped,
                } => {
                    // When the `__no_tools__` sentinel was injected on this turn, silently drop
                    // any hallucinated `__no_tools__` toolUse without affecting real user tools.
                    if options.sentinel_injected && name == BEDROCK_NO_TOOLS_SENTINEL {
                        suppressed_sentinel_tool = true;
                        continue;
                    }

                    // Truncated turn: discard incomplete/truncated tool calls cleanly so callers
                    // receive truthful `Length` termination instead of malformed-JSON errors or
                    // fabricated `{}` proposals.
                    if !allow_tool_proposals {
                        continue;
                    }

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
                                "Bedrock toolUse `{}` at contentBlockIndex {block_idx} has missing or empty toolUseId",
                                scrub_error_label(&name)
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
                                "Bedrock toolUse batch contained duplicate toolUseId `{}`",
                                scrub_error_label(&tool_use_id)
                            ),
                        });
                    }
                    seen_native_tool_ids.insert(tool_use_id.clone(), logical_call_id);

                    let provider_call_id = ProviderCallId::new(tool_use_id)?;
                    let (arguments_json, raw_args) = if input_json_buf.trim().is_empty() {
                        if !stopped && finish_reason != ProviderFinishReason::ToolCalls {
                            return Err(BedrockError::MalformedResponse(format!(
                                "toolUse `{}` at contentBlockIndex {block_idx} did not complete before messageStop",
                                scrub_error_label(&name)
                            )));
                        }
                        (Value::Object(serde_json::Map::new()), "{}".to_owned())
                    } else {
                        let parsed: Value =
                            serde_json::from_str(&input_json_buf).map_err(|error| {
                                BedrockError::MalformedResponse(format!(
                                    "invalid JSON toolUse.input for `{}`: {error}",
                                    scrub_error_label(&name)
                                ))
                            })?;
                        if !parsed.is_object() {
                            return Err(BedrockError::MalformedResponse(format!(
                                "toolUse.input for `{}` must decode to a JSON object",
                                scrub_error_label(&name)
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

        let effective_finish = if suppressed_sentinel_tool
            && pending_tool_calls.is_empty()
            && finish_reason == ProviderFinishReason::ToolCalls
        {
            ProviderFinishReason::Stop
        } else if finish_reason == ProviderFinishReason::Stop && !pending_tool_calls.is_empty() {
            ProviderFinishReason::ToolCalls
        } else {
            finish_reason
        };

        // When empty-completion retries are active and no output/tool/reasoning attachment was
        // produced, defer terminal events so a discarded empty attempt leaks zero duplicate events.
        if defer_empty_completion_events
            && !self.emitted_any_observable
            && pending_tool_calls.is_empty()
            && signed_reasoning_records.is_empty()
            && effective_finish == ProviderFinishReason::Stop
            && self.usage.output_tokens <= 1
        {
            let candidate = oms_contracts::ProviderTurnResult {
                response_id: ctx.response_id.clone(),
                assistant_content: assistant_content.clone(),
                tool_calls: Vec::new(),
                finish_reason: effective_finish,
                usage: self.usage,
                replay_attachments: Vec::new(),
                continuation: None,
            };
            if !has_visible_assistant_content(&candidate) {
                let mut deferred_events = Vec::with_capacity(3);
                if let Some(ack) = self.pending_ack.take() {
                    deferred_events.push(ack);
                }
                if let Some(usage) = self.pending_usage.take() {
                    deferred_events.push(ProviderEvent::UsageUpdate(usage));
                }
                deferred_events.push(ProviderEvent::Completed(candidate.clone()));
                return Ok(ParsedStreamInternal {
                    outcome: ParseStreamOutcome {
                        turn_result: candidate,
                        cache_write_input_tokens: self.cache_write_input_tokens,
                        input_transformations: self.input_transformations,
                        emitted_any_delta: false,
                    },
                    deferred_events,
                });
            }
        }

        self.flush_pending_ack_and_usage(event_tx).await?;

        // Phase 2: All B4 checks succeeded — emit ToolCallProposed + ToolCallArgumentsDelta.
        let mut tool_calls = Vec::with_capacity(pending_tool_calls.len());
        let mut correlations = Vec::with_capacity(pending_tool_calls.len());
        let mut emitted_any_observable = self.emitted_any_observable;
        for (spec, raw_args) in pending_tool_calls {
            emitted_any_observable = true;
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
            .map_err(|error| BedrockError::MalformedResponse(error.to_string()))?;

        if !signed_reasoning_records.is_empty() {
            let payload = BedrockSignedReasoningPayload {
                response_id: ctx.response_id.clone(),
                turn_id: ctx.turn_id,
                covered_entries: ctx.covered_entries.clone(),
                blocks: signed_reasoning_records,
            };
            let bytes = serde_json::to_vec(&payload)
                .map_err(|error| BedrockError::Json(error.to_string()))?;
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
            emitted_any_observable = true;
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
            let bytes = serde_json::to_vec(&payload)
                .map_err(|error| BedrockError::Json(error.to_string()))?;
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
            emitted_any_observable = true;
            send_event(
                event_tx,
                ProviderEvent::ReplayAttachmentProduced(attachment.clone()),
            )
            .await?;
            replay_attachments.push(attachment);
        }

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
        Ok(ParsedStreamInternal {
            outcome: ParseStreamOutcome {
                turn_result: result,
                cache_write_input_tokens: self.cache_write_input_tokens,
                input_transformations: self.input_transformations,
                emitted_any_delta: emitted_any_observable,
            },
            deferred_events: Vec::new(),
        })
    }
}
