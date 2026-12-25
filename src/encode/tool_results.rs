//! Encoding of tool outcomes as Bedrock Converse `toolResult` blocks.

use std::collections::HashMap;

use oms_contracts::{
    CanonicalMessage, ContentBlock, LogicalCallId, ProviderCallId, ToolOutcome, ToolResultBlock,
};
use serde_json::{Value, json};

use super::media::{ActiveImageResolver, encode_image_ref_block};
use crate::error::{BedrockError, MalformedCorrelationKind, scrub_error_label};

/// Encode a canonical [`ToolOutcome`] into `(content_text, is_error)` enforcing the
/// non-empty text invariant whenever `status == "error"`.
pub fn encode_tool_outcome(outcome: &ToolOutcome) -> (String, bool) {
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut parts = Vec::new();
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } if !text.is_empty() => parts.push(text.clone()),
                    ContentBlock::ImageRef {
                        blob_ref,
                        media_type,
                    } => {
                        parts.push(format!("[image: {media_type} ({blob_ref})]"));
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
            finalize_completed_tool_text(&parts, false, output.is_error)
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => (format_failed_outcome(error_code, message, *retryable), true),
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => (format_denied_outcome(reason, *hard_denial), true),
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => (
            format_cancelled_outcome(reason, *non_execution_proven),
            true,
        ),
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => (format_unknown_outcome(reason, last_observed_state), true),
    }
}

fn finalize_completed_tool_text(
    parts: &[String],
    has_images: bool,
    is_error: bool,
) -> (String, bool) {
    let joined = parts.join("\n");
    if is_error {
        let text = if joined.trim().is_empty() {
            if has_images {
                "(see attached image)".to_owned()
            } else {
                "Tool execution returned an error.".to_owned()
            }
        } else {
            joined
        };
        (text, true)
    } else {
        let text = if joined.is_empty() {
            if has_images {
                "(see attached image)".to_owned()
            } else {
                "(ok)".to_owned()
            }
        } else {
            joined
        };
        (text, false)
    }
}

fn format_failed_outcome(error_code: &str, message: &str, retryable: bool) -> String {
    if message.trim().is_empty() {
        format!("Tool failed with code `{error_code}` (retryable={retryable}).")
    } else {
        format!("Tool failed [{error_code}] (retryable={retryable}): {message}")
    }
}

fn format_denied_outcome(reason: &str, hard_denial: bool) -> String {
    if reason.trim().is_empty() {
        format!("Tool execution denied (hard_denial={hard_denial}).")
    } else {
        format!("Tool execution denied (hard_denial={hard_denial}): {reason}")
    }
}

fn format_cancelled_outcome(reason: &str, non_execution_proven: bool) -> String {
    if reason.trim().is_empty() {
        format!("Tool execution cancelled (non_execution_proven={non_execution_proven}).")
    } else {
        format!("Tool execution cancelled (non_execution_proven={non_execution_proven}): {reason}")
    }
}

fn format_unknown_outcome(reason: &str, last_observed_state: &impl std::fmt::Debug) -> String {
    if reason.trim().is_empty() {
        format!("Tool execution outcome unknown (last_observed_state={last_observed_state:?}).")
    } else {
        format!(
            "Tool execution outcome unknown (last_observed_state={last_observed_state:?}): {reason}"
        )
    }
}

fn encode_tool_outcome_multimodal(
    outcome: &ToolOutcome,
    image_resolver: ActiveImageResolver<'_>,
) -> Result<(String, Vec<Value>, bool), BedrockError> {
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
                        if let Some(img) =
                            encode_image_ref_block(blob_ref, media_type, image_resolver)?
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
            let (text, is_error) =
                finalize_completed_tool_text(&parts, !images.is_empty(), output.is_error);
            Ok((text, images, is_error))
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => Ok((
            format_failed_outcome(error_code, message, *retryable),
            Vec::new(),
            true,
        )),
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => Ok((
            format_denied_outcome(reason, *hard_denial),
            Vec::new(),
            true,
        )),
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => Ok((
            format_cancelled_outcome(reason, *non_execution_proven),
            Vec::new(),
            true,
        )),
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => Ok((
            format_unknown_outcome(reason, last_observed_state),
            Vec::new(),
            true,
        )),
    }
}

/// `toolUseId` of a call or a result. A result without a call has none (RFC-0001 B4).
pub(super) fn require_tool_use_id<'a>(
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

pub(super) fn collect_tool_results_from_msg(
    msg: &CanonicalMessage,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    image_resolver: ActiveImageResolver<'_>,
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
            let (text, images, is_error) = encode_tool_outcome_multimodal(outcome, image_resolver)?;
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
