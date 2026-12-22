//! Encoding of tool outcomes as Bedrock Converse `toolResult` blocks.

use std::collections::HashMap;

use oms_contracts::{
    CanonicalMessage, ContentBlock, LogicalCallId, ProviderCallId, ToolOutcome, ToolResultBlock,
};
use serde_json::{Value, json};

use super::{ImageBlobResolver, encode_image_block};
use crate::error::{BedrockError, MalformedCorrelationKind, scrub_error_label};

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
