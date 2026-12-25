//! Pure helper functions for Amazon Bedrock Converse Stream response parsing.

use base64::Engine as _;
use oms_contracts::{ProviderEvent, ProviderFinishReason};
use serde_json::Value;
use tokio::sync::mpsc;

use super::UpstreamScrub;
use crate::error::{
    BedrockError, bedrock_stream_exception_status, is_bedrock_context_overflow,
    is_retryable_status, scrub_error_label, scrub_error_message,
};

pub(super) fn to_block_index(raw: u64) -> Result<usize, BedrockError> {
    usize::try_from(raw).map_err(|_| {
        BedrockError::MalformedResponse(format!("contentBlockIndex {raw} is out of range"))
    })
}

pub(super) fn map_stop_reason(reason: Option<&str>) -> ProviderFinishReason {
    match reason {
        Some("end_turn" | "stop_sequence") => ProviderFinishReason::Stop,
        Some("tool_use") => ProviderFinishReason::ToolCalls,
        Some("max_tokens" | "model_context_window_exceeded") => ProviderFinishReason::Length,
        Some("guardrail_intervened" | "content_filtered") => ProviderFinishReason::ContentFilter,
        Some("refusal") => ProviderFinishReason::Refusal,
        _ => ProviderFinishReason::Error,
    }
}

pub(super) fn stream_exception(
    code: &str,
    message: &str,
    scrub: UpstreamScrub<'_>,
) -> BedrockError {
    let status = bedrock_stream_exception_status(code);
    let scrubbed_code = scrub_error_label(&scrub(code));
    let scrubbed_message = scrub_error_message(&scrub(message));
    let context_overflow =
        is_bedrock_context_overflow(status, Some(scrubbed_code.as_str()), &scrubbed_message);
    BedrockError::StreamException {
        code: scrubbed_code,
        status,
        message: scrubbed_message,
        retryable: is_retryable_status(status) && !context_overflow,
    }
}

pub(super) fn extract_exception_message(payload: &[u8]) -> String {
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

pub(super) fn join_redacted_base64_chunks(chunks: &[String]) -> Result<String, BedrockError> {
    let mut raw = Vec::new();
    for chunk in chunks {
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(chunk.trim())
            .map_err(|error| {
                BedrockError::MalformedResponse(format!(
                    "invalid base64 in Bedrock redactedContent delta: {error}"
                ))
            })?;
        raw.extend_from_slice(&decoded);
    }
    Ok(base64::engine::general_purpose::STANDARD.encode(&raw))
}

pub(super) async fn send_event(
    tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), BedrockError> {
    tx.send(event)
        .await
        .map_err(|_| BedrockError::StreamReceiverClosed)
}
