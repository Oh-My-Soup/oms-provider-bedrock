//! Error definitions and in-stream exception HTTP status mapping for
//! `oms-provider-bedrock` (RFC-0001 v5 §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{cmp::Reverse, fmt, time::Duration};

use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ImageEncodeError, LogicalCallIdsExhausted, REDACTED_CREDENTIAL, ReplayDigestMismatch,
    UnresolvedContribution, WireCallIdConflict,
    retry::{StreamReceiverClosed, is_retryable_http_status},
};
use oms_sdk::SdkError;
use thiserror::Error;

use crate::sigv4::scrub_aws_secrets_in_text;

/// Classification of an RFC-0001 B4 malformed native correlation failure for
/// Amazon Bedrock Converse `toolUse` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MalformedCorrelationKind {
    /// Host-owned `toolUse` omitted or sent an empty/whitespace native `toolUseId`.
    MissingOrEmptyToolUseId,
    /// Two or more host-owned `toolUse` blocks in the same batch shared a native `toolUseId`.
    DuplicateToolUseId,
    /// Host-owned `toolUse` omitted or sent an empty/whitespace tool `name`.
    MissingToolName,
}

impl fmt::Display for MalformedCorrelationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOrEmptyToolUseId => f.write_str("missing_or_empty_tool_use_id"),
            Self::DuplicateToolUseId => f.write_str("duplicate_tool_use_id"),
            Self::MissingToolName => f.write_str("missing_tool_name"),
        }
    }
}

/// Map an Amazon Bedrock in-stream `:exception-type` / `:error-code` shape name
/// to its authoritative bedrock-runtime service-model HTTP status code.
///
/// Mirrors upstream `bedrockStreamExceptionStatus` in `amazon-bedrock.ts`:
/// frame headers carry bare shape names in camelCase (`internalServerException`)
/// or `PascalCase` (`InternalServerException`); unknown shapes default to `400`
/// so unrecognized rejections are never retried by accident.
pub fn bedrock_stream_exception_status(code: &str) -> u16 {
    match code.trim().to_ascii_lowercase().as_str() {
        "accessdeniedexception" => 403,
        "internalserverexception" => 500,
        "modelerrorexception" | "modelstreamerrorexception" => 424,
        "modelnotreadyexception" | "throttlingexception" => 429,
        "modeltimeoutexception" => 408,
        "resourcenotfoundexception" => 404,
        "serviceunavailableexception" => 503,
        _ => 400,
    }
}

/// Returns `true` when an HTTP status code represents a transient / retryable
/// Bedrock Runtime failure rather than a deterministic client rejection
/// (`408`, `424`, `429`, `500`, `502`, `503`, `504`, `529`).
pub const fn is_retryable_status(status: u16) -> bool {
    is_retryable_http_status(status)
}

/// Typed errors produced by `oms-provider-bedrock` across AWS credential resolution,
/// `SigV4` signing, binary `application/vnd.amazon.eventstream` framing, Converse
/// request encoding, response parsing, and brokered HTTP transport.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BedrockError {
    /// RFC-0001 B4: Provider batch contained duplicate, missing, or empty `toolUseId`s
    /// (or empty tool names). Rejected fail-closed BEFORE emitting `ToolCallProposed`.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// Binary `application/vnd.amazon.eventstream` framing, CRC-32, bounds, or
    /// truncation violation.
    #[error("eventstream frame error: {0}")]
    EventStreamFrame(String),

    /// Stream closed cleanly at TCP/EOF before a terminal `messageStop` event arrived.
    #[error("incomplete Bedrock stream: {0}")]
    IncompleteStream(String),

    /// In-stream `:message-type = "exception"` or `"error"` frame emitted inside
    /// an HTTP 200 Converse Stream response.
    #[error("Bedrock stream exception {code} (status={status}, retryable={retryable}): {message}")]
    StreamException {
        code: String,
        status: u16,
        message: String,
        retryable: bool,
    },

    /// HTTP credential/signing broker returned a non-2xx status code.
    #[error(
        "Bedrock HTTP error {status} (code={provider_code:?}, retryable={retryable}): {body_excerpt}"
    )]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },

    /// AWS credential chain resolution failure (env, web identity, profile, SSO, STS, ECS, `IMDSv2`).
    #[error("AWS credential resolution error: {0}")]
    CredentialResolution(String),

    /// AWS `SigV4` canonicalization or signing failure.
    #[error("AWS SigV4 error: {0}")]
    SigV4(String),

    /// Invalid provider configuration or forbidden redirect policy.
    #[error("invalid Bedrock provider config: {0}")]
    InvalidConfig(String),

    /// Converse response stream or JSON event payload was malformed.
    #[error("malformed Bedrock Converse response: {0}")]
    MalformedResponse(String),

    /// Verbatim signed reasoning replay payload failed SHA-256 integrity verification.
    #[error("replay payload integrity error: {0}")]
    ReplayIntegrityError(String),

    /// A prompt contribution of the plan has no text. The request was not sent.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// Inline multimodal `ImageRef` validation, digest verification, or payload resolution failed.
    #[error("inline image encoding error: {0}")]
    ImageEncode(#[from] ImageEncodeError),

    /// Checked non-wrapping identifier counter overflowed `u64::MAX`.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / HTTP / AWS credential broker failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl BedrockError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }

    /// Returns `true` if this failure is classified as transient and retryable.
    pub const fn is_retryable(&self) -> bool {
        match self {
            Self::StreamException { retryable, .. } | Self::HttpStatus { retryable, .. } => {
                *retryable
            }
            Self::IncompleteStream(_) => true,
            _ => false,
        }
    }

    /// Returns `true` if this HTTP 400 error indicates an Anthropic thinking-block
    /// prefix-binding / signature mismatch that can be recovered once by stripping
    /// historical `reasoningContent` blocks.
    pub fn is_thinking_prefix_binding_error(&self) -> bool {
        let Self::HttpStatus {
            status: 400,
            body_excerpt,
            ..
        } = self
        else {
            return false;
        };
        let lower = body_excerpt.to_ascii_lowercase();
        let mentions_thinking = lower.contains("thinking")
            || lower.contains("reasoningcontent")
            || lower.contains("reasoning_content")
            || lower.contains("redacted_thinking");
        let mentions_mismatch = lower.contains("prefix")
            || lower.contains("signature")
            || lower.contains("modified")
            || lower.contains("block_binding")
            || lower.contains("mismatch")
            || lower.contains("invalid_thinking");
        mentions_thinking && mentions_mismatch
    }
}

impl From<LogicalCallIdsExhausted> for BedrockError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<WireCallIdConflict> for BedrockError {
    fn from(conflict: WireCallIdConflict) -> Self {
        Self::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateToolUseId,
            detail: scrub_error_label(&conflict.to_string()),
            logical_call_ids: vec![conflict.logical_call_id],
            native_call_id: Some(conflict.call_id.as_str().to_owned()),
        }
    }
}

impl From<ReplayDigestMismatch> for BedrockError {
    fn from(error: ReplayDigestMismatch) -> Self {
        Self::ReplayIntegrityError(error.to_string())
    }
}

impl From<StreamReceiverClosed> for BedrockError {
    fn from(_: StreamReceiverClosed) -> Self {
        Self::StreamReceiverClosed
    }
}

impl From<BedrockError> for SdkError {
    fn from(err: BedrockError) -> Self {
        match err {
            BedrockError::Broker(sdk_err) => sdk_err,
            BedrockError::Contract(contract_err) => Self::Contract(contract_err),
            BedrockError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            BedrockError::HttpStatus {
                status,
                ref provider_code,
                ref body_excerpt,
                retryable,
                retry_after,
            } => {
                let context_overflow =
                    is_bedrock_context_overflow(status, provider_code.as_deref(), body_excerpt);
                Self::ProviderRejected {
                    status,
                    retryable: retryable && !context_overflow,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            BedrockError::StreamException {
                ref code,
                status,
                ref message,
                retryable,
            } => {
                let context_overflow =
                    is_bedrock_context_overflow(status, Some(code.as_str()), message);
                Self::ProviderRejected {
                    status,
                    retryable: retryable && !context_overflow,
                    retry_after: None,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            BedrockError::ImageEncode(err) => Self::InvalidArgument(err.to_string()),
            BedrockError::CredentialResolution(msg) => Self::CapabilityDenied(msg),
            BedrockError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            BedrockError::MalformedNativeCorrelation { .. }
            | BedrockError::EventStreamFrame(_)
            | BedrockError::IncompleteStream(_)
            | BedrockError::SigV4(_)
            | BedrockError::MalformedResponse(_)
            | BedrockError::ReplayIntegrityError(_)
            | BedrockError::UnresolvedContribution(_)
            | BedrockError::IdOverflow(_)
            | BedrockError::Json(_) => Self::Internal(err.to_string()),
        }
    }
}

/// Detect Amazon Bedrock context-window overflow rejections without misclassifying throttling or
/// rate-limit errors.
pub(crate) fn is_bedrock_context_overflow(status: u16, code: Option<&str>, message: &str) -> bool {
    if status == 429
        || code.is_some_and(|raw| {
            raw.eq_ignore_ascii_case("throttlingexception")
                || raw.eq_ignore_ascii_case("modelnotreadyexception")
        })
    {
        return false;
    }
    if !matches!(status, 400 | 413 | 424)
        && !code.is_some_and(|raw| {
            raw.eq_ignore_ascii_case("validationexception")
                || raw.eq_ignore_ascii_case("modelstreamerrorexception")
                || raw.eq_ignore_ascii_case("modelerrorexception")
        })
    {
        return false;
    }
    let lower = message.to_ascii_lowercase();
    if lower.contains("per min")
        || lower.contains("per-min")
        || lower.contains("per sec")
        || lower.contains("per-sec")
        || lower.contains("rate limit")
        || lower.contains("too many requests")
        || lower.contains("throttl")
    {
        return false;
    }
    lower.contains("input is too long")
        || lower.contains("prompt is too long")
        || lower.contains("too many tokens")
        || lower.contains("too many input tokens")
        || lower.contains("input tokens exceeded")
        || lower.contains("input tokens exceed")
        || lower.contains("exceed model maximum")
        || lower.contains("exceeds model maximum")
        || lower.contains("maximum context length")
        || lower.contains("exceeds the maximum number of tokens")
        || lower.contains("exceeds context")
        || lower.contains("exceed context")
        || lower.contains("context length exceeded")
        || lower.contains("context_length_exceeded")
        || lower.contains("context window")
}

/// Replace every complete copy of `secrets` in `text`, longest first so that a secret
/// containing another one leaves no remainder.
pub(crate) fn scrub_literals(text: &str, secrets: &[&str]) -> String {
    let mut ordered: Vec<&str> = secrets
        .iter()
        .copied()
        .filter(|secret| !secret.is_empty())
        .collect();
    ordered.sort_unstable_by_key(|secret| Reverse(secret.len()));
    ordered
        .into_iter()
        .fold(text.to_owned(), |scrubbed, secret| {
            scrubbed.replace(secret, REDACTED_CREDENTIAL)
        })
}

/// Scrub and bound an upstream error message.
pub(crate) fn scrub_error_message(raw: &str) -> String {
    oms_provider_support::scrub_error_message(&scrub_aws_secrets_in_text(raw))
}

/// Scrub and bound a short upstream value (error code, tool name or native ID) for error text.
pub(crate) fn scrub_error_label(raw: &str) -> String {
    oms_provider_support::scrub_error_label(&scrub_aws_secrets_in_text(raw))
}

/// Scrubbed excerpt of an upstream error body, without the `secrets` sent in its request.
pub(crate) fn upstream_body_excerpt(body: &[u8], secrets: &[&str]) -> String {
    let text = scrub_literals(&String::from_utf8_lossy(body), secrets);
    oms_provider_support::scrub_raw_body_excerpt(scrub_aws_secrets_in_text(&text).as_bytes())
}
