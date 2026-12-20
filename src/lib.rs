//! `oms-provider-bedrock` — Amazon Bedrock Converse Stream API Provider for OMS v2
//! (Slot 1, RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Pure-Rust AWS SigV4 Signer & Brokered Credential Isolation (`sigv4.rs`, `R19`, `B5`)**:
//!   Signs canonical requests with `AWS4-HMAC-SHA256`, strips `SIGNER_OWNED_HEADERS` and
//!   `BEDROCK_RESERVED_HEADERS` before signing, and holds raw AWS credentials strictly inside
//!   [`ScopedAwsCredentialBroker`] (or bearer tokens inside `ScopedHttpCredentialBroker`)
//!   behind opaque [`oms_contracts::SecretHandleId`]s with redacted `Debug` and
//!   [`oms_contracts::RedirectPolicy::DenyAll`].
//! - **Pure-Rust Binary `application/vnd.amazon.eventstream` Codec (`eventstream.rs`)**:
//!   Validates IEEE CRC-32 over BOTH prelude and full message fail-closed, enforces
//!   [`MAX_EVENTSTREAM_FRAME_BYTES`] (16 MiB) before allocation, decodes all 10 AWS typed
//!   header variants, and handles arbitrary chunk splits.
//! - **Bedrock Converse Stream Encoding, Verbatim Signed Reasoning Replay & RFC-0001 B4
//!   Enforcement (`encode.rs`, `parse.rs`, `replay.rs`, `provider.rs`)**:
//!   Preserves `reasoningContent` (`signature` & `redactedContent`) verbatim in durable
//!   `ReplayAttachment`s, maps in-stream `:message-type = "exception"` via
//!   [`bedrock_stream_exception_status`], and rejects missing/empty/duplicate `toolUseId`s
//!   fail-closed before execution.

#![forbid(unsafe_code)]

pub mod config;
pub mod encode;
pub mod error;
pub mod eventstream;
pub mod parse;
pub mod provider;
pub mod replay;
pub mod sigv4;

pub use config::{
    resolve_bedrock_converse_endpoint, AtomicEpochProvider, BedrockAdaptiveEffort,
    BedrockAuthMode, BedrockConfig, BedrockPromptCacheTtl, BedrockThinkingConfig,
    BedrockThinkingDisplay, Clock, EpochProvider, EpochSnapshot, FixedClock,
    LogicalCallIdAllocator, StaticEpochProvider, SystemClock, BEDROCK_CONVERSE_API_FAMILY,
    BEDROCK_INTERLEAVED_THINKING_BETA, DEFAULT_BEDROCK_REGION, DEFAULT_COMPAT_CLASS,
    DEFAULT_ENCODING_REV, DEFAULT_TIMEOUT_MS, PROVIDER_MODULE_ID, PROVIDER_VERSION,
};
pub use encode::{
    compute_projection_digest, effective_model, encode_converse_request,
    encode_converse_request_with_options, encode_tool_outcome, encode_tool_spec,
    ContributionResolver, EncodeOptions, EncodedConverseRequest, InMemoryContributionResolver,
};
pub use error::{
    bedrock_stream_exception_status, is_retryable_status, BedrockError, MalformedCorrelationKind,
};
pub use eventstream::{
    crc32_ieee, decode_eventstream_bytes, decode_eventstream_frame, encode_eventstream_exception,
    encode_eventstream_frame, encode_eventstream_json_event, EventStreamDecoder,
    EventStreamHeaderValue, EventStreamMessage, HEADER_BLOCK_OFFSET,
    MAX_EVENTSTREAM_FRAME_BYTES, MAX_EVENTSTREAM_HEADERS_BYTES, MESSAGE_CRC_LEN,
    MIN_EVENTSTREAM_FRAME_BYTES, PRELUDE_CRC_LEN, PRELUDE_LEN,
};
pub use parse::{parse_converse_stream_bytes, parse_converse_stream_chunks, ParseContext};
pub use provider::BedrockConverseProvider;
pub use replay::{
    load_verified_payload, store_verified_payload, BedrockCallCorrelation,
    BedrockCorrelationPayload, BedrockReasoningBlockKind, BedrockReasoningBlockRecord,
    BedrockSignedReasoningPayload, InMemoryReplayPayloadStore, ReplayPayloadStore,
};
pub use sigv4::{
    canonical_query, canonical_uri, derive_signing_key, encode_rfc3986, format_amz_date,
    hmac_sha256, is_bedrock_reserved_header, is_signer_owned_header, is_unsignable_header,
    sanitize_bedrock_caller_headers, sha256_hex, sign_request, AwsBrokerSecretEntry,
    AwsCredentials, AwsSignedHttpRequest, AwsSigningBroker, ScopedAwsCredentialBroker,
    SigV4SignRequest, SigV4SignedHeaders, AWS4_ALGORITHM, AWS4_REQUEST_TERMINATOR,
    BEDROCK_RESERVED_HEADERS, BEDROCK_SERVICE_NAME, SIGNER_OWNED_HEADERS, UNSIGNABLE_HEADERS,
};
