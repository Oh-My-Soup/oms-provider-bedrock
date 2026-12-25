//! `oms-provider-bedrock` — Amazon Bedrock Converse Stream API Provider for OMS v2
//! (Slot 1, RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`, zero AWS SDK dependencies
//! - **Full 5-Tier AWS Credential Chain & Brokered `SigV4` Isolation (`profile.rs`, `credentials.rs`,
//!   `sigv4.rs`, `R19`, `B5`)**:
//!   Resolves static env, Web Identity / EKS IRSA (STS `AssumeRoleWithWebIdentity`), shared
//!   `~/.aws/{credentials,config}` profiles (static + 5m file-session TTL, AWS SSO + OIDC
//!   `refresh_token` atomic write-back, cycle-guarded `role_arn` STS `AssumeRole`, gated
//!   `credential_process`), ECS container credentials, and EC2 `IMDSv2` behind opaque
//!   [`oms_contracts::SecretHandleId`]s with redacted `Debug`, single-flight coalescing,
//!   401/403 refresh, and [`oms_contracts::RedirectPolicy::DenyAll`].
//! - **Geo-Aware Inference Profile Routing, Capabilities & Live Discovery (`profiles.rs`, `discovery.rs`)**:
//!   Resolves ARN-embedded & cross-region (`us.`, `us-gov.`, `eu.`, `apac.`, `au.`, `jp.`, `global.`)
//!   regions, configures per-model capabilities (Claude 4.7/4.6/4.x/3.7, `OpenAI` GPT-5, Amazon Ergo,
//!   Amazon Nova, `DeepSeek`), and discovers live foundation models & inference profiles via the
//!   Bedrock control plane.
//! - **Pure-Rust Binary `application/vnd.amazon.eventstream` Codec (`eventstream.rs`)**:
//!   Validates IEEE CRC-32 over BOTH prelude and full message fail-closed, enforces
//!   [`MAX_EVENTSTREAM_FRAME_BYTES`] (16 MiB) before allocation, decodes all 10 AWS typed
//!   header variants, and handles arbitrary chunk splits.
//! - **Full Bedrock Converse Stream Encoding, Verbatim Signed Reasoning Replay & RFC-0001 B4
//!   Enforcement (`encode.rs`, `parse.rs`, `replay.rs`, `provider.rs`)**:
//!   Guardrails, AWS-sanitized `requestMetadata`, `toolChoice` + thinking conflict resolution,
//!   `__no_tools__` sentinel injection/suppression, thinking prefix-binding controls & recovery,
//!   multimodal images + error `toolResult` image hoisting, dual-form reasoning replay preference,
//!   consecutive `user` turn merging, cache checkpoint budgets, and pre-delta transient retries.

#![forbid(unsafe_code)]

pub mod config;
pub mod credentials;
pub mod discovery;
pub mod encode;
pub mod error;
pub mod eventstream;
pub mod parse;
pub mod profile;
pub mod profiles;
pub mod provider;
mod region;
pub mod replay;
pub mod sigv4;

pub use config::{
    AtomicEpochProvider, BEDROCK_CONVERSE_API_FAMILY, BEDROCK_INTERLEAVED_THINKING_BETA,
    BEDROCK_NO_TOOLS_SENTINEL, BEDROCK_REQUEST_METADATA_MAX_ENTRIES,
    BEDROCK_REQUEST_METADATA_MAX_LEN, BEDROCK_THINKING_BINDING_CONTROLS_BETA,
    BedrockAdaptiveEffort, BedrockAuthMode, BedrockConfig, BedrockGuardrailConfig,
    BedrockGuardrailTrace, BedrockPrefixMismatchBehavior, BedrockPromptCacheTtl,
    BedrockReasoningSummary, BedrockThinkingConfig, BedrockThinkingDisplay, BedrockToolChoice,
    Clock, DEFAULT_BEDROCK_REGION, DEFAULT_COMPAT_CLASS, DEFAULT_ENCODING_REV,
    DEFAULT_MAX_CACHE_CHECKPOINTS, DEFAULT_RETRY_BASE_DELAY_MS, DEFAULT_TIMEOUT_MS, EpochProvider,
    EpochSnapshot, FixedClock, LogicalCallIdAllocator, PROVIDER_MODULE_ID, PROVIDER_VERSION,
    RetryPolicy, StaticEpochProvider, SystemClock, is_bedrock_request_metadata_value,
    resolve_bedrock_converse_endpoint, sanitize_request_metadata,
};
pub use credentials::{
    AwsCredentialChain, AwsCredentialChainOptions, AwsHttpRequest, AwsHttpResponse,
    AwsHttpTransport, DEFAULT_CREDENTIAL_PROCESS_TIMEOUT_MS, DEFAULT_EXPIRY_SKEW_MS,
    DEFAULT_IMDS_TIMEOUT_MS, DEFAULT_STS_TIMEOUT_MS, DynamicAwsCredentialBroker,
    FILE_SESSION_CREDS_TTL_MS, ReqwestAwsTransport, ResolvedAwsCredentials, extract_xml_tag,
    parse_iso8601_utc_ms, parse_posix_command, parse_windows_command, sts_endpoint_url,
};
pub use discovery::{
    BedrockDiscoveredModel, BedrockDiscoveryAuth, BedrockDiscoveryClient, BedrockDiscoveryResult,
    BedrockInferenceProfilesPage, DEFAULT_DISCOVERY_TIMEOUT_MS, MAX_DISCOVERY_PAGES,
    parse_foundation_models_json, parse_inference_profiles_json,
};
pub use encode::{
    BEDROCK_MAX_INLINE_IMAGE_BYTES, BEDROCK_MAX_REQUEST_IMAGE_BASE64_BYTES,
    BEDROCK_MAX_REQUEST_IMAGES, ContributionResolver, EncodeOptions, EncodedConverseRequest,
    EncodedImageBlock, ImageBlobResolver, ImageDetail, ImageEncodeError, ImagePayloadLookup,
    ImagePayloadResolver, InMemoryContributionResolver, InMemoryImageBlobResolver,
    InMemoryImagePayloadResolver, MAX_INLINE_IMAGE_BYTES, bedrock_image_format,
    bedrock_service_tier_wire, compute_projection_digest, effective_model, encode_converse_request,
    encode_converse_request_with_options, encode_tool_spec, strip_reasoning_content_from_body,
};
pub use error::{
    BedrockError, MalformedCorrelationKind, bedrock_stream_exception_status, is_retryable_status,
};
pub use eventstream::{
    EventStreamDecoder, EventStreamHeaderValue, EventStreamMessage, HEADER_BLOCK_OFFSET,
    MAX_EVENTSTREAM_FRAME_BYTES, MAX_EVENTSTREAM_HEADERS_BYTES, MESSAGE_CRC_LEN,
    MIN_EVENTSTREAM_FRAME_BYTES, PRELUDE_CRC_LEN, PRELUDE_LEN, crc32_ieee,
    decode_eventstream_bytes, decode_eventstream_frame, encode_eventstream_exception,
    encode_eventstream_frame, encode_eventstream_json_event,
};
pub use parse::{
    ParseContext, ParseOptions, ParseStreamOutcome, parse_converse_stream_bytes,
    parse_converse_stream_bytes_with_options, parse_converse_stream_chunks,
    parse_converse_stream_chunks_with_options, parse_converse_stream_receiver,
};
pub use profile::{
    AwsEnv, AwsIniFile, AwsProfileProbeOptions, AwsSharedFilePaths, LoadedAwsProfile, MapAwsEnv,
    ProcessAwsEnv, aws_shared_file_paths, aws_shared_file_paths_with_env,
    has_configured_aws_profile, has_configured_aws_profile_with_env,
    has_configured_aws_profile_with_options, load_aws_profile_with_env, parse_aws_ini,
    resolve_aws_ambient_region, resolve_aws_ambient_region_with_env, resolve_aws_profile,
    resolve_aws_profile_region, resolve_aws_profile_region_with_env, resolve_aws_profile_with_env,
    resolve_aws_region, resolve_aws_region_with_env, should_load_aws_shared_config,
    should_load_aws_shared_config_with_env,
};
pub use profiles::{
    BedrockGeoScope, BedrockModelCapabilities, BedrockReasoningApiKind, BedrockRegionResolveInput,
    BedrockSamplingCapabilities, BedrockServiceTierCapabilities, BedrockTopKWire,
    bedrock_foundation_key, bedrock_foundation_name, bedrock_model_family, bedrock_profile_name,
    bedrock_profile_rank, default_region_for_geo, extract_aws_regional_bedrock_host_region,
    parse_bedrock_arn_region, parse_bedrock_geo_prefix, region_serves_geo, resolve_bedrock_region,
    resolve_bedrock_region_with_env,
};
pub use provider::BedrockConverseProvider;
pub use replay::{
    BedrockCallCorrelation, BedrockCorrelationPayload, BedrockReasoningBlockKind,
    BedrockReasoningBlockRecord, BedrockSignedReasoningPayload, InMemoryReplayPayloadStore,
    ReplayPayloadStore, load_verified_payload, store_verified_payload,
};
pub use sigv4::{
    AWS4_ALGORITHM, AWS4_REQUEST_TERMINATOR, AwsBrokerSecretEntry, AwsCredentials,
    AwsSignedHttpRequest, AwsSigningBroker, BEDROCK_RESERVED_HEADERS, BEDROCK_SERVICE_NAME,
    SIGNER_OWNED_HEADERS, ScopedAwsCredentialBroker, SigV4SignRequest, SigV4SignedHeaders,
    UNSIGNABLE_HEADERS, canonical_query, canonical_uri, derive_signing_key, encode_rfc3986,
    format_amz_date, hmac_sha256, is_bedrock_reserved_header, is_signer_owned_header,
    is_unsignable_header, sanitize_bedrock_caller_headers, scrub_aws_secrets_in_text, sha256_hex,
    sign_request,
};
