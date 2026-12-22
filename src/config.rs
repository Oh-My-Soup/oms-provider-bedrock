//! Configuration, endpoint URL resolution, authentication mode, guardrails,
//! request metadata sanitization, tool choice, thinking modes, epoch fencing,
//! clock abstraction, and checked `LogicalCallId` allocator for
//! `oms-provider-bedrock` (RFC-0001 v5 §4.3, §4.4 Slot 1, R19, B5).

use std::{
    collections::BTreeMap,
    sync::{
        RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, LogicalCallId, PolicyEpoch, ProviderAccountAffinity,
    RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::{
    error::BedrockError,
    profiles::BedrockModelCapabilities,
    sigv4::{encode_rfc3986, sanitize_bedrock_caller_headers},
};

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-bedrock";

/// Package version of `oms-provider-bedrock`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// API family tag embedded in [`ReplayCompatibilityKey`].
pub const BEDROCK_CONVERSE_API_FAMILY: &str = "bedrock_converse_stream";

/// Default AWS region for Amazon Bedrock Runtime.
pub const DEFAULT_BEDROCK_REGION: &str = "us-east-1";

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "bedrock-converse-v1";

/// Default encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "converse-v1";

/// Default per-request HTTP timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Default maximum explicit `cachePoint` checkpoints per request.
pub const DEFAULT_MAX_CACHE_CHECKPOINTS: usize = 4;

/// Default initial exponential backoff delay in milliseconds for retryable Bedrock errors.
pub const DEFAULT_RETRY_BASE_DELAY_MS: u64 = 250;

/// Anthropic beta token for interleaved extended thinking on Bedrock.
pub const BEDROCK_INTERLEAVED_THINKING_BETA: &str = "interleaved-thinking-2025-05-14";

/// Placeholder tool name injected ONLY when history contains `toolUse`/`toolResult`
/// blocks and the current turn has zero active tools (or `toolChoice == None`).
pub const BEDROCK_NO_TOOLS_SENTINEL: &str = "__no_tools__";

/// Maximum number of `requestMetadata` key-value pairs accepted by Bedrock Converse.
pub const BEDROCK_REQUEST_METADATA_MAX_ENTRIES: usize = 16;

/// Maximum UTF-8 character/byte length of a Bedrock `requestMetadata` key or value.
pub const BEDROCK_REQUEST_METADATA_MAX_LEN: usize = 256;

fn is_aws_regional_bedrock_host(host: &str) -> bool {
    let Some(rest) = host.strip_prefix("bedrock-runtime.") else {
        return false;
    };
    let Some(region) = rest
        .strip_suffix(".amazonaws.com.cn")
        .or_else(|| rest.strip_suffix(".amazonaws.com"))
    else {
        return false;
    };
    !region.is_empty()
        && region
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// Build the Amazon Bedrock Converse Stream endpoint URL:
/// - Default: `https://bedrock-runtime.{region}.amazonaws.com/model/{url_encoded_model_id}/converse-stream`
///   (using `.amazonaws.com.cn` for `cn-*` partitions)
/// - Custom `base_url`: preserved verbatim (origin, path prefix, and query for VPC endpoints
///   or gateways), except AWS's own regional `bedrock-runtime.<region>.amazonaws.com` host
///   which is re-pointed to `region` so signing and routing agree.
pub fn resolve_bedrock_converse_endpoint(
    region: &str,
    model_id: &str,
    base_url: Option<&str>,
) -> Result<String, BedrockError> {
    let region = region.trim();
    if region.is_empty() {
        return Err(BedrockError::InvalidConfig(
            "AWS region must not be empty".to_owned(),
        ));
    }
    let model_id = model_id.trim();
    if model_id.is_empty() {
        return Err(BedrockError::InvalidConfig(
            "Bedrock model_id must not be empty".to_owned(),
        ));
    }

    let encoded_model = encode_rfc3986(model_id);
    let raw_base = base_url.map(str::trim).filter(|url| !url.is_empty());
    let default_domain = if region.starts_with("cn-") {
        "amazonaws.com.cn"
    } else {
        "amazonaws.com"
    };

    let mut base = match raw_base {
        Some(url_str) => Url::parse(url_str).map_err(|error| {
            BedrockError::InvalidConfig(format!("invalid Bedrock base_url `{url_str}`: {error}"))
        })?,
        None => Url::parse(&format!(
            "https://bedrock-runtime.{region}.{default_domain}"
        ))
        .map_err(|error| {
            BedrockError::InvalidConfig(format!("invalid Bedrock region `{region}`: {error}"))
        })?,
    };

    if !matches!(base.scheme(), "https" | "http") {
        return Err(BedrockError::InvalidConfig(format!(
            "unsupported Bedrock base_url scheme `{}`; expected http or https",
            base.scheme()
        )));
    }
    if !base.username().is_empty() || base.password().is_some() {
        return Err(BedrockError::InvalidConfig(
            "Bedrock base_url must not contain embedded userinfo".to_owned(),
        ));
    }

    if let Some(host) = base.host_str() {
        if is_aws_regional_bedrock_host(host) {
            base.set_host(Some(&format!("bedrock-runtime.{region}.{default_domain}")))
                .map_err(|error| {
                    BedrockError::InvalidConfig(format!(
                        "failed setting regional Bedrock host for `{region}`: {error}"
                    ))
                })?;
        }
    }

    let prefix = base.path().trim_end_matches('/');
    let full_path = format!("{prefix}/model/{encoded_model}/converse-stream");
    let query_suffix = base.query().map_or_default(|query| format!("?{query}"));

    let host = base
        .host_str()
        .ok_or_else(|| BedrockError::InvalidConfig("Bedrock URL missing host".to_owned()))?;
    let authority = match base.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_owned(),
    };

    Ok(format!(
        "{}://{authority}{full_path}{query_suffix}",
        base.scheme()
    ))
}

/// Check Bedrock Converse `requestMetadata` character set and length limits
/// (`<= 256` chars matching `[a-zA-Z0-9\s:_@$#=/+,-.]`). Keys must also be non-empty.
pub fn is_bedrock_request_metadata_value(value: &str) -> bool {
    value.len() <= BEDROCK_REQUEST_METADATA_MAX_LEN
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || byte.is_ascii_whitespace()
                || matches!(
                    byte,
                    b':' | b'_' | b'@' | b'$' | b'#' | b'=' | b'/' | b'+' | b',' | b'-' | b'.'
                )
        })
}

/// Sanitize caller-provided `requestMetadata` according to AWS Bedrock Converse limits:
/// drops invalid keys (empty, >256, disallowed chars) and invalid values, and retains
/// at most [`BEDROCK_REQUEST_METADATA_MAX_ENTRIES`] (16) entries without failing turns.
pub fn sanitize_request_metadata(raw: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (key, value) in raw {
        if out.len() >= BEDROCK_REQUEST_METADATA_MAX_ENTRIES {
            break;
        }
        if key.is_empty()
            || !is_bedrock_request_metadata_value(key)
            || !is_bedrock_request_metadata_value(value)
        {
            continue;
        }
        out.insert(key.clone(), value.clone());
    }
    out
}

/// Brokered authentication mode for Amazon Bedrock Runtime.
///
/// Strictly stores ONLY an opaque [`SecretHandleId`] (NEVER raw AWS access/secret keys,
/// session tokens, or bearer tokens).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum BedrockAuthMode {
    /// AWS `SigV4` signing executed inside [`crate::AwsSigningBroker`] /
    /// [`crate::ScopedAwsCredentialBroker`] / [`crate::DynamicAwsCredentialBroker`].
    SigV4 { secret_handle: SecretHandleId },
    /// Amazon Bedrock API key (`AWS_BEARER_TOKEN_BEDROCK`) injected by
    /// [`oms_sdk::HttpCredentialBroker`] as `authorization: Bearer <secret>`.
    BearerToken { secret_handle: SecretHandleId },
}

impl BedrockAuthMode {
    pub fn secret_handle(&self) -> &SecretHandleId {
        match self {
            Self::SigV4 { secret_handle } | Self::BearerToken { secret_handle } => secret_handle,
        }
    }
}

/// Amazon Bedrock Guardrails trace level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockGuardrailTrace {
    Enabled,
    Disabled,
    EnabledFull,
}

impl BedrockGuardrailTrace {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Enabled => "enabled",
            Self::Disabled => "disabled",
            Self::EnabledFull => "enabled_full",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "enabled" => Some(Self::Enabled),
            "disabled" => Some(Self::Disabled),
            "enabled_full" | "enabledfull" => Some(Self::EnabledFull),
            _ => None,
        }
    }
}

/// Amazon Bedrock Guardrails configuration serialized into `guardrailConfig`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockGuardrailConfig {
    pub guardrail_identifier: String,
    #[serde(default = "default_guardrail_version")]
    pub guardrail_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<BedrockGuardrailTrace>,
}

fn default_guardrail_version() -> String {
    "DRAFT".to_owned()
}

impl BedrockGuardrailConfig {
    pub fn new(guardrail_identifier: impl Into<String>) -> Self {
        Self {
            guardrail_identifier: guardrail_identifier.into(),
            guardrail_version: default_guardrail_version(),
            trace: None,
        }
    }

    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        let requested = version.into();
        let trimmed = requested.trim();
        if !trimmed.is_empty() {
            trimmed.clone_into(&mut self.guardrail_version);
        }
        self
    }

    pub fn with_trace(mut self, trace: BedrockGuardrailTrace) -> Self {
        self.trace = Some(trace);
        self
    }
}

/// Bedrock Converse `toolConfig.toolChoice` directive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum BedrockToolChoice {
    Auto,
    Any,
    None,
    Tool { name: String },
}

impl BedrockToolChoice {
    pub const fn is_forced(&self) -> bool {
        matches!(self, Self::Any | Self::Tool { .. })
    }
}

/// Reasoning summary verbosity for `OpenAI` / Amazon Ergo `reasoning` request fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockReasoningSummary {
    Auto,
    Concise,
    Detailed,
}

impl BedrockReasoningSummary {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
        }
    }
}

/// Behavior for Anthropic Claude thinking prefix-binding mismatches (`block_binding`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockPrefixMismatchBehavior {
    /// Drop mismatched historical thinking blocks automatically (`drop_block`).
    DropBlock,
    /// Surface mismatch as a hard HTTP 400 error without automatic stripping (`error`).
    Error,
}

impl BedrockPrefixMismatchBehavior {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DropBlock => "drop_block",
            Self::Error => "error",
        }
    }
}

/// Controls how Anthropic Claude models on Bedrock return thinking text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockThinkingDisplay {
    Summarized,
    Omitted,
}

impl BedrockThinkingDisplay {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Summarized => "summarized",
            Self::Omitted => "omitted",
        }
    }
}

/// Adaptive thinking effort levels for Anthropic Claude models on Bedrock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockAdaptiveEffort {
    Low,
    Medium,
    High,
    Max,
}

impl BedrockAdaptiveEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

/// Extended / adaptive / reasoning-effort configuration serialized into
/// `additionalModelRequestFields` for Bedrock Converse requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum BedrockThinkingConfig {
    /// Explicitly disable Anthropic thinking (`{"thinking":{"type":"disabled"},"output_config":{"effort":"low"}}`).
    Disabled,
    /// Fixed-budget Anthropic extended thinking (`{"thinking":{"type":"enabled","budget_tokens":N}}`),
    /// optionally enabling the `interleaved-thinking-2025-05-14` beta header.
    Enabled {
        budget_tokens: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display: Option<BedrockThinkingDisplay>,
        #[serde(default)]
        interleaved: bool,
    },
    /// Anthropic adaptive thinking (`{"thinking":{"type":"adaptive"},"output_config":{"effort":"..."}}`).
    Adaptive {
        effort: BedrockAdaptiveEffort,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display: Option<BedrockThinkingDisplay>,
    },
    /// `OpenAI` GPT-5/o-series and Amazon Ergo reasoning effort (`{"reasoning":{"effort":"...", "summary":"..."}}`).
    ReasoningEffort {
        effort: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<BedrockReasoningSummary>,
    },
}

/// Optional Bedrock explicit prompt-cache TTL (`default` 5m vs extended `1h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockPromptCacheTtl {
    Default5m,
    Extended1h,
}

impl BedrockPromptCacheTtl {
    pub const fn wire_ttl(self) -> Option<&'static str> {
        match self {
            Self::Default5m => None,
            Self::Extended1h => Some("1h"),
        }
    }
}

/// Configuration for [`crate::BedrockConverseProvider`].
///
/// Strictly holds an opaque [`SecretHandleId`] via [`BedrockAuthMode`] — raw AWS
/// credentials and bearer tokens NEVER live inside `BedrockConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "public serialized config whose boolean fields are independent capability and caching switches"
)]
pub struct BedrockConfig {
    /// AWS region used for regional endpoint routing and `SigV4` credential scope.
    pub region: String,
    /// Default Bedrock model identifier or inference profile ID/ARN.
    pub model: String,
    /// Optional AWS shared profile name associated with this provider configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Optional verbatim base URL override (VPC endpoint, Bedrock gateway, local mock).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque brokered authentication handle (`SigV4` or Bedrock Bearer Token).
    pub auth: BedrockAuthMode,
    /// Model compatibility class scoped into [`ReplayCompatibilityKey`].
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional `inferenceConfig.maxTokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Optional `inferenceConfig.temperature`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Optional `inferenceConfig.topP`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Optional system prompt prepended to Converse `system` blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_override: Option<String>,
    /// Optional thinking/reasoning configuration in `additionalModelRequestFields`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<BedrockThinkingConfig>,
    /// Optional Anthropic thinking prefix-binding mismatch control (`block_binding`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_mismatch_behavior: Option<BedrockPrefixMismatchBehavior>,
    /// Whether the target model accepts Anthropic `output_config.effort` (Claude 4.6/4.7/Fable 5).
    /// When `false`, `BedrockThinkingConfig::Disabled` omits `output_config` so older Claude models
    /// (e.g. Claude 3.7 / 4.0 / 4.5) do not reject the request.
    #[serde(default)]
    pub supports_output_config_effort: bool,
    /// Optional Amazon Bedrock Guardrails configuration (`guardrailConfig`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrail: Option<BedrockGuardrailConfig>,
    /// Optional Bedrock Converse `requestMetadata` key-value pairs (sanitized at encode time).
    #[serde(default)]
    pub request_metadata: BTreeMap<String, String>,
    /// Optional Converse `toolConfig.toolChoice` directive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<BedrockToolChoice>,
    /// Whether the target model accepts forced tool choices (`any`/`tool`) alongside thinking.
    #[serde(default = "default_true")]
    pub supports_forced_tool_choice: bool,
    /// Whether images inside `toolResult` blocks should always be hoisted into sibling user blocks.
    #[serde(default)]
    pub requires_tool_result_image_hoisting: bool,
    /// Emit `{"cachePoint": {"type": "default"}}` checkpoints on system and final user messages.
    #[serde(default)]
    pub enable_prompt_caching: bool,
    /// Force prompt caching regardless of model-capability heuristics (`AWS_BEDROCK_FORCE_CACHE`).
    #[serde(default)]
    pub force_prompt_caching: bool,
    /// Maximum number of explicit `cachePoint` checkpoints emitted per request.
    #[serde(default = "default_max_cache_checkpoints")]
    pub max_cache_checkpoints: usize,
    /// Optional cache point TTL (`5m` default vs `1h`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_ttl: Option<BedrockPromptCacheTtl>,
    /// Optional tracing/attribution headers (sanitized against `SIGNER_OWNED_HEADERS` and
    /// `BEDROCK_RESERVED_HEADERS` before signing).
    #[serde(default)]
    pub custom_headers: BTreeMap<String, String>,
    /// Redirect policy enforced by the host HTTP broker. Defaults to [`RedirectPolicy::DenyAll`].
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Per-request HTTP timeout in milliseconds.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Maximum number of pre-delta transport retries for retryable HTTP/stream failures.
    /// Defaults to `0` so coordinator-managed attempts stay deterministic unless opted in.
    #[serde(default)]
    pub max_retries: u32,
    /// Initial exponential backoff delay (ms) between retries when `Retry-After` is absent.
    #[serde(default = "default_retry_base_delay_ms")]
    pub retry_base_delay_ms: u64,
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

const fn default_max_cache_checkpoints() -> usize {
    DEFAULT_MAX_CACHE_CHECKPOINTS
}

const fn default_retry_base_delay_ms() -> u64 {
    DEFAULT_RETRY_BASE_DELAY_MS
}

const fn default_true() -> bool {
    true
}

impl BedrockConfig {
    /// Construct a new [`BedrockConfig`] with secure defaults (`RedirectPolicy::DenyAll`).
    pub fn new(
        region: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        auth: BedrockAuthMode,
    ) -> Self {
        Self {
            region: region.into(),
            model: model.into(),
            profile: None,
            base_url: None,
            account_affinity,
            auth,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            max_tokens: None,
            temperature: None,
            top_p: None,
            system_override: None,
            thinking: None,
            prefix_mismatch_behavior: None,
            supports_output_config_effort: false,
            guardrail: None,
            request_metadata: BTreeMap::new(),
            tool_choice: None,
            supports_forced_tool_choice: true,
            requires_tool_result_image_hoisting: false,
            enable_prompt_caching: false,
            force_prompt_caching: false,
            max_cache_checkpoints: DEFAULT_MAX_CACHE_CHECKPOINTS,
            cache_ttl: None,
            custom_headers: BTreeMap::new(),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_retries: 0,
            retry_base_delay_ms: DEFAULT_RETRY_BASE_DELAY_MS,
        }
    }

    /// Apply model-family capability defaults (caching checkpoints, forced tool choice,
    /// image hoisting, and optional prefix-binding behavior) from [`BedrockModelCapabilities`].
    pub fn apply_model_capabilities(mut self, caps: &BedrockModelCapabilities) -> Self {
        self.supports_forced_tool_choice = caps.supports_forced_tool_choice;
        self.requires_tool_result_image_hoisting = caps.requires_tool_result_image_hoisting;
        self.supports_output_config_effort = caps.supports_output_config_effort;
        if caps.supports_prompt_caching {
            self.enable_prompt_caching = true;
            self.max_cache_checkpoints = caps.max_cache_checkpoints;
        }
        if caps.supports_prefix_binding && self.prefix_mismatch_behavior.is_none() {
            self.prefix_mismatch_behavior = Some(BedrockPrefixMismatchBehavior::DropBlock);
        }
        self
    }

    pub fn with_supports_output_config_effort(mut self, supported: bool) -> Self {
        self.supports_output_config_effort = supported;
        self
    }

    pub fn with_profile(mut self, profile: impl Into<String>) -> Self {
        self.profile = Some(profile.into());
        self
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn with_top_p(mut self, top_p: f64) -> Self {
        self.top_p = Some(top_p);
        self
    }

    pub fn with_system_override(mut self, system: impl Into<String>) -> Self {
        self.system_override = Some(system.into());
        self
    }

    pub fn with_thinking(mut self, thinking: BedrockThinkingConfig) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub fn with_prefix_mismatch_behavior(
        mut self,
        behavior: BedrockPrefixMismatchBehavior,
    ) -> Self {
        self.prefix_mismatch_behavior = Some(behavior);
        self
    }

    pub fn with_guardrail(mut self, guardrail: BedrockGuardrailConfig) -> Self {
        self.guardrail = Some(guardrail);
        self
    }

    pub fn with_request_metadata_entry(
        mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.request_metadata.insert(key.into(), value.into());
        self
    }

    pub fn with_request_metadata(mut self, metadata: BTreeMap<String, String>) -> Self {
        self.request_metadata = metadata;
        self
    }

    pub fn with_tool_choice(mut self, choice: BedrockToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }

    pub fn with_supports_forced_tool_choice(mut self, supported: bool) -> Self {
        self.supports_forced_tool_choice = supported;
        self
    }

    pub fn with_requires_tool_result_image_hoisting(mut self, required: bool) -> Self {
        self.requires_tool_result_image_hoisting = required;
        self
    }

    pub fn with_prompt_caching(mut self, enabled: bool) -> Self {
        self.enable_prompt_caching = enabled;
        self
    }

    pub fn with_force_prompt_caching(mut self, force: bool) -> Self {
        self.force_prompt_caching = force;
        self
    }

    pub fn with_max_cache_checkpoints(mut self, max_checkpoints: usize) -> Self {
        self.max_cache_checkpoints = max_checkpoints;
        self
    }

    pub fn with_cache_ttl(mut self, ttl: BedrockPromptCacheTtl) -> Self {
        self.cache_ttl = Some(ttl);
        self
    }

    pub fn with_custom_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.custom_headers.insert(name.into(), value.into());
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    pub fn with_retry_base_delay_ms(mut self, delay_ms: u64) -> Self {
        self.retry_base_delay_ms = delay_ms;
        self
    }

    /// Resolve the effective Converse Stream endpoint URL for `model_id`.
    pub fn endpoint_url_for_model(&self, model_id: &str) -> Result<String, BedrockError> {
        resolve_bedrock_converse_endpoint(&self.region, model_id, self.base_url.as_deref())
    }

    /// Return sanitized caller headers with all `SIGNER_OWNED_HEADERS` and
    /// `BEDROCK_RESERVED_HEADERS` removed.
    pub fn sanitized_custom_headers(&self) -> BTreeMap<String, String> {
        sanitize_bedrock_caller_headers(&self.custom_headers)
    }

    /// Validate structural and security invariants (RFC-0001 R19, B5).
    pub fn validate(&self) -> Result<(), BedrockError> {
        let _ = self.endpoint_url_for_model(&self.model)?;
        if self.compat_class.trim().is_empty() {
            return Err(BedrockError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(BedrockError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(BedrockError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        if let Some(max_tokens) = self.max_tokens {
            if max_tokens == 0 {
                return Err(BedrockError::InvalidConfig(
                    "max_tokens must be greater than zero".to_owned(),
                ));
            }
        }
        if let Some(guardrail) = &self.guardrail {
            if guardrail.guardrail_identifier.trim().is_empty() {
                return Err(BedrockError::InvalidConfig(
                    "guardrail_identifier must not be empty".to_owned(),
                ));
            }
            if guardrail.guardrail_version.trim().is_empty() {
                return Err(BedrockError::InvalidConfig(
                    "guardrail_version must not be empty".to_owned(),
                ));
            }
        }
        if let Some(BedrockToolChoice::Tool { ref name }) = self.tool_choice {
            if name.trim().is_empty() {
                return Err(BedrockError::InvalidConfig(
                    "BedrockToolChoice::Tool name must not be empty".to_owned(),
                ));
            }
        }
        match &self.thinking {
            Some(BedrockThinkingConfig::Enabled { budget_tokens, .. }) if *budget_tokens == 0 => {
                return Err(BedrockError::InvalidConfig(
                    "thinking budget_tokens must be greater than zero".to_owned(),
                ));
            }
            Some(BedrockThinkingConfig::ReasoningEffort { effort, .. })
                if effort.trim().is_empty() =>
            {
                return Err(BedrockError::InvalidConfig(
                    "reasoning effort must not be empty".to_owned(),
                ));
            }
            _ => {}
        }
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(BedrockError::InvalidConfig(
                    "Bedrock provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        let endpoint = self
            .endpoint_url_for_model(&self.model)
            .unwrap_or_else(|_| format!("bedrock://{}", self.region));
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: BEDROCK_CONVERSE_API_FAMILY.to_owned(),
            endpoint,
            account_scope: self.account_affinity.clone(),
            model_compat_class: self.compat_class.clone(),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

/// Snapshot of runtime fencing epochs stamped onto every broker request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSnapshot {
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl Default for EpochSnapshot {
    fn default() -> Self {
        Self {
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }
}

/// Live source of runtime fencing epochs forwarded to the credential broker.
pub trait EpochProvider: Send + Sync {
    fn current_epochs(&self) -> EpochSnapshot;
}

/// Fixed epoch provider returning a constant [`EpochSnapshot`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticEpochProvider {
    snapshot: EpochSnapshot,
}

impl StaticEpochProvider {
    pub const fn new(snapshot: EpochSnapshot) -> Self {
        Self { snapshot }
    }
}

impl EpochProvider for StaticEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        self.snapshot
    }
}

/// Thread-safe mutable epoch provider for live runtime integration.
///
/// Publishes coherent [`EpochSnapshot`] triples atomically via [`RwLock`] so
/// readers never observe mixed-generation `(lease, policy, capability)` epochs.
#[derive(Debug)]
pub struct AtomicEpochProvider {
    snapshot: RwLock<EpochSnapshot>,
}

impl AtomicEpochProvider {
    pub const fn new(initial: EpochSnapshot) -> Self {
        Self {
            snapshot: RwLock::new(initial),
        }
    }

    pub fn set(&self, snapshot: EpochSnapshot) {
        let mut guard = self
            .snapshot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = snapshot;
    }
}

impl Default for AtomicEpochProvider {
    fn default() -> Self {
        Self::new(EpochSnapshot::default())
    }
}

impl EpochProvider for AtomicEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        *self
            .snapshot
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Time source abstraction used for `SigV4` timestamps and acknowledgment events.
pub trait Clock: Send + Sync {
    fn now_unix_ms(&self) -> u64;

    fn now_unix_secs(&self) -> u64 {
        self.now_unix_ms() / 1_000
    }
}

/// Wall-clock [`Clock`] backed by [`SystemTime::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            })
    }
}

/// Deterministic controllable [`Clock`] for tests and reproducible `SigV4` signing.
#[derive(Debug)]
pub struct FixedClock {
    now_ms: AtomicU64,
}

impl FixedClock {
    pub const fn new(initial_unix_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_unix_ms),
        }
    }

    pub fn set_unix_ms(&self, unix_ms: u64) {
        self.now_ms.store(unix_ms, Ordering::Release);
    }

    pub fn advance_ms(&self, delta_ms: u64) {
        self.now_ms.fetch_add(delta_ms, Ordering::AcqRel);
    }
}

impl Clock for FixedClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Acquire)
    }
}

/// Checked, monotonic, non-wrapping allocator for internal [`LogicalCallId`]s (RFC-0001 B4).
#[derive(Debug)]
pub struct LogicalCallIdAllocator {
    next_id: AtomicU64,
}

impl LogicalCallIdAllocator {
    pub const fn new(first_id: LogicalCallId) -> Self {
        Self {
            next_id: AtomicU64::new(first_id.as_u64()),
        }
    }

    pub fn allocate(&self) -> Result<LogicalCallId, BedrockError> {
        let mut current = self.next_id.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(BedrockError::IdOverflow(
                    "logical_call_id counter exhausted (u64::MAX reached)".to_owned(),
                ));
            }
            let next = current.checked_add(1).unwrap_or(0);
            match self.next_id.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(LogicalCallId::new(current)),
                Err(observed) => current = observed,
            }
        }
    }
}

impl Default for LogicalCallIdAllocator {
    fn default() -> Self {
        Self::new(LogicalCallId::initial())
    }
}
