//! Configuration, endpoint URL resolution, authentication mode, epoch fencing,
//! clock abstraction, and checked `LogicalCallId` allocator for `oms-provider-bedrock`
//! (RFC-0001 v5 §4.3, §4.4 Slot 1, R19, B5).

use crate::error::BedrockError;
use crate::sigv4::{encode_rfc3986, sanitize_bedrock_caller_headers};
use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, LogicalCallId, PolicyEpoch, ProviderAccountAffinity,
    RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use url::Url;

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

/// Anthropic beta token for interleaved extended thinking on Bedrock.
pub const BEDROCK_INTERLEAVED_THINKING_BETA: &str = "interleaved-thinking-2025-05-14";

fn is_aws_regional_bedrock_host(host: &str) -> bool {
    let Some(rest) = host.strip_prefix("bedrock-runtime.") else {
        return false;
    };
    let Some(region) = rest.strip_suffix(".amazonaws.com") else {
        return false;
    };
    !region.is_empty()
        && region
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Build the Amazon Bedrock Converse Stream endpoint URL:
/// - Default: `https://bedrock-runtime.{region}.amazonaws.com/model/{url_encoded_model_id}/converse-stream`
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
    let raw_base = base_url.map(str::trim).filter(|s| !s.is_empty());

    let mut base = match raw_base {
        Some(url_str) => Url::parse(url_str).map_err(|e| {
            BedrockError::InvalidConfig(format!("invalid Bedrock base_url `{url_str}`: {e}"))
        })?,
        None => Url::parse(&format!("https://bedrock-runtime.{region}.amazonaws.com")).map_err(
            |e| BedrockError::InvalidConfig(format!("invalid Bedrock region `{region}`: {e}")),
        )?,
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
            base.set_host(Some(&format!("bedrock-runtime.{region}.amazonaws.com")))
                .map_err(|e| {
                    BedrockError::InvalidConfig(format!(
                        "failed setting regional Bedrock host for `{region}`: {e}"
                    ))
                })?;
        }
    }

    let prefix = base.path().trim_end_matches('/');
    let full_path = format!("{prefix}/model/{encoded_model}/converse-stream");
    let query_suffix = base
        .query()
        .map(|q| format!("?{q}"))
        .unwrap_or_default();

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

/// Brokered authentication mode for Amazon Bedrock Runtime.
///
/// Strictly stores ONLY an opaque [`SecretHandleId`] (NEVER raw AWS access/secret keys,
/// session tokens, or bearer tokens).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum BedrockAuthMode {
    /// AWS SigV4 signing executed inside [`crate::AwsSigningBroker`] /
    /// [`crate::ScopedAwsCredentialBroker`].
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

/// Extended / adaptive thinking configuration serialized into
/// `additionalModelRequestFields` for Bedrock Converse requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum BedrockThinkingConfig {
    /// Explicitly disable thinking (`{"thinking":{"type":"disabled"},"output_config":{"effort":"low"}}`).
    Disabled,
    /// Fixed-budget extended thinking (`{"thinking":{"type":"enabled","budget_tokens":N}}`),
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
pub struct BedrockConfig {
    /// AWS region used for regional endpoint routing and SigV4 credential scope.
    pub region: String,
    /// Default Bedrock model identifier or inference profile ID/ARN.
    pub model: String,
    /// Optional verbatim base URL override (VPC endpoint, Bedrock gateway, local mock).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque brokered authentication handle (SigV4 or Bedrock Bearer Token).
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
    /// Optional Anthropic extended/adaptive thinking settings in `additionalModelRequestFields`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<BedrockThinkingConfig>,
    /// Emit `{"cachePoint": {"type": "default"}}` checkpoints on system and final user messages.
    #[serde(default)]
    pub enable_prompt_caching: bool,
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
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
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
            enable_prompt_caching: false,
            cache_ttl: None,
            custom_headers: BTreeMap::new(),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
        }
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

    pub fn with_prompt_caching(mut self, enabled: bool) -> Self {
        self.enable_prompt_caching = enabled;
        self
    }

    pub fn with_cache_ttl(mut self, ttl: BedrockPromptCacheTtl) -> Self {
        self.cache_ttl = Some(ttl);
        self
    }

    pub fn with_custom_header(
        mut self,
        name: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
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
        if let Some(BedrockThinkingConfig::Enabled { budget_tokens, .. }) = &self.thinking {
            if *budget_tokens == 0 {
                return Err(BedrockError::InvalidConfig(
                    "thinking budget_tokens must be greater than zero".to_owned(),
                ));
            }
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
#[derive(Debug)]
pub struct AtomicEpochProvider {
    lease_epoch: AtomicU64,
    policy_epoch: AtomicU64,
    capability_epoch: AtomicU64,
}

impl AtomicEpochProvider {
    pub const fn new(initial: EpochSnapshot) -> Self {
        Self {
            lease_epoch: AtomicU64::new(initial.lease_epoch.as_u64()),
            policy_epoch: AtomicU64::new(initial.policy_epoch.as_u64()),
            capability_epoch: AtomicU64::new(initial.capability_epoch.as_u64()),
        }
    }

    pub fn set(&self, snapshot: EpochSnapshot) {
        self.lease_epoch
            .store(snapshot.lease_epoch.as_u64(), Ordering::Release);
        self.policy_epoch
            .store(snapshot.policy_epoch.as_u64(), Ordering::Release);
        self.capability_epoch
            .store(snapshot.capability_epoch.as_u64(), Ordering::Release);
    }
}

impl Default for AtomicEpochProvider {
    fn default() -> Self {
        Self::new(EpochSnapshot::default())
    }
}

impl EpochProvider for AtomicEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        EpochSnapshot {
            lease_epoch: LeaseEpoch::new(self.lease_epoch.load(Ordering::Acquire)),
            policy_epoch: PolicyEpoch::new(self.policy_epoch.load(Ordering::Acquire)),
            capability_epoch: CapabilityEpoch::new(self.capability_epoch.load(Ordering::Acquire)),
        }
    }
}

/// Time source abstraction used for SigV4 timestamps and acknowledgment events.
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
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0)
    }
}

/// Deterministic controllable [`Clock`] for tests and reproducible SigV4 signing.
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
