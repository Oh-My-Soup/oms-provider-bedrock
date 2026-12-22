//! Pure-Rust 5-tier AWS credential resolution chain and [`DynamicAwsCredentialBroker`].
//!
//! # Resolution Precedence (matches AWS SDK & upstream `aws-credentials.ts`)
//! 1. Static environment credentials (`AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY` [+ `AWS_SESSION_TOKEN`])
//! 2. Web Identity / EKS IRSA (`AWS_WEB_IDENTITY_TOKEN_FILE` + `AWS_ROLE_ARN` -> STS `AssumeRoleWithWebIdentity`)
//! 3. Shared profile (`~/.aws/credentials` overlaid on `~/.aws/config`):
//!    - Static profile keys (with 5-minute TTL cap when `aws_session_token` is present so
//!      `aws-vault` / `saml2aws` rotations are picked up promptly)
//!    - AWS SSO / IAM Identity Center (legacy `sso_start_url` & modern `sso_session`, SHA-1
//!      cache lookup, transparent OIDC `refresh_token` exchange with atomic `0o600` cache write-back)
//!    - `role_arn` chaining (cycle-guarded recursive `source_profile`, `web_identity_token_file`,
//!      `credential_source` in `Environment|EcsContainer|Ec2InstanceMetadata`, `external_id`,
//!      `duration_seconds`, clear error on non-interactive `mfa_serial`, `SigV4` STS `AssumeRole`)
//!    - `credential_process` (botocore-compatible POSIX tokenizer, direct exec without shell,
//!      explicitly gated by `allow_credential_process`)
//! 4. ECS / Container credentials (`AWS_CONTAINER_CREDENTIALS_RELATIVE_URI` or HTTPS/loopback/metadata
//!    `AWS_CONTAINER_CREDENTIALS_FULL_URI` + `AWS_CONTAINER_AUTHORIZATION_TOKEN[_FILE]`)
//! 5. EC2 `IMDSv2` (`PUT /latest/api/token` + role credentials, respecting `AWS_EC2_METADATA_DISABLED=true`,
//!    IPv4 `169.254.169.254` and IPv6 `[fd00:ec2::254]`, 1s bounded timeout).
//!
//! # Security Guarantees
//! - `#![forbid(unsafe_code)]`
//! - Redacted `Debug` on all credential & broker structs
//! - Single-flight per-`(profile, region, load_shared_config)` coalescing with 60s expiry skew
//! - `RedirectPolicy::DenyAll` & `LiveEpochFence` enforcement inside [`DynamicAwsCredentialBroker`]
//! - Explicit [`AwsSigningBroker::invalidate_credentials`] hook so 401/403 responses refresh once.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    future::Future,
    net::IpAddr,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, PoisonError, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use oms_contracts::{HttpBrokerRequest, HttpBrokerResponse, SecretHandleId};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use oms_security_runtime::{
    LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker, canonical_origin,
    parse_canonical_origin,
};
use serde_json::{Value, json};
use sha1::{Digest as _, Sha1};
use tokio::sync::Mutex;
use url::Url;

use crate::{
    config::{Clock, SystemClock},
    error::{
        BedrockError, scrub_error_label, scrub_error_message, scrub_literals, upstream_body_excerpt,
    },
    profile::{
        AwsEnv, AwsIniFile, ProcessAwsEnv, aws_shared_file_paths_with_env,
        load_aws_profile_with_env, resolve_aws_profile_with_env, resolve_aws_region_with_env,
        should_load_aws_shared_config_with_env,
    },
    sigv4::{
        AwsCredentials, AwsSignedHttpRequest, AwsSigningBroker, SIGNER_OWNED_HEADERS,
        SigV4SignRequest, encode_rfc3986, scrub_aws_credentials, scrub_aws_secrets_in_text,
        sign_request,
    },
};

/// Default expiration skew window (60 seconds) before proactively refreshing cached credentials.
pub const DEFAULT_EXPIRY_SKEW_MS: u64 = 60_000;
/// Default TTL (5 minutes) for file-sourced credentials carrying an `aws_session_token` without
/// an explicit expiration timestamp (e.g. `aws-vault` / `saml2aws` rotations).
pub const FILE_SESSION_CREDS_TTL_MS: u64 = 5 * 60_000;
/// Default timeout for EC2 `IMDSv2` link-local metadata requests (1 second).
pub const DEFAULT_IMDS_TIMEOUT_MS: u64 = 1_000;
/// Default timeout for STS, SSO, and ECS credential exchanges (15 seconds).
pub const DEFAULT_STS_TIMEOUT_MS: u64 = 15_000;
/// Default timeout for external `credential_process` execution (30 seconds).
pub const DEFAULT_CREDENTIAL_PROCESS_TIMEOUT_MS: u64 = 30_000;

/// Minimal HTTP request DTO used by [`AwsHttpTransport`] for STS, SSO, ECS, `IMDSv2`, and discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwsHttpRequest {
    pub method: String,
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
    pub timeout_ms: u64,
}

/// Minimal HTTP response DTO returned by [`AwsHttpTransport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwsHttpResponse {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

/// Pluggable HTTP transport for AWS control-plane and credential endpoints (STS, SSO, ECS, `IMDSv2`,
/// Bedrock model discovery) so all resolution paths are 100% unit-testable offline.
#[async_trait]
pub trait AwsHttpTransport: Send + Sync {
    async fn send(&self, req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError>;
}

/// Production `reqwest` implementation of [`AwsHttpTransport`] with redirects disabled fail-closed
/// (`Policy::none()`) and `no_proxy()` on link-local/loopback metadata calls.
#[derive(Clone)]
pub struct ReqwestAwsTransport {
    public_client: reqwest::Client,
    local_client: reqwest::Client,
}

impl fmt::Debug for ReqwestAwsTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReqwestAwsTransport")
            .field("redirects", &"disabled")
            .finish()
    }
}

impl ReqwestAwsTransport {
    pub fn new() -> Result<Self, BedrockError> {
        let public_client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "failed to build AWS HTTP client: {error}"
                ))
            })?;
        let local_client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .build()
            .map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "failed to build AWS link-local HTTP client: {error}"
                ))
            })?;
        Ok(Self {
            public_client,
            local_client,
        })
    }
}

fn is_local_or_metadata_host(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let normalized = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if normalized == "localhost" {
        return true;
    }
    if let Ok(ip) = normalized.parse::<IpAddr>() {
        if ip.is_loopback() {
            return true;
        }
        match ip {
            IpAddr::V4(v4) => {
                let octets = v4.octets();
                octets[0] == 169 && octets[1] == 254
            }
            IpAddr::V6(v6) => {
                let segs = v6.segments();
                // AWS EC2/ECS IPv6 metadata ULA prefix `fd00:ec2::*` or link-local `fe80::*`
                (segs[0] == 0xfd00 && segs[1] == 0x0ec2) || (segs[0] & 0xffc0) == 0xfe80
            }
        }
    } else {
        false
    }
}

#[async_trait]
impl AwsHttpTransport for ReqwestAwsTransport {
    async fn send(&self, req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> {
        let parsed = Url::parse(&req.url).map_err(|error| {
            BedrockError::CredentialResolution(format!(
                "invalid AWS HTTP URL `{}`: {error}",
                req.url
            ))
        })?;
        let client = if is_local_or_metadata_host(&parsed) {
            &self.local_client
        } else {
            &self.public_client
        };
        let method =
            reqwest::Method::from_bytes(req.method.trim().as_bytes()).map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "invalid HTTP method `{}`: {error}",
                    req.method
                ))
            })?;

        let mut builder = client
            .request(method, parsed)
            .timeout(Duration::from_millis(req.timeout_ms.max(100)));
        for (name, value) in &req.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        if !req.body.is_empty() {
            builder = builder.body(req.body);
        }

        let resp = builder.send().await.map_err(|error| {
            BedrockError::CredentialResolution(scrub_aws_secrets_in_text(&format!(
                "AWS HTTP request failed: {error}"
            )))
        })?;
        let status = resp.status().as_u16();
        let mut headers = BTreeMap::new();
        for (name, value) in resp.headers() {
            if let Ok(val) = value.to_str() {
                headers.insert(name.as_str().to_ascii_lowercase(), val.to_owned());
            }
        }
        let body = resp.bytes().await.map_err(|error| {
            BedrockError::CredentialResolution(format!(
                "failed reading AWS HTTP response body: {error}"
            ))
        })?;
        Ok(AwsHttpResponse {
            status,
            headers,
            body: body.to_vec(),
        })
    }
}

/// Resolved AWS credentials with optional absolute expiration timestamp (Unix ms) and
/// non-sensitive source label. Implements redacted [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct ResolvedAwsCredentials {
    pub credentials: AwsCredentials,
    /// Absolute UTC expiration timestamp in Unix milliseconds (`None` = static / non-expiring).
    pub expires_at_unix_ms: Option<u64>,
    /// Diagnostic source description (e.g. `"env"`, `"web_identity"`, `"profile:dev(sso)"`, `"imds"`).
    pub source: String,
}

impl fmt::Debug for ResolvedAwsCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedAwsCredentials")
            .field("credentials", &self.credentials)
            .field("expires_at_unix_ms", &self.expires_at_unix_ms)
            .field("source", &self.source)
            .finish()
    }
}

/// Behavioral knobs for [`AwsCredentialChain`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwsCredentialChainOptions {
    /// Whether `credential_process` commands in `~/.aws/config` may be executed.
    /// Defaults to `false` for defense-in-depth; opt in explicitly in trusted CLI contexts.
    pub allow_credential_process: bool,
    /// Proactive refresh window before credential expiration (default: 60s).
    pub expiry_skew_ms: u64,
    /// TTL cap for file-sourced static credentials that include an `aws_session_token` (default: 5m).
    pub file_session_ttl_ms: u64,
    /// Bounded timeout for EC2 `IMDSv2` link-local HTTP calls (default: 1s).
    pub imds_timeout_ms: u64,
    /// Bounded timeout for STS / SSO / ECS HTTP calls (default: 15s).
    pub sts_timeout_ms: u64,
    /// Bounded timeout for external `credential_process` commands (default: 30s).
    pub credential_process_timeout_ms: u64,
}

impl Default for AwsCredentialChainOptions {
    fn default() -> Self {
        Self {
            allow_credential_process: false,
            expiry_skew_ms: DEFAULT_EXPIRY_SKEW_MS,
            file_session_ttl_ms: FILE_SESSION_CREDS_TTL_MS,
            imds_timeout_ms: DEFAULT_IMDS_TIMEOUT_MS,
            sts_timeout_ms: DEFAULT_STS_TIMEOUT_MS,
            credential_process_timeout_ms: DEFAULT_CREDENTIAL_PROCESS_TIMEOUT_MS,
        }
    }
}

impl AwsCredentialChainOptions {
    pub fn with_allow_credential_process(mut self, allow: bool) -> Self {
        self.allow_credential_process = allow;
        self
    }

    pub fn with_expiry_skew_ms(mut self, ms: u64) -> Self {
        self.expiry_skew_ms = ms;
        self
    }

    pub fn with_file_session_ttl_ms(mut self, ms: u64) -> Self {
        self.file_session_ttl_ms = ms;
        self
    }

    pub fn with_imds_timeout_ms(mut self, ms: u64) -> Self {
        self.imds_timeout_ms = ms;
        self
    }

    pub fn with_sts_timeout_ms(mut self, ms: u64) -> Self {
        self.sts_timeout_ms = ms;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    profile: String,
    region: String,
    load_shared_config: bool,
    /// Distinguishes explicit profile selection (`resolve(Some("dev"), ...)`) from ambient
    /// resolution (`resolve(None, ...)`) so differing env-vs-profile precedence never collides.
    explicit_profile: bool,
}

/// Thread-safe, single-flight, 5-tier AWS credential resolver with proactive expiration
/// skew refresh, generation-fenced cache invalidation, and per-SSO-cache-file serialization.
pub struct AwsCredentialChain {
    env: Arc<dyn AwsEnv>,
    transport: Arc<dyn AwsHttpTransport>,
    clock: Arc<dyn Clock>,
    options: AwsCredentialChainOptions,
    cache: Arc<Mutex<HashMap<CacheKey, ResolvedAwsCredentials>>>,
    locks: Arc<Mutex<HashMap<CacheKey, Arc<Mutex<()>>>>>,
    sso_locks: Arc<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>>,
    generation: Arc<AtomicU64>,
}

impl fmt::Debug for AwsCredentialChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsCredentialChain")
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl AwsCredentialChain {
    /// Construct a production [`AwsCredentialChain`] using the live process environment,
    /// `ReqwestAwsTransport`, and `SystemClock`.
    pub fn new_default(options: AwsCredentialChainOptions) -> Result<Self, BedrockError> {
        let transport = ReqwestAwsTransport::new()?;
        Ok(Self::new(
            Arc::new(ProcessAwsEnv),
            Arc::new(transport),
            Arc::new(SystemClock),
            options,
        ))
    }

    /// Construct an [`AwsCredentialChain`] with injectable environment, HTTP transport, and clock.
    pub fn new(
        env: Arc<dyn AwsEnv>,
        transport: Arc<dyn AwsHttpTransport>,
        clock: Arc<dyn Clock>,
        options: AwsCredentialChainOptions,
    ) -> Self {
        Self {
            env,
            transport,
            clock,
            options,
            cache: Arc::new(Mutex::new(HashMap::new())),
            locks: Arc::new(Mutex::new(HashMap::new())),
            sso_locks: Arc::new(Mutex::new(HashMap::new())),
            generation: Arc::new(AtomicU64::new(0)),
        }
    }

    fn is_fresh(&self, entry: &ResolvedAwsCredentials, now_ms: u64) -> bool {
        match entry.expires_at_unix_ms {
            None => true,
            Some(exp) => exp > now_ms.saturating_add(self.options.expiry_skew_ms),
        }
    }

    /// Resolve AWS credentials via the full 5-tier AWS precedence chain with per-key
    /// single-flight coalescing, generation-fenced caching, and expiration-aware refresh.
    pub async fn resolve(
        &self,
        explicit_profile: Option<&str>,
        explicit_region: Option<&str>,
    ) -> Result<ResolvedAwsCredentials, BedrockError> {
        let normalized_explicit = explicit_profile
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let profile = resolve_aws_profile_with_env(normalized_explicit, self.env.as_ref());
        let region =
            resolve_aws_region_with_env(explicit_region, normalized_explicit, self.env.as_ref());
        let load_shared_config =
            should_load_aws_shared_config_with_env(normalized_explicit, self.env.as_ref());
        let key = CacheKey {
            profile: profile.clone(),
            region: region.clone(),
            load_shared_config,
            explicit_profile: normalized_explicit.is_some(),
        };

        // Fast-path cache check.
        let now_ms = self.clock.now_unix_ms();
        {
            let guard = self.cache.lock().await;
            if let Some(hit) = guard.get(&key) {
                if self.is_fresh(hit, now_ms) {
                    return Ok(hit.clone());
                }
            }
        }

        // Single-flight lock per `(profile, region, load_shared_config, explicit_profile)`.
        let key_lock = {
            let mut locks_guard = self.locks.lock().await;
            locks_guard
                .entry(key.clone())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let _flight = key_lock.lock().await;

        // Re-check cache after acquiring single-flight lock.
        let now_ms = self.clock.now_unix_ms();
        {
            let guard = self.cache.lock().await;
            if let Some(hit) = guard.get(&key) {
                if self.is_fresh(hit, now_ms) {
                    return Ok(hit.clone());
                }
            }
        }

        // Snapshot invalidation generation BEFORE network/disk resolution so an invalidation
        // that happens concurrently cannot be overwritten by an obsolete in-flight result.
        let start_generation = self.generation.load(Ordering::Acquire);

        let resolved = self
            .resolve_fresh(normalized_explicit, &profile, &region)
            .await?;

        let now_after = self.clock.now_unix_ms();
        if self.is_fresh(&resolved, now_after)
            && self.generation.load(Ordering::Acquire) == start_generation
        {
            let mut guard = self.cache.lock().await;
            if self.generation.load(Ordering::Acquire) == start_generation {
                guard.insert(key, resolved.clone());
            }
        }
        Ok(resolved)
    }

    /// Invalidate cached credentials matching `(profile, region)` (or all entries if `None`)
    /// and bump the invalidation generation so in-flight resolutions cannot repopulate stale entries.
    /// Returns `true` if at least one cached credential entry was removed.
    pub async fn invalidate(&self, profile: Option<&str>, region: Option<&str>) -> bool {
        let mut guard = self.cache.lock().await;
        self.generation.fetch_add(1, Ordering::AcqRel);
        let before = guard.len();
        guard.retain(|key, _| {
            let profile_matches = profile.is_none_or(|wanted| key.profile == wanted);
            let region_matches = region.is_none_or(|wanted| key.region == wanted);
            !(profile_matches && region_matches)
        });
        guard.len() < before
    }

    async fn resolve_fresh(
        &self,
        explicit_profile: Option<&str>,
        profile: &str,
        region: &str,
    ) -> Result<ResolvedAwsCredentials, BedrockError> {
        // 1. Static environment credentials (unless caller explicitly requested a named profile
        //    different from env — when explicit_profile is None, AWS SDK always checks env first).
        if explicit_profile.is_none() {
            if let Some(creds) = self.read_env_credentials() {
                return Ok(creds);
            }
            // 2. Web identity / EKS IRSA from environment.
            if let Some(creds) = self.read_env_web_identity(region).await? {
                return Ok(creds);
            }
        }

        // 3. Shared profile (`~/.aws/credentials` + `~/.aws/config`).
        if let Some(creds) = self
            .read_profile_credentials(explicit_profile, profile, region)
            .await?
        {
            return Ok(creds);
        }

        // If an explicit profile was requested and not found in files, fall back to env/web-identity.
        if explicit_profile.is_some() {
            if let Some(creds) = self.read_env_credentials() {
                return Ok(creds);
            }
            if let Some(creds) = self.read_env_web_identity(region).await? {
                return Ok(creds);
            }
        }

        // 4. ECS / Container credentials.
        if let Some(creds) = self.read_container_credentials().await? {
            return Ok(creds);
        }

        // 5. EC2 IMDSv2.
        if !matches!(
            self.env
                .get("AWS_EC2_METADATA_DISABLED")
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("true")
        ) {
            if let Some(creds) = self.read_imds_credentials().await? {
                return Ok(creds);
            }
        }

        Err(BedrockError::CredentialResolution(
            "Unable to resolve AWS credentials. Configure AWS_BEARER_TOKEN_BEDROCK, static AWS environment keys, web identity (EKS IRSA), an AWS profile in ~/.aws/{credentials,config}, ECS container credentials, or an EC2 instance role.".to_owned(),
        ))
    }

    fn read_env_credentials(&self) -> Option<ResolvedAwsCredentials> {
        let access_key_id = self.env.get("AWS_ACCESS_KEY_ID")?;
        let secret_access_key = self.env.get("AWS_SECRET_ACCESS_KEY")?;
        let session_token = self.env.get("AWS_SESSION_TOKEN");
        Some(ResolvedAwsCredentials {
            credentials: AwsCredentials::new(access_key_id, secret_access_key, session_token),
            expires_at_unix_ms: None,
            source: "env".to_owned(),
        })
    }

    async fn read_env_web_identity(
        &self,
        region: &str,
    ) -> Result<Option<ResolvedAwsCredentials>, BedrockError> {
        let Some(token_file) = self.env.get("AWS_WEB_IDENTITY_TOKEN_FILE") else {
            return Ok(None);
        };
        let Some(role_arn) = self.env.get("AWS_ROLE_ARN") else {
            return Ok(None);
        };
        let session_name = self
            .env
            .get("AWS_ROLE_SESSION_NAME")
            .unwrap_or_else(|| "oms-bedrock-web-identity".to_owned());
        let creds = self
            .assume_role_with_web_identity(&role_arn, &token_file, &session_name, None, region)
            .await?;
        Ok(Some(creds))
    }

    async fn read_profile_credentials(
        &self,
        explicit_profile: Option<&str>,
        profile: &str,
        region: &str,
    ) -> Result<Option<ResolvedAwsCredentials>, BedrockError> {
        let loaded = load_aws_profile_with_env(explicit_profile, self.env.as_ref());
        let mut visited = HashSet::new();
        self.resolve_profile_entry(
            profile,
            region,
            loaded.credentials_ini.as_ref(),
            loaded.config_ini.as_ref(),
            &mut visited,
        )
        .await
    }

    fn resolve_profile_entry<'a>(
        &'a self,
        profile: &'a str,
        region: &'a str,
        credentials_ini: Option<&'a AwsIniFile>,
        config_ini: Option<&'a AwsIniFile>,
        visited: &'a mut HashSet<String>,
    ) -> Pin<
        Box<dyn Future<Output = Result<Option<ResolvedAwsCredentials>, BedrockError>> + Send + 'a>,
    > {
        Box::pin(async move {
            if !visited.insert(profile.to_owned()) {
                return Err(BedrockError::CredentialResolution(format!(
                    "AWS profile role chaining cycle detected involving profile `{profile}`"
                )));
            }

            let mut merged = BTreeMap::new();
            if let Some(sec) = config_ini.and_then(|ini| ini.get(profile)) {
                merged.extend(sec.clone());
            }
            if let Some(sec) = credentials_ini.and_then(|ini| ini.get(profile)) {
                merged.extend(sec.clone());
            }
            if merged.is_empty() {
                return Ok(None);
            }

            let effective_region = merged
                .get("region")
                .map(String::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .unwrap_or(region);

            // 3a. Role chaining (`role_arn`)
            if let Some(role_arn) = non_empty(&merged, "role_arn") {
                if let Some(mfa) = non_empty(&merged, "mfa_serial") {
                    return Err(BedrockError::CredentialResolution(format!(
                        "AWS profile `{profile}` requires MFA (`mfa_serial = {mfa}`), which cannot be completed non-interactively; authenticate via AWS SSO, `aws-vault`, or `aws sts get-session-token`."
                    )));
                }

                let session_name = non_empty(&merged, "role_session_name").map_or_else(
                    || format!("oms-bedrock-{}", sanitize_session_name(profile)),
                    ToOwned::to_owned,
                );
                let duration_secs = non_empty(&merged, "duration_seconds")
                    .and_then(|text| text.parse::<u32>().ok());
                let external_id = non_empty(&merged, "external_id");

                if let Some(token_file) = non_empty(&merged, "web_identity_token_file") {
                    let creds = self
                        .assume_role_with_web_identity(
                            role_arn,
                            token_file,
                            &session_name,
                            duration_secs,
                            effective_region,
                        )
                        .await?;
                    return Ok(Some(creds));
                }

                let base_creds = if let Some(cred_source) = non_empty(&merged, "credential_source")
                {
                    match cred_source {
                        "Environment" => self.read_env_credentials().ok_or_else(|| {
                            BedrockError::CredentialResolution(format!(
                                "AWS profile `{profile}` specifies `credential_source = Environment`, but AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY are not set"
                            ))
                        })?,
                        "EcsContainer" => self.read_container_credentials().await?.ok_or_else(|| {
                            BedrockError::CredentialResolution(format!(
                                "AWS profile `{profile}` specifies `credential_source = EcsContainer`, but ECS container credential env vars are not set"
                            ))
                        })?,
                        "Ec2InstanceMetadata" => {
                            self.read_imds_credentials().await?.ok_or_else(|| {
                                BedrockError::CredentialResolution(format!(
                                    "AWS profile `{profile}` specifies `credential_source = Ec2InstanceMetadata`, but IMDSv2 returned no role credentials"
                                ))
                            })?
                        }
                        other => {
                            return Err(BedrockError::CredentialResolution(format!(
                                "AWS profile `{profile}` has unsupported `credential_source = {other}`"
                            )));
                        }
                    }
                } else if let Some(source_profile) = non_empty(&merged, "source_profile") {
                    self.resolve_profile_entry(
                        source_profile,
                        effective_region,
                        credentials_ini,
                        config_ini,
                        visited,
                    )
                    .await?
                    .ok_or_else(|| {
                        BedrockError::CredentialResolution(format!(
                            "AWS profile `{profile}` references `source_profile = {source_profile}`, which has no configured credentials"
                        ))
                    })?
                } else {
                    return Err(BedrockError::CredentialResolution(format!(
                        "AWS profile `{profile}` sets `role_arn` without `source_profile`, `credential_source`, or `web_identity_token_file`"
                    )));
                };

                let assumed = self
                    .assume_role(
                        &base_creds.credentials,
                        role_arn,
                        &session_name,
                        external_id,
                        duration_secs,
                        effective_region,
                        profile,
                    )
                    .await?;
                return Ok(Some(assumed));
            }

            // 3b. Static keys in profile
            if let (Some(ak), Some(sk)) = (
                non_empty(&merged, "aws_access_key_id"),
                non_empty(&merged, "aws_secret_access_key"),
            ) {
                let st = non_empty(&merged, "aws_session_token").map(ToOwned::to_owned);
                // Cap TTL at 5 minutes when an aws_session_token is present so rotations by
                // aws-vault / saml2aws are picked up automatically.
                let expires_at_unix_ms = if st.is_some() {
                    Some(
                        self.clock
                            .now_unix_ms()
                            .saturating_add(self.options.file_session_ttl_ms),
                    )
                } else {
                    None
                };
                return Ok(Some(ResolvedAwsCredentials {
                    credentials: AwsCredentials::new(ak, sk, st),
                    expires_at_unix_ms,
                    source: format!("profile:{profile}(static)"),
                }));
            }

            // 3c. AWS SSO / IAM Identity Center (legacy & modern `sso_session`)
            if let (Some(account_id), Some(role_name)) = (
                non_empty(&merged, "sso_account_id"),
                non_empty(&merged, "sso_role_name"),
            ) {
                let sso_session_name = non_empty(&merged, "sso_session");
                let (cache_key_seed, sso_region) = if let Some(sess_name) = sso_session_name {
                    let section_key = format!("sso-session:{sess_name}");
                    let sess = config_ini
                        .and_then(|ini| ini.get(&section_key))
                        .ok_or_else(|| {
                            BedrockError::CredentialResolution(format!(
                                "AWS profile `{profile}` references `sso_session = {sess_name}`, but `[sso-session {sess_name}]` was not found in AWS config"
                            ))
                        })?;
                    let reg = non_empty(sess, "sso_region")
                        .or_else(|| non_empty(&merged, "sso_region"))
                        .ok_or_else(|| {
                            BedrockError::CredentialResolution(format!(
                                "AWS SSO session `{sess_name}` is missing `sso_region`"
                            ))
                        })?;
                    let _start_url = non_empty(sess, "sso_start_url")
                        .or_else(|| non_empty(&merged, "sso_start_url"))
                        .ok_or_else(|| {
                            BedrockError::CredentialResolution(format!(
                                "AWS SSO session `{sess_name}` is missing `sso_start_url`"
                            ))
                        })?;
                    (sess_name.to_owned(), reg.to_owned())
                } else if let (Some(start_url), Some(reg)) = (
                    non_empty(&merged, "sso_start_url"),
                    non_empty(&merged, "sso_region"),
                ) {
                    (start_url.to_owned(), reg.to_owned())
                } else {
                    return Err(BedrockError::CredentialResolution(format!(
                        "AWS profile `{profile}` sets `sso_account_id`/`sso_role_name` without `sso_session` or (`sso_start_url` + `sso_region`)"
                    )));
                };

                let creds = self
                    .resolve_sso_credentials(
                        profile,
                        &cache_key_seed,
                        &sso_region,
                        account_id,
                        role_name,
                    )
                    .await?;
                return Ok(Some(creds));
            }

            // 3d. `credential_process`
            if let Some(cmd_line) = non_empty(&merged, "credential_process") {
                if !self.options.allow_credential_process {
                    return Err(BedrockError::CredentialResolution(format!(
                        "AWS profile `{profile}` configures `credential_process`, which is disabled by default for security; opt in with `allow_credential_process` (or `OMS_AWS_ALLOW_CREDENTIAL_PROCESS=1`)"
                    )));
                }
                let creds = self.run_credential_process(profile, cmd_line).await?;
                return Ok(Some(creds));
            }

            Ok(None)
        })
    }

    async fn resolve_sso_credentials(
        &self,
        profile: &str,
        cache_key_seed: &str,
        sso_region: &str,
        account_id: &str,
        role_name: &str,
    ) -> Result<ResolvedAwsCredentials, BedrockError> {
        let paths = aws_shared_file_paths_with_env(self.env.as_ref());
        let hash_hex = sha1_hex(cache_key_seed.as_bytes());
        let cache_file = paths.sso_cache_dir.join(format!("{hash_hex}.json"));

        // Serialize SSO cache reads and OIDC token refreshes by cache file identity so
        // multiple profiles/regions sharing one SSO session never race on rotated refresh tokens.
        let sso_lock = {
            let mut map = self.sso_locks.lock().await;
            map.entry(cache_file.clone())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };

        let bearer = {
            let _sso_guard = sso_lock.lock().await;

            // Always reread from disk after acquiring the per-cache-file lock so a waiter
            // sees any freshly persisted accessToken / refreshToken written by another profile.
            let raw = std::fs::read_to_string(&cache_file).map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "AWS SSO cache file `{}` missing or unreadable for profile `{profile}` ({error}); run `aws sso login --profile {profile}`",
                    cache_file.display()
                ))
            })?;
            let mut token_doc: Value = serde_json::from_str(&raw).map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "invalid JSON in AWS SSO cache `{}`: {error}",
                    cache_file.display()
                ))
            })?;

            let now_ms = self.clock.now_unix_ms();
            let expires_ms = token_doc
                .get("expiresAt")
                .and_then(Value::as_str)
                .and_then(parse_iso8601_utc_ms)
                .unwrap_or(0);
            let mut access_token = token_doc
                .get("accessToken")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .filter(|value| !value.is_empty());

            let needs_refresh = access_token.is_none()
                || expires_ms <= now_ms.saturating_add(self.options.expiry_skew_ms);

            if needs_refresh {
                let refresh_token = token_doc
                    .get("refreshToken")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty());
                let client_id = token_doc
                    .get("clientId")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty());
                let client_secret = token_doc
                    .get("clientSecret")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty());

                if let (Some(rt), Some(cid), Some(csec)) = (refresh_token, client_id, client_secret)
                {
                    let oidc_url = format!("https://oidc.{sso_region}.amazonaws.com/token");
                    let oidc_body = serde_json::to_vec(&json!({
                        "grantType": "refresh_token",
                        "clientId": cid,
                        "clientSecret": csec,
                        "refreshToken": rt,
                    }))
                    .map_err(|error| BedrockError::Json(error.to_string()))?;

                    let mut headers = BTreeMap::new();
                    headers.insert("content-type".to_owned(), "application/json".to_owned());
                    let resp = self
                        .transport
                        .send(AwsHttpRequest {
                            method: "POST".to_owned(),
                            url: oidc_url,
                            headers,
                            body: oidc_body,
                            timeout_ms: self.options.sts_timeout_ms,
                        })
                        .await?;
                    if !(200..300).contains(&resp.status) {
                        return Err(BedrockError::CredentialResolution(format!(
                            "AWS SSO OIDC token refresh failed (HTTP {}) for profile `{profile}`: {}; run `aws sso login --profile {profile}`",
                            resp.status,
                            upstream_body_excerpt(&resp.body, &[rt, csec])
                        )));
                    }
                    let refreshed: Value = serde_json::from_slice(&resp.body).map_err(|error| {
                        BedrockError::CredentialResolution(format!(
                            "invalid JSON from AWS SSO OIDC refresh: {error}"
                        ))
                    })?;
                    let new_access = refreshed
                        .get("accessToken")
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                        .ok_or_else(|| {
                            BedrockError::CredentialResolution(
                                "AWS SSO OIDC refresh response missing `accessToken`".to_owned(),
                            )
                        })?
                        .to_owned();
                    let expires_in_secs = refreshed
                        .get("expiresIn")
                        .and_then(Value::as_u64)
                        .unwrap_or(3_600);
                    let new_expires_ms = self
                        .clock
                        .now_unix_ms()
                        .saturating_add(expires_in_secs.saturating_mul(1_000));
                    let new_expires_iso = format_iso8601_utc(new_expires_ms / 1_000);

                    if let Some(obj) = token_doc.as_object_mut() {
                        obj.insert("accessToken".to_owned(), Value::String(new_access.clone()));
                        obj.insert("expiresAt".to_owned(), Value::String(new_expires_iso));
                        if let Some(new_rt) = refreshed
                            .get("refreshToken")
                            .and_then(Value::as_str)
                            .filter(|value| !value.is_empty())
                        {
                            obj.insert("refreshToken".to_owned(), Value::String(new_rt.to_owned()));
                        }
                    }
                    // Propagate cache persistence failures so rotated refresh tokens are never silently dropped.
                    write_json_atomic_0600(&cache_file, &token_doc)?;
                    access_token = Some(new_access);
                } else {
                    return Err(BedrockError::CredentialResolution(format!(
                        "AWS SSO session for profile `{profile}` has expired and has no refresh token; run `aws sso login --profile {profile}`"
                    )));
                }
            }

            access_token.ok_or_else(|| {
                BedrockError::CredentialResolution(format!(
                    "AWS SSO cache for profile `{profile}` has no `accessToken`"
                ))
            })?
        };

        let portal_url = format!(
            "https://portal.sso.{sso_region}.amazonaws.com/federation/credentials?account_id={}&role_name={}",
            encode_rfc3986(account_id),
            encode_rfc3986(role_name)
        );
        let mut headers = BTreeMap::new();
        headers.insert("x-amz-sso_bearer_token".to_owned(), bearer.clone());
        headers.insert("accept".to_owned(), "application/json".to_owned());

        let resp = self
            .transport
            .send(AwsHttpRequest {
                method: "GET".to_owned(),
                url: portal_url,
                headers,
                body: Vec::new(),
                timeout_ms: self.options.sts_timeout_ms,
            })
            .await?;

        if !(200..300).contains(&resp.status) {
            return Err(BedrockError::CredentialResolution(format!(
                "AWS SSO GetRoleCredentials failed (HTTP {}) for profile `{profile}`: {}",
                resp.status,
                upstream_body_excerpt(&resp.body, &[&bearer])
            )));
        }

        let doc: Value = serde_json::from_slice(&resp.body).map_err(|error| {
            BedrockError::CredentialResolution(format!(
                "invalid JSON from AWS SSO GetRoleCredentials: {error}"
            ))
        })?;
        let rc = doc
            .get("roleCredentials")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                BedrockError::CredentialResolution(
                    "AWS SSO response missing `roleCredentials`".to_owned(),
                )
            })?;

        let access_key_id = rc
            .get("accessKeyId")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                BedrockError::CredentialResolution("AWS SSO missing `accessKeyId`".to_owned())
            })?
            .to_owned();
        let secret_access_key = rc
            .get("secretAccessKey")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                BedrockError::CredentialResolution("AWS SSO missing `secretAccessKey`".to_owned())
            })?
            .to_owned();
        let session_token = rc
            .get("sessionToken")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned);
        let expiration = rc
            .get("expiration")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                BedrockError::CredentialResolution(
                    "AWS SSO response has missing or invalid `expiration`".to_owned(),
                )
            })?;

        Ok(ResolvedAwsCredentials {
            credentials: AwsCredentials::new(access_key_id, secret_access_key, session_token),
            expires_at_unix_ms: Some(expiration),
            source: format!("profile:{profile}(sso)"),
        })
    }

    async fn assume_role_with_web_identity(
        &self,
        role_arn: &str,
        token_file: &str,
        session_name: &str,
        duration_seconds: Option<u32>,
        region: &str,
    ) -> Result<ResolvedAwsCredentials, BedrockError> {
        let token = std::fs::read_to_string(token_file).map_err(|error| {
            BedrockError::CredentialResolution(format!(
                "failed reading AWS web identity token file `{token_file}`: {error}"
            ))
        })?;
        let token = token.trim();
        if token.is_empty() {
            return Err(BedrockError::CredentialResolution(format!(
                "AWS web identity token file `{token_file}` is empty"
            )));
        }

        let mut form = format!(
            "Action=AssumeRoleWithWebIdentity&Version=2011-06-15&RoleArn={}&RoleSessionName={}&WebIdentityToken={}",
            encode_rfc3986(role_arn),
            encode_rfc3986(session_name),
            encode_rfc3986(token),
        );
        if let Some(dur) = duration_seconds {
            form.push_str("&DurationSeconds=");
            form.push_str(&dur.to_string());
        }

        let sts_url = sts_endpoint_url(region);
        let mut headers = BTreeMap::new();
        headers.insert(
            "content-type".to_owned(),
            "application/x-www-form-urlencoded; charset=utf-8".to_owned(),
        );
        headers.insert("accept".to_owned(), "application/xml".to_owned());

        let resp = self
            .transport
            .send(AwsHttpRequest {
                method: "POST".to_owned(),
                url: sts_url,
                headers,
                body: form.into_bytes(),
                timeout_ms: self.options.sts_timeout_ms,
            })
            .await?;

        parse_sts_credentials_xml(
            &resp,
            "STS AssumeRoleWithWebIdentity",
            "web_identity",
            &[token],
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "private helper taking the independent STS AssumeRole parameters"
    )]
    async fn assume_role(
        &self,
        source_creds: &AwsCredentials,
        role_arn: &str,
        session_name: &str,
        external_id: Option<&str>,
        duration_seconds: Option<u32>,
        region: &str,
        profile: &str,
    ) -> Result<ResolvedAwsCredentials, BedrockError> {
        let mut form = format!(
            "Action=AssumeRole&Version=2011-06-15&RoleArn={}&RoleSessionName={}",
            encode_rfc3986(role_arn),
            encode_rfc3986(session_name),
        );
        if let Some(ext) = external_id {
            form.push_str("&ExternalId=");
            form.push_str(&encode_rfc3986(ext));
        }
        if let Some(dur) = duration_seconds {
            form.push_str("&DurationSeconds=");
            form.push_str(&dur.to_string());
        }

        let sts_url = sts_endpoint_url(region);
        let parsed = Url::parse(&sts_url).map_err(|error| {
            BedrockError::CredentialResolution(format!("invalid STS URL `{sts_url}`: {error}"))
        })?;
        let host = parsed.host_str().unwrap_or("sts.amazonaws.com").to_owned();
        let body_bytes = form.into_bytes();

        let mut base_headers = BTreeMap::new();
        base_headers.insert(
            "content-type".to_owned(),
            "application/x-www-form-urlencoded; charset=utf-8".to_owned(),
        );
        base_headers.insert("accept".to_owned(), "application/xml".to_owned());

        let sign_req = SigV4SignRequest::new(
            "POST",
            &host,
            parsed.path(),
            body_bytes.clone(),
            region,
            "sts",
            self.clock.now_unix_secs(),
        )
        .with_headers(base_headers.clone());

        let signed = sign_request(&sign_req, source_creds)?;
        let mut wire_headers = base_headers;
        wire_headers.insert("x-amz-date".to_owned(), signed.x_amz_date);
        wire_headers.insert(
            "x-amz-content-sha256".to_owned(),
            signed.x_amz_content_sha256,
        );
        wire_headers.insert("authorization".to_owned(), signed.authorization);
        if let Some(token) = signed.x_amz_security_token {
            wire_headers.insert("x-amz-security-token".to_owned(), token);
        }

        let resp = self
            .transport
            .send(AwsHttpRequest {
                method: "POST".to_owned(),
                url: sts_url,
                headers: wire_headers,
                body: body_bytes,
                timeout_ms: self.options.sts_timeout_ms,
            })
            .await?;

        parse_sts_credentials_xml(
            &resp,
            "STS AssumeRole",
            &format!("profile:{profile}(assume_role)"),
            &[
                &source_creds.secret_access_key,
                source_creds.session_token.as_deref().unwrap_or_default(),
            ],
        )
    }

    #[expect(
        clippy::let_underscore_must_use,
        reason = "killing and reaping the child is best-effort; the original failure is returned"
    )]
    async fn run_credential_process(
        &self,
        profile: &str,
        cmd_line: &str,
    ) -> Result<ResolvedAwsCredentials, BedrockError> {
        let argv = parse_posix_command(cmd_line)?;
        let Some((program, program_args)) = argv.split_first() else {
            return Err(BedrockError::CredentialResolution(
                "credential_process command is empty".to_owned(),
            ));
        };
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(program_args);
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        cmd.kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|error| {
            BedrockError::CredentialResolution(format!(
                "failed executing credential_process `{program}` for profile `{profile}`: {error}"
            ))
        })?;

        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();
        let wait_fut = async {
            use tokio::io::AsyncReadExt as _;
            let read_out = async {
                let mut buf = Vec::new();
                if let Some(ref mut pipe) = stdout_pipe {
                    pipe.read_to_end(&mut buf).await?;
                }
                Ok::<Vec<u8>, std::io::Error>(buf)
            };
            let read_err = async {
                let mut buf = Vec::new();
                if let Some(ref mut pipe) = stderr_pipe {
                    pipe.read_to_end(&mut buf).await?;
                }
                Ok::<Vec<u8>, std::io::Error>(buf)
            };
            let (status_res, out_res, err_res) = tokio::join!(child.wait(), read_out, read_err);
            let status = status_res?;
            let stdout = out_res?;
            let stderr = err_res?;
            Ok::<std::process::Output, std::io::Error>(std::process::Output {
                status,
                stdout,
                stderr,
            })
        };

        let output = match tokio::time::timeout(
            Duration::from_millis(self.options.credential_process_timeout_ms),
            wait_fut,
        )
        .await
        {
            Ok(Ok(out)) => out,
            Ok(Err(error)) => {
                let _ = child.start_kill();
                let _ = child.wait().await;
                return Err(BedrockError::CredentialResolution(format!(
                    "failed waiting on credential_process `{program}` for profile `{profile}`: {error}"
                )));
            }
            Err(_) => {
                // Explicitly kill and reap timed-out child process so overlapping processes never leak.
                let _ = child.start_kill();
                let _ = child.wait().await;
                return Err(BedrockError::CredentialResolution(format!(
                    "credential_process timed out after {}ms for profile `{profile}`",
                    self.options.credential_process_timeout_ms
                )));
            }
        };

        if !output.status.success() {
            let stderr = scrub_aws_secrets_in_text(&String::from_utf8_lossy(&output.stderr));
            return Err(BedrockError::CredentialResolution(format!(
                "credential_process exited with {} for profile `{profile}`: {}",
                output.status,
                stderr.trim()
            )));
        }

        let doc: Value = serde_json::from_slice(&output.stdout).map_err(|error| {
            BedrockError::CredentialResolution(format!(
                "credential_process returned invalid JSON for profile `{profile}`: {error}"
            ))
        })?;
        let version = doc.get("Version").and_then(Value::as_u64).unwrap_or(0);
        if version != 1 {
            return Err(BedrockError::CredentialResolution(format!(
                "credential_process for profile `{profile}` returned unsupported Version={version} (expected 1)"
            )));
        }
        let access_key_id = doc
            .get("AccessKeyId")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                BedrockError::CredentialResolution(
                    "credential_process response missing `AccessKeyId`".to_owned(),
                )
            })?
            .to_owned();
        let secret_access_key = doc
            .get("SecretAccessKey")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                BedrockError::CredentialResolution(
                    "credential_process response missing `SecretAccessKey`".to_owned(),
                )
            })?
            .to_owned();
        let session_token = doc
            .get("SessionToken")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned);
        // Optional Expiration: when absent or malformed, set expires_at to now so we don't cache indefinitely.
        let expires_at_unix_ms = doc
            .get("Expiration")
            .and_then(Value::as_str)
            .and_then(parse_iso8601_utc_ms)
            .or_else(|| Some(self.clock.now_unix_ms()));

        Ok(ResolvedAwsCredentials {
            credentials: AwsCredentials::new(access_key_id, secret_access_key, session_token),
            expires_at_unix_ms,
            source: format!("profile:{profile}(credential_process)"),
        })
    }

    async fn read_container_credentials(
        &self,
    ) -> Result<Option<ResolvedAwsCredentials>, BedrockError> {
        let url_str = if let Some(rel) = self.env.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") {
            let normalized = if rel.starts_with('/') {
                rel
            } else {
                format!("/{rel}")
            };
            format!("http://169.254.170.2{normalized}")
        } else if let Some(full) = self.env.get("AWS_CONTAINER_CREDENTIALS_FULL_URI") {
            let parsed = Url::parse(&full).map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "invalid AWS_CONTAINER_CREDENTIALS_FULL_URI `{full}`: {error}"
                ))
            })?;
            let allowed = parsed.scheme() == "https"
                || (parsed.scheme() == "http" && is_allowed_ecs_http_host(&parsed));
            if !allowed {
                return Err(BedrockError::CredentialResolution(format!(
                    "refusing insecure cleartext AWS_CONTAINER_CREDENTIALS_FULL_URI `{full}` (must use HTTPS, loopback, or AWS link-local metadata host)"
                )));
            }
            full
        } else {
            return Ok(None);
        };

        let mut headers = BTreeMap::new();
        headers.insert("accept".to_owned(), "application/json".to_owned());
        if let Some(auth_file) = self.env.get("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE") {
            let tok = std::fs::read_to_string(&auth_file).map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "failed reading AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE `{auth_file}`: {error}"
                ))
            })?;
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                headers.insert("authorization".to_owned(), trimmed.to_owned());
            }
        } else if let Some(tok) = self.env.get("AWS_CONTAINER_AUTHORIZATION_TOKEN") {
            headers.insert("authorization".to_owned(), tok);
        }
        let auth_token = headers.get("authorization").cloned().unwrap_or_default();

        let resp = self
            .transport
            .send(AwsHttpRequest {
                method: "GET".to_owned(),
                url: url_str,
                headers,
                body: Vec::new(),
                timeout_ms: self.options.sts_timeout_ms,
            })
            .await?;

        if !(200..300).contains(&resp.status) {
            return Err(BedrockError::CredentialResolution(format!(
                "ECS container credential endpoint returned HTTP {}: {}",
                resp.status,
                upstream_body_excerpt(&resp.body, &[&auth_token])
            )));
        }

        let creds = parse_aws_metadata_json(&resp.body, "ECS container credentials", "ecs")?;
        Ok(Some(creds))
    }

    async fn read_imds_credentials(&self) -> Result<Option<ResolvedAwsCredentials>, BedrockError> {
        let base = if let Some(explicit) = self.env.get("AWS_EC2_METADATA_SERVICE_ENDPOINT") {
            explicit.trim_end_matches('/').to_owned()
        } else if matches!(
            self.env
                .get("AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE")
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("ipv6")
        ) {
            "http://[fd00:ec2::254]".to_owned()
        } else {
            "http://169.254.169.254".to_owned()
        };

        // 1. Obtain IMDSv2 session token.
        let mut token_headers = BTreeMap::new();
        token_headers.insert(
            "x-aws-ec2-metadata-token-ttl-seconds".to_owned(),
            "21600".to_owned(),
        );
        let token_resp = match self
            .transport
            .send(AwsHttpRequest {
                method: "PUT".to_owned(),
                url: format!("{base}/latest/api/token"),
                headers: token_headers,
                body: Vec::new(),
                timeout_ms: self.options.imds_timeout_ms,
            })
            .await
        {
            Ok(response) if (200..300).contains(&response.status) => response,
            _ => return Ok(None),
        };
        let imds_token = String::from_utf8_lossy(&token_resp.body).trim().to_owned();
        if imds_token.is_empty() {
            return Ok(None);
        }

        // 2. Discover IAM role name attached to instance.
        let mut role_headers = BTreeMap::new();
        role_headers.insert("x-aws-ec2-metadata-token".to_owned(), imds_token.clone());
        let roles_resp = match self
            .transport
            .send(AwsHttpRequest {
                method: "GET".to_owned(),
                url: format!("{base}/latest/meta-data/iam/security-credentials/"),
                headers: role_headers.clone(),
                body: Vec::new(),
                timeout_ms: self.options.imds_timeout_ms,
            })
            .await
        {
            Ok(response) if (200..300).contains(&response.status) => response,
            _ => return Ok(None),
        };
        let role_list = String::from_utf8_lossy(&roles_resp.body);
        let Some(role_name) = role_list
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
        else {
            return Ok(None);
        };

        // 3. Fetch role credentials.
        let creds_resp = self
            .transport
            .send(AwsHttpRequest {
                method: "GET".to_owned(),
                url: format!(
                    "{base}/latest/meta-data/iam/security-credentials/{}",
                    encode_rfc3986(role_name)
                ),
                headers: role_headers,
                body: Vec::new(),
                timeout_ms: self.options.imds_timeout_ms,
            })
            .await?;

        if !(200..300).contains(&creds_resp.status) {
            return Err(BedrockError::CredentialResolution(format!(
                "EC2 IMDSv2 role `{}` credentials returned HTTP {}",
                scrub_error_label(role_name),
                creds_resp.status
            )));
        }

        let creds =
            parse_aws_metadata_json(&creds_resp.body, "EC2 IMDSv2", &format!("imds:{role_name}"))?;
        Ok(Some(creds))
    }
}

fn non_empty<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    map.get(key)
        .map(String::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn sanitize_session_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '=' | ',' | '.' | '@' | '-' | '_') {
                ch
            } else {
                '_'
            }
        })
        .take(40)
        .collect();
    if cleaned.is_empty() {
        "session".to_owned()
    } else {
        cleaned
    }
}

/// Resolve the regional STS endpoint URL (honoring `cn-*` partition suffix).
pub fn sts_endpoint_url(region: &str) -> String {
    let trimmed = region.trim();
    if trimmed.starts_with("cn-") {
        format!("https://sts.{trimmed}.amazonaws.com.cn/")
    } else {
        format!("https://sts.{trimmed}.amazonaws.com/")
    }
}

fn is_allowed_ecs_http_host(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let normalized = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if normalized == "localhost" {
        return true;
    }
    if let Ok(ip) = normalized.parse::<IpAddr>() {
        if ip.is_loopback() {
            return true;
        }
        match ip {
            IpAddr::V4(v4) => {
                let octets = v4.octets();
                octets == [169, 254, 170, 2] || octets == [169, 254, 170, 23]
            }
            IpAddr::V6(v6) => {
                let segments = v6.segments();
                segments == [0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0023]
            }
        }
    } else {
        false
    }
}

/// Parse an STS response. `sent_secrets` are the secrets its request carried, which are
/// removed from error text.
fn parse_sts_credentials_xml(
    resp: &AwsHttpResponse,
    op_name: &str,
    source: &str,
    sent_secrets: &[&str],
) -> Result<ResolvedAwsCredentials, BedrockError> {
    let xml = String::from_utf8_lossy(&resp.body);
    if !(200..300).contains(&resp.status) {
        let code = extract_xml_tag(&xml, "Code").unwrap_or_else(|| "StsError".to_owned());
        let msg = extract_xml_tag(&xml, "Message").unwrap_or_else(|| xml.trim().to_owned());
        return Err(BedrockError::CredentialResolution(format!(
            "{op_name} failed (HTTP {}, {}): {}",
            resp.status,
            scrub_error_label(&scrub_literals(&code, sent_secrets)),
            scrub_error_message(&scrub_literals(&msg, sent_secrets))
        )));
    }

    let access_key_id = extract_xml_tag(&xml, "AccessKeyId")
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!("{op_name} XML missing `<AccessKeyId>`"))
        })?;
    let secret_access_key = extract_xml_tag(&xml, "SecretAccessKey")
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!("{op_name} XML missing `<SecretAccessKey>`"))
        })?;
    let session_token = extract_xml_tag(&xml, "SessionToken").filter(|value| !value.is_empty());
    let exp_raw = extract_xml_tag(&xml, "Expiration");
    let expires_at = exp_raw
        .as_deref()
        .and_then(parse_iso8601_utc_ms)
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!(
                "{op_name} XML response has missing or invalid `<Expiration>`"
            ))
        })?;

    Ok(ResolvedAwsCredentials {
        credentials: AwsCredentials::new(access_key_id, secret_access_key, session_token),
        expires_at_unix_ms: Some(expires_at),
        source: source.to_owned(),
    })
}

fn parse_aws_metadata_json(
    body: &[u8],
    op_name: &str,
    source: &str,
) -> Result<ResolvedAwsCredentials, BedrockError> {
    let doc: Value = serde_json::from_slice(body).map_err(|error| {
        BedrockError::CredentialResolution(format!("{op_name} returned invalid JSON: {error}"))
    })?;
    let access_key_id = doc
        .get("AccessKeyId")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!("{op_name} missing `AccessKeyId`"))
        })?
        .to_owned();
    let secret_access_key = doc
        .get("SecretAccessKey")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!("{op_name} missing `SecretAccessKey`"))
        })?
        .to_owned();
    let session_token = doc
        .get("Token")
        .or_else(|| doc.get("SessionToken"))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
    let expires_at = doc
        .get("Expiration")
        .and_then(Value::as_str)
        .and_then(parse_iso8601_utc_ms)
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!(
                "{op_name} response has missing or invalid `Expiration`"
            ))
        })?;

    Ok(ResolvedAwsCredentials {
        credentials: AwsCredentials::new(access_key_id, secret_access_key, session_token),
        expires_at_unix_ms: Some(expires_at),
        source: source.to_owned(),
    })
}

/// Extract text inside `<tag>...</tag>` (or `<tag attr=...>...</tag>`) and unescape basic XML entities.
pub fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let mut rest = xml;
    while let Some((_, after_name)) = rest.split_once(open_prefix.as_str()) {
        if !after_name.starts_with(['>', ' ', '\t', '\r', '\n']) {
            rest = after_name;
            continue;
        }
        let (_, content) = after_name.split_once('>')?;
        let (raw, _) = content.split_once(close_tag.as_str())?;
        return Some(unescape_xml_entities(raw.trim()));
    }
    None
}

fn unescape_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(ch) = rest.chars().next() {
        if let Some((entity, tail)) = rest
            .strip_prefix('&')
            .and_then(|after| after.split_once(';'))
        {
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => entity
                    .strip_prefix('#')
                    .and_then(|number| match number.strip_prefix(['x', 'X']) {
                        Some(hex_digits) => u32::from_str_radix(hex_digits, 16).ok(),
                        None => number.parse::<u32>().ok(),
                    })
                    .and_then(char::from_u32),
            };
            if let Some(unescaped) = decoded {
                out.push(unescaped);
                rest = tail;
                continue;
            }
        }
        out.push(ch);
        rest = rest.split_at(ch.len_utf8()).1;
    }
    out
}

/// Pure-Rust POSIX command tokenizer matching botocore's `credential_process` parser.
pub fn parse_posix_command(command: &str) -> Result<Vec<String>, BedrockError> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = command.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            continue;
        }
        if in_double {
            match ch {
                '"' => in_double = false,
                '\\' => {
                    if let Some(next) =
                        chars.next_if(|&next| matches!(next, '"' | '\\' | '$' | '`' | '\n'))
                    {
                        current.push(next);
                    } else if chars.peek().is_some() {
                        current.push('\\');
                    } else {
                        return Err(BedrockError::CredentialResolution(
                            "unterminated escape inside double-quoted credential_process"
                                .to_owned(),
                        ));
                    }
                }
                _ => current.push(ch),
            }
            continue;
        }

        match ch {
            '\'' => {
                in_single = true;
                in_token = true;
            }
            '"' => {
                in_double = true;
                in_token = true;
            }
            '\\' => {
                let escaped = chars.next().ok_or_else(|| {
                    BedrockError::CredentialResolution(
                        "dangling trailing backslash in credential_process".to_owned(),
                    )
                })?;
                current.push(escaped);
                in_token = true;
            }
            space if space.is_ascii_whitespace() => {
                if in_token {
                    args.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            other => {
                current.push(other);
                in_token = true;
            }
        }
    }

    if in_single || in_double {
        return Err(BedrockError::CredentialResolution(
            "unclosed quote in credential_process command".to_owned(),
        ));
    }
    if in_token {
        args.push(current);
    }
    if args.is_empty() {
        return Err(BedrockError::CredentialResolution(
            "credential_process command is empty".to_owned(),
        ));
    }
    Ok(args)
}

/// Pure-Rust RFC-3339 / ISO-8601 UTC timestamp parser returning Unix epoch milliseconds.
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "the time of day is at most 86_400 and `secs_utc` is checked non-negative"
)]
pub fn parse_iso8601_utc_ms(raw: &str) -> Option<u64> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    // Accept plain numeric Unix timestamps (seconds or ms) if returned by external tools.
    if text.bytes().all(|byte| byte.is_ascii_digit()) {
        let num = text.parse::<u64>().ok()?;
        return Some(if num > 10_000_000_000 {
            num
        } else {
            num.saturating_mul(1_000)
        });
    }

    // Expected minimum: YYYY-MM-DDTHH:MM:SSZ (20 chars)
    if text.len() < 20 {
        return None;
    }
    let &[
        _,
        _,
        _,
        _,
        b'-',
        _,
        _,
        b'-',
        _,
        _,
        b'T' | b't' | b' ',
        _,
        _,
        b':',
        _,
        _,
        b':',
        ..,
    ] = text.as_bytes()
    else {
        return None;
    };

    let year: i64 = text.get(0..4)?.parse().ok()?;
    let month: u32 = text.get(5..7)?.parse().ok()?;
    let day: u32 = text.get(8..10)?.parse().ok()?;
    let hour: u64 = text.get(11..13)?.parse().ok()?;
    let minute: u64 = text.get(14..16)?.parse().ok()?;
    let second: u64 = text.get(17..19)?.parse().ok()?;

    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }

    let mut rest = text.get(19..)?;
    let mut millis: u64 = 0;
    if let Some(after_dot) = rest.strip_prefix('.') {
        let frac_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if frac_len == 0 {
            return None;
        }
        let (frac_str, tail) = after_dot.split_at_checked(frac_len)?;
        let mut scaled = String::with_capacity(3);
        for ch in frac_str.chars().take(3) {
            scaled.push(ch);
        }
        while scaled.len() < 3 {
            scaled.push('0');
        }
        millis = scaled.parse().ok()?;
        rest = tail;
    }

    let offset_secs: i64 = if rest.eq_ignore_ascii_case("Z") {
        0
    } else if let &[sign_byte @ (b'+' | b'-'), _, _, b':', _, _] = rest.as_bytes() {
        let sign: i64 = if sign_byte == b'+' { 1 } else { -1 };
        let oh: i64 = rest.get(1..3)?.parse().ok()?;
        let om: i64 = rest.get(4..6)?.parse().ok()?;
        if oh > 23 || om > 59 {
            return None;
        }
        sign * (oh * 3_600 + om * 60)
    } else if let &[sign_byte @ (b'+' | b'-'), _, _, _, _] = rest.as_bytes() {
        let sign: i64 = if sign_byte == b'+' { 1 } else { -1 };
        let oh: i64 = rest.get(1..3)?.parse().ok()?;
        let om: i64 = rest.get(3..5)?.parse().ok()?;
        if oh > 23 || om > 59 {
            return None;
        }
        sign * (oh * 3_600 + om * 60)
    } else {
        return None;
    };

    let days = days_from_civil(year, month, day);
    let secs_utc = days
        .checked_mul(86_400)?
        .checked_add((hour * 3_600 + minute * 60 + second) as i64)?
        .checked_sub(offset_secs)?;
    if secs_utc < 0 {
        return None;
    }
    let ms = (secs_utc as u64).checked_mul(1_000)?.checked_add(millis)?;
    Some(ms)
}

/// Howard Hinnant's `days_from_civil` (days since 1970-01-01 in proleptic Gregorian calendar).
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "`yoe` is in 0..=399 and `doe` in 0..=146_096"
)]
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let month_number = u64::from(month);
    let doy =
        (153 * (if month_number > 2 {
            month_number - 3
        } else {
            month_number + 9
        }) + 2)
            / 5
            + u64::from(day)
            - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[expect(
    clippy::string_slice,
    reason = "`format_amz_date` returns at least 16 ASCII bytes"
)]
fn format_iso8601_utc(unix_secs: u64) -> String {
    let (long_date, _) = crate::sigv4::format_amz_date(unix_secs);
    // Convert YYYYMMDDTHHMMSSZ -> YYYY-MM-DDTHH:MM:SSZ
    format!(
        "{}-{}-{}T{}:{}:{}Z",
        &long_date[0..4],
        &long_date[4..6],
        &long_date[6..8],
        &long_date[9..11],
        &long_date[11..13],
        &long_date[13..15],
    )
}

fn sha1_hex(bytes: &[u8]) -> String {
    let digest = Sha1::digest(bytes);
    hex::encode(digest)
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "syncing and removing the temp file are best-effort; the write or rename error is returned"
)]
fn write_json_atomic_0600(target: &Path, value: &Value) -> Result<(), BedrockError> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|error| {
        BedrockError::CredentialResolution(format!(
            "failed creating SSO cache directory `{}`: {error}",
            parent.display()
        ))
    })?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let tmp_name = format!(
        ".{}.{}.{}.{}.tmp",
        target
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("sso-cache"),
        std::process::id(),
        seq,
        nanos
    );
    let tmp_path: PathBuf = parent.join(tmp_name);
    let serialized =
        serde_json::to_vec_pretty(value).map_err(|error| BedrockError::Json(error.to_string()))?;

    #[cfg(unix)]
    {
        use std::{io::Write as _, os::unix::fs::OpenOptionsExt as _};
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&tmp_path)
            .map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "failed opening temp SSO cache `{}`: {error}",
                    tmp_path.display()
                ))
            })?;
        if let Err(error) = file.write_all(&serialized) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(BedrockError::CredentialResolution(format!(
                "failed writing temp SSO cache `{}`: {error}",
                tmp_path.display()
            )));
        }
        let _ = file.sync_all();
    }
    #[cfg(not(unix))]
    {
        if let Err(error) = std::fs::write(&tmp_path, &serialized) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(BedrockError::CredentialResolution(format!(
                "failed writing temp SSO cache `{}`: {error}",
                tmp_path.display()
            )));
        }
    }

    std::fs::rename(&tmp_path, target).map_err(|error| {
        let _ = std::fs::remove_file(&tmp_path);
        BedrockError::CredentialResolution(format!(
            "failed atomically updating SSO cache `{}`: {error}",
            target.display()
        ))
    })?;
    Ok(())
}

// ============================================================================
// DynamicAwsCredentialBroker (implements AwsSigningBroker with live chain + refresh)
// ============================================================================

/// Dynamic brokered AWS `SigV4` signer backed by [`AwsCredentialChain`].
///
/// Enforces:
/// - [`LiveEpochFence`] validation on every outbound call
/// - Origin & path-prefix allow-listing per opaque [`SecretHandleId`]
/// - Anti-smuggling checks rejecting caller-supplied `host` or `authorization`
/// - Dynamic 5-tier AWS credential resolution with proactive 60s expiry refresh
/// - Explicit cache invalidation via [`AwsSigningBroker::invalidate_credentials`] so
///   401/403 token rotations transparently refresh once.
pub struct DynamicAwsCredentialBroker {
    chain: Arc<AwsCredentialChain>,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epochs: LiveEpochFence,
    allowed_handle: SecretHandleId,
    profile: Option<String>,
    allowed_origins: Vec<String>,
    allowed_path_prefixes: Vec<String>,
    /// The last two credentials used to sign, newest first, for scrubbing upstream error text.
    /// Two, because a turn signed before a refresh can still fail after it.
    signed_with: RwLock<Vec<AwsCredentials>>,
}

impl fmt::Debug for DynamicAwsCredentialBroker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicAwsCredentialBroker")
            .field("epochs", &self.epochs)
            .field("allowed_handle", &self.allowed_handle)
            .field("profile", &self.profile)
            .field("allowed_origins", &self.allowed_origins)
            .field("allowed_path_prefixes", &self.allowed_path_prefixes)
            .finish_non_exhaustive()
    }
}

impl DynamicAwsCredentialBroker {
    /// Construct a [`DynamicAwsCredentialBroker`] bound to an explicit [`AwsCredentialChain`]
    /// and [`HttpCredentialBroker`].
    #[expect(
        clippy::needless_pass_by_value,
        reason = "public signature that callers build against"
    )]
    pub fn new(
        epochs: LiveEpochFence,
        chain: Arc<AwsCredentialChain>,
        http_broker: Arc<dyn HttpCredentialBroker>,
        allowed_handle: SecretHandleId,
        profile: Option<String>,
        allowed_origins: Vec<String>,
        allowed_path_prefixes: Vec<String>,
    ) -> Result<Self, SdkError> {
        let normalized_origins = allowed_origins
            .iter()
            .map(|origin| parse_canonical_origin(origin))
            .collect::<Result<Vec<_>, _>>()?;
        for prefix in &allowed_path_prefixes {
            if !prefix.starts_with('/') {
                return Err(SdkError::InvalidArgument(format!(
                    "allowed path prefix `{prefix}` must start with '/'"
                )));
            }
        }
        Ok(Self {
            chain,
            http_broker,
            epochs,
            allowed_handle,
            profile,
            allowed_origins: normalized_origins,
            allowed_path_prefixes,
            signed_with: RwLock::new(Vec::new()),
        })
    }

    /// Convenience constructor backed by an internal [`ScopedHttpCredentialBroker`].
    pub fn with_scoped_http_broker(
        epochs: LiveEpochFence,
        chain: Arc<AwsCredentialChain>,
        allowed_handle: SecretHandleId,
        profile: Option<String>,
        allowed_origins: Vec<String>,
        allowed_path_prefixes: Vec<String>,
    ) -> Result<Self, SdkError> {
        let http = ScopedHttpCredentialBroker::new(epochs.clone())?;
        Self::new(
            epochs,
            chain,
            Arc::new(http),
            allowed_handle,
            profile,
            allowed_origins,
            allowed_path_prefixes,
        )
    }

    /// Borrow the underlying [`AwsCredentialChain`].
    pub fn chain(&self) -> &Arc<AwsCredentialChain> {
        &self.chain
    }

    fn remember_signing_credentials(&self, creds: &AwsCredentials) {
        let mut recent = self
            .signed_with
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if recent.first() == Some(creds) {
            return;
        }
        recent.retain(|known| known != creds);
        recent.insert(0, creds.clone());
        recent.truncate(2);
    }

    fn scrub_with_creds(creds: &AwsCredentials, text: &str) -> String {
        let mut protected = Vec::new();
        if !creds.secret_access_key.is_empty() {
            protected.push(ProtectedSecret::new(
                "aws_secret_access_key".to_owned(),
                creds.secret_access_key.as_bytes().to_vec(),
                b"[REDACTED]".to_vec(),
            ));
        }
        if let Some(ref tok) = creds.session_token {
            if !tok.is_empty() {
                protected.push(ProtectedSecret::new(
                    "aws_session_token".to_owned(),
                    tok.as_bytes().to_vec(),
                    b"[REDACTED]".to_vec(),
                ));
            }
        }
        let partially = if protected.is_empty() {
            text.to_owned()
        } else {
            match oms_security_runtime::redact_whole(&protected, text.as_bytes()) {
                Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                Err(_) => text.to_owned(),
            }
        };
        scrub_aws_secrets_in_text(&partially)
    }
}

fn contains_encoded_path_traversal(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c")
}

fn path_matches_prefixes(path: &str, allowed_prefixes: &[String]) -> bool {
    if allowed_prefixes.is_empty() {
        return true;
    }
    if contains_encoded_path_traversal(path) || path.split('/').any(|seg| seg == "..") {
        return false;
    }
    allowed_prefixes.iter().any(|prefix| {
        if !prefix.starts_with('/') {
            return false;
        }
        if prefix == "/" || prefix.ends_with('/') {
            path.starts_with(prefix.as_str())
        } else {
            path == prefix.as_str()
                || (path.starts_with(prefix.as_str())
                    && path.as_bytes().get(prefix.len()) == Some(&b'/'))
        }
    })
}

fn wire_host_header(url: &Url) -> Result<String, SdkError> {
    let host = url
        .host_str()
        .ok_or_else(|| SdkError::InvalidArgument("URL is missing a host".to_owned()))?;
    match url.port() {
        Some(port) => Ok(format!("{host}:{port}")),
        None => Ok(host.to_owned()),
    }
}

impl DynamicAwsCredentialBroker {
    async fn prepare_signed_broker_request(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<(HttpBrokerRequest, AwsCredentials), SdkError> {
        self.epochs
            .validate(req.lease_epoch, req.policy_epoch, req.capability_epoch)?;

        if req.secret_handle != self.allowed_handle {
            return Err(SdkError::CapabilityDenied(format!(
                "unknown or unauthorized AWS secret handle '{}'",
                req.secret_handle
            )));
        }

        let parsed_url = Url::parse(&req.url)
            .map_err(|err| SdkError::InvalidArgument(format!("invalid AWS URL: {err}")))?;
        let origin = canonical_origin(&parsed_url)?;

        let origin_allowed = self.allowed_origins.iter().any(|allowed| {
            parse_canonical_origin(allowed).is_ok_and(|canonical| canonical == origin)
        });
        if !origin_allowed {
            return Err(SdkError::CapabilityDenied(format!(
                "AWS secret handle '{}' is not authorized for origin '{}'",
                req.secret_handle, origin
            )));
        }
        if !path_matches_prefixes(parsed_url.path(), &self.allowed_path_prefixes) {
            return Err(SdkError::CapabilityDenied(format!(
                "AWS secret handle '{}' is not authorized for path '{}' on origin '{}'",
                req.secret_handle,
                parsed_url.path(),
                origin
            )));
        }

        for name in req.headers.keys() {
            let lower = name.trim().to_ascii_lowercase();
            if lower == "host" || lower == "authorization" {
                return Err(SdkError::CapabilityDenied(format!(
                    "caller-supplied '{lower}' header is forbidden on SigV4-signed requests"
                )));
            }
        }

        let resolved = self
            .chain
            .resolve(self.profile.as_deref(), Some(&req.region))
            .await
            .map_err(SdkError::from)?;

        let mut sign_headers = BTreeMap::new();
        for (name, val) in &req.headers {
            let lower = name.trim().to_ascii_lowercase();
            if SIGNER_OWNED_HEADERS.contains(&lower.as_str()) {
                continue;
            }
            sign_headers.insert(lower, val.clone());
        }

        let host_header = wire_host_header(&parsed_url)?;
        let sign_params = SigV4SignRequest::new(
            &req.method,
            &host_header,
            parsed_url.path(),
            req.body.clone(),
            &req.region,
            &req.service,
            req.timestamp_unix_secs,
        )
        .with_query(parsed_url.query().map(ToOwned::to_owned))
        .with_headers(sign_headers.clone());

        let signed = sign_request(&sign_params, &resolved.credentials).map_err(|error| {
            SdkError::Internal(Self::scrub_with_creds(
                &resolved.credentials,
                &error.to_string(),
            ))
        })?;
        self.remember_signing_credentials(&resolved.credentials);

        let mut wire_headers = sign_headers;
        wire_headers.insert("x-amz-date".to_owned(), signed.x_amz_date);
        wire_headers.insert(
            "x-amz-content-sha256".to_owned(),
            signed.x_amz_content_sha256,
        );
        wire_headers.insert("authorization".to_owned(), signed.authorization);
        if let Some(token) = signed.x_amz_security_token {
            wire_headers.insert("x-amz-security-token".to_owned(), token);
        }

        let broker_req = HttpBrokerRequest {
            method: req.method,
            url: req.url,
            headers: wire_headers,
            body: req.body,
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            redirect_policy: req.redirect_policy,
            timeout_ms: req.timeout_ms,
            lease_epoch: req.lease_epoch,
            policy_epoch: req.policy_epoch,
            capability_epoch: req.capability_epoch,
        };
        Ok((broker_req, resolved.credentials))
    }

    fn scrub_err(creds: &AwsCredentials, err: SdkError) -> SdkError {
        match err {
            SdkError::CapabilityDenied(message) => {
                SdkError::CapabilityDenied(Self::scrub_with_creds(creds, &message))
            }
            SdkError::StaleEpoch(message) => {
                SdkError::StaleEpoch(Self::scrub_with_creds(creds, &message))
            }
            SdkError::InvalidArgument(message) => {
                SdkError::InvalidArgument(Self::scrub_with_creds(creds, &message))
            }
            SdkError::Internal(message) => {
                SdkError::Internal(Self::scrub_with_creds(creds, &message))
            }
            other => other,
        }
    }
}

#[async_trait]
impl AwsSigningBroker for DynamicAwsCredentialBroker {
    async fn sign_and_execute(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<HttpBrokerResponse, SdkError> {
        let (broker_req, creds) = self.prepare_signed_broker_request(req).await?;
        self.http_broker
            .execute_http(broker_req)
            .await
            .map_err(|err| Self::scrub_err(&creds, err))
    }

    async fn sign_and_execute_stream(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let (broker_req, creds) = self.prepare_signed_broker_request(req).await?;
        self.http_broker
            .execute_http_stream(broker_req)
            .await
            .map_err(|err| Self::scrub_err(&creds, err))
    }

    async fn invalidate_credentials(&self, secret_handle: &SecretHandleId, region: &str) -> bool {
        if *secret_handle != self.allowed_handle {
            return false;
        }
        let target_profile =
            resolve_aws_profile_with_env(self.profile.as_deref(), self.chain.env.as_ref());
        self.chain
            .invalidate(Some(&target_profile), Some(region))
            .await
    }

    fn scrub_upstream_text(&self, text: &str) -> String {
        self.signed_with
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .fold(text.to_owned(), |scrubbed, creds| {
                scrub_aws_credentials(creds, &scrubbed)
            })
    }
}
