//! Resolution order, caching and shared profiles of the AWS credential chain.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use oms_security_runtime::StreamingLiteralRedactor;
use tokio::sync::Mutex;

use super::http_transport::{AwsHttpTransport, ReqwestAwsTransport};
use crate::{
    config::{Clock, SystemClock},
    error::BedrockError,
    profile::{
        AwsEnv, AwsIniFile, ProcessAwsEnv, check_aws_files_are_readable, is_aws_profile_selected,
        is_ec2_metadata_disabled, load_aws_profile_with_env, resolve_aws_profile_with_env,
        resolve_aws_region_with_env, should_load_aws_shared_config_with_env,
    },
    sigv4::AwsCredentials,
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
///
/// Clones share the cache and the locks.
#[derive(Clone)]
pub struct AwsCredentialChain {
    pub(super) env: Arc<dyn AwsEnv>,
    pub(super) transport: Arc<dyn AwsHttpTransport>,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) options: AwsCredentialChainOptions,
    pub(super) secret_redactor: Option<StreamingLiteralRedactor>,
    cache: Arc<Mutex<HashMap<CacheKey, ResolvedAwsCredentials>>>,
    locks: Arc<Mutex<HashMap<CacheKey, Arc<Mutex<()>>>>>,
    pub(super) sso_locks: Arc<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>>,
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
            secret_redactor: None,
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
        self.protect_credentials(&resolved.credentials)?;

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

        // 5. EC2 IMDSv2 (honors AWS_EC2_METADATA_DISABLED=true inside read_imds_credentials).
        if let Some(creds) = self.read_imds_credentials().await? {
            return Ok(creds);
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
        let resolved = self
            .resolve_profile_entry(
                profile,
                region,
                loaded.credentials_ini.as_ref(),
                loaded.config_ini.as_ref(),
                &mut visited,
            )
            .await?;
        // The next source can belong to another account. Do not go on to it because the file with
        // the chosen profile is broken.
        if resolved.is_none() && is_aws_profile_selected(explicit_profile, self.env.as_ref()) {
            check_aws_files_are_readable(self.env.as_ref())?;
        }
        Ok(resolved)
    }

    /// Credentials from the static keys of a profile.
    fn static_profile_credentials(
        &self,
        profile: &str,
        merged: &BTreeMap<String, String>,
    ) -> Option<ResolvedAwsCredentials> {
        let access_key_id = non_empty(merged, "aws_access_key_id")?;
        let secret_access_key = non_empty(merged, "aws_secret_access_key")?;
        let session_token = non_empty(merged, "aws_session_token").map(ToOwned::to_owned);
        // Cap TTL at 5 minutes when an aws_session_token is present so rotations by
        // aws-vault / saml2aws are picked up automatically.
        let expires_at_unix_ms = session_token.is_some().then(|| {
            self.clock
                .now_unix_ms()
                .saturating_add(self.options.file_session_ttl_ms)
        });
        Some(ResolvedAwsCredentials {
            credentials: AwsCredentials::new(access_key_id, secret_access_key, session_token),
            expires_at_unix_ms,
            source: format!("profile:{profile}(static)"),
        })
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
                            if is_ec2_metadata_disabled(self.env.as_ref()) {
                                return Err(BedrockError::CredentialResolution(format!(
                                    "AWS profile `{profile}` specifies `credential_source = Ec2InstanceMetadata`, but EC2 instance metadata is disabled via AWS_EC2_METADATA_DISABLED"
                                )));
                            }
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
                } else if let Some(own_keys) = non_empty(&merged, "source_profile")
                    .filter(|source| *source == profile)
                    .and_then(|_| self.static_profile_credentials(profile, &merged))
                {
                    // A profile may use its own static keys to assume its role.
                    own_keys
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
            if let Some(creds) = self.static_profile_credentials(profile, &merged) {
                return Ok(Some(creds));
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
