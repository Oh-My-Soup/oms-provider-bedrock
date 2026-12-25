//! Pure-Rust AWS shared configuration (`~/.aws/config`) and credentials
//! (`~/.aws/credentials`) INI parser, profile/region precedence, and recursive
//! credential-source availability probing.
//!
//! Mirrors upstream `oh-my-soup/packages/ai/src/utils/aws-profile.ts` with
//! `#![forbid(unsafe_code)]` and an injectable [`AwsEnv`] trait so tests run
//! deterministically in parallel without mutating global process environment
//! variables.

use std::{
    collections::{BTreeMap, HashSet},
    io::ErrorKind,
    path::{Path, PathBuf},
};

use crate::error::BedrockError;

/// Parsed AWS INI file: normalized section name -> key/value pairs.
///
/// Section normalization:
/// - `[profile foo]` -> `"foo"`
/// - `[sso-session bar]` -> `"sso-session:bar"`
/// - `[default]` -> `"default"`
pub type AwsIniFile = BTreeMap<String, BTreeMap<String, String>>;

/// Abstraction over environment variables and home directory lookup.
pub trait AwsEnv: Send + Sync {
    /// Read a trimmed, non-empty environment variable value.
    fn get(&self, key: &str) -> Option<String>;

    /// Resolve the user's home directory (`$HOME` on Unix, `%USERPROFILE%` on Windows).
    fn home_dir(&self) -> Option<PathBuf>;
}

/// Live process environment implementation of [`AwsEnv`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessAwsEnv;

impl AwsEnv for ProcessAwsEnv {
    fn get(&self, key: &str) -> Option<String> {
        std::env::var(key)
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    }

    fn home_dir(&self) -> Option<PathBuf> {
        std::env::var_os("HOME")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("USERPROFILE")
                    .filter(|value| !value.is_empty())
                    .map(PathBuf::from)
            })
    }
}

/// Deterministic in-memory [`AwsEnv`] for unit and integration testing.
#[derive(Debug, Clone, Default)]
pub struct MapAwsEnv {
    vars: BTreeMap<String, String>,
    home: Option<PathBuf>,
}

impl MapAwsEnv {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_home(mut self, home: impl Into<PathBuf>) -> Self {
        self.home = Some(home.into());
        self
    }

    pub fn with_var(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.vars.insert(key.into(), value.into());
        self
    }

    pub fn set_var(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.vars.insert(key.into(), value.into());
    }

    pub fn remove_var(&mut self, key: &str) {
        self.vars.remove(key);
    }
}

impl AwsEnv for MapAwsEnv {
    fn get(&self, key: &str) -> Option<String> {
        self.vars
            .get(key)
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    }

    fn home_dir(&self) -> Option<PathBuf> {
        self.home.clone()
    }
}

/// Resolved locations of AWS shared credentials, shared config, and SSO cache files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwsSharedFilePaths {
    pub credentials_path: PathBuf,
    pub config_path: PathBuf,
    pub sso_cache_dir: PathBuf,
}

/// Loaded AWS profile data with merged `config` + `credentials` keys (where
/// `credentials` wins over `config` on duplicate keys, matching the AWS SDK).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadedAwsProfile {
    pub profile_name: String,
    pub merged: BTreeMap<String, String>,
    pub credentials_ini: Option<AwsIniFile>,
    pub config_ini: Option<AwsIniFile>,
}

/// Parse an AWS INI file (`~/.aws/credentials` or `~/.aws/config`).
///
/// - Ignores blank lines and lines starting with `#` or `;`.
/// - Normalizes `[profile <name>]` to `<name>` and `[sso-session <name>]` to `sso-session:<name>`.
///   The AWS CLI puts quotes around such a name when it contains spaces.
/// - Skips the byte order mark that some Windows editors write.
/// - Splits key/value pairs on the first `=` so values containing `=`, `#`, or `;`
///   (such as base64 tokens, URLs, or `credential_process` commands) are preserved verbatim.
pub fn parse_aws_ini(text: &str) -> AwsIniFile {
    let mut out: AwsIniFile = BTreeMap::new();
    let mut current_section: Option<String> = None;

    for raw_line in text.trim_start_matches('\u{feff}').lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(header) = line
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
        {
            let header = header.trim();
            let name = if let Some(rest) = header.strip_prefix("profile ") {
                unquote(rest.trim()).to_owned()
            } else if let Some(rest) = header.strip_prefix("sso-session ") {
                format!("sso-session:{}", unquote(rest.trim()))
            } else {
                header.to_owned()
            };
            if name.is_empty() {
                current_section = None;
                continue;
            }
            out.entry(name.clone()).or_default();
            current_section = Some(name);
            continue;
        }
        let Some(ref section_name) = current_section else {
            continue;
        };
        let Some((raw_k, raw_v)) = line.split_once('=') else {
            continue;
        };
        let key = raw_k.trim();
        if key.is_empty() {
            continue;
        }
        let val = raw_v.trim();
        if let Some(section) = out.get_mut(section_name) {
            section.insert(key.to_owned(), val.to_owned());
        }
    }

    out
}

fn unquote(name: &str) -> &str {
    ['"', '\'']
        .into_iter()
        .find_map(|quote| name.strip_prefix(quote)?.strip_suffix(quote))
        .unwrap_or(name)
}

fn read_aws_ini_sync(path: &Path) -> Option<AwsIniFile> {
    let content = std::fs::read_to_string(path).ok()?;
    Some(parse_aws_ini(&content))
}

/// Report a shared AWS file that exists but cannot be read.
pub(crate) fn check_aws_files_are_readable(env: &dyn AwsEnv) -> Result<(), BedrockError> {
    let paths = aws_shared_file_paths_with_env(env);
    for path in [paths.credentials_path, paths.config_path] {
        match std::fs::read_to_string(&path) {
            Err(error) if error.kind() != ErrorKind::NotFound => {
                return Err(BedrockError::CredentialResolution(format!(
                    "cannot read the AWS file `{}`: {error}",
                    path.display()
                )));
            }
            Ok(_) | Err(_) => {}
        }
    }
    Ok(())
}

fn expand_tilde(raw: &str, home: Option<&Path>) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home_dir) = home {
            return home_dir.join(rest);
        }
    } else if raw == "~" {
        if let Some(home_dir) = home {
            return home_dir.to_path_buf();
        }
    }
    PathBuf::from(raw)
}

/// Resolve the active AWS shared profile name using an explicit [`AwsEnv`].
///
/// Precedence: explicit argument -> `AWS_PROFILE` -> `AWS_DEFAULT_PROFILE` -> `"default"`.
pub fn resolve_aws_profile_with_env(explicit: Option<&str>, env: &dyn AwsEnv) -> String {
    if let Some(name) = explicit.map(str::trim).filter(|value| !value.is_empty()) {
        return name.to_owned();
    }
    env.get("AWS_PROFILE")
        .or_else(|| env.get("AWS_DEFAULT_PROFILE"))
        .unwrap_or_else(|| "default".to_owned())
}

/// Resolve the active AWS shared profile name from process environment variables.
pub fn resolve_aws_profile(explicit: Option<&str>) -> String {
    resolve_aws_profile_with_env(explicit, &ProcessAwsEnv)
}

/// Whether `AWS_EC2_METADATA_DISABLED` disables EC2 instance metadata (`IMDSv2`) access.
pub(crate) fn is_ec2_metadata_disabled(env: &dyn AwsEnv) -> bool {
    env.get("AWS_EC2_METADATA_DISABLED")
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
}

/// Whether the user named a profile, in the configuration or with `AWS_PROFILE` or
/// `AWS_DEFAULT_PROFILE`.
pub(crate) fn is_aws_profile_selected(explicit: Option<&str>, env: &dyn AwsEnv) -> bool {
    explicit.is_some_and(|value| !value.trim().is_empty())
        || env.get("AWS_PROFILE").is_some()
        || env.get("AWS_DEFAULT_PROFILE").is_some()
}

/// Whether `~/.aws/config` participates in profile and region resolution.
///
/// Explicit profile selection (`explicit` or `AWS_PROFILE`/`AWS_DEFAULT_PROFILE`)
/// always enables shared config; the implicit `default` profile honors
/// `AWS_SDK_LOAD_CONFIG` (`1` / `true`), matching AWS SDK v2/v3 and upstream `aws-profile.ts`.
pub fn should_load_aws_shared_config_with_env(explicit: Option<&str>, env: &dyn AwsEnv) -> bool {
    if is_aws_profile_selected(explicit, env) {
        return true;
    }
    matches!(
        env.get("AWS_SDK_LOAD_CONFIG")
            .as_deref()
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true")
    )
}

/// Process-environment wrapper around [`should_load_aws_shared_config_with_env`].
pub fn should_load_aws_shared_config(explicit: Option<&str>) -> bool {
    should_load_aws_shared_config_with_env(explicit, &ProcessAwsEnv)
}

/// Resolve AWS shared credentials, config, and SSO cache paths honoring env overrides.
pub fn aws_shared_file_paths_with_env(env: &dyn AwsEnv) -> AwsSharedFilePaths {
    let home = env.home_dir();
    let aws_dir = home
        .clone()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".aws");

    let credentials_path = env.get("AWS_SHARED_CREDENTIALS_FILE").map_or_else(
        || aws_dir.join("credentials"),
        |path| expand_tilde(&path, home.as_deref()),
    );

    let config_path = env.get("AWS_CONFIG_FILE").map_or_else(
        || aws_dir.join("config"),
        |path| expand_tilde(&path, home.as_deref()),
    );

    let sso_cache_dir = env.get("AWS_SSO_CACHE_DIR").map_or_else(
        || aws_dir.join("sso").join("cache"),
        |path| expand_tilde(&path, home.as_deref()),
    );

    AwsSharedFilePaths {
        credentials_path,
        config_path,
        sso_cache_dir,
    }
}

/// Process-environment wrapper around [`aws_shared_file_paths_with_env`].
pub fn aws_shared_file_paths() -> AwsSharedFilePaths {
    aws_shared_file_paths_with_env(&ProcessAwsEnv)
}

/// Load merged profile settings from `~/.aws/credentials` and (when enabled) `~/.aws/config`.
pub fn load_aws_profile_with_env(
    explicit_profile: Option<&str>,
    env: &dyn AwsEnv,
) -> LoadedAwsProfile {
    let profile_name = resolve_aws_profile_with_env(explicit_profile, env);
    let paths = aws_shared_file_paths_with_env(env);
    let credentials_ini = read_aws_ini_sync(&paths.credentials_path);
    let config_ini = if should_load_aws_shared_config_with_env(explicit_profile, env) {
        read_aws_ini_sync(&paths.config_path)
    } else {
        None
    };

    let mut merged = BTreeMap::new();
    if let Some(cfg_sec) = config_ini.as_ref().and_then(|ini| ini.get(&profile_name)) {
        merged.extend(cfg_sec.clone());
    }
    if let Some(cred_sec) = credentials_ini
        .as_ref()
        .and_then(|ini| ini.get(&profile_name))
    {
        merged.extend(cred_sec.clone());
    }

    LoadedAwsProfile {
        profile_name,
        merged,
        credentials_ini,
        config_ini,
    }
}

/// Resolve the `region` field configured on the active shared-config profile.
pub fn resolve_aws_profile_region_with_env(
    explicit_profile: Option<&str>,
    env: &dyn AwsEnv,
) -> Option<String> {
    if !should_load_aws_shared_config_with_env(explicit_profile, env) {
        return None;
    }
    let profile_name = resolve_aws_profile_with_env(explicit_profile, env);
    let paths = aws_shared_file_paths_with_env(env);
    let ini = read_aws_ini_sync(&paths.config_path)?;
    ini.get(&profile_name)
        .and_then(|sec| sec.get("region"))
        .map(|region| region.trim().to_owned())
        .filter(|region| !region.is_empty())
}

/// Process-environment wrapper around [`resolve_aws_profile_region_with_env`].
pub fn resolve_aws_profile_region(explicit_profile: Option<&str>) -> Option<String> {
    resolve_aws_profile_region_with_env(explicit_profile, &ProcessAwsEnv)
}

/// Resolve the ambient AWS region (`AWS_REGION` -> `AWS_DEFAULT_REGION` -> profile `region`).
pub fn resolve_aws_ambient_region_with_env(
    explicit_profile: Option<&str>,
    env: &dyn AwsEnv,
) -> Option<String> {
    env.get("AWS_REGION")
        .or_else(|| env.get("AWS_DEFAULT_REGION"))
        .or_else(|| resolve_aws_profile_region_with_env(explicit_profile, env))
}

/// Process-environment wrapper around [`resolve_aws_ambient_region_with_env`].
pub fn resolve_aws_ambient_region(explicit_profile: Option<&str>) -> Option<String> {
    resolve_aws_ambient_region_with_env(explicit_profile, &ProcessAwsEnv)
}

/// Resolve AWS region precedence: explicit -> ambient (`AWS_REGION`/`AWS_DEFAULT_REGION`/profile) -> `"us-east-1"`.
pub fn resolve_aws_region_with_env(
    explicit_region: Option<&str>,
    explicit_profile: Option<&str>,
    env: &dyn AwsEnv,
) -> String {
    if let Some(region) = explicit_region
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return region.to_owned();
    }
    resolve_aws_ambient_region_with_env(explicit_profile, env)
        .unwrap_or_else(|| crate::config::DEFAULT_BEDROCK_REGION.to_owned())
}

/// Process-environment wrapper around [`resolve_aws_region_with_env`].
pub fn resolve_aws_region(explicit_region: Option<&str>, explicit_profile: Option<&str>) -> String {
    resolve_aws_region_with_env(explicit_region, explicit_profile, &ProcessAwsEnv)
}

/// Options aligning [`has_configured_aws_profile_with_options`] with
/// [`crate::credentials::AwsCredentialChainOptions`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AwsProfileProbeOptions {
    /// Whether `credential_process` counts as a usable credential source.
    /// Defaults to `false`, matching [`crate::credentials::AwsCredentialChainOptions::default`].
    pub allow_credential_process: bool,
}

impl AwsProfileProbeOptions {
    pub const fn with_allow_credential_process(mut self, allow: bool) -> Self {
        self.allow_credential_process = allow;
        self
    }
}

/// Probe whether the selected AWS shared profile terminates in a usable credential source
/// using explicit [`AwsProfileProbeOptions`] and [`AwsEnv`].
///
/// Mirrors [`crate::credentials::AwsCredentialChain`]'s exact per-profile dispatch:
/// - `role_arn` chaining: rejects `mfa_serial` FIRST (matching non-interactive resolver),
///   then checks `web_identity_token_file`, `credential_source`, or cycle-guarded `source_profile`.
/// - Static keys (`aws_access_key_id` + `aws_secret_access_key`)
/// - Legacy SSO (`sso_start_url` + `sso_region` + `sso_account_id` + `sso_role_name`)
///   or modern SSO (`sso_session` -> `[sso-session <name>]`)
/// - `credential_process` ONLY when `options.allow_credential_process == true`.
pub fn has_configured_aws_profile_with_options(
    explicit_profile: Option<&str>,
    options: AwsProfileProbeOptions,
    env: &dyn AwsEnv,
) -> bool {
    let loaded = load_aws_profile_with_env(explicit_profile, env);
    let mut seen = HashSet::new();
    profile_has_credential_source(
        &loaded.profile_name,
        loaded.credentials_ini.as_ref(),
        loaded.config_ini.as_ref(),
        options,
        env,
        &mut seen,
    )
}

/// Probe whether the selected AWS shared profile terminates in a usable credential source
/// (with default probe options: `allow_credential_process = false`).
pub fn has_configured_aws_profile_with_env(
    explicit_profile: Option<&str>,
    env: &dyn AwsEnv,
) -> bool {
    has_configured_aws_profile_with_options(
        explicit_profile,
        AwsProfileProbeOptions::default(),
        env,
    )
}

/// Process-environment wrapper around [`has_configured_aws_profile_with_env`].
pub fn has_configured_aws_profile(explicit_profile: Option<&str>) -> bool {
    has_configured_aws_profile_with_env(explicit_profile, &ProcessAwsEnv)
}

fn non_empty_field<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    map.get(key)
        .map(String::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn has_static_keys(profile: &BTreeMap<String, String>) -> bool {
    non_empty_field(profile, "aws_access_key_id").is_some()
        && non_empty_field(profile, "aws_secret_access_key").is_some()
}

fn profile_has_credential_source(
    profile: &str,
    credentials_ini: Option<&AwsIniFile>,
    config_ini: Option<&AwsIniFile>,
    options: AwsProfileProbeOptions,
    env: &dyn AwsEnv,
    seen: &mut HashSet<String>,
) -> bool {
    if !seen.insert(profile.to_owned()) {
        return false;
    }

    let mut merged = BTreeMap::new();
    if let Some(sec) = config_ini.and_then(|ini| ini.get(profile)) {
        merged.extend(sec.clone());
    }
    if let Some(sec) = credentials_ini.and_then(|ini| ini.get(profile)) {
        merged.extend(sec.clone());
    }

    if non_empty_field(&merged, "role_arn").is_some() {
        // Match AwsCredentialChain::resolve_profile_entry: reject mfa_serial BEFORE web_identity_token_file.
        if non_empty_field(&merged, "mfa_serial").is_some() {
            return false;
        }
        if non_empty_field(&merged, "web_identity_token_file").is_some() {
            return true;
        }
        if let Some(src) = non_empty_field(&merged, "credential_source") {
            return match src {
                "Environment" => {
                    env.get("AWS_ACCESS_KEY_ID").is_some()
                        && env.get("AWS_SECRET_ACCESS_KEY").is_some()
                }
                "EcsContainer" => {
                    env.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI").is_some()
                        || env.get("AWS_CONTAINER_CREDENTIALS_FULL_URI").is_some()
                }
                "Ec2InstanceMetadata" => !is_ec2_metadata_disabled(env),
                _ => false,
            };
        }
        if let Some(source_profile) = non_empty_field(&merged, "source_profile") {
            if source_profile == profile {
                return has_static_keys(&merged);
            }
            return profile_has_credential_source(
                source_profile,
                credentials_ini,
                config_ini,
                options,
                env,
                seen,
            );
        }
        return false;
    }

    if has_static_keys(&merged) {
        return true;
    }

    if let (Some(_), Some(_)) = (
        non_empty_field(&merged, "sso_account_id"),
        non_empty_field(&merged, "sso_role_name"),
    ) {
        if non_empty_field(&merged, "sso_start_url").is_some()
            && non_empty_field(&merged, "sso_region").is_some()
        {
            return true;
        }

        if let Some(session_name) = non_empty_field(&merged, "sso_session") {
            let session_key = format!("sso-session:{session_name}");
            if let Some(session) = config_ini.and_then(|ini| ini.get(&session_key)) {
                return non_empty_field(session, "sso_start_url").is_some()
                    && non_empty_field(session, "sso_region").is_some();
            }
        }
    }

    options.allow_credential_process && non_empty_field(&merged, "credential_process").is_some()
}
