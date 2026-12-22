//! AWS SSO / IAM Identity Center credentials, OIDC token refresh and the SSO token cache.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};
use sha1::{Digest as _, Sha1};
use tokio::sync::Mutex;

use super::{
    chain::{AwsCredentialChain, ResolvedAwsCredentials},
    http_transport::AwsHttpRequest,
    iso8601::{format_iso8601_utc, parse_iso8601_utc_ms},
};
use crate::{
    error::{BedrockError, upstream_body_excerpt},
    profile::aws_shared_file_paths_with_env,
    sigv4::{AwsCredentials, encode_rfc3986},
};

impl AwsCredentialChain {
    pub(super) async fn resolve_sso_credentials(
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
                    self.protect_secret("aws_sso_refresh_token", rt)?;
                    self.protect_secret("aws_sso_client_secret", csec)?;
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
                    if let Some(new_rt) = refreshed.get("refreshToken").and_then(Value::as_str) {
                        self.protect_secret("aws_sso_refresh_token", new_rt)?;
                    }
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
        self.protect_secret("aws_sso_access_token", &bearer)?;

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
