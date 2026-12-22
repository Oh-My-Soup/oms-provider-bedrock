//! `SigV4` signing broker with registered credentials.

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, HttpBrokerResponse, RedirectPolicy, SecretHandleId,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use oms_security_runtime::{
    CredentialBounds, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    canonical_origin, parse_canonical_origin, path_matches_prefixes,
};
use url::Url;

use super::{
    signature::{AwsCredentials, SIGNER_OWNED_HEADERS, SigV4SignRequest, sign_request},
    signing_broker::{AwsSignedHttpRequest, AwsSigningBroker, wire_host_header},
};

/// Scoped AWS credential entry registered inside [`ScopedAwsCredentialBroker`].
///
/// Strictly redacts secret material in [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct AwsBrokerSecretEntry {
    pub handle: SecretHandleId,
    credentials: AwsCredentials,
    /// Canonical `scheme://host:port` origins authorized for this AWS secret handle.
    pub allowed_origins: Vec<String>,
    /// Allowed URL path prefixes on authorized origins (empty allows any path on allowed origins).
    pub allowed_path_prefixes: Vec<String>,
    /// Provider instance, account, methods and expiry that the credentials are bound to.
    pub bounds: CredentialBounds,
}

impl AwsBrokerSecretEntry {
    /// Construct and validate a scoped AWS credential entry.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "public signature that callers build against"
    )]
    pub fn new(
        handle: SecretHandleId,
        credentials: AwsCredentials,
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
            handle,
            credentials,
            allowed_origins: normalized_origins,
            allowed_path_prefixes,
            bounds: CredentialBounds::default(),
        })
    }

    /// Accept only requests that name this provider instance and account.
    pub fn with_credential_scope(mut self, scope: CredentialScope) -> Self {
        self.bounds.scope = Some(scope);
        self
    }

    /// Accept only these HTTP methods, given in upper case.
    pub fn with_allowed_methods<I, M>(mut self, methods: I) -> Self
    where
        I: IntoIterator<Item = M>,
        M: Into<String>,
    {
        self.bounds.allowed_methods = methods.into_iter().map(Into::into).collect();
        self
    }

    /// Refuse the credentials from this time on.
    pub fn with_expires_at_unix_ms(mut self, expires_at_unix_ms: u64) -> Self {
        self.bounds.expires_at_unix_ms = Some(expires_at_unix_ms);
        self
    }

    pub fn access_key_id(&self) -> &str {
        &self.credentials.access_key_id
    }
}

impl fmt::Debug for AwsBrokerSecretEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsBrokerSecretEntry")
            .field("handle", &self.handle)
            .field("credentials", &self.credentials)
            .field("allowed_origins", &self.allowed_origins)
            .field("allowed_path_prefixes", &self.allowed_path_prefixes)
            .field("bounds", &self.bounds)
            .finish()
    }
}

/// Scoped AWS `SigV4` Credential Broker holding AWS secrets strictly behind opaque
/// [`SecretHandleId`]s with redacted [`fmt::Debug`], enforcing live epoch fencing,
/// origin/path allow-lists and [`CredentialBounds`]. Requests go through an underlying
/// [`HttpCredentialBroker`] with [`RedirectPolicy::DenyAll`].
pub struct ScopedAwsCredentialBroker {
    http_broker: Arc<dyn HttpCredentialBroker>,
    epochs: LiveEpochFence,
    secrets: Arc<RwLock<HashMap<SecretHandleId, AwsBrokerSecretEntry>>>,
}

impl fmt::Debug for ScopedAwsCredentialBroker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.secrets.read().map_or_default(|guard| guard.len());
        f.debug_struct("ScopedAwsCredentialBroker")
            .field("epochs", &self.epochs)
            .field("registered_aws_handles", &count)
            .finish_non_exhaustive()
    }
}

impl ScopedAwsCredentialBroker {
    /// Construct a [`ScopedAwsCredentialBroker`] backed by an explicit [`HttpCredentialBroker`].
    pub fn new(epochs: LiveEpochFence, http_broker: Arc<dyn HttpCredentialBroker>) -> Self {
        Self {
            http_broker,
            epochs,
            secrets: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Convenience constructor creating an internal [`ScopedHttpCredentialBroker`]
    /// with implicit redirects disabled (`Policy::none()`) and `no_proxy()`.
    pub fn with_scoped_http_broker(epochs: LiveEpochFence) -> Result<Self, SdkError> {
        let http = ScopedHttpCredentialBroker::new(epochs.clone())?;
        Ok(Self::new(epochs, Arc::new(http)))
    }

    /// Register (or replace) a scoped AWS credential entry under its opaque [`SecretHandleId`].
    pub fn register_credentials(&self, entry: AwsBrokerSecretEntry) -> Result<(), SdkError> {
        let mut guard = self
            .secrets
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(entry.handle.clone(), entry);
        Ok(())
    }

    /// Revoke a registered AWS credential handle.
    pub fn revoke_credentials(&self, handle: &SecretHandleId) -> bool {
        let mut guard = self
            .secrets
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(handle).is_some()
    }

    /// Borrow the enforced [`LiveEpochFence`].
    pub fn epochs(&self) -> &LiveEpochFence {
        &self.epochs
    }

    /// Scrub registered AWS secret keys and session tokens from diagnostic text.
    pub fn scrub_diagnostic(&self, text: &str) -> String {
        let guard = self
            .secrets
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut protected = Vec::new();
        for entry in guard.values() {
            if !entry.credentials.secret_access_key.is_empty() {
                protected.push(ProtectedSecret::new(
                    format!("{}:secret", entry.handle),
                    entry.credentials.secret_access_key.as_bytes().to_vec(),
                    b"[REDACTED]".to_vec(),
                ));
            }
            if let Some(ref tok) = entry.credentials.session_token {
                if !tok.is_empty() {
                    protected.push(ProtectedSecret::new(
                        format!("{}:session", entry.handle),
                        tok.as_bytes().to_vec(),
                        b"[REDACTED]".to_vec(),
                    ));
                }
            }
        }
        if protected.is_empty() {
            return text.to_owned();
        }
        match oms_security_runtime::redact_whole(&protected, text.as_bytes()) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(_) => text.to_owned(),
        }
    }

    fn lookup(&self, handle: &SecretHandleId) -> Option<AwsBrokerSecretEntry> {
        let guard = self
            .secrets
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(handle).cloned()
    }

    fn prepare_signed_broker_request(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<HttpBrokerRequest, SdkError> {
        // 1. Validate live epoch fence BEFORE any URL parsing or signing.
        self.epochs
            .validate(req.lease_epoch, req.policy_epoch, req.capability_epoch)?;

        // 2. Parse URL and validate scheme + zero embedded userinfo.
        let parsed_url = Url::parse(&req.url).map_err(|err| {
            SdkError::InvalidArgument(self.scrub_diagnostic(&format!("invalid AWS URL: {err}")))
        })?;
        let origin = canonical_origin(&parsed_url)?;

        // 3. Look up AWS credentials by opaque handle and authorize destination origin/path.
        let entry = self.lookup(&req.secret_handle).ok_or_else(|| {
            SdkError::CapabilityDenied(format!(
                "unknown or revoked AWS secret handle '{}'",
                req.secret_handle
            ))
        })?;

        let origin_allowed = entry.allowed_origins.iter().any(|allowed| {
            parse_canonical_origin(allowed).is_ok_and(|canonical| canonical == origin)
        });
        if !origin_allowed {
            return Err(SdkError::CapabilityDenied(format!(
                "AWS secret handle '{}' is not authorized for origin '{}'",
                entry.handle, origin
            )));
        }
        if !path_matches_prefixes(parsed_url.path(), &entry.allowed_path_prefixes) {
            return Err(SdkError::CapabilityDenied(format!(
                "AWS secret handle '{}' is not authorized for path '{}' on origin '{}'",
                entry.handle,
                parsed_url.path(),
                origin
            )));
        }
        entry.bounds.authorize(
            &entry.handle,
            req.credential_scope.as_ref(),
            &req.method,
            &RedirectPolicy::DenyAll,
        )?;

        // 4. Anti-smuggling: reject caller-supplied `host` or `authorization` headers.
        for name in req.headers.keys() {
            let lower = name.trim().to_ascii_lowercase();
            if lower == "host" || lower == "authorization" {
                return Err(SdkError::CapabilityDenied(format!(
                    "caller-supplied '{lower}' header is forbidden on SigV4-signed requests"
                )));
            }
        }

        // 5. Strip signer-owned headers before signing so caller input can never break SigV4.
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

        let signed = sign_request(&sign_params, &entry.credentials)
            .map_err(|error| SdkError::Internal(self.scrub_diagnostic(&error.to_string())))?;

        // 6. Attach SigV4 headers (omitting `host`, which the HTTP transport derives from URL).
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

        Ok(HttpBrokerRequest {
            method: req.method,
            url: req.url,
            headers: wire_headers,
            body: req.body,
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            credential_scope: req.credential_scope,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: req.timeout_ms,
            lease_epoch: req.lease_epoch,
            policy_epoch: req.policy_epoch,
            capability_epoch: req.capability_epoch,
        })
    }

    fn scrub_sdk_error(&self, err: SdkError) -> SdkError {
        match err {
            SdkError::CapabilityDenied(message) => {
                SdkError::CapabilityDenied(self.scrub_diagnostic(&message))
            }
            SdkError::StaleEpoch(message) => SdkError::StaleEpoch(self.scrub_diagnostic(&message)),
            SdkError::InvalidArgument(message) => {
                SdkError::InvalidArgument(self.scrub_diagnostic(&message))
            }
            SdkError::Internal(message) => SdkError::Internal(self.scrub_diagnostic(&message)),
            other => other,
        }
    }
}

#[async_trait]
impl AwsSigningBroker for ScopedAwsCredentialBroker {
    async fn sign_and_execute(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<HttpBrokerResponse, SdkError> {
        let broker_req = self.prepare_signed_broker_request(req)?;
        self.http_broker
            .execute_http(broker_req)
            .await
            .map_err(|err| self.scrub_sdk_error(err))
    }

    async fn sign_and_execute_stream(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let broker_req = self.prepare_signed_broker_request(req)?;
        self.http_broker
            .execute_http_stream(broker_req)
            .await
            .map_err(|err| self.scrub_sdk_error(err))
    }

    fn scrub_upstream_text(&self, text: &str) -> String {
        self.scrub_diagnostic(text)
    }
}
