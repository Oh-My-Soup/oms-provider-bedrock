//! `SigV4` signing broker that resolves its credentials through [`AwsCredentialChain`].

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, PoisonError, RwLock},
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

use super::chain::AwsCredentialChain;
use crate::{
    profile::resolve_aws_profile_with_env,
    sigv4::{
        AwsCredentials, AwsSignedHttpRequest, AwsSigningBroker, SIGNER_OWNED_HEADERS,
        SigV4SignRequest, scrub_aws_credentials, scrub_aws_secrets_in_text, sign_request,
        wire_host_header,
    },
};

/// Dynamic brokered AWS `SigV4` signer backed by [`AwsCredentialChain`].
///
/// Enforces:
/// - [`LiveEpochFence`] validation on every outbound call
/// - Origin & path-prefix allow-listing per opaque [`SecretHandleId`]
/// - Provider instance, account, method and expiry limits ([`CredentialBounds`]), and no redirects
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
    bounds: CredentialBounds,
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
            .field("bounds", &self.bounds)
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
            bounds: CredentialBounds::default(),
            signed_with: RwLock::new(Vec::new()),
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
        self.bounds.authorize(
            &req.secret_handle,
            req.credential_scope.as_ref(),
            &req.method,
            &RedirectPolicy::DenyAll,
        )?;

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
            credential_scope: req.credential_scope,
            redirect_policy: RedirectPolicy::DenyAll,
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
