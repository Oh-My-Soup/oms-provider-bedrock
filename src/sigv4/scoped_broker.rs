//! `SigV4` signing broker with registered credentials.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{CredentialScope, HttpBrokerRequest, HttpBrokerResponse, SecretHandleId};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use oms_security_runtime::{CredentialBounds, LiveEpochFence, ScopedHttpCredentialBroker};

use super::{
    broker_request::{authorize_request, canonical_targets, scrub_sdk_error, sign_broker_request},
    secret_scrubbing::scrub_aws_credentials,
    signature::AwsCredentials,
    signing_broker::{AwsSignedHttpRequest, AwsSigningBroker},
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
        Ok(Self {
            handle,
            credentials,
            allowed_origins: canonical_targets(&allowed_origins, &allowed_path_prefixes)?,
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
/// [`HttpCredentialBroker`] with [`oms_contracts::RedirectPolicy::DenyAll`].
pub struct ScopedAwsCredentialBroker {
    http_broker: Arc<dyn HttpCredentialBroker>,
    epochs: LiveEpochFence,
    secrets: Arc<RwLock<BTreeMap<SecretHandleId, AwsBrokerSecretEntry>>>,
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
            secrets: Arc::new(RwLock::new(BTreeMap::new())),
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
        scrub_aws_credentials(guard.values().map(|entry| &entry.credentials), text)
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
        self.epochs
            .validate(req.lease_epoch, req.policy_epoch, req.capability_epoch)?;
        let entry = self.lookup(&req.secret_handle).ok_or_else(|| {
            SdkError::CapabilityDenied(format!(
                "unknown or revoked AWS secret handle '{}'",
                req.secret_handle
            ))
        })?;
        let url = authorize_request(
            &req,
            &entry.allowed_origins,
            &entry.allowed_path_prefixes,
            &entry.bounds,
        )?;
        sign_broker_request(req, &url, &entry.credentials)
            .map_err(|error| SdkError::Internal(self.scrub_diagnostic(&error.to_string())))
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
            .map_err(|error| scrub_sdk_error(error, |text| self.scrub_diagnostic(text)))
    }

    async fn sign_and_execute_stream(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let broker_req = self.prepare_signed_broker_request(req)?;
        self.http_broker
            .execute_http_stream(broker_req)
            .await
            .map_err(|error| scrub_sdk_error(error, |text| self.scrub_diagnostic(text)))
    }

    fn scrub_upstream_text(&self, text: &str) -> String {
        self.scrub_diagnostic(text)
    }
}
