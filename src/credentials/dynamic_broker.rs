//! `SigV4` signing broker that resolves its credentials through [`AwsCredentialChain`].

use std::{
    fmt,
    sync::{Arc, PoisonError, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{CredentialScope, HttpBrokerRequest, HttpBrokerResponse, SecretHandleId};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use oms_security_runtime::{CredentialBounds, LiveEpochFence, ScopedHttpCredentialBroker};

use super::chain::AwsCredentialChain;
use crate::{
    profile::resolve_aws_profile_with_env,
    sigv4::{
        AwsCredentials, AwsSignedHttpRequest, AwsSigningBroker, authorize_bounds,
        authorize_request, canonical_targets, scrub_aws_credentials, scrub_aws_secrets_in_text,
        scrub_sdk_error, sign_broker_request,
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
        let allowed_origins = canonical_targets(&allowed_origins, &allowed_path_prefixes)?;
        Ok(Self {
            chain,
            http_broker,
            epochs,
            allowed_handle,
            profile,
            allowed_origins,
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
        scrub_aws_secrets_in_text(&scrub_aws_credentials([creds], text))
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

        let url = authorize_request(
            &req,
            &self.allowed_origins,
            &self.allowed_path_prefixes,
            &self.bounds,
        )?;

        let credentials = self
            .chain
            .resolve(self.profile.as_deref(), Some(&req.region))
            .await?
            .credentials;
        // The lookup can wait for a server. Permissions may have ended in the meantime.
        self.epochs
            .validate(req.lease_epoch, req.policy_epoch, req.capability_epoch)?;
        authorize_bounds(&req, &self.bounds)?;
        let broker_req = sign_broker_request(req, &url, &credentials).map_err(|error| {
            SdkError::Internal(Self::scrub_with_creds(&credentials, &error.to_string()))
        })?;
        self.remember_signing_credentials(&credentials);
        Ok((broker_req, credentials))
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
            .map_err(|error| scrub_sdk_error(error, |text| Self::scrub_with_creds(&creds, text)))
    }

    async fn sign_and_execute_stream(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let (broker_req, creds) = self.prepare_signed_broker_request(req).await?;
        self.http_broker
            .execute_http_stream(broker_req)
            .await
            .map_err(|error| scrub_sdk_error(error, |text| Self::scrub_with_creds(&creds, text)))
    }

    async fn invalidate_credentials(&self, secret_handle: &SecretHandleId, region: &str) -> bool {
        if *secret_handle != self.allowed_handle {
            return false;
        }
        let target_profile =
            resolve_aws_profile_with_env(self.profile.as_deref(), self.chain.env.as_ref());
        self.chain
            .invalidate(Some(&target_profile), Some(region))
            .await;
        // Another turn that was refused at the same time may have emptied the cache already. This
        // turn was signed with the old credentials too, so it needs its retry all the same.
        true
    }

    fn scrub_upstream_text(&self, text: &str) -> String {
        let recent = self
            .signed_with
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        scrub_aws_credentials(recent.iter(), text)
    }
}
