//! Interface of the host broker that signs AWS requests (RFC-0001 v5 §4.3, R19, B5).

use std::collections::BTreeMap;

use async_trait::async_trait;
use oms_contracts::{
    CapabilityEpoch, CredentialScope, HttpBrokerResponse, LeaseEpoch, PolicyEpoch, RedirectPolicy,
    SecretHandleId,
};
use oms_sdk::{HttpBrokerStreamResponse, SdkError};
use url::Url;

/// Outbound HTTP request signed and executed by an [`AwsSigningBroker`] using only
/// an opaque [`SecretHandleId`] (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwsSignedHttpRequest {
    pub method: String,
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
    pub secret_handle: SecretHandleId,
    /// Provider instance and account that the request acts for.
    pub credential_scope: Option<CredentialScope>,
    pub region: String,
    pub service: String,
    pub timestamp_unix_secs: u64,
    /// Widest redirect policy the caller accepts. The brokers of this crate follow no redirect,
    /// because a signature is valid for one method, host and path only.
    pub redirect_policy: RedirectPolicy,
    pub timeout_ms: u64,
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

/// Host security broker that signs outbound AWS requests with `SigV4` at the
/// transport boundary so raw AWS secret keys never cross into provider modules.
#[async_trait]
pub trait AwsSigningBroker: Send + Sync {
    async fn sign_and_execute(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<HttpBrokerResponse, SdkError>;

    /// Sign and execute an outbound AWS request returning incremental body chunks.
    ///
    /// Default implementation delegates to [`Self::sign_and_execute`] for backwards compatibility.
    async fn sign_and_execute_stream(
        &self,
        req: AwsSignedHttpRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let resp = self.sign_and_execute(req).await?;
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        if !resp.body.is_empty() {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "`rx` is still held here, so the send cannot fail"
            )]
            let _ = tx.send(Ok(resp.body)).await;
        }
        Ok(HttpBrokerStreamResponse {
            status: resp.status,
            headers: resp.headers,
            final_url: resp.final_url,
            redirect_count: resp.redirect_count,
            chunks: rx,
        })
    }

    /// Forget cached AWS credentials after AWS refused them (HTTP 401/403).
    ///
    /// Returns `true` if the broker looks the credentials up again for the next request, so that
    /// one retry is worthwhile. Brokers with fixed credentials return `false`.
    async fn invalidate_credentials(&self, _secret_handle: &SecretHandleId, _region: &str) -> bool {
        false
    }

    /// Replace the secret keys and session tokens this broker signs with in upstream error text.
    ///
    /// The default returns `text` unchanged. Brokers that hold credentials should override it,
    /// because a secret access key has no recognizable pattern.
    fn scrub_upstream_text(&self, text: &str) -> String {
        text.to_owned()
    }
}

/// `Host` header that the HTTP transport sends for `url`.
pub(crate) fn wire_host_header(url: &Url) -> Result<String, SdkError> {
    let host = url
        .host_str()
        .ok_or_else(|| SdkError::InvalidArgument("URL is missing a host".to_owned()))?;
    match url.port() {
        Some(port) => Ok(format!("{host}:{port}")),
        None => Ok(host.to_owned()),
    }
}
