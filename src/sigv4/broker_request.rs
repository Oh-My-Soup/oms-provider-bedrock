//! Authorization and signing of one request, for both signing brokers (RFC-0001 §4.3, R19, B5).

use std::collections::BTreeMap;

use oms_contracts::{HttpBrokerRequest, RedirectPolicy};
use oms_sdk::SdkError;
use oms_security_runtime::{
    CredentialBounds, canonical_origin, parse_canonical_origin, path_matches_prefixes,
};
use url::Url;

use super::{
    signature::{AwsCredentials, SIGNER_OWNED_HEADERS, SigV4SignRequest, sign_request},
    signing_broker::{AwsSignedHttpRequest, wire_host_header},
};
use crate::error::BedrockError;

/// Validate origins and path prefixes of a credential, and return the canonical origins.
pub(crate) fn canonical_targets(
    allowed_origins: &[String],
    allowed_path_prefixes: &[String],
) -> Result<Vec<String>, SdkError> {
    for prefix in allowed_path_prefixes {
        if !prefix.starts_with('/') {
            return Err(SdkError::InvalidArgument(format!(
                "allowed path prefix `{prefix}` must start with '/'"
            )));
        }
    }
    allowed_origins
        .iter()
        .map(|origin| parse_canonical_origin(origin))
        .collect()
}

/// Check that the credential behind `req.secret_handle` may sign `req`, and return its URL.
pub(crate) fn authorize_request(
    req: &AwsSignedHttpRequest,
    allowed_origins: &[String],
    allowed_path_prefixes: &[String],
    bounds: &CredentialBounds,
) -> Result<Url, SdkError> {
    let url = Url::parse(&req.url)
        .map_err(|err| SdkError::InvalidArgument(format!("invalid AWS URL: {err}")))?;
    let origin = canonical_origin(&url)?;
    let origin_allowed = allowed_origins
        .iter()
        .any(|allowed| parse_canonical_origin(allowed).is_ok_and(|canonical| canonical == origin));
    if !origin_allowed {
        return Err(SdkError::CapabilityDenied(format!(
            "AWS secret handle '{}' is not authorized for origin '{origin}'",
            req.secret_handle
        )));
    }
    if !path_matches_prefixes(url.path(), allowed_path_prefixes) {
        return Err(SdkError::CapabilityDenied(format!(
            "AWS secret handle '{}' is not authorized for path '{}' on origin '{origin}'",
            req.secret_handle,
            url.path(),
        )));
    }
    authorize_bounds(req, bounds)?;

    // Anti-smuggling: these two headers belong to the transport and to the signer.
    for name in req.headers.keys() {
        let lower = name.trim().to_ascii_lowercase();
        if lower == "host" || lower == "authorization" {
            return Err(SdkError::CapabilityDenied(format!(
                "caller-supplied '{lower}' header is forbidden on SigV4-signed requests"
            )));
        }
    }
    Ok(url)
}

/// Check the account, method and lifetime that the credential is bound to.
pub(crate) fn authorize_bounds(
    req: &AwsSignedHttpRequest,
    bounds: &CredentialBounds,
) -> Result<(), SdkError> {
    bounds.authorize(
        &req.secret_handle,
        req.credential_scope.as_ref(),
        &req.method,
        &RedirectPolicy::DenyAll,
    )
}

/// Sign an authorized request. The result follows no redirect, because a signature is valid for
/// one method, host and path only.
pub(crate) fn sign_broker_request(
    req: AwsSignedHttpRequest,
    url: &Url,
    credentials: &AwsCredentials,
) -> Result<HttpBrokerRequest, BedrockError> {
    // Strip signer-owned headers before signing so caller input can never break SigV4.
    let mut headers = BTreeMap::new();
    for (name, value) in req.headers {
        let lower = name.trim().to_ascii_lowercase();
        if !SIGNER_OWNED_HEADERS.contains(&lower.as_str()) {
            headers.insert(lower, value);
        }
    }

    let sign_params = SigV4SignRequest::new(
        &req.method,
        wire_host_header(url)?,
        url.path(),
        req.body,
        req.region,
        req.service,
        req.timestamp_unix_secs,
    )
    .with_query(url.query().map(ToOwned::to_owned))
    .with_headers(headers);
    let signed = sign_request(&sign_params, credentials)?;

    // `host` is left out, because the HTTP transport derives it from the URL.
    let mut headers = sign_params.headers;
    headers.insert("x-amz-date".to_owned(), signed.x_amz_date);
    headers.insert(
        "x-amz-content-sha256".to_owned(),
        signed.x_amz_content_sha256,
    );
    headers.insert("authorization".to_owned(), signed.authorization);
    if let Some(token) = signed.x_amz_security_token {
        headers.insert("x-amz-security-token".to_owned(), token);
    }

    Ok(HttpBrokerRequest {
        method: req.method,
        url: req.url,
        headers,
        body: sign_params.body,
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

/// Pass the text of `error` through `scrub`.
pub(crate) fn scrub_sdk_error(error: SdkError, scrub: impl Fn(&str) -> String) -> SdkError {
    match error {
        SdkError::CapabilityDenied(message) => SdkError::CapabilityDenied(scrub(&message)),
        SdkError::StaleEpoch(message) => SdkError::StaleEpoch(scrub(&message)),
        SdkError::InvalidArgument(message) => SdkError::InvalidArgument(scrub(&message)),
        SdkError::Internal(message) => SdkError::Internal(scrub(&message)),
        other => other,
    }
}
