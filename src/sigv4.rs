//! Pure-Rust AWS Signature Version 4 (`AWS4-HMAC-SHA256`) signer and brokered
//! [`AwsSigningBroker`] / [`ScopedAwsCredentialBroker`] boundary (RFC-0001 v5 §4.3, R19, B5).
//!
//! # Security Guarantees
//! - Raw AWS credentials (`access_key_id`, `secret_access_key`, optional `session_token`)
//!   NEVER live in [`crate::BedrockConfig`], logs, or error strings.
//! - [`AwsCredentials`], [`AwsBrokerSecretEntry`], and [`ScopedAwsCredentialBroker`] all
//!   implement redacted [`std::fmt::Debug`] so secret material cannot be printed.
//! - Enforces upstream `SIGNER_OWNED_HEADERS` (`host`, `x-amz-date`, `x-amz-content-sha256`,
//!   `x-amz-security-token`) and `BEDROCK_RESERVED_HEADERS` (`content-type`, `accept`,
//!   `authorization`, `content-length`) stripping before signing so caller headers can
//!   NEVER corrupt signatures.
//! - Delegates outbound HTTP through [`oms_sdk::HttpCredentialBroker`] /
//!   [`oms_security_runtime::ScopedHttpCredentialBroker`] enforcing live epoch fencing,
//!   origin/path allow-lists, and [`oms_contracts::RedirectPolicy::DenyAll`].

mod broker_request;
mod scoped_broker;
mod secret_scrubbing;
mod signature;
mod signing_broker;

pub(crate) use broker_request::{
    authorize_bounds, authorize_request, canonical_targets, scrub_sdk_error, sign_broker_request,
};
pub use scoped_broker::{AwsBrokerSecretEntry, ScopedAwsCredentialBroker};
pub(crate) use secret_scrubbing::scrub_aws_credentials;
pub use secret_scrubbing::scrub_aws_secrets_in_text;
pub use signature::{
    AWS4_ALGORITHM, AWS4_REQUEST_TERMINATOR, AwsCredentials, BEDROCK_RESERVED_HEADERS,
    BEDROCK_SERVICE_NAME, SIGNER_OWNED_HEADERS, SigV4SignRequest, SigV4SignedHeaders,
    UNSIGNABLE_HEADERS, canonical_query, canonical_uri, derive_signing_key, encode_rfc3986,
    format_amz_date, hmac_sha256, is_bedrock_reserved_header, is_signer_owned_header,
    is_unsignable_header, sanitize_bedrock_caller_headers, sha256_hex, sign_request,
};
pub use signing_broker::{AwsSignedHttpRequest, AwsSigningBroker};
