//! Pure-Rust 5-tier AWS credential resolution chain and [`DynamicAwsCredentialBroker`].
//!
//! # Resolution Precedence (matches AWS SDK & upstream `aws-credentials.ts`)
//! 1. Static environment credentials (`AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY` [+ `AWS_SESSION_TOKEN`])
//! 2. Web Identity / EKS IRSA (`AWS_WEB_IDENTITY_TOKEN_FILE` + `AWS_ROLE_ARN` -> STS `AssumeRoleWithWebIdentity`)
//! 3. Shared profile (`~/.aws/credentials` overlaid on `~/.aws/config`):
//!    - Static profile keys (with 5-minute TTL cap when `aws_session_token` is present so
//!      `aws-vault` / `saml2aws` rotations are picked up promptly)
//!    - AWS SSO / IAM Identity Center (legacy `sso_start_url` & modern `sso_session`, SHA-1
//!      cache lookup, transparent OIDC `refresh_token` exchange with atomic `0o600` cache write-back)
//!    - `role_arn` chaining (cycle-guarded recursive `source_profile`, `web_identity_token_file`,
//!      `credential_source` in `Environment|EcsContainer|Ec2InstanceMetadata`, `external_id`,
//!      `duration_seconds`, clear error on non-interactive `mfa_serial`, `SigV4` STS `AssumeRole`)
//!    - `credential_process` (split like botocore does on this system, direct exec without shell,
//!      explicitly gated by `allow_credential_process`)
//! 4. ECS / Container credentials (`AWS_CONTAINER_CREDENTIALS_RELATIVE_URI` or HTTPS/loopback/metadata
//!    `AWS_CONTAINER_CREDENTIALS_FULL_URI` + `AWS_CONTAINER_AUTHORIZATION_TOKEN[_FILE]`)
//! 5. EC2 `IMDSv2` (`PUT /latest/api/token` + role credentials, respecting `AWS_EC2_METADATA_DISABLED=true`,
//!    IPv4 `169.254.169.254` and IPv6 `[fd00:ec2::254]`, 1s bounded timeout).
//!
//! # Security Guarantees
//! - `#![forbid(unsafe_code)]`
//! - Redacted `Debug` on all credential & broker structs
//! - Every resolved secret key and token is registered with the session redactor before its first
//!   use ([`AwsCredentialChain::with_secret_redactor`])
//! - Single-flight per-`(profile, region, load_shared_config)` coalescing with 60s expiry skew
//! - `RedirectPolicy::DenyAll` & `LiveEpochFence` enforcement inside [`DynamicAwsCredentialBroker`]
//! - Explicit [`crate::AwsSigningBroker::invalidate_credentials`] hook so 401/403 responses refresh once.

mod chain;
mod credential_process;
mod dynamic_broker;
mod http_transport;
mod instance_metadata;
mod iso8601;
mod secret_protection;
mod sso;
mod sts;

pub use chain::{
    AwsCredentialChain, AwsCredentialChainOptions, DEFAULT_CREDENTIAL_PROCESS_TIMEOUT_MS,
    DEFAULT_EXPIRY_SKEW_MS, DEFAULT_IMDS_TIMEOUT_MS, DEFAULT_STS_TIMEOUT_MS,
    FILE_SESSION_CREDS_TTL_MS, ResolvedAwsCredentials,
};
pub use credential_process::{parse_posix_command, parse_windows_command};
pub use dynamic_broker::DynamicAwsCredentialBroker;
pub use http_transport::{AwsHttpRequest, AwsHttpResponse, AwsHttpTransport, ReqwestAwsTransport};
pub use iso8601::parse_iso8601_utc_ms;
pub use sts::{extract_xml_tag, sts_endpoint_url};
