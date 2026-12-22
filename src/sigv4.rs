//! Pure-Rust AWS Signature Version 4 (`AWS4-HMAC-SHA256`) signer and brokered
//! [`AwsSigningBroker`] / [`ScopedAwsCredentialBroker`] boundary (RFC-0001 v5 §4.3, R19, B5).
//!
//! # Security Guarantees
//! - Raw AWS credentials (`access_key_id`, `secret_access_key`, optional `session_token`)
//!   NEVER live in [`crate::BedrockConfig`], logs, or error strings.
//! - [`AwsCredentials`], [`AwsBrokerSecretEntry`], and [`ScopedAwsCredentialBroker`] all
//!   implement redacted [`fmt::Debug`] so secret material cannot be printed.
//! - Enforces upstream `SIGNER_OWNED_HEADERS` (`host`, `x-amz-date`, `x-amz-content-sha256`,
//!   `x-amz-security-token`) and `BEDROCK_RESERVED_HEADERS` (`content-type`, `accept`,
//!   `authorization`, `content-length`) stripping before signing so caller headers can
//!   NEVER corrupt signatures.
//! - Delegates outbound HTTP through [`oms_sdk::HttpCredentialBroker`] /
//!   [`oms_security_runtime::ScopedHttpCredentialBroker`] enforcing live epoch fencing,
//!   origin/path allow-lists, and [`oms_contracts::RedirectPolicy::DenyAll`].

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use hmac::{Hmac, Mac};
use oms_contracts::{
    CapabilityEpoch, HttpBrokerRequest, HttpBrokerResponse, LeaseEpoch, PolicyEpoch,
    RedirectPolicy, SecretHandleId,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use oms_security_runtime::{
    LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker, canonical_origin,
    parse_canonical_origin,
};
use sha2::{Digest, Sha256};
use url::Url;

use crate::error::{BedrockError, scrub_literals};

/// AWS Signature V4 algorithm identifier.
pub const AWS4_ALGORITHM: &str = "AWS4-HMAC-SHA256";
/// AWS Signature V4 credential scope terminator.
pub const AWS4_REQUEST_TERMINATOR: &str = "aws4_request";
/// AWS service name for Amazon Bedrock Runtime `SigV4` signing.
pub const BEDROCK_SERVICE_NAME: &str = "bedrock";

/// Headers generated and owned exclusively by `SigV4`. Caller copies MUST be stripped
/// before signing so the signed values always match the wire headers.
pub const SIGNER_OWNED_HEADERS: &[&str] = &[
    "host",
    "x-amz-date",
    "x-amz-content-sha256",
    "x-amz-security-token",
];

/// Headers owned exclusively by the Bedrock HTTP transport layer.
pub const BEDROCK_RESERVED_HEADERS: &[&str] =
    &["content-type", "accept", "authorization", "content-length"];

/// Headers excluded from `SigV4` canonical headers (matches `@smithy/signature-v4`
/// and upstream `aws-sigv4.ts`).
pub const UNSIGNABLE_HEADERS: &[&str] = &[
    "authorization",
    "cache-control",
    "connection",
    "expect",
    "from",
    "keep-alive",
    "max-forwards",
    "pragma",
    "referer",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "user-agent",
    "x-amzn-trace-id",
];

/// Returns `true` if `name` (case-insensitive) is owned by the `SigV4` signer.
pub fn is_signer_owned_header(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    SIGNER_OWNED_HEADERS.contains(&lower.as_str())
}

/// Returns `true` if `name` (case-insensitive) is reserved by the Bedrock transport layer.
pub fn is_bedrock_reserved_header(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    BEDROCK_RESERVED_HEADERS.contains(&lower.as_str())
}

/// Returns `true` if `name` (already lowercased) is excluded from `SigV4` signature calculation.
pub fn is_unsignable_header(lower_name: &str) -> bool {
    UNSIGNABLE_HEADERS.contains(&lower_name)
        || lower_name.starts_with("proxy-")
        || lower_name.starts_with("sec-")
}

/// Strip all `SIGNER_OWNED_HEADERS` and `BEDROCK_RESERVED_HEADERS` from caller-provided
/// headers (case-insensitively), normalizing kept keys to lowercase.
pub fn sanitize_bedrock_caller_headers(
    headers: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut sanitized = BTreeMap::new();
    for (name, value) in headers {
        let lower = name.trim().to_ascii_lowercase();
        if lower.is_empty()
            || SIGNER_OWNED_HEADERS.contains(&lower.as_str())
            || BEDROCK_RESERVED_HEADERS.contains(&lower.as_str())
        {
            continue;
        }
        sanitized.insert(lower, value.clone());
    }
    sanitized
}

/// Compute lowercase hex SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    hex::encode(digest)
}

/// Compute raw 32-byte HMAC-SHA256(key, data).
#[expect(
    clippy::expect_used,
    reason = "HMAC-SHA256 accepts keys of any length, so `new_from_slice` cannot fail"
)]
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    type HmacSha256 = Hmac<Sha256>;
    // HMAC-SHA256 accepts keys of any length; `new_from_slice` is infallible.
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC-SHA256 accepts any key size");
    mac.update(data);
    let result = mac.finalize().into_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(&result);
    out
}

/// Derive the AWS `SigV4` signing key via the HMAC-SHA256 chain:
/// `AWS4<secret> -> short_date -> region -> service -> aws4_request`.
pub fn derive_signing_key(
    secret_access_key: &str,
    short_date: &str,
    region: &str,
    service: &str,
) -> [u8; 32] {
    let mut initial_key = Vec::with_capacity(4 + secret_access_key.len());
    initial_key.extend_from_slice(b"AWS4");
    initial_key.extend_from_slice(secret_access_key.as_bytes());
    let k_date = hmac_sha256(&initial_key, short_date.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    hmac_sha256(&k_service, AWS4_REQUEST_TERMINATOR.as_bytes())
}

/// Format Unix epoch seconds into AWS `(long_date, short_date)`:
/// `("YYYYMMDDTHHMMSSZ", "YYYYMMDD")` in pure Rust UTC calendar math.
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "days <= u64::MAX / 86_400 fits i64; doe is in 0..=146_096 and yoe in 0..=399"
)]
pub fn format_amz_date(unix_secs: u64) -> (String, String) {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil_from_days algorithm (exact proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    let short_date = format!("{year:04}{month:02}{day:02}");
    let long_date = format!("{short_date}T{hour:02}{minute:02}{second:02}Z");
    (long_date, short_date)
}

/// RFC 3986 percent-encoding: leaves unreserved ASCII `[A-Za-z0-9._~-]` literal and
/// percent-encodes every other byte as uppercase `%XX`.
#[expect(
    clippy::indexing_slicing,
    reason = "both nibbles are below 16, the length of `HEX`"
)]
pub fn encode_rfc3986(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if matches!(
            byte,
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~'
        ) {
            out.push(byte as char);
        } else {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            out.push('%');
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0F) as usize] as char);
        }
    }
    out
}

fn percent_decode_component(raw: &str) -> Result<String, BedrockError> {
    let mut rest = raw.as_bytes();
    let mut decoded = Vec::with_capacity(rest.len());
    while let Some((&byte, tail)) = rest.split_first() {
        if byte == b'%' {
            let [high_digit, low_digit, remainder @ ..] = tail else {
                return Err(BedrockError::SigV4(format!(
                    "truncated percent-encoding in query component `{raw}`"
                )));
            };
            let hi = hex_nibble(*high_digit).ok_or_else(|| {
                BedrockError::SigV4(format!("invalid hex digit in percent-encoding of `{raw}`"))
            })?;
            let lo = hex_nibble(*low_digit).ok_or_else(|| {
                BedrockError::SigV4(format!("invalid hex digit in percent-encoding of `{raw}`"))
            })?;
            decoded.push((hi << 4) | lo);
            rest = remainder;
        } else {
            decoded.push(byte);
            rest = tail;
        }
    }
    String::from_utf8(decoded).map_err(|error| {
        BedrockError::SigV4(format!("invalid UTF-8 after percent-decoding: {error}"))
    })
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Canonicalize a request URI path per AWS `SigV4`: each `/`-delimited segment is
/// RFC 3986 percent-encoded while `/` separators stay literal.
pub fn canonical_uri(path: &str) -> String {
    if path.is_empty() {
        return "/".to_owned();
    }
    let normalized = if path.starts_with('/') {
        path.to_owned()
    } else {
        format!("/{path}")
    };
    normalized
        .split('/')
        .map(|seg| {
            if seg.is_empty() {
                String::new()
            } else {
                encode_rfc3986(seg)
            }
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Canonicalize a query string (without leading `?`) per AWS `SigV4`:
/// decode each raw parameter, RFC 3986 re-encode, then sort by `(encoded_name, encoded_value)`.
pub fn canonical_query(query: Option<&str>) -> Result<String, BedrockError> {
    let Some(query_text) = query else {
        return Ok(String::new());
    };
    if query_text.is_empty() {
        return Ok(String::new());
    }
    let mut pairs: Vec<(String, String)> = Vec::new();
    for part in query_text.split('&') {
        if part.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = part.split_once('=').unwrap_or((part, ""));
        let dec_k = percent_decode_component(raw_k)?;
        let dec_v = percent_decode_component(raw_v)?;
        pairs.push((encode_rfc3986(&dec_k), encode_rfc3986(&dec_v)));
    }
    pairs.sort();
    Ok(pairs
        .into_iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join("&"))
}

fn normalize_header_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_ws = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

/// AWS `SigV4` credentials held strictly inside [`ScopedAwsCredentialBroker`] (NEVER in
/// [`crate::BedrockConfig`]). Implements redacted [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct AwsCredentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
}

impl AwsCredentials {
    pub fn new(
        access_key_id: impl Into<String>,
        secret_access_key: impl Into<String>,
        session_token: Option<String>,
    ) -> Self {
        Self {
            access_key_id: access_key_id.into(),
            secret_access_key: secret_access_key.into(),
            session_token,
        }
    }
}

impl fmt::Debug for AwsCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsCredentials")
            .field("access_key_id", &self.access_key_id)
            .field("secret_access_key", &"<REDACTED>")
            .field("has_session_token", &self.session_token.is_some())
            .finish()
    }
}

/// Parameters for a single AWS `SigV4` signing computation.
#[derive(Debug, Clone)]
pub struct SigV4SignRequest {
    pub method: String,
    pub host: String,
    pub path: String,
    pub query: Option<String>,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
    pub region: String,
    pub service: String,
    pub timestamp_unix_secs: u64,
    /// When `true` (default for Bedrock), includes `x-amz-content-sha256` in signed headers.
    pub include_content_sha256_header: bool,
}

impl SigV4SignRequest {
    pub fn new(
        method: impl Into<String>,
        host: impl Into<String>,
        path: impl Into<String>,
        body: Vec<u8>,
        region: impl Into<String>,
        service: impl Into<String>,
        timestamp_unix_secs: u64,
    ) -> Self {
        Self {
            method: method.into(),
            host: host.into(),
            path: path.into(),
            query: None,
            headers: BTreeMap::new(),
            body,
            region: region.into(),
            service: service.into(),
            timestamp_unix_secs,
            include_content_sha256_header: true,
        }
    }

    pub fn with_query(mut self, query: Option<String>) -> Self {
        self.query = query;
        self
    }

    pub fn with_headers(mut self, headers: BTreeMap<String, String>) -> Self {
        self.headers = headers;
        self
    }

    pub fn with_include_content_sha256_header(mut self, include: bool) -> Self {
        self.include_content_sha256_header = include;
        self
    }
}

/// Output of AWS `SigV4` signing.
#[derive(Clone, PartialEq, Eq)]
pub struct SigV4SignedHeaders {
    pub host: String,
    pub x_amz_date: String,
    pub x_amz_content_sha256: String,
    pub x_amz_security_token: Option<String>,
    pub authorization: String,
    pub signed_headers: String,
    pub canonical_request: String,
    pub string_to_sign: String,
    pub signature: String,
}

impl fmt::Debug for SigV4SignedHeaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigV4SignedHeaders")
            .field("host", &self.host)
            .field("x_amz_date", &self.x_amz_date)
            .field("x_amz_content_sha256", &self.x_amz_content_sha256)
            .field(
                "x_amz_security_token",
                &self.x_amz_security_token.as_ref().map(|_| "<REDACTED>"),
            )
            .field("signed_headers", &self.signed_headers)
            .field("signature", &self.signature)
            .finish_non_exhaustive()
    }
}

/// Sign an HTTP request with AWS Signature Version 4 (`AWS4-HMAC-SHA256`).
///
/// Caller headers overlapping `SIGNER_OWNED_HEADERS` (`host`, `x-amz-date`,
/// `x-amz-content-sha256`, `x-amz-security-token`) or `UNSIGNABLE_HEADERS` are
/// stripped before building the canonical headers so caller input can NEVER
/// invalidate the signature.
pub fn sign_request(
    params: &SigV4SignRequest,
    credentials: &AwsCredentials,
) -> Result<SigV4SignedHeaders, BedrockError> {
    if params.method.trim().is_empty() {
        return Err(BedrockError::SigV4(
            "HTTP method must not be empty".to_owned(),
        ));
    }
    if params.host.trim().is_empty() {
        return Err(BedrockError::SigV4("host must not be empty".to_owned()));
    }
    if params.region.trim().is_empty() {
        return Err(BedrockError::SigV4("region must not be empty".to_owned()));
    }
    if params.service.trim().is_empty() {
        return Err(BedrockError::SigV4("service must not be empty".to_owned()));
    }
    if credentials.access_key_id.is_empty() || credentials.secret_access_key.is_empty() {
        return Err(BedrockError::SigV4(
            "AWS access_key_id and secret_access_key must not be empty".to_owned(),
        ));
    }

    let (long_date, short_date) = format_amz_date(params.timestamp_unix_secs);
    let payload_hash = sha256_hex(&params.body);

    let mut signed_map: BTreeMap<String, String> = BTreeMap::new();
    for (name, value) in &params.headers {
        let lk = name.trim().to_ascii_lowercase();
        if lk.is_empty() || is_unsignable_header(&lk) || SIGNER_OWNED_HEADERS.contains(&lk.as_str())
        {
            continue;
        }
        signed_map.insert(lk, normalize_header_value(value));
    }

    // Signer-owned headers always win unconditionally.
    signed_map.insert("host".to_owned(), normalize_header_value(&params.host));
    signed_map.insert("x-amz-date".to_owned(), long_date.clone());
    if params.include_content_sha256_header {
        signed_map.insert("x-amz-content-sha256".to_owned(), payload_hash.clone());
    }
    if let Some(ref token) = credentials.session_token {
        signed_map.insert(
            "x-amz-security-token".to_owned(),
            normalize_header_value(token),
        );
    }

    let mut canonical_headers = String::new();
    let mut header_names = Vec::with_capacity(signed_map.len());
    for (name, val) in &signed_map {
        canonical_headers.push_str(name);
        canonical_headers.push(':');
        canonical_headers.push_str(val);
        canonical_headers.push('\n');
        header_names.push(name.as_str());
    }
    let signed_headers = header_names.join(";");

    let method_upper = params.method.trim().to_ascii_uppercase();
    let canon_uri = canonical_uri(&params.path);
    let canon_query = canonical_query(params.query.as_deref())?;

    let canonical_request = format!(
        "{method_upper}\n{canon_uri}\n{canon_query}\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    );
    let scope = format!(
        "{short_date}/{}/{}/{}",
        params.region, params.service, AWS4_REQUEST_TERMINATOR
    );
    let string_to_sign = format!(
        "{AWS4_ALGORITHM}\n{long_date}\n{scope}\n{}",
        sha256_hex(canonical_request.as_bytes())
    );

    let signing_key = derive_signing_key(
        &credentials.secret_access_key,
        &short_date,
        &params.region,
        &params.service,
    );
    let signature = hex::encode(hmac_sha256(&signing_key, string_to_sign.as_bytes()));

    let authorization = format!(
        "{AWS4_ALGORITHM} Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
        credentials.access_key_id
    );

    Ok(SigV4SignedHeaders {
        host: params.host.clone(),
        x_amz_date: long_date,
        x_amz_content_sha256: payload_hash,
        x_amz_security_token: credentials.session_token.clone(),
        authorization,
        signed_headers,
        canonical_request,
        string_to_sign,
        signature,
    })
}

// ============================================================================
// Brokered AWS SigV4 Credential Boundary (`AwsSigningBroker` & `ScopedAwsCredentialBroker`)
// ============================================================================

/// Outbound HTTP request signed and executed by an [`AwsSigningBroker`] using only
/// an opaque [`SecretHandleId`] (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwsSignedHttpRequest {
    pub method: String,
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
    pub secret_handle: SecretHandleId,
    pub region: String,
    pub service: String,
    pub timestamp_unix_secs: u64,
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

    /// Optionally invalidate cached dynamic AWS credentials (e.g., on HTTP 401/403).
    /// Returns `true` when cached dynamic credentials were evicted and retrying once
    /// with refreshed credentials is warranted; static brokers return `false`.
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

/// Scrub AWS access keys (`AKIA*`/`ASIA*`/`ABIA*`/`ACCA*`), Bedrock API keys
/// (`ABSK*`/`bedrock-api-key-*`), `Bearer` tokens, `SigV4` `Credential=`/`Signature=`
/// clauses, and `x-amz-security-token` header values from error excerpts or diagnostic
/// strings.
pub fn scrub_aws_secrets_in_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(ch) = rest.chars().next() {
        // 1. AWS Access Key IDs (20-char prefix AKIA/ASIA/ABIA/ACCA followed by 16 upper alnum).
        if let Some((key, tail)) = rest.split_at_checked(20) {
            if (key.starts_with("AKIA")
                || key.starts_with("ASIA")
                || key.starts_with("ABIA")
                || key.starts_with("ACCA"))
                && key
                    .bytes()
                    .skip(4)
                    .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit())
            {
                out.push_str("[REDACTED_AWS_KEY]");
                rest = tail;
                continue;
            }
        }

        // Bedrock API keys, at the start of a word.
        if !out.ends_with(|prev: char| prev.is_ascii_alphanumeric()) {
            if let Some(tail) = rest
                .strip_prefix("ABSK")
                .or_else(|| rest.strip_prefix("bedrock-api-key-"))
            {
                let after = tail.trim_start_matches(|next: char| {
                    next.is_ascii_alphanumeric() || matches!(next, '+' | '/' | '=' | '-' | '_')
                });
                if after.len() < tail.len() {
                    out.push_str("[REDACTED]");
                    rest = after;
                    continue;
                }
            }
        }

        // 2. Bearer <token> (case-insensitive prefix)
        if let Some((prefix, tail)) = split_prefix_ignore_ascii_case(rest, "bearer ") {
            out.push_str(prefix);
            out.push_str("[REDACTED]");
            rest = tail
                .trim_start_matches(' ')
                .trim_start_matches(|next: char| {
                    !(next.is_ascii_whitespace() || matches!(next, '"' | '\'' | ',' | '}' | ')'))
                });
            continue;
        }

        // 3. SigV4 Signature=<hex>
        if let Some((prefix, tail)) = split_prefix_ignore_ascii_case(rest, "signature=") {
            out.push_str(prefix);
            out.push_str("[REDACTED]");
            rest = tail.trim_start_matches(|next: char| next.is_ascii_hexdigit());
            continue;
        }

        // 4. SigV4 Credential=<akid>/...
        if let Some((prefix, tail)) = split_prefix_ignore_ascii_case(rest, "credential=") {
            out.push_str(prefix);
            out.push_str("[REDACTED]");
            rest = tail.trim_start_matches(|next: char| {
                !(next == '/' || next.is_ascii_whitespace() || matches!(next, ',' | '"' | '\''))
            });
            continue;
        }

        // 5. x-amz-security-token: <val> or x-amz-security-token=<val>
        if let Some((name, after)) = split_prefix_ignore_ascii_case(rest, "x-amz-security-token") {
            if let Some((sep, value)) = after.split_at_checked(1) {
                if sep == ":" || sep == "=" {
                    out.push_str(name);
                    out.push_str(sep);
                    let unpadded = value.trim_start_matches(' ');
                    out.extend(value.chars().take_while(|next| *next == ' '));
                    out.push_str("[REDACTED]");
                    rest = unpadded.trim_start_matches(|next: char| {
                        !(next.is_ascii_whitespace()
                            || matches!(next, '"' | '\'' | ',' | '&' | '}'))
                    });
                    continue;
                }
            }
        }

        out.push(ch);
        rest = rest.split_at(ch.len_utf8()).1;
    }

    out
}

/// Replace the secret key and session token of `creds` in `text`.
pub(crate) fn scrub_aws_credentials(creds: &AwsCredentials, text: &str) -> String {
    scrub_literals(
        text,
        &[
            &creds.secret_access_key,
            creds.session_token.as_deref().unwrap_or_default(),
        ],
    )
}

/// Split `text` after `prefix.len()` bytes when those bytes equal `prefix` ignoring ASCII case.
fn split_prefix_ignore_ascii_case<'a>(text: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    text.split_at_checked(prefix.len())
        .filter(|(head, _)| head.eq_ignore_ascii_case(prefix))
}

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
        })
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
            .finish()
    }
}

fn contains_encoded_path_traversal(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c")
}

fn path_matches_prefixes(path: &str, allowed_prefixes: &[String]) -> bool {
    if allowed_prefixes.is_empty() {
        return true;
    }
    if contains_encoded_path_traversal(path) || path.split('/').any(|seg| seg == "..") {
        return false;
    }
    allowed_prefixes.iter().any(|prefix| {
        if !prefix.starts_with('/') {
            return false;
        }
        if prefix == "/" || prefix.ends_with('/') {
            path.starts_with(prefix.as_str())
        } else {
            path == prefix.as_str()
                || (path.starts_with(prefix.as_str())
                    && path.as_bytes().get(prefix.len()) == Some(&b'/'))
        }
    })
}

fn wire_host_header(url: &Url) -> Result<String, SdkError> {
    let host = url
        .host_str()
        .ok_or_else(|| SdkError::InvalidArgument("URL is missing a host".to_owned()))?;
    match url.port() {
        Some(port) => Ok(format!("{host}:{port}")),
        None => Ok(host.to_owned()),
    }
}

/// Scoped AWS `SigV4` Credential Broker holding AWS secrets strictly behind opaque
/// [`SecretHandleId`]s with redacted [`fmt::Debug`], enforcing live epoch fencing,
/// origin/path allow-lists, and [`RedirectPolicy`] via an underlying [`HttpCredentialBroker`].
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
            redirect_policy: req.redirect_policy,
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
