//! AWS Signature Version 4 canonicalization and signing.

use std::{collections::BTreeMap, fmt};

use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

use crate::error::BedrockError;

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

/// AWS `SigV4` credentials held strictly inside [`crate::ScopedAwsCredentialBroker`] (NEVER in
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
