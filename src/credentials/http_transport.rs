//! HTTP transport for AWS credential and control-plane endpoints.

use std::{collections::BTreeMap, fmt, net::IpAddr, time::Duration};

use async_trait::async_trait;
use url::Url;

use crate::error::{BedrockError, scrub_error_message};

/// Longest response body that is read. The largest ones list the models of a region.
const MAX_AWS_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Minimal HTTP request DTO used by [`AwsHttpTransport`] for STS, SSO, ECS, `IMDSv2`, and discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwsHttpRequest {
    pub method: String,
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
    pub timeout_ms: u64,
}

/// Minimal HTTP response DTO returned by [`AwsHttpTransport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwsHttpResponse {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

/// Pluggable HTTP transport for AWS control-plane and credential endpoints (STS, SSO, ECS, `IMDSv2`,
/// Bedrock model discovery) so all resolution paths are 100% unit-testable offline.
#[async_trait]
pub trait AwsHttpTransport: Send + Sync {
    async fn send(&self, req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError>;
}

/// Production `reqwest` implementation of [`AwsHttpTransport`] with redirects disabled fail-closed
/// (`Policy::none()`) and `no_proxy()` on link-local/loopback metadata calls.
#[derive(Clone)]
pub struct ReqwestAwsTransport {
    public_client: reqwest::Client,
    local_client: reqwest::Client,
}

impl fmt::Debug for ReqwestAwsTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReqwestAwsTransport")
            .field("redirects", &"disabled")
            .finish()
    }
}

impl ReqwestAwsTransport {
    pub fn new() -> Result<Self, BedrockError> {
        let public_client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "failed to build AWS HTTP client: {error}"
                ))
            })?;
        let local_client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .build()
            .map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "failed to build AWS link-local HTTP client: {error}"
                ))
            })?;
        Ok(Self {
            public_client,
            local_client,
        })
    }
}

fn is_local_or_metadata_host(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let normalized = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if normalized == "localhost" {
        return true;
    }
    if let Ok(ip) = normalized.parse::<IpAddr>() {
        if ip.is_loopback() {
            return true;
        }
        match ip {
            IpAddr::V4(v4) => {
                let octets = v4.octets();
                octets[0] == 169 && octets[1] == 254
            }
            IpAddr::V6(v6) => {
                let segs = v6.segments();
                // AWS EC2/ECS IPv6 metadata ULA prefix `fd00:ec2::*` or link-local `fe80::*`
                (segs[0] == 0xfd00 && segs[1] == 0x0ec2) || (segs[0] & 0xffc0) == 0xfe80
            }
        }
    } else {
        false
    }
}

#[async_trait]
impl AwsHttpTransport for ReqwestAwsTransport {
    async fn send(&self, req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> {
        let parsed = Url::parse(&req.url).map_err(|error| {
            BedrockError::CredentialResolution(format!("invalid AWS HTTP URL: {error}"))
        })?;
        if !matches!(parsed.scheme(), "https" | "http") {
            return Err(BedrockError::CredentialResolution(format!(
                "unsupported AWS HTTP URL scheme `{}`; expected http or https",
                parsed.scheme()
            )));
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(BedrockError::CredentialResolution(
                "AWS HTTP URL must not contain embedded userinfo".to_owned(),
            ));
        }
        let client = if is_local_or_metadata_host(&parsed) {
            &self.local_client
        } else {
            &self.public_client
        };
        let method =
            reqwest::Method::from_bytes(req.method.trim().as_bytes()).map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "invalid HTTP method `{}`: {error}",
                    req.method
                ))
            })?;

        let mut builder = client
            .request(method, parsed)
            .timeout(Duration::from_millis(req.timeout_ms.max(100)));
        for (name, value) in &req.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        if !req.body.is_empty() {
            builder = builder.body(req.body);
        }

        let mut resp = builder.send().await.map_err(|error| {
            let error = error.without_url();
            BedrockError::CredentialResolution(scrub_error_message(&format!(
                "AWS HTTP request failed: {error}"
            )))
        })?;
        let status = resp.status().as_u16();
        let mut headers = BTreeMap::new();
        for (name, value) in resp.headers() {
            if let Ok(val) = value.to_str() {
                headers.insert(name.as_str().to_ascii_lowercase(), val.to_owned());
            }
        }
        let mut body = Vec::new();
        while let Some(chunk) = resp.chunk().await.map_err(|error| {
            let error = error.without_url();
            BedrockError::CredentialResolution(scrub_error_message(&format!(
                "failed reading AWS HTTP response body: {error}"
            )))
        })? {
            if body.len().saturating_add(chunk.len()) > MAX_AWS_RESPONSE_BYTES {
                return Err(BedrockError::CredentialResolution(format!(
                    "AWS HTTP response body is longer than {MAX_AWS_RESPONSE_BYTES} bytes"
                )));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(AwsHttpResponse {
            status,
            headers,
            body,
        })
    }
}
