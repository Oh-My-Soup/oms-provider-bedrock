//! Live Amazon Bedrock control-plane discovery for foundation models and
//! cross-region inference profiles (`GET /foundation-models` & `GET /inference-profiles`).
//!
//! Supports both SigV4 (via [`AwsCredentialChain`]) and Bedrock Bearer Token authentication,
//! uses the injectable [`AwsHttpTransport`] so discovery is 100% testable offline, and
//! enriches every returned entry with [`BedrockModelCapabilities`].

use crate::config::{Clock, SystemClock};
use crate::credentials::{
    AwsCredentialChain, AwsHttpRequest, AwsHttpResponse, AwsHttpTransport, ReqwestAwsTransport,
};
use crate::error::{is_retryable_status, BedrockError};
use crate::profiles::{
    bedrock_foundation_name, bedrock_profile_name, bedrock_profile_rank, BedrockModelCapabilities,
};
use crate::sigv4::{
    encode_rfc3986, scrub_aws_secrets_in_text, sign_request, SigV4SignRequest,
    BEDROCK_SERVICE_NAME,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use url::Url;

/// Maximum pagination pages fetched from `GET /inference-profiles` to prevent unbounded loops.
pub const MAX_DISCOVERY_PAGES: usize = 10;
/// Default timeout for Bedrock control-plane discovery requests (15 seconds).
pub const DEFAULT_DISCOVERY_TIMEOUT_MS: u64 = 15_000;

/// Normalized model or inference profile entry returned by Bedrock control-plane discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockDiscoveredModel {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arn: Option<String>,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_name: Option<String>,
    pub is_inference_profile: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default)]
    pub input_modalities: Vec<String>,
    #[serde(default)]
    pub output_modalities: Vec<String>,
    pub response_streaming_supported: bool,
    pub capabilities: BedrockModelCapabilities,
}

/// Authentication mechanism for [`BedrockDiscoveryClient`].
pub enum BedrockDiscoveryAuth {
    SigV4 {
        chain: Arc<AwsCredentialChain>,
        profile: Option<String>,
    },
    BearerToken(String),
}

impl fmt::Debug for BedrockDiscoveryAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SigV4 { profile, .. } => f
                .debug_struct("BedrockDiscoveryAuth::SigV4")
                .field("profile", profile)
                .finish(),
            Self::BearerToken(_) => f.write_str("BedrockDiscoveryAuth::BearerToken(<REDACTED>)"),
        }
    }
}

/// Control-plane discovery client querying `https://bedrock.{region}.amazonaws.com`.
pub struct BedrockDiscoveryClient {
    auth: BedrockDiscoveryAuth,
    transport: Arc<dyn AwsHttpTransport>,
    clock: Arc<dyn Clock>,
    base_url_override: Option<String>,
    timeout_ms: u64,
}

impl fmt::Debug for BedrockDiscoveryClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BedrockDiscoveryClient")
            .field("auth", &self.auth)
            .field("base_url_override", &self.base_url_override)
            .field("timeout_ms", &self.timeout_ms)
            .finish()
    }
}

impl BedrockDiscoveryClient {
    /// Construct a production [`BedrockDiscoveryClient`] backed by [`ReqwestAwsTransport`].
    pub fn new_default(auth: BedrockDiscoveryAuth) -> Result<Self, BedrockError> {
        let transport = ReqwestAwsTransport::new()?;
        Ok(Self::new(auth, Arc::new(transport), Arc::new(SystemClock)))
    }

    /// Construct a [`BedrockDiscoveryClient`] with explicit transport and clock (for testing).
    pub fn new(
        auth: BedrockDiscoveryAuth,
        transport: Arc<dyn AwsHttpTransport>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self {
            auth,
            transport,
            clock,
            base_url_override: None,
            timeout_ms: DEFAULT_DISCOVERY_TIMEOUT_MS,
        }
    }

    pub fn with_base_url_override(mut self, base_url: impl Into<String>) -> Self {
        self.base_url_override = Some(base_url.into());
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    fn control_plane_origin(&self, region: &str) -> Result<String, BedrockError> {
        if let Some(ref ov) = self.base_url_override {
            let trimmed = ov.trim().trim_end_matches('/');
            if !trimmed.is_empty() {
                return Ok(trimmed.to_owned());
            }
        }
        let r = region.trim();
        if r.is_empty() {
            return Err(BedrockError::InvalidConfig(
                "Bedrock discovery region must not be empty".to_owned(),
            ));
        }
        if r.starts_with("cn-") {
            Ok(format!("https://bedrock.{r}.amazonaws.com.cn"))
        } else {
            Ok(format!("https://bedrock.{r}.amazonaws.com"))
        }
    }

    async fn get_json(&self, region: &str, path_and_query: &str) -> Result<Value, BedrockError> {
        let origin = self.control_plane_origin(region)?;
        let full_url = format!("{origin}{path_and_query}");
        let parsed = Url::parse(&full_url).map_err(|e| {
            BedrockError::InvalidConfig(format!("invalid Bedrock discovery URL `{full_url}`: {e}"))
        })?;
        let host = parsed
            .host_str()
            .ok_or_else(|| BedrockError::InvalidConfig("Bedrock discovery URL missing host".to_owned()))?;
        let host_header = match parsed.port() {
            Some(port) => format!("{host}:{port}"),
            None => host.to_owned(),
        };

        let resp = self
            .send_authorized_get(&full_url, &parsed, &host_header, region)
            .await?;

        if !(200..300).contains(&resp.status) {
            let excerpt = scrub_aws_secrets_in_text(&String::from_utf8_lossy(&resp.body));
            return Err(BedrockError::HttpStatus {
                status: resp.status,
                provider_code: None,
                body_excerpt: excerpt.trim().chars().take(512).collect(),
                retryable: is_retryable_status(resp.status),
            });
        }

        serde_json::from_slice(&resp.body).map_err(|e| {
            BedrockError::MalformedResponse(format!(
                "invalid JSON from Bedrock discovery `{path_and_query}`: {e}"
            ))
        })
    }

    async fn send_authorized_get(
        &self,
        full_url: &str,
        parsed: &Url,
        host_header: &str,
        region: &str,
    ) -> Result<AwsHttpResponse, BedrockError> {
        match &self.auth {
            BedrockDiscoveryAuth::BearerToken(token) => {
                let mut headers = BTreeMap::new();
                headers.insert("accept".to_owned(), "application/json".to_owned());
                headers.insert("authorization".to_owned(), format!("Bearer {token}"));
                self.transport
                    .send(AwsHttpRequest {
                        method: "GET".to_owned(),
                        url: full_url.to_owned(),
                        headers,
                        body: Vec::new(),
                        timeout_ms: self.timeout_ms,
                    })
                    .await
            }
            BedrockDiscoveryAuth::SigV4 { chain, profile } => {
                let resolved = chain.resolve(profile.as_deref(), Some(region)).await?;
                let mut base_headers = BTreeMap::new();
                base_headers.insert("accept".to_owned(), "application/json".to_owned());
                let sign_req = SigV4SignRequest::new(
                    "GET",
                    host_header,
                    parsed.path(),
                    Vec::new(),
                    region,
                    BEDROCK_SERVICE_NAME,
                    self.clock.now_unix_secs(),
                )
                .with_query(parsed.query().map(ToOwned::to_owned))
                .with_headers(base_headers.clone());
                let signed = sign_request(&sign_req, &resolved.credentials)?;
                let mut wire_headers = base_headers;
                wire_headers.insert("x-amz-date".to_owned(), signed.x_amz_date);
                wire_headers.insert(
                    "x-amz-content-sha256".to_owned(),
                    signed.x_amz_content_sha256,
                );
                wire_headers.insert("authorization".to_owned(), signed.authorization);
                if let Some(tok) = signed.x_amz_security_token {
                    wire_headers.insert("x-amz-security-token".to_owned(), tok);
                }
                self.transport
                    .send(AwsHttpRequest {
                        method: "GET".to_owned(),
                        url: full_url.to_owned(),
                        headers: wire_headers,
                        body: Vec::new(),
                        timeout_ms: self.timeout_ms,
                    })
                    .await
            }
        }
    }

    /// List foundation models available in `region` via `GET /foundation-models`.
    pub async fn list_foundation_models(
        &self,
        region: &str,
    ) -> Result<Vec<BedrockDiscoveredModel>, BedrockError> {
        let doc = self.get_json(region, "/foundation-models").await?;
        Ok(parse_foundation_models_json(&doc))
    }

    /// List system & application inference profiles available in `region` via
    /// `GET /inference-profiles` (following `nextToken` up to [`MAX_DISCOVERY_PAGES`]).
    pub async fn list_inference_profiles(
        &self,
        region: &str,
    ) -> Result<Vec<BedrockDiscoveredModel>, BedrockError> {
        let mut all = Vec::new();
        let mut next_token: Option<String> = None;
        for _ in 0..MAX_DISCOVERY_PAGES {
            let path = match next_token.as_deref() {
                Some(tok) => format!("/inference-profiles?nextToken={}", encode_rfc3986(tok)),
                None => "/inference-profiles".to_owned(),
            };
            let doc = self.get_json(region, &path).await?;
            all.extend(parse_inference_profiles_json(&doc));
            next_token = doc
                .get("nextToken")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            if next_token.is_none() {
                break;
            }
        }
        Ok(all)
    }

    /// Discover both inference profiles and foundation models in `region`, returning
    /// a unified list sorted by `(bedrock_profile_rank, id)` (preferring `global.` then
    /// regional cross-region profiles then bare foundation models).
    pub async fn discover_all(
        &self,
        region: &str,
    ) -> Result<Vec<BedrockDiscoveredModel>, BedrockError> {
        let (profiles_res, models_res) =
            tokio::join!(self.list_inference_profiles(region), self.list_foundation_models(region));
        let mut combined = Vec::new();
        match (profiles_res, models_res) {
            (Ok(profiles), Ok(models)) => {
                combined.extend(profiles);
                combined.extend(models);
            }
            (Ok(profiles), Err(_)) => combined.extend(profiles),
            (Err(_), Ok(models)) => combined.extend(models),
            (Err(e1), Err(_)) => return Err(e1),
        }
        combined.sort_by(|a, b| {
            bedrock_profile_rank(&a.id)
                .cmp(&bedrock_profile_rank(&b.id))
                .then_with(|| a.id.cmp(&b.id))
        });
        combined.dedup_by(|a, b| a.id == b.id);
        Ok(combined)
    }
}

/// Pure JSON parser for `GET /foundation-models` responses.
pub fn parse_foundation_models_json(doc: &Value) -> Vec<BedrockDiscoveredModel> {
    let Some(list) = doc.get("modelSummaries").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        let Some(id) = item
            .get("modelId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let arn = item
            .get("modelArn")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let name = item
            .get("modelName")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| bedrock_foundation_name(id));
        let provider_name = item
            .get("providerName")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let status = item
            .get("modelLifecycle")
            .and_then(|l| l.get("status"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let input_modalities = extract_string_array(item.get("inputModalities"));
        let output_modalities = extract_string_array(item.get("outputModalities"));
        let response_streaming_supported = item
            .get("responseStreamingSupported")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        out.push(BedrockDiscoveredModel {
            id: id.to_owned(),
            arn,
            name,
            provider_name,
            is_inference_profile: false,
            status,
            input_modalities,
            output_modalities,
            response_streaming_supported,
            capabilities: BedrockModelCapabilities::for_model(id),
        });
    }
    out
}

/// Pure JSON parser for `GET /inference-profiles` responses.
pub fn parse_inference_profiles_json(doc: &Value) -> Vec<BedrockDiscoveredModel> {
    let Some(list) = doc
        .get("inferenceProfileSummaries")
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        let Some(id) = item
            .get("inferenceProfileId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let arn = item
            .get("inferenceProfileArn")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let name = item
            .get("inferenceProfileName")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| bedrock_profile_name(id));
        let status = item
            .get("status")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let provider_name = infer_provider_from_profile_id(id);

        out.push(BedrockDiscoveredModel {
            id: id.to_owned(),
            arn,
            name,
            provider_name,
            is_inference_profile: true,
            status,
            input_modalities: vec!["TEXT".to_owned()],
            output_modalities: vec!["TEXT".to_owned()],
            response_streaming_supported: true,
            capabilities: BedrockModelCapabilities::for_model(id),
        });
    }
    out
}

fn extract_string_array(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn infer_provider_from_profile_id(id: &str) -> Option<String> {
    let key = crate::profiles::bedrock_foundation_key(id);
    let prefix = key.split_once('.').map(|(p, _)| p)?;
    let display = match prefix {
        "anthropic" => "Anthropic",
        "amazon" => "Amazon",
        "openai" => "OpenAI",
        "meta" => "Meta",
        "mistral" => "Mistral AI",
        "deepseek" => "DeepSeek",
        "qwen" => "Qwen",
        "cohere" => "Cohere",
        "ai21" => "AI21 Labs",
        other => other,
    };
    Some(display.to_owned())
}
