//! Live Amazon Bedrock control-plane discovery for foundation models and
//! cross-region / application inference profiles (`GET /foundation-models` &
//! `GET /inference-profiles`).
//!
//! Supports both `SigV4` (via [`AwsCredentialChain`]) and Bedrock Bearer Token authentication,
//! uses the injectable [`AwsHttpTransport`] so discovery is 100% testable offline, resolves
//! application inference-profile capabilities and modalities from `models[].modelArn` and
//! foundation-model metadata, and surfaces pagination truncation and partial-operation
//! warnings explicitly via [`BedrockDiscoveryResult`].

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use crate::{
    config::{Clock, SystemClock},
    credentials::{
        AwsCredentialChain, AwsHttpRequest, AwsHttpResponse, AwsHttpTransport, ReqwestAwsTransport,
    },
    error::{BedrockError, is_retryable_status, upstream_body_excerpt},
    profiles::{
        BedrockModelCapabilities, bedrock_foundation_key, bedrock_foundation_name,
        bedrock_profile_name, bedrock_profile_rank,
    },
    region::regional_host,
    sigv4::{BEDROCK_SERVICE_NAME, SigV4SignRequest, encode_rfc3986, sign_request},
};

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
    /// Underlying foundation model ID resolved from `models[].modelArn` for inference profiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub underlying_model_id: Option<String>,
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

/// Paginated response from `GET /inference-profiles` explicitly flagging truncation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockInferenceProfilesPage {
    pub profiles: Vec<BedrockDiscoveredModel>,
    /// `true` when [`MAX_DISCOVERY_PAGES`] was reached while `nextToken` was still present.
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_token: Option<String>,
}

/// Complete discovery result from [`BedrockDiscoveryClient::discover_all_detailed`],
/// explicitly surfacing pagination truncation and partial-endpoint failures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockDiscoveryResult {
    pub models: Vec<BedrockDiscoveredModel>,
    /// `true` if either pagination stopped early or one of the two control-plane calls failed.
    pub incomplete: bool,
    /// `true` specifically when `/inference-profiles` stopped at [`MAX_DISCOVERY_PAGES`] with
    /// an unconsumed `nextToken`.
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_token: Option<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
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
            .finish_non_exhaustive()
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
            let trimmed = ov.trim();
            if !trimmed.is_empty() {
                let parsed = Url::parse(trimmed).map_err(|error| {
                    BedrockError::InvalidConfig(format!("invalid Bedrock discovery URL: {error}"))
                })?;
                if !matches!(parsed.scheme(), "https" | "http") {
                    return Err(BedrockError::InvalidConfig(format!(
                        "unsupported Bedrock discovery URL scheme `{}`; expected http or https",
                        parsed.scheme()
                    )));
                }
                if !parsed.username().is_empty() || parsed.password().is_some() {
                    return Err(BedrockError::InvalidConfig(
                        "Bedrock discovery URL must not contain embedded userinfo".to_owned(),
                    ));
                }
                if parsed.host_str().is_none() {
                    return Err(BedrockError::InvalidConfig(
                        "Bedrock discovery URL missing host".to_owned(),
                    ));
                }
                return Ok(trimmed.trim_end_matches('/').to_owned());
            }
        }
        Ok(format!("https://{}", regional_host("bedrock", region)?))
    }

    async fn get_json(&self, region: &str, path_and_query: &str) -> Result<Value, BedrockError> {
        let origin = self.control_plane_origin(region)?;
        let full_url = format!("{origin}{path_and_query}");
        let parsed = Url::parse(&full_url).map_err(|error| {
            BedrockError::InvalidConfig(format!("invalid Bedrock discovery URL: {error}"))
        })?;
        let host = parsed.host_str().ok_or_else(|| {
            BedrockError::InvalidConfig("Bedrock discovery URL missing host".to_owned())
        })?;
        let host_header = match parsed.port() {
            Some(port) => format!("{host}:{port}"),
            None => host.to_owned(),
        };

        let (resp, sent_secrets) = self
            .send_authorized_get(&full_url, &parsed, &host_header, region)
            .await?;

        if !(200..300).contains(&resp.status) {
            let secrets: Vec<&str> = sent_secrets.iter().map(String::as_str).collect();
            return Err(BedrockError::HttpStatus {
                status: resp.status,
                provider_code: None,
                body_excerpt: upstream_body_excerpt(&resp.body, &secrets),
                retryable: is_retryable_status(resp.status),
                retry_after: None,
            });
        }

        serde_json::from_slice(&resp.body).map_err(|error| {
            BedrockError::MalformedResponse(format!(
                "invalid JSON from Bedrock discovery `{path_and_query}`: {error}"
            ))
        })
    }

    /// Send the request and return the response with the secrets that authorized it, so that
    /// the caller can remove them from error text.
    async fn send_authorized_get(
        &self,
        full_url: &str,
        parsed: &Url,
        host_header: &str,
        region: &str,
    ) -> Result<(AwsHttpResponse, Vec<String>), BedrockError> {
        match &self.auth {
            BedrockDiscoveryAuth::BearerToken(token) => {
                let mut headers = BTreeMap::new();
                headers.insert("accept".to_owned(), "application/json".to_owned());
                headers.insert("authorization".to_owned(), format!("Bearer {token}"));
                let resp = self
                    .transport
                    .send(AwsHttpRequest {
                        method: "GET".to_owned(),
                        url: full_url.to_owned(),
                        headers,
                        body: Vec::new(),
                        timeout_ms: self.timeout_ms,
                    })
                    .await?;
                Ok((resp, vec![token.clone()]))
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
                let resp = self
                    .transport
                    .send(AwsHttpRequest {
                        method: "GET".to_owned(),
                        url: full_url.to_owned(),
                        headers: wire_headers,
                        body: Vec::new(),
                        timeout_ms: self.timeout_ms,
                    })
                    .await?;
                let mut secrets = vec![resolved.credentials.secret_access_key];
                secrets.extend(resolved.credentials.session_token);
                Ok((resp, secrets))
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
    /// `GET /inference-profiles` with explicit pagination truncation metadata.
    pub async fn list_inference_profiles_paged(
        &self,
        region: &str,
    ) -> Result<BedrockInferenceProfilesPage, BedrockError> {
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
                .filter(|token| !token.is_empty())
                .map(ToOwned::to_owned);
            if next_token.is_none() {
                break;
            }
        }
        let truncated = next_token.is_some();
        Ok(BedrockInferenceProfilesPage {
            profiles: all,
            truncated,
            next_token,
        })
    }

    /// List inference profiles available in `region` (convenience wrapper).
    pub async fn list_inference_profiles(
        &self,
        region: &str,
    ) -> Result<Vec<BedrockDiscoveredModel>, BedrockError> {
        Ok(self.list_inference_profiles_paged(region).await?.profiles)
    }

    /// Discover both inference profiles and foundation models in `region`, joining
    /// foundation-model metadata (modalities, streaming support, provider name, and
    /// capabilities) onto system & application inference profiles and surfacing any
    /// truncation or partial failure explicitly in [`BedrockDiscoveryResult`].
    pub async fn discover_all_detailed(
        &self,
        region: &str,
    ) -> Result<BedrockDiscoveryResult, BedrockError> {
        let (profiles_res, models_res) = tokio::join!(
            self.list_inference_profiles_paged(region),
            self.list_foundation_models(region)
        );

        let mut warnings = Vec::new();
        let mut truncated = false;
        let mut next_token: Option<String> = None;

        let (mut profiles, foundation_models) = match (profiles_res, models_res) {
            (Ok(page), Ok(models)) => {
                if page.truncated {
                    truncated = true;
                    next_token = page.next_token;
                    warnings.push(format!(
                        "inference-profiles pagination truncated after {MAX_DISCOVERY_PAGES} pages; additional profiles remain"
                    ));
                }
                (page.profiles, models)
            }
            (Ok(page), Err(err)) => {
                if page.truncated {
                    truncated = true;
                    next_token = page.next_token;
                    warnings.push(format!(
                        "inference-profiles pagination truncated after {MAX_DISCOVERY_PAGES} pages; additional profiles remain"
                    ));
                }
                warnings.push(format!(
                    "foundation-models listing failed (returning inference profiles only): {err}"
                ));
                (page.profiles, Vec::new())
            }
            (Err(err), Ok(models)) => {
                warnings.push(format!(
                    "inference-profiles listing failed (returning foundation models only): {err}"
                ));
                (Vec::new(), models)
            }
            (Err(e1), Err(_)) => return Err(e1),
        };

        // Join foundation-model metadata onto inference profiles (especially opaque
        // application inference profiles whose underlying model comes from `models[].modelArn`).
        if !foundation_models.is_empty() {
            let by_key: HashMap<String, &BedrockDiscoveredModel> = foundation_models
                .iter()
                .map(|model| (bedrock_foundation_key(&model.id), model))
                .collect();
            for prof in &mut profiles {
                let lookup_key = prof
                    .underlying_model_id
                    .as_deref()
                    .map_or_else(|| bedrock_foundation_key(&prof.id), bedrock_foundation_key);
                if let Some(fm) = by_key.get(&lookup_key) {
                    prof.input_modalities.clone_from(&fm.input_modalities);
                    prof.output_modalities.clone_from(&fm.output_modalities);
                    prof.response_streaming_supported = fm.response_streaming_supported;
                    if prof.provider_name.is_none() {
                        prof.provider_name.clone_from(&fm.provider_name);
                    }
                    prof.capabilities = fm.capabilities.clone();
                }
            }
        }

        let mut combined = Vec::with_capacity(profiles.len() + foundation_models.len());
        combined.extend(profiles);
        combined.extend(foundation_models);
        combined.sort_by(|left, right| {
            bedrock_profile_rank(&left.id)
                .cmp(&bedrock_profile_rank(&right.id))
                .then_with(|| left.id.cmp(&right.id))
        });
        combined.dedup_by(|left, right| left.id == right.id);

        let incomplete = truncated || !warnings.is_empty();
        Ok(BedrockDiscoveryResult {
            models: combined,
            incomplete,
            truncated,
            next_token,
            warnings,
        })
    }

    /// Convenience wrapper returning only the unified sorted list from
    /// [`Self::discover_all_detailed`].
    pub async fn discover_all(
        &self,
        region: &str,
    ) -> Result<Vec<BedrockDiscoveredModel>, BedrockError> {
        Ok(self.discover_all_detailed(region).await?.models)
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
            .filter(|text| !text.is_empty())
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
            .filter(|text| !text.is_empty())
            .map_or_else(|| bedrock_foundation_name(id), ToOwned::to_owned);
        let provider_name = item
            .get("providerName")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let status = item
            .get("modelLifecycle")
            .and_then(|lifecycle| lifecycle.get("status"))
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
            underlying_model_id: None,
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

/// Extract the underlying foundation model ID from `models[].modelArn`
/// (e.g. `arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-opus-4-7-v1:0`).
fn extract_underlying_model_id(item: &Value) -> Option<String> {
    let models = item.get("models")?.as_array()?;
    for entry in models {
        if let Some(arn) = entry.get("modelArn").and_then(Value::as_str) {
            if let Some((_, tail)) = arn.split_once("foundation-model/") {
                let trimmed = tail.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
    }
    None
}

/// Pure JSON parser for `GET /inference-profiles` responses.
///
/// Resolves capabilities and provider names from `models[].modelArn` when present
/// (essential for opaque application inference profile IDs) rather than guessing from
/// opaque profile IDs or blindly hardcoding modalities/streaming flags.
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
            .filter(|text| !text.is_empty())
        else {
            continue;
        };
        let arn = item
            .get("inferenceProfileArn")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let underlying_model_id = extract_underlying_model_id(item);
        let cap_source = underlying_model_id.as_deref().unwrap_or(id);
        let provider_name = infer_provider_from_profile_id(cap_source);
        let capabilities = BedrockModelCapabilities::for_model(cap_source);

        let name = item
            .get("inferenceProfileName")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map_or_else(|| bedrock_profile_name(id), ToOwned::to_owned);
        let status = item
            .get("status")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        // Leave modalities empty & streaming conservative (`false`) until enriched from
        // foundation-model metadata in `discover_all_detailed` (unless explicitly supplied).
        let input_modalities = extract_string_array(item.get("inputModalities"));
        let output_modalities = extract_string_array(item.get("outputModalities"));
        let response_streaming_supported = item
            .get("responseStreamingSupported")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        out.push(BedrockDiscoveredModel {
            id: id.to_owned(),
            arn,
            underlying_model_id,
            name,
            provider_name,
            is_inference_profile: true,
            status,
            input_modalities,
            output_modalities,
            response_streaming_supported,
            capabilities,
        });
    }
    out
}

fn extract_string_array(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array).map_or_default(|arr| {
        arr.iter()
            .filter_map(Value::as_str)
            .map(ToOwned::to_owned)
            .collect()
    })
}

fn infer_provider_from_profile_id(id: &str) -> Option<String> {
    let key = bedrock_foundation_key(id);
    let prefix = key.split_once('.').map(|(vendor, _)| vendor)?;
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
