//! Geo-aware Amazon Bedrock inference profile routing, profile naming/ranking,
//! and per-model capability profiles (Claude 4.7/4.6/4.x/3.7, `OpenAI` GPT-5/o-series,
//! Amazon Ergo, Amazon Nova, `DeepSeek`, Qwen, Llama, Mistral).
//!
//! Mirrors upstream `oh-my-soup/packages/catalog/src/provider-models/bedrock-profiles.ts`
//! and `amazon-bedrock.ts` region routing rules in pure Rust (`#![forbid(unsafe_code)]`).

use oms_contracts::ServiceTier;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::{
    config::{
        BedrockAdaptiveEffort, BedrockReasoningSummary, BedrockThinkingConfig,
        BedrockThinkingDisplay, DEFAULT_BEDROCK_REGION,
    },
    profile::{AwsEnv, ProcessAwsEnv, resolve_aws_ambient_region_with_env},
    region::is_region_name,
};

/// Cross-region geographic prefix on Amazon Bedrock inference profile IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BedrockGeoScope {
    Us,
    UsGov,
    Eu,
    Apac,
    Au,
    Jp,
    Global,
}

impl BedrockGeoScope {
    /// Canonical lowercase inference-profile prefix without trailing dot.
    pub const fn as_prefix(self) -> &'static str {
        match self {
            Self::Us => "us",
            Self::UsGov => "us-gov",
            Self::Eu => "eu",
            Self::Apac => "apac",
            Self::Au => "au",
            Self::Jp => "jp",
            Self::Global => "global",
        }
    }

    /// Human-readable short display tag for inference profile titles.
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Us => "US",
            Self::UsGov => "US-Gov",
            Self::Eu => "EU",
            Self::Apac => "APAC",
            Self::Au => "AU",
            Self::Jp => "JP",
            Self::Global => "Global",
        }
    }
}

/// Extract the embedded AWS region from a Bedrock model, inference-profile, or guardrail ARN:
/// `arn:aws(-cn|-us-gov)?:bedrock:<region>:<account>:<resource>`.
pub fn parse_bedrock_arn_region(identifier: &str) -> Option<&str> {
    let trimmed = identifier.trim();
    if !trimmed.starts_with("arn:") {
        return None;
    }
    let mut parts = trimmed.splitn(6, ':');
    let _arn = parts.next()?;
    let partition = parts.next()?;
    let service = parts.next()?;
    let region = parts.next()?;
    if !partition.starts_with("aws") || service != "bedrock" {
        return None;
    }
    is_region_name(region).then_some(region)
}

/// Extract the cross-region geo prefix from a Bedrock inference profile ID
/// (e.g. `us.anthropic.claude-sonnet-4-...` -> `Some(BedrockGeoScope::Us)`).
pub fn parse_bedrock_geo_prefix(model_id: &str) -> Option<BedrockGeoScope> {
    let lower = model_id.trim().to_ascii_lowercase();
    if lower.starts_with("us-gov.") {
        Some(BedrockGeoScope::UsGov)
    } else if lower.starts_with("us.") {
        Some(BedrockGeoScope::Us)
    } else if lower.starts_with("eu.") {
        Some(BedrockGeoScope::Eu)
    } else if lower.starts_with("apac.") {
        Some(BedrockGeoScope::Apac)
    } else if lower.starts_with("au.") {
        Some(BedrockGeoScope::Au)
    } else if lower.starts_with("jp.") {
        Some(BedrockGeoScope::Jp)
    } else if lower.starts_with("global.") {
        Some(BedrockGeoScope::Global)
    } else {
        None
    }
}

/// Returns `true` if AWS `region` is valid for serving Bedrock inference profile `geo`.
pub fn region_serves_geo(region: &str, geo: BedrockGeoScope) -> bool {
    let normalized = region.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return false;
    }
    match geo {
        BedrockGeoScope::Us => normalized.starts_with("us-") && !normalized.starts_with("us-gov-"),
        BedrockGeoScope::UsGov => normalized.starts_with("us-gov-"),
        BedrockGeoScope::Eu => normalized.starts_with("eu-"),
        BedrockGeoScope::Apac => normalized.starts_with("ap-"),
        BedrockGeoScope::Au => {
            matches!(normalized.as_str(), "ap-southeast-2" | "ap-southeast-4")
        }
        BedrockGeoScope::Jp => {
            matches!(normalized.as_str(), "ap-northeast-1" | "ap-northeast-3")
        }
        BedrockGeoScope::Global => true,
    }
}

/// Canonical default AWS region for a cross-region Bedrock geo prefix.
pub const fn default_region_for_geo(geo: BedrockGeoScope) -> &'static str {
    match geo {
        BedrockGeoScope::Us => "us-east-1",
        BedrockGeoScope::UsGov => "us-gov-west-1",
        BedrockGeoScope::Eu => "eu-west-1",
        BedrockGeoScope::Apac => "ap-southeast-1",
        BedrockGeoScope::Au => "ap-southeast-2",
        BedrockGeoScope::Jp => "ap-northeast-1",
        BedrockGeoScope::Global => DEFAULT_BEDROCK_REGION,
    }
}

/// Extract the region from an AWS regional Bedrock host URL
/// (`https://bedrock-runtime.<region>.amazonaws.com` or `https://bedrock.<region>.amazonaws.com`).
pub fn extract_aws_regional_bedrock_host_region(base_url: &str) -> Option<String> {
    let url = Url::parse(base_url.trim()).ok()?;
    let host = url.host_str()?.to_ascii_lowercase();
    let rest = host
        .strip_prefix("bedrock-runtime.")
        .or_else(|| host.strip_prefix("bedrock."))?;
    let region = rest
        .strip_suffix(".amazonaws.com.cn")
        .or_else(|| rest.strip_suffix(".amazonaws.com"))?;
    is_region_name(region).then(|| region.to_owned())
}

/// Inputs for geo-aware Amazon Bedrock region resolution.
#[derive(Debug, Clone, Default)]
pub struct BedrockRegionResolveInput<'a> {
    pub model_id: &'a str,
    pub explicit_region: Option<&'a str>,
    pub profile: Option<&'a str>,
    pub guardrail_id: Option<&'a str>,
    pub base_url: Option<&'a str>,
}

/// Resolve the authoritative AWS region for a Bedrock Converse request using an explicit [`AwsEnv`].
///
/// Precedence:
/// 1. Explicit `region` override
/// 2. Region embedded in `model_id` ARN (`arn:aws:bedrock:<region>:...`)
/// 3. For regional cross-region geo prefixes (`us.`, `us-gov.`, `eu.`, `apac.`, `au.`, `jp.`):
///    - ambient region (`AWS_REGION` / `AWS_DEFAULT_REGION` / profile `region`) if it serves `geo`
///    - guardrail ARN region if it serves `geo`
///    - regional AWS host in `base_url` if it serves `geo`
///    - `default_region_for_geo(geo)`
/// 4. For `global.` profiles and bare foundation models:
///    - ambient region -> guardrail ARN region -> `base_url` AWS regional host -> `"us-east-1"`.
pub fn resolve_bedrock_region_with_env(
    input: &BedrockRegionResolveInput<'_>,
    env: &dyn AwsEnv,
) -> String {
    if let Some(explicit) = input
        .explicit_region
        .map(str::trim)
        .filter(|region| !region.is_empty())
    {
        return explicit.to_owned();
    }

    if let Some(arn_region) = parse_bedrock_arn_region(input.model_id) {
        return arn_region.to_owned();
    }

    let ambient = resolve_aws_ambient_region_with_env(input.profile, env);
    let guardrail_region = input
        .guardrail_id
        .and_then(parse_bedrock_arn_region)
        .map(ToOwned::to_owned);
    let base_url_region = input
        .base_url
        .and_then(extract_aws_regional_bedrock_host_region);

    if let Some(geo) = parse_bedrock_geo_prefix(input.model_id) {
        if geo != BedrockGeoScope::Global {
            if let Some(region) = &ambient {
                if region_serves_geo(region, geo) {
                    return region.clone();
                }
            }
            if let Some(region) = &guardrail_region {
                if region_serves_geo(region, geo) {
                    return region.clone();
                }
            }
            if let Some(region) = &base_url_region {
                if region_serves_geo(region, geo) {
                    return region.clone();
                }
            }
            return default_region_for_geo(geo).to_owned();
        }
    }

    ambient
        .or(guardrail_region)
        .or(base_url_region)
        .unwrap_or_else(|| DEFAULT_BEDROCK_REGION.to_owned())
}

/// Process-environment wrapper around [`resolve_bedrock_region_with_env`].
pub fn resolve_bedrock_region(
    model_id: &str,
    explicit_region: Option<&str>,
    profile: Option<&str>,
    guardrail_id: Option<&str>,
    base_url: Option<&str>,
) -> String {
    resolve_bedrock_region_with_env(
        &BedrockRegionResolveInput {
            model_id,
            explicit_region,
            profile,
            guardrail_id,
            base_url,
        },
        &ProcessAwsEnv,
    )
}

/// Normalize a Bedrock model ID or cross-region inference profile ID down to its
/// lowercase foundation key (stripping geo prefixes like `us.` / `eu.` / `global.`).
pub fn bedrock_foundation_key(model_id: &str) -> String {
    let trimmed = model_id.trim();
    let base = if let Some(rest) = trimmed.rsplit_once('/').map(|(_, tail)| tail) {
        rest
    } else {
        trimmed
    };
    let lower = base.to_ascii_lowercase();
    for prefix in ["us-gov.", "global.", "apac.", "us.", "eu.", "au.", "jp."] {
        if let Some(stripped) = lower.strip_prefix(prefix) {
            return stripped.to_owned();
        }
    }
    lower
}

/// Model family that signed reasoning can be replayed within: the foundation key without its
/// context, version and date suffixes (`us.anthropic.claude-sonnet-4-20250514-v1:0` ->
/// `anthropic.claude-sonnet-4`).
///
/// An ID that has none of these suffixes is a family of its own.
pub fn bedrock_model_family(model_id: &str) -> String {
    let key = bedrock_foundation_key(model_id);
    if key.starts_with("arn:") {
        return key;
    }
    let is_number = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    let name = key.split_once(':').map_or(key.as_str(), |(head, _)| head);
    let name = match name.rsplit_once("-v") {
        Some((head, version)) if is_number(version) => head,
        _ => name,
    };
    match name.rsplit_once('-') {
        Some((head, date)) if date.len() == 8 && is_number(date) => head.to_owned(),
        _ => name.to_owned(),
    }
}

/// Preference rank for Bedrock model/profile IDs sharing a foundation model.
/// Lower rank is preferred (`global.` = 0, regional geo = 1, bare foundation = 2).
pub fn bedrock_profile_rank(model_id: &str) -> u8 {
    match parse_bedrock_geo_prefix(model_id) {
        Some(BedrockGeoScope::Global) => 0,
        Some(_) => 1,
        None => 2,
    }
}

/// Derive a clean human-readable foundation model name from a Bedrock model ID.
pub fn bedrock_foundation_name(model_id: &str) -> String {
    let key = bedrock_foundation_key(model_id);
    let raw_model = key.split_once('.').map_or(key.as_str(), |(_, rest)| rest);
    let without_version = raw_model
        .split_once(':')
        .map_or(raw_model, |(head, _)| head);
    let cleaned = without_version
        .trim_end_matches("-v1")
        .trim_end_matches("-v2")
        .trim_end_matches("-v3");

    cleaned
        .split('-')
        .filter(|seg| !seg.is_empty())
        .filter(|seg| !(seg.len() == 8 && seg.bytes().all(|byte| byte.is_ascii_digit())))
        .map(|seg| {
            let mut chars = seg.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Derive a human-readable inference profile display name (e.g. `"Claude Sonnet 4 (US)"`).
pub fn bedrock_profile_name(model_id: &str) -> String {
    let base = bedrock_foundation_name(model_id);
    match parse_bedrock_geo_prefix(model_id) {
        Some(geo) => format!("{base} ({})", geo.display_label()),
        None => base,
    }
}

/// Reasoning / thinking wire API dialect expected by a Bedrock model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockReasoningApiKind {
    /// Model does not accept thinking/reasoning request fields.
    None,
    /// Anthropic adaptive thinking (`{"thinking":{"type":"adaptive"},"output_config":{"effort":...}}`).
    AnthropicAdaptive,
    /// Anthropic fixed-budget extended thinking (`{"thinking":{"type":"enabled","budget_tokens":N}}`).
    AnthropicFixedBudget,
    /// `OpenAI` on Bedrock (`{"reasoning":{"effort":...}}`).
    OpenAiReasoningEffort,
    /// Amazon Ergo (`{"reasoning":{"effort":...,"summary":"auto"}}`).
    AmazonErgoReasoningEffort,
    /// Amazon Nova reasoning (unsigned text-only replay).
    AmazonNovaTextOnly,
}

/// Wire placement for `SamplingParams::top_k` inside Bedrock Converse
/// `additionalModelRequestFields`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockTopKWire {
    /// Model does not accept `top_k`.
    #[default]
    None,
    /// Anthropic Claude wire field (`additionalModelRequestFields.top_k`).
    AnthropicTopK,
    /// Amazon Nova wire field (`additionalModelRequestFields.inferenceConfig.topK`).
    AmazonNovaInferenceTopK,
}

/// Sampling parameter constraints for a Bedrock foundation model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum BedrockSamplingCapabilities {
    /// Model accepts standard `temperature` and `topP` (including together) plus optional `top_k`.
    Unrestricted {
        /// Wire placement for `top_k` when supported.
        #[serde(default)]
        top_k: BedrockTopKWire,
    },
    /// Claude 3.x–4.6: `temperature` and `topP` are mutually exclusive, neither nor `top_k`
    /// may be sent while thinking is active, and `top_k` maps to `additionalModelRequestFields.top_k`.
    ClaudeStandard,
    /// Claude 4.7+ / Mythos / Fable 5+: rejects `top_k`, omits sampling while thinking is active,
    /// and only accepts fixed `temperature == 1.0` or `topP == 0.99` (mutually exclusive).
    ClaudeFixed,
}

impl Default for BedrockSamplingCapabilities {
    fn default() -> Self {
        Self::Unrestricted {
            top_k: BedrockTopKWire::None,
        }
    }
}

/// Supported Amazon Bedrock Converse `serviceTier` values for a model family.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockServiceTierCapabilities {
    /// Whether `serviceTier: {"type": "priority"}` is accepted.
    pub supports_priority: bool,
    /// Whether `serviceTier: {"type": "flex"}` is accepted.
    pub supports_flex: bool,
}

/// Per-model capability profile driving request encoding, thinking configuration,
/// prompt caching, tool-choice conflict resolution, sampling, service tiers, and image hoisting
/// on Amazon Bedrock.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "public serialized capability record; each flag is an independent model feature"
)]
pub struct BedrockModelCapabilities {
    pub reasoning_api: BedrockReasoningApiKind,
    /// Whether `thinking.display` (`summarized` / `omitted`) is accepted (Claude 4.7 / Fable 5).
    pub supports_thinking_display: bool,
    /// Default `thinking.display` when thinking is enabled on models that default to omitted.
    pub default_thinking_display: Option<BedrockThinkingDisplay>,
    /// Whether Anthropic thinking `block_binding.prefix_mismatch_behavior` is supported.
    pub supports_prefix_binding: bool,
    /// Whether `interleaved-thinking-2025-05-14` beta token is supported for fixed-budget thinking.
    pub supports_interleaved_thinking_beta: bool,
    /// Whether Anthropic `output_config.effort` is supported (adaptive Claude 4.6/4.7/Fable 5 only).
    pub supports_output_config_effort: bool,
    /// Whether the model accepts `"thinking": {"type": "disabled"}` (Claude 3.7–4.8, Opus/Sonnet 5,
    /// Haiku 5.5). Models that reject `"disabled"` (Claude Opus/Sonnet 5.5+, Fable, Mythos) receive
    /// only `"output_config": {"effort": "low"}` when thinking effort is `off`.
    #[serde(default)]
    pub supports_thinking_disabled: bool,
    /// Whether explicit `cachePoint` blocks are supported.
    pub supports_prompt_caching: bool,
    /// Whether extended `1h` TTL on `cachePoint` is supported.
    pub supports_extended_cache_ttl_1h: bool,
    /// Maximum number of explicit `cachePoint` checkpoints permitted per request.
    pub max_cache_checkpoints: usize,
    /// Whether forced `toolChoice` (`any` / `tool`) is accepted on this model.
    pub supports_forced_tool_choice: bool,
    /// Whether images inside `toolResult` blocks must be hoisted into sibling user blocks.
    pub requires_tool_result_image_hoisting: bool,
    /// Nominal default context window in tokens.
    pub default_context_window: u64,
    /// Model-specific sampling parameter constraints.
    #[serde(default)]
    pub sampling: BedrockSamplingCapabilities,
    /// Model-specific Bedrock `serviceTier` support (`priority` / `flex`).
    #[serde(default)]
    pub service_tiers: BedrockServiceTierCapabilities,
}

impl Default for BedrockModelCapabilities {
    fn default() -> Self {
        Self {
            reasoning_api: BedrockReasoningApiKind::None,
            supports_thinking_display: false,
            default_thinking_display: None,
            supports_prefix_binding: false,
            supports_interleaved_thinking_beta: false,
            supports_output_config_effort: false,
            supports_thinking_disabled: false,
            supports_prompt_caching: false,
            supports_extended_cache_ttl_1h: false,
            max_cache_checkpoints: 0,
            supports_forced_tool_choice: true,
            requires_tool_result_image_hoisting: false,
            default_context_window: 128_000,
            sampling: BedrockSamplingCapabilities::default(),
            service_tiers: BedrockServiceTierCapabilities::default(),
        }
    }
}

impl BedrockModelCapabilities {
    /// Returns `true` when this model accepts the non-default Bedrock `serviceTier` mapped from `tier`.
    pub const fn supports_service_tier(&self, tier: ServiceTier) -> bool {
        match tier {
            ServiceTier::Default => true,
            ServiceTier::Fast | ServiceTier::UltraFast => self.service_tiers.supports_priority,
            ServiceTier::Slow => self.service_tiers.supports_flex,
        }
    }

    /// Derive [`BedrockModelCapabilities`] from a Bedrock model ID, inference profile ID, or ARN.
    pub fn for_model(model_id: &str) -> Self {
        let key = bedrock_foundation_key(model_id);

        // Anthropic Claude & Fable families on Bedrock.
        // Older Claude generations (<= 4.6) are matched explicitly so newer/unlisted Claude models
        // (4.7, 4.8, 5, 5.5, Mythos, Fable, etc.) default safely to adaptive thinking, prompt
        // caching, and fixed-only sampling without sending rejected sampling parameters.
        // Per AWS Bedrock model cards, no Claude model supports Priority or Flex service tiers.
        if key.contains("claude") || key.contains("fable") {
            let no_service_tiers = BedrockServiceTierCapabilities::default();
            if key.contains("4-6") || key.contains("4.6") {
                return Self {
                    reasoning_api: BedrockReasoningApiKind::AnthropicAdaptive,
                    supports_thinking_display: false,
                    default_thinking_display: None,
                    supports_prefix_binding: true,
                    supports_interleaved_thinking_beta: false,
                    supports_output_config_effort: true,
                    supports_thinking_disabled: true,
                    supports_prompt_caching: true,
                    supports_extended_cache_ttl_1h: true,
                    max_cache_checkpoints: 4,
                    supports_forced_tool_choice: true,
                    requires_tool_result_image_hoisting: false,
                    default_context_window: 200_000,
                    sampling: BedrockSamplingCapabilities::ClaudeStandard,
                    service_tiers: no_service_tiers,
                };
            }
            if is_claude_4_0_to_4_5(&key) {
                return Self {
                    reasoning_api: BedrockReasoningApiKind::AnthropicFixedBudget,
                    supports_thinking_display: false,
                    default_thinking_display: None,
                    supports_prefix_binding: false,
                    supports_interleaved_thinking_beta: true,
                    supports_output_config_effort: false,
                    supports_thinking_disabled: true,
                    supports_prompt_caching: true,
                    supports_extended_cache_ttl_1h: true,
                    max_cache_checkpoints: 4,
                    supports_forced_tool_choice: true,
                    requires_tool_result_image_hoisting: false,
                    default_context_window: 200_000,
                    sampling: BedrockSamplingCapabilities::ClaudeStandard,
                    service_tiers: no_service_tiers,
                };
            }
            if key.contains("3-7") || key.contains("3.7") {
                // Claude 3.7 supports fixed-budget extended thinking, but does NOT support
                // the Claude 4 interleaved-thinking beta or adaptive `output_config.effort`.
                return Self {
                    reasoning_api: BedrockReasoningApiKind::AnthropicFixedBudget,
                    supports_thinking_display: false,
                    default_thinking_display: None,
                    supports_prefix_binding: false,
                    supports_interleaved_thinking_beta: false,
                    supports_output_config_effort: false,
                    supports_thinking_disabled: true,
                    supports_prompt_caching: true,
                    supports_extended_cache_ttl_1h: false,
                    max_cache_checkpoints: 4,
                    supports_forced_tool_choice: true,
                    requires_tool_result_image_hoisting: false,
                    default_context_window: 200_000,
                    sampling: BedrockSamplingCapabilities::ClaudeStandard,
                    service_tiers: no_service_tiers,
                };
            }
            if key.contains("3-5") || key.contains("3.5") {
                return Self {
                    reasoning_api: BedrockReasoningApiKind::None,
                    supports_thinking_display: false,
                    default_thinking_display: None,
                    supports_prefix_binding: false,
                    supports_interleaved_thinking_beta: false,
                    supports_output_config_effort: false,
                    supports_thinking_disabled: false,
                    supports_prompt_caching: true,
                    supports_extended_cache_ttl_1h: false,
                    max_cache_checkpoints: 4,
                    supports_forced_tool_choice: true,
                    requires_tool_result_image_hoisting: false,
                    default_context_window: 200_000,
                    sampling: BedrockSamplingCapabilities::ClaudeStandard,
                    service_tiers: no_service_tiers,
                };
            }
            if is_legacy_claude_pre_3_5(&key) {
                return Self {
                    reasoning_api: BedrockReasoningApiKind::None,
                    supports_thinking_display: false,
                    default_thinking_display: None,
                    supports_prefix_binding: false,
                    supports_interleaved_thinking_beta: false,
                    supports_output_config_effort: false,
                    supports_thinking_disabled: false,
                    supports_prompt_caching: false,
                    supports_extended_cache_ttl_1h: false,
                    max_cache_checkpoints: 0,
                    supports_forced_tool_choice: true,
                    requires_tool_result_image_hoisting: false,
                    default_context_window: 200_000,
                    sampling: BedrockSamplingCapabilities::ClaudeStandard,
                    service_tiers: no_service_tiers,
                };
            }
            return Self {
                reasoning_api: BedrockReasoningApiKind::AnthropicAdaptive,
                supports_thinking_display: true,
                default_thinking_display: Some(BedrockThinkingDisplay::Summarized),
                supports_prefix_binding: true,
                supports_interleaved_thinking_beta: false,
                supports_output_config_effort: true,
                supports_thinking_disabled: is_newer_claude_supporting_disabled_thinking(&key),
                supports_prompt_caching: true,
                supports_extended_cache_ttl_1h: true,
                max_cache_checkpoints: 4,
                supports_forced_tool_choice: false,
                requires_tool_result_image_hoisting: false,
                default_context_window: 200_000,
                sampling: BedrockSamplingCapabilities::ClaudeFixed,
                service_tiers: no_service_tiers,
            };
        }

        // OpenAI GPT-5 / GPT-OSS hosted on Amazon Bedrock.
        // Per AWS Bedrock model cards, only `gpt-oss` supports Priority and Flex tiers.
        if key.starts_with("openai.") || key.contains("gpt-5") || key.contains("gpt-oss") {
            let is_gpt_oss = key.contains("gpt-oss");
            let context_window = if is_gpt_oss { 128_000 } else { 256_000 };
            return Self {
                reasoning_api: BedrockReasoningApiKind::OpenAiReasoningEffort,
                supports_thinking_display: false,
                default_thinking_display: None,
                supports_prefix_binding: false,
                supports_interleaved_thinking_beta: false,
                supports_output_config_effort: false,
                supports_thinking_disabled: false,
                supports_prompt_caching: false,
                supports_extended_cache_ttl_1h: false,
                max_cache_checkpoints: 0,
                supports_forced_tool_choice: true,
                requires_tool_result_image_hoisting: true,
                default_context_window: context_window,
                sampling: BedrockSamplingCapabilities::default(),
                service_tiers: BedrockServiceTierCapabilities {
                    supports_priority: is_gpt_oss,
                    supports_flex: is_gpt_oss,
                },
            };
        }

        // Amazon Ergo (model card lists Flex only, not Priority).
        if key.contains("ergo") {
            return Self {
                reasoning_api: BedrockReasoningApiKind::AmazonErgoReasoningEffort,
                supports_thinking_display: false,
                default_thinking_display: None,
                supports_prefix_binding: false,
                supports_interleaved_thinking_beta: false,
                supports_output_config_effort: false,
                supports_thinking_disabled: false,
                supports_prompt_caching: true,
                supports_extended_cache_ttl_1h: false,
                max_cache_checkpoints: 2,
                supports_forced_tool_choice: true,
                requires_tool_result_image_hoisting: true,
                default_context_window: 256_000,
                sampling: BedrockSamplingCapabilities::default(),
                service_tiers: BedrockServiceTierCapabilities {
                    supports_priority: false,
                    supports_flex: true,
                },
            };
        }

        // Amazon Nova family (Nova Micro = 128K; Lite/Pro/Premier/Nova 2 = 300K).
        // Per AWS Bedrock model cards, Nova Pro and Nova 2 Lite support Priority & Flex;
        // Nova Lite v1 and Nova Micro support neither.
        if key.contains("amazon.nova") || key.contains("nova-") {
            let context_window = if key.contains("nova-micro") {
                128_000
            } else {
                300_000
            };
            let supports_tiers = key.contains("nova-pro") || key.contains("nova-2-lite");
            return Self {
                reasoning_api: BedrockReasoningApiKind::AmazonNovaTextOnly,
                supports_thinking_display: false,
                default_thinking_display: None,
                supports_prefix_binding: false,
                supports_interleaved_thinking_beta: false,
                supports_output_config_effort: false,
                supports_thinking_disabled: false,
                supports_prompt_caching: true,
                supports_extended_cache_ttl_1h: false,
                max_cache_checkpoints: 2,
                supports_forced_tool_choice: true,
                requires_tool_result_image_hoisting: true,
                default_context_window: context_window,
                sampling: BedrockSamplingCapabilities::Unrestricted {
                    top_k: BedrockTopKWire::AmazonNovaInferenceTopK,
                },
                service_tiers: BedrockServiceTierCapabilities {
                    supports_priority: supports_tiers,
                    supports_flex: supports_tiers,
                },
            };
        }

        // DeepSeek R1 / V3 on Bedrock (V3.2 supports Priority & Flex).
        if key.contains("deepseek") {
            let is_v3_2 = key.contains("v3.2") || key.contains("v3-2");
            return Self {
                reasoning_api: BedrockReasoningApiKind::None,
                supports_thinking_display: false,
                default_thinking_display: None,
                supports_prefix_binding: false,
                supports_interleaved_thinking_beta: false,
                supports_output_config_effort: false,
                supports_thinking_disabled: false,
                supports_prompt_caching: false,
                supports_extended_cache_ttl_1h: false,
                max_cache_checkpoints: 0,
                supports_forced_tool_choice: false,
                requires_tool_result_image_hoisting: true,
                default_context_window: 128_000,
                sampling: BedrockSamplingCapabilities::default(),
                service_tiers: BedrockServiceTierCapabilities {
                    supports_priority: is_v3_2,
                    supports_flex: is_v3_2,
                },
            };
        }

        // Qwen3 (except `qwen3-coder-next`) and Mistral Large 3 support Priority & Flex per AWS
        // Bedrock model cards; unknown and other Converse models omit service tiers by default.
        let is_mistral_large_3 =
            key.contains("mistral") && (key.contains("large-3") || key.contains("large3"));
        let is_qwen3 = key.contains("qwen3") && !key.contains("qwen3-coder-next");
        let supports_both_tiers = is_mistral_large_3 || is_qwen3;

        Self {
            reasoning_api: BedrockReasoningApiKind::None,
            supports_thinking_display: false,
            default_thinking_display: None,
            supports_prefix_binding: false,
            supports_interleaved_thinking_beta: false,
            supports_output_config_effort: false,
            supports_thinking_disabled: false,
            supports_prompt_caching: false,
            supports_extended_cache_ttl_1h: false,
            max_cache_checkpoints: 0,
            supports_forced_tool_choice: true,
            requires_tool_result_image_hoisting: true,
            default_context_window: 128_000,
            sampling: BedrockSamplingCapabilities::default(),
            service_tiers: BedrockServiceTierCapabilities {
                supports_priority: supports_both_tiers,
                supports_flex: supports_both_tiers,
            },
        }
    }

    /// Translate a normalized effort label (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`)
    /// into the appropriate [`BedrockThinkingConfig`] for this model family.
    pub fn thinking_config_for_effort(&self, effort: &str) -> Option<BedrockThinkingConfig> {
        let norm = effort.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return None;
        }
        match self.reasoning_api {
            BedrockReasoningApiKind::None | BedrockReasoningApiKind::AmazonNovaTextOnly => None,
            BedrockReasoningApiKind::AnthropicAdaptive => match norm.as_str() {
                "off" | "none" => Some(BedrockThinkingConfig::Disabled),
                "minimal" | "low" => Some(BedrockThinkingConfig::Adaptive {
                    effort: BedrockAdaptiveEffort::Low,
                    display: self.default_thinking_display,
                }),
                "medium" => Some(BedrockThinkingConfig::Adaptive {
                    effort: BedrockAdaptiveEffort::Medium,
                    display: self.default_thinking_display,
                }),
                "high" => Some(BedrockThinkingConfig::Adaptive {
                    effort: BedrockAdaptiveEffort::High,
                    display: self.default_thinking_display,
                }),
                "xhigh" | "max" => Some(BedrockThinkingConfig::Adaptive {
                    effort: BedrockAdaptiveEffort::Max,
                    display: self.default_thinking_display,
                }),
                _ => None,
            },
            BedrockReasoningApiKind::AnthropicFixedBudget => match norm.as_str() {
                "off" | "none" => Some(BedrockThinkingConfig::Disabled),
                "minimal" => Some(BedrockThinkingConfig::Enabled {
                    budget_tokens: 1_024,
                    display: self.default_thinking_display,
                    interleaved: self.supports_interleaved_thinking_beta,
                }),
                "low" => Some(BedrockThinkingConfig::Enabled {
                    budget_tokens: 2_048,
                    display: self.default_thinking_display,
                    interleaved: self.supports_interleaved_thinking_beta,
                }),
                "medium" => Some(BedrockThinkingConfig::Enabled {
                    budget_tokens: 4_096,
                    display: self.default_thinking_display,
                    interleaved: self.supports_interleaved_thinking_beta,
                }),
                "high" => Some(BedrockThinkingConfig::Enabled {
                    budget_tokens: 8_192,
                    display: self.default_thinking_display,
                    interleaved: self.supports_interleaved_thinking_beta,
                }),
                "xhigh" | "max" => Some(BedrockThinkingConfig::Enabled {
                    budget_tokens: 16_384,
                    display: self.default_thinking_display,
                    interleaved: self.supports_interleaved_thinking_beta,
                }),
                _ => None,
            },
            BedrockReasoningApiKind::OpenAiReasoningEffort => match norm.as_str() {
                "minimal" | "low" => Some(BedrockThinkingConfig::ReasoningEffort {
                    effort: "low".to_owned(),
                    summary: None,
                }),
                "medium" => Some(BedrockThinkingConfig::ReasoningEffort {
                    effort: "medium".to_owned(),
                    summary: None,
                }),
                "high" | "xhigh" | "max" => Some(BedrockThinkingConfig::ReasoningEffort {
                    effort: "high".to_owned(),
                    summary: None,
                }),
                _ => None,
            },
            BedrockReasoningApiKind::AmazonErgoReasoningEffort => match norm.as_str() {
                "minimal" | "low" => Some(BedrockThinkingConfig::ReasoningEffort {
                    effort: "low".to_owned(),
                    summary: Some(BedrockReasoningSummary::Auto),
                }),
                "medium" => Some(BedrockThinkingConfig::ReasoningEffort {
                    effort: "medium".to_owned(),
                    summary: Some(BedrockReasoningSummary::Auto),
                }),
                "high" | "xhigh" | "max" => Some(BedrockThinkingConfig::ReasoningEffort {
                    effort: "high".to_owned(),
                    summary: Some(BedrockReasoningSummary::Auto),
                }),
                _ => None,
            },
        }
    }
}

/// Returns `true` for legacy Claude 4.0, 4.1, and 4.5 foundation keys (excluding 4.6+).
fn is_claude_4_0_to_4_5(key: &str) -> bool {
    if key.contains("4-5")
        || key.contains("4.5")
        || key.contains("4-1")
        || key.contains("4.1")
        || key.contains("4-0")
        || key.contains("4.0")
    {
        return true;
    }
    for prefix in ["claude-opus-4", "claude-sonnet-4", "claude-haiku-4"] {
        if let Some(pos) = key.find(prefix) {
            let rest = key.get(pos + prefix.len()..).unwrap_or("");
            if rest.is_empty()
                || rest.starts_with(':')
                || rest.starts_with("-v")
                || rest.starts_with("-202")
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` for pre-3.5 legacy Claude models (Claude Instant, Claude 2, Claude 3.0).
fn is_legacy_claude_pre_3_5(key: &str) -> bool {
    key.contains("claude-instant")
        || key.contains("claude-v")
        || key.contains("claude-2")
        || (key.contains("claude-3-")
            && !key.contains("3-5")
            && !key.contains("3.5")
            && !key.contains("3-7")
            && !key.contains("3.7"))
}

/// Returns `true` for adaptive Claude models newer than 4.6 that still accept
/// `"thinking": {"type": "disabled"}` (Claude Opus 4.7, 4.8, 5; Sonnet 5; Haiku 5.5).
/// Claude Opus/Sonnet 5.5+, Fable, Mythos, and future models reject `"disabled"` with HTTP 400.
fn is_newer_claude_supporting_disabled_thinking(key: &str) -> bool {
    if key.contains("opus-4-7")
        || key.contains("opus-4.7")
        || key.contains("opus-4-8")
        || key.contains("opus-4.8")
        || key.contains("opus-5-0")
        || key.contains("opus-5.0")
        || key.contains("sonnet-5-0")
        || key.contains("sonnet-5.0")
        || key.contains("haiku-5-5")
        || key.contains("haiku-5.5")
    {
        return true;
    }
    for prefix in ["claude-opus-5", "claude-sonnet-5"] {
        if let Some(pos) = key.find(prefix) {
            let rest = key.get(pos + prefix.len()..).unwrap_or("");
            let has_date_suffix = rest.starts_with('-')
                && rest
                    .get(1..9)
                    .is_some_and(|digits| digits.bytes().all(|byte| byte.is_ascii_digit()));
            if rest.is_empty() || rest.starts_with(':') || rest.starts_with("-v") || has_date_suffix
            {
                return true;
            }
        }
    }
    false
}
