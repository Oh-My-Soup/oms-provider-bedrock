//! Mapping of [`ModelRequestOptions`] (`ServiceTier`, `CacheRetention`, `SamplingParams`)
//! onto Amazon Bedrock Converse Stream wire fields (`inferenceConfig`, `serviceTier`, `cachePoint`,
//! and model-specific `additionalModelRequestFields`) guarded by [`BedrockModelCapabilities`].

use oms_contracts::{CacheRetention, ModelRequestOptions, SamplingParams, ServiceTier};
use serde_json::{Map, Value, json};

use crate::{
    config::{BedrockConfig, BedrockPromptCacheTtl, BedrockThinkingConfig},
    error::BedrockError,
    profiles::{
        BedrockModelCapabilities, BedrockReasoningApiKind, BedrockSamplingCapabilities,
        BedrockTopKWire,
    },
};

/// Map a canonical [`ServiceTier`] to the Amazon Bedrock Converse `serviceTier.type` wire token.
///
/// Returns `None` for [`ServiceTier::Default`] so standard requests omit `serviceTier`.
pub const fn bedrock_service_tier_wire(tier: ServiceTier) -> Option<&'static str> {
    match tier {
        ServiceTier::Default => None,
        ServiceTier::Fast | ServiceTier::UltraFast => Some("priority"),
        ServiceTier::Slow => Some("flex"),
    }
}

pub(super) struct EffectiveCacheSettings {
    pub enabled: bool,
    pub budget: usize,
    pub ttl: Option<BedrockPromptCacheTtl>,
}

pub(super) fn resolve_cache_settings(
    config: &BedrockConfig,
    caps: &BedrockModelCapabilities,
    request_options: Option<&ModelRequestOptions>,
) -> EffectiveCacheSettings {
    let retention = request_options.map_or(CacheRetention::Default, |opts| opts.cache_retention);
    let fallback_budget = if config.max_cache_checkpoints == 0 {
        caps.max_cache_checkpoints.max(2)
    } else {
        config.max_cache_checkpoints
    };
    match retention {
        CacheRetention::Default => EffectiveCacheSettings {
            enabled: config.enable_prompt_caching || config.force_prompt_caching,
            budget: if config.force_prompt_caching {
                fallback_budget
            } else {
                config.max_cache_checkpoints
            },
            ttl: config.cache_ttl,
        },
        CacheRetention::Ephemeral | CacheRetention::Persistent => {
            if !caps.supports_prompt_caching && !config.force_prompt_caching {
                return EffectiveCacheSettings {
                    enabled: false,
                    budget: 0,
                    ttl: None,
                };
            }
            let ttl = match retention {
                CacheRetention::Persistent if caps.supports_extended_cache_ttl_1h => {
                    Some(BedrockPromptCacheTtl::Extended1h)
                }
                _ => Some(BedrockPromptCacheTtl::Default5m),
            };
            // A request can turn caching on, but not raise the limit of the config or the model.
            let budget = if config.force_prompt_caching {
                fallback_budget
            } else {
                config.max_cache_checkpoints.min(caps.max_cache_checkpoints)
            };
            EffectiveCacheSettings {
                enabled: true,
                budget,
                ttl,
            }
        }
    }
}

pub(super) fn is_thinking_active(
    caps: &BedrockModelCapabilities,
    thinking: Option<&BedrockThinkingConfig>,
) -> bool {
    match thinking {
        Some(
            BedrockThinkingConfig::Enabled { .. }
            | BedrockThinkingConfig::Adaptive { .. }
            | BedrockThinkingConfig::ReasoningEffort { .. },
        ) => true,
        Some(BedrockThinkingConfig::Disabled) => {
            caps.reasoning_api == BedrockReasoningApiKind::AnthropicAdaptive
                && !caps.supports_thinking_disabled
        }
        None => false,
    }
}

const FLOAT_EPSILON: f64 = 1e-6;

fn is_close(value: f64, expected: f64) -> bool {
    (value - expected).abs() <= FLOAT_EPSILON
}

/// Refuse sampling values of a request that would not reach the model or that it rejects (`CS-34`).
///
/// Without this, the turn would run with other settings than the caller asked for. Values in
/// [`BedrockConfig`] are defaults for every model and are left out instead. The only value that a
/// model accepts is allowed, even where it is not sent, because the model uses it anyway.
fn reject_unsupported_sampling(
    caps: &BedrockModelCapabilities,
    effective_thinking: Option<&BedrockThinkingConfig>,
    sampling: &SamplingParams,
) -> Result<(), BedrockError> {
    let thinking_active = is_thinking_active(caps, effective_thinking);
    let accepts_temperature = |value: f64| match caps.sampling {
        // Converse itself has a maximum of 1.0 for all models.
        BedrockSamplingCapabilities::Unrestricted { .. } => value <= 1.0,
        BedrockSamplingCapabilities::ClaudeStandard if !thinking_active => value <= 1.0,
        BedrockSamplingCapabilities::ClaudeStandard | BedrockSamplingCapabilities::ClaudeFixed => {
            is_close(value, 1.0)
        }
    };
    let accepts_top_p = |value: f64| match caps.sampling {
        BedrockSamplingCapabilities::Unrestricted { .. } => true,
        BedrockSamplingCapabilities::ClaudeStandard => {
            !thinking_active && sampling.temperature().is_none()
        }
        BedrockSamplingCapabilities::ClaudeFixed => {
            is_close(value, 0.99) && sampling.temperature().is_none()
        }
    };

    let mut refused = Vec::new();
    if sampling
        .temperature()
        .is_some_and(|value| !accepts_temperature(value))
    {
        refused.push("sampling.temperature");
    }
    if sampling.top_p().is_some_and(|value| !accepts_top_p(value)) {
        refused.push("sampling.top_p");
    }
    if sampling.top_k().is_some() && top_k_wire(caps, effective_thinking) == BedrockTopKWire::None {
        refused.push("sampling.top_k");
    }

    if refused.is_empty() {
        return Ok(());
    }
    Err(BedrockError::InvalidConfig(format!(
        "the model does not accept these sampling options with the requested values and thinking mode: {}",
        refused.join(", ")
    )))
}

pub(super) fn build_inference_config(
    config: &BedrockConfig,
    caps: &BedrockModelCapabilities,
    effective_thinking: Option<&BedrockThinkingConfig>,
    plan_has_tools: bool,
    request_options: Option<&ModelRequestOptions>,
) -> Result<Option<Value>, BedrockError> {
    let sampling = request_options.and_then(|opts| opts.sampling.as_ref());
    if let Some(sampling) = sampling {
        reject_unsupported_sampling(caps, effective_thinking, sampling)?;
    }

    let max_tokens = sampling
        .and_then(SamplingParams::max_output_tokens)
        .or(config.max_tokens);

    // AWS Bedrock requires `maxTokens > thinking.budget_tokens` for fixed-budget thinking
    // unless interleaved thinking is enabled with tools.
    if let Some(BedrockThinkingConfig::Enabled {
        budget_tokens,
        interleaved,
        ..
    }) = effective_thinking
    {
        if !(*interleaved && plan_has_tools) {
            if let Some(tokens) = max_tokens {
                if tokens <= *budget_tokens {
                    return Err(BedrockError::InvalidConfig(format!(
                        "effective `maxTokens` ({tokens}) must exceed `thinking.budget_tokens` ({budget_tokens})"
                    )));
                }
            }
        }
    }

    let req_temperature = sampling.and_then(SamplingParams::temperature);
    let req_top_p = sampling.and_then(SamplingParams::top_p);
    let mut temperature = req_temperature.or(config.temperature);
    let mut top_p = req_top_p.or(config.top_p);
    let stop_sequences: &[String] = sampling.map_or(&[], SamplingParams::stop_sequences);

    let thinking_active = is_thinking_active(caps, effective_thinking);
    match caps.sampling {
        BedrockSamplingCapabilities::Unrestricted { .. } => {}
        BedrockSamplingCapabilities::ClaudeStandard => {
            if thinking_active {
                temperature = None;
                top_p = None;
            }
            if temperature.is_some() && top_p.is_some() {
                // Prefer the caller's explicit request_options parameter when only top_p was
                // requested; otherwise keep temperature so Claude does not reject the pair.
                if req_top_p.is_some() && req_temperature.is_none() {
                    temperature = None;
                } else {
                    top_p = None;
                }
            }
        }
        BedrockSamplingCapabilities::ClaudeFixed => {
            if thinking_active {
                temperature = None;
                top_p = None;
            } else {
                temperature = temperature.filter(|&temp| is_close(temp, 1.0));
                top_p = top_p.filter(|&nucleus| is_close(nucleus, 0.99));
                if temperature.is_some() && top_p.is_some() {
                    if req_top_p.is_some() && req_temperature.is_none() {
                        temperature = None;
                    } else {
                        top_p = None;
                    }
                }
            }
        }
    }

    let mut inference = Map::new();
    if let Some(tokens) = max_tokens {
        inference.insert("maxTokens".to_owned(), json!(tokens));
    }
    if let Some(temp) = temperature {
        inference.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(nucleus) = top_p {
        inference.insert("topP".to_owned(), json!(nucleus));
    }
    if !stop_sequences.is_empty() {
        inference.insert("stopSequences".to_owned(), json!(stop_sequences));
    }
    Ok((!inference.is_empty()).then_some(Value::Object(inference)))
}

pub(super) fn apply_service_tier(
    config: &BedrockConfig,
    caps: &BedrockModelCapabilities,
    request_options: Option<&ModelRequestOptions>,
    root: &mut Map<String, Value>,
) {
    let effective_tier = request_options
        .map(|opts| opts.service_tier)
        .filter(|tier| *tier != ServiceTier::Default)
        .or(config.service_tier)
        .unwrap_or(ServiceTier::Default);
    if !caps.supports_service_tier(effective_tier) {
        return;
    }
    if let Some(wire_tier) = bedrock_service_tier_wire(effective_tier) {
        root.insert("serviceTier".to_owned(), json!({ "type": wire_tier }));
    }
}

/// Where `top_k` goes in the request, or [`BedrockTopKWire::None`] when the model does not accept it
/// under the active thinking configuration.
fn top_k_wire(
    caps: &BedrockModelCapabilities,
    effective_thinking: Option<&BedrockThinkingConfig>,
) -> BedrockTopKWire {
    match caps.sampling {
        BedrockSamplingCapabilities::Unrestricted { top_k } => top_k,
        BedrockSamplingCapabilities::ClaudeStandard
            if !is_thinking_active(caps, effective_thinking) =>
        {
            BedrockTopKWire::AnthropicTopK
        }
        BedrockSamplingCapabilities::ClaudeStandard | BedrockSamplingCapabilities::ClaudeFixed => {
            BedrockTopKWire::None
        }
    }
}

/// Apply `SamplingParams::top_k` into `additionalModelRequestFields`. [`build_inference_config`]
/// has already refused it for models that do not accept it.
pub(super) fn apply_top_k_field(
    caps: &BedrockModelCapabilities,
    effective_thinking: Option<&BedrockThinkingConfig>,
    request_options: Option<&ModelRequestOptions>,
    additional_fields: &mut Option<Value>,
) {
    let Some(top_k) = request_options
        .and_then(|opts| opts.sampling.as_ref())
        .and_then(SamplingParams::top_k)
    else {
        return;
    };

    match top_k_wire(caps, effective_thinking) {
        BedrockTopKWire::None => {}
        BedrockTopKWire::AnthropicTopK => {
            let fields = additional_fields.get_or_insert_with(|| Value::Object(Map::new()));
            if let Some(map) = fields.as_object_mut() {
                map.insert("top_k".to_owned(), json!(top_k));
            }
        }
        BedrockTopKWire::AmazonNovaInferenceTopK => {
            let fields = additional_fields.get_or_insert_with(|| Value::Object(Map::new()));
            if let Some(map) = fields.as_object_mut() {
                let entry = map
                    .entry("inferenceConfig".to_owned())
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Some(inf_map) = entry.as_object_mut() {
                    inf_map.insert("topK".to_owned(), json!(top_k));
                }
            }
        }
    }
}
