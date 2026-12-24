//! Mapping of Wave 0 [`ModelRequestOptions`] (`ServiceTier`, `CacheRetention`, `SamplingParams`)
//! onto Amazon Bedrock Converse Stream wire fields (`inferenceConfig`, `serviceTier`, `cachePoint`,
//! and model-specific `additionalModelRequestFields`).

use oms_contracts::{CacheRetention, ModelRequestOptions, SamplingParams, ServiceTier};
use serde_json::{Map, Value, json};

use crate::{
    config::{BedrockConfig, BedrockPromptCacheTtl},
    profiles::bedrock_foundation_key,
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
    request_options: Option<&ModelRequestOptions>,
) -> EffectiveCacheSettings {
    let retention = request_options.map_or(CacheRetention::Default, |opts| opts.cache_retention);
    let fallback_budget = if config.max_cache_checkpoints == 0 {
        2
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
        CacheRetention::Ephemeral => EffectiveCacheSettings {
            enabled: true,
            budget: fallback_budget,
            ttl: Some(BedrockPromptCacheTtl::Default5m),
        },
        CacheRetention::Persistent => EffectiveCacheSettings {
            enabled: true,
            budget: fallback_budget,
            ttl: Some(BedrockPromptCacheTtl::Extended1h),
        },
    }
}

pub(super) fn build_inference_config(
    config: &BedrockConfig,
    request_options: Option<&ModelRequestOptions>,
) -> Option<Value> {
    let sampling = request_options.and_then(|opts| opts.sampling.as_ref());
    let max_tokens = sampling
        .and_then(SamplingParams::max_output_tokens)
        .or(config.max_tokens);
    let temperature = sampling
        .and_then(SamplingParams::temperature)
        .or(config.temperature);
    let top_p = sampling.and_then(SamplingParams::top_p).or(config.top_p);
    let stop_sequences: &[String] = sampling.map_or(&[], SamplingParams::stop_sequences);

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
    (!inference.is_empty()).then_some(Value::Object(inference))
}

pub(super) fn apply_service_tier(
    config: &BedrockConfig,
    request_options: Option<&ModelRequestOptions>,
    root: &mut Map<String, Value>,
) {
    let effective_tier = request_options
        .map(|opts| opts.service_tier)
        .filter(|tier| *tier != ServiceTier::Default)
        .or(config.service_tier)
        .unwrap_or(ServiceTier::Default);
    if let Some(wire_tier) = bedrock_service_tier_wire(effective_tier) {
        root.insert("serviceTier".to_owned(), json!({ "type": wire_tier }));
    }
}

/// Apply `SamplingParams::top_k` into `additionalModelRequestFields` for model families whose
/// Bedrock Converse schema supports top-k sampling (Anthropic Claude/Fable `top_k` and Amazon
/// Nova `inferenceConfig.topK`).
pub(super) fn apply_top_k_field(
    model_id: &str,
    request_options: Option<&ModelRequestOptions>,
    additional_fields: &mut Option<Value>,
) {
    let Some(top_k) = request_options
        .and_then(|opts| opts.sampling.as_ref())
        .and_then(SamplingParams::top_k)
    else {
        return;
    };
    let key = bedrock_foundation_key(model_id);
    let is_anthropic = key.contains("claude") || key.contains("fable");
    let is_nova = key.contains("amazon.nova") || key.contains("nova-");
    if !is_anthropic && !is_nova {
        return;
    }

    let fields = additional_fields.get_or_insert_with(|| Value::Object(Map::new()));
    let Some(map) = fields.as_object_mut() else {
        return;
    };
    if is_anthropic {
        map.insert("top_k".to_owned(), json!(top_k));
    } else {
        let entry = map
            .entry("inferenceConfig".to_owned())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(inf_map) = entry.as_object_mut() {
            inf_map.insert("topK".to_owned(), json!(top_k));
        }
    }
}
