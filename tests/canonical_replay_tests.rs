//! What a Bedrock request contains and what a reply leaves in the transcript: prompt regions,
//! signed reasoning, native tool call IDs and refusals (RFC-0001 §4.4).

#![forbid(unsafe_code)]

use oms_contracts::{
    ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention,
    CanonicalMessage, ContentBlock, ContentDigest, DeliveryState, ExecutionContextScope,
    ExecutionOwner, InjectionReceipt, LogicalCallId, MessageRole, ModelRequestOptions, ModuleId,
    PromptRegion, ProviderAccountAffinity, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, ReplayAttachment, ReplayMode, RunId, SecretHandleId, SessionId,
    ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_provider_bedrock::{
    BedrockAuthMode, BedrockConfig, BedrockError, BedrockReasoningBlockKind,
    BedrockReasoningBlockRecord, BedrockSignedReasoningPayload, EncodeOptions,
    InMemoryContributionResolver, InMemoryReplayPayloadStore, LogicalCallIdAllocator,
    MalformedCorrelationKind, PROVIDER_MODULE_ID, ParseContext, ParseOptions, bedrock_model_family,
    encode_converse_request, encode_converse_request_with_options, encode_eventstream_json_event,
    parse_converse_stream_bytes_with_options, store_verified_payload,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

const MODEL: &str = "us.anthropic.claude-sonnet-4-20250514-v1:0";

fn config(account: &str, model: &str) -> BedrockConfig {
    BedrockConfig::new(
        "us-east-1",
        model,
        ProviderAccountAffinity::new(account).unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: SecretHandleId::new("bearer").unwrap(),
        },
    )
}

fn text(value: &str) -> ContentBlock {
    ContentBlock::Text {
        text: value.to_owned(),
    }
}

fn message(entry_id: u64, role: MessageRole, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: None,
        turn_id: TurnId::new(1),
        role,
        content,
        created_at_unix_ms: 1,
        injection_receipts: Vec::new(),
    }
}

fn plan(messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(2),
        attempt_id: AttemptId::new(1),
        model: MODEL.to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

fn receipt(id: &str, placement: PromptRegion, ordering_key: &str) -> InjectionReceipt {
    InjectionReceipt {
        injection_id: id.to_owned(),
        module_digest: ArtifactDigest::sha256_of(b"module"),
        config_digest: ContentDigest::sha256_of(b"config"),
        renderer_version: semver::Version::new(1, 0, 0),
        placement,
        ordering_key: ordering_key.to_owned(),
        rendered_content_ref: BlobRef::new(format!("blob:{id}")).unwrap(),
        rendered_content_digest: ContentDigest::sha256_of(id.as_bytes()),
        visibility_scope: ExecutionContextScope::UserGlobal,
        delivery_state: DeliveryState::Frozen,
        delivered_at_unix_ms: None,
    }
}

fn texts(blocks: &Value) -> Vec<&str> {
    blocks
        .as_array()
        .unwrap()
        .iter()
        .map(|block| block["text"].as_str().unwrap())
        .collect()
}

#[test]
fn every_prompt_region_is_sent_with_turn_text_after_the_question() {
    let mut request = plan(vec![message(1, MessageRole::User, vec![text("question")])]);
    request.rendered_contributions = vec![
        receipt("epoch", PromptRegion::CompactionEpoch, "a"),
        receipt("tail", PromptRegion::VolatileTail, "a"),
        receipt("recall-2", PromptRegion::TurnLocalRecall, "b"),
        receipt("recall-1", PromptRegion::TurnLocalRecall, "a"),
        receipt("history", PromptRegion::HistoricalExchanges, "a"),
        receipt("memory", PromptRegion::SessionStartMemory, "a"),
        receipt("tools", PromptRegion::ToolDefs, "a"),
        receipt("rules", PromptRegion::SystemInstructions, "a"),
    ];
    let mut resolver = InMemoryContributionResolver::new();
    for known in &request.rendered_contributions {
        resolver.insert(known.rendered_content_ref.clone(), &known.injection_id);
    }
    let options = EncodeOptions::new().with_contribution_resolver(&resolver);
    let config = config("account", MODEL);

    let body = encode_converse_request_with_options(&config, &request, &options)
        .unwrap()
        .body;
    assert_eq!(texts(&body["system"]), ["rules"]);
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(
        texts(&body["messages"][0]["content"]),
        [
            "tools", "memory", "history", "epoch", "question", "recall-1", "recall-2", "tail"
        ]
    );

    // A contribution without text would be recorded as delivered, so nothing is sent.
    request
        .rendered_contributions
        .push(receipt("lost", PromptRegion::TurnLocalRecall, "c"));
    let error = encode_converse_request_with_options(&config, &request, &options).unwrap_err();
    assert!(
        matches!(&error, BedrockError::UnresolvedContribution(lost) if lost.injection_id == "lost"),
        "{error:?}"
    );
}

#[test]
fn a_new_recall_leaves_the_history_before_it_unchanged_and_cached() {
    let config = config("account", MODEL).with_prompt_caching(true);
    let encode = |messages: Vec<CanonicalMessage>, recall: &str| {
        let mut request = plan(messages);
        request.rendered_contributions = vec![
            receipt("memory", PromptRegion::SessionStartMemory, "a"),
            receipt(recall, PromptRegion::TurnLocalRecall, "a"),
        ];
        let mut resolver = InMemoryContributionResolver::new();
        for known in &request.rendered_contributions {
            resolver.insert(known.rendered_content_ref.clone(), &known.injection_id);
        }
        let options = EncodeOptions::new().with_contribution_resolver(&resolver);
        encode_converse_request_with_options(&config, &request, &options)
            .unwrap()
            .body["messages"]
            .clone()
    };
    let cache_point = json!({ "cachePoint": { "type": "default" } });
    let first = vec![message(1, MessageRole::User, vec![text("first")])];
    let mut second = first.clone();
    second.push(message(2, MessageRole::Assistant, vec![text("answer")]));
    second.push(message(3, MessageRole::User, vec![text("second")]));

    let history = [json!({ "text": "memory" }), json!({ "text": "first" })];
    let before = encode(first, "recall-1");
    assert_eq!(
        before[0]["content"],
        json!([
            history[0], history[1], cache_point, { "text": "recall-1" }, cache_point
        ])
    );
    let after = encode(second, "recall-2");
    assert_eq!(after[0]["content"], json!(history));
    assert_eq!(
        after[2]["content"],
        json!([{ "text": "second" }, cache_point, { "text": "recall-2" }, cache_point])
    );
}

#[test]
fn requested_caching_stays_within_the_limits_of_the_config_and_the_model() {
    let nova = "amazon.nova-pro-v1:0";
    let mut request = plan(vec![message(1, MessageRole::User, vec![text("question")])]);
    request.model = nova.to_owned();
    let recall = receipt("recall", PromptRegion::TurnLocalRecall, "a");
    let mut resolver = InMemoryContributionResolver::new();
    resolver.insert(recall.rendered_content_ref.clone(), &recall.injection_id);
    request.rendered_contributions = vec![recall];

    let request_options =
        ModelRequestOptions::new().with_cache_retention(CacheRetention::Persistent);
    let options = EncodeOptions::new()
        .with_contribution_resolver(&resolver)
        .with_request_options(&request_options);
    let cache_points = |config: BedrockConfig| {
        encode_converse_request_with_options(&config, &request, &options)
            .unwrap()
            .body
            .to_string()
            .matches("cachePoint")
            .count()
    };

    // There are three places for a checkpoint, and Nova has a limit of two.
    let config = config("account", nova).with_system_override("rules");
    assert_eq!(cache_points(config.clone()), 2);
    assert_eq!(cache_points(config.with_max_cache_checkpoints(0)), 0);
}

#[test]
fn signed_reasoning_is_sent_only_from_a_compatible_attachment() {
    let store = InMemoryReplayPayloadStore::new();
    let payload = BedrockSignedReasoningPayload {
        response_id: None,
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        blocks: vec![BedrockReasoningBlockRecord {
            block_index: 0,
            kind: BedrockReasoningBlockKind::SignedText {
                text: "original thought".to_owned(),
                signature: "signature".to_owned(),
            },
        }],
    };
    let own = config("account-1", MODEL);
    let attachment = ReplayAttachment {
        owner: ModuleId::new(PROVIDER_MODULE_ID).unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1".to_owned(),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"base"),
        compatibility_key: own.compatibility_key(),
        payload_ref: store_verified_payload(Some(&store), serde_json::to_vec(&payload).unwrap())
            .unwrap(),
        replay_mode: ReplayMode::SignedBlock,
    };
    let mut request = plan(vec![
        message(1, MessageRole::User, vec![text("first")]),
        message(
            2,
            MessageRole::Assistant,
            vec![
                ContentBlock::Reasoning {
                    text: "[REDACTED] thought".to_owned(),
                    signature: Some("signature".to_owned()),
                },
                text("answer"),
            ],
        ),
        message(3, MessageRole::User, vec![text("second")]),
    ]);
    let options = EncodeOptions::new().with_replay_store(&store);
    let assistant_blocks = |config: &BedrockConfig, request: &ProviderRequestPlan| {
        encode_converse_request_with_options(config, request, &options)
            .unwrap()
            .body["messages"][1]["content"]
            .clone()
    };

    // No attachment: the canonical signature may come from any provider.
    assert_eq!(
        assistant_blocks(&own, &request),
        json!([{ "text": "answer" }])
    );

    request.replay_attachments = vec![attachment.clone()];
    assert_eq!(
        assistant_blocks(&own, &request),
        json!([
            { "reasoningContent": { "reasoningText": {
                "text": "original thought", "signature": "signature"
            } } },
            { "text": "answer" }
        ])
    );

    // The same attachment from another account or model family is left out.
    assert_eq!(
        assistant_blocks(&config("account-2", MODEL), &request),
        json!([{ "text": "answer" }])
    );
    let mut other_family = attachment;
    other_family.compatibility_key.model_compat_class =
        config("account-1", "us.anthropic.claude-opus-4-6-v1:0")
            .compatibility_key()
            .model_compat_class;
    request.replay_attachments = vec![other_family];
    assert_eq!(
        assistant_blocks(&own, &request),
        json!([{ "text": "answer" }])
    );
}

#[test]
fn model_family_ignores_geography_date_and_version_only() {
    for (model, family) in [
        (MODEL, "anthropic.claude-sonnet-4"),
        (
            "eu.anthropic.claude-sonnet-4-20250514-v2:0",
            "anthropic.claude-sonnet-4",
        ),
        (
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "anthropic.claude-sonnet-4-5",
        ),
        ("us.anthropic.claude-opus-4-7", "anthropic.claude-opus-4-7"),
        ("amazon.nova-micro-v1:0", "amazon.nova-micro"),
        (
            "arn:aws:bedrock:us-east-1:1:application-inference-profile/abc123",
            "abc123",
        ),
    ] {
        assert_eq!(bedrock_model_family(model), family);
    }
}

#[test]
fn calls_without_a_native_id_are_replayed_with_a_derived_one_and_orphans_are_an_error() {
    let call = |native_id: Option<&str>| {
        ContentBlock::ToolCall(ToolCallSpec {
            logical_call_id: LogicalCallId::new(7),
            provider_call_id: native_id.map(|id| ProviderCallId::new(id).unwrap()),
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: "read_file".to_owned(),
            arguments_json: json!({ "path": "a" }),
        })
    };
    let result = ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: LogicalCallId::new(7),
        provider_call_id: None,
        provider_item_id: None,
        tool_name: "read_file".to_owned(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput::text("ok"),
        },
    });
    let history = |calls: Vec<ContentBlock>| {
        plan(vec![
            message(1, MessageRole::User, vec![text("read it")]),
            message(2, MessageRole::Assistant, calls),
            message(3, MessageRole::Tool, vec![result.clone()]),
        ])
    };
    let config = config("account", MODEL);

    // The result takes the ID of its call.
    let body = encode_converse_request(&config, &history(vec![call(Some("tooluse_1"))]))
        .unwrap()
        .body;
    assert_eq!(
        body["messages"][2]["content"][0]["toolResult"]["toolUseId"],
        "tooluse_1"
    );

    // A call of a provider without native IDs, replayed after a switch to Bedrock.
    let body = encode_converse_request(&config, &history(vec![call(None)]))
        .unwrap()
        .body;
    assert_eq!(
        body["messages"][1]["content"][0]["toolUse"]["toolUseId"],
        "oms_call_7"
    );
    assert_eq!(
        body["messages"][2]["content"][0]["toolResult"]["toolUseId"],
        "oms_call_7"
    );

    // An ID that an older version invented for an Ollama call is replaced in call and result.
    let mut stored = history(vec![call(Some("ollama-call-0"))]);
    let ContentBlock::ToolResult(old) = &mut stored.messages[2].content[0] else {
        panic!("the last message has the result");
    };
    old.provider_call_id = Some(ProviderCallId::new("ollama-call-0").unwrap());
    let body = encode_converse_request(&config, &stored).unwrap().body;
    assert_eq!(
        body["messages"][1]["content"][0]["toolUse"]["toolUseId"],
        "oms_call_7"
    );
    assert_eq!(
        body["messages"][2]["content"][0]["toolResult"]["toolUseId"],
        "oms_call_7"
    );

    let mut conflict = history(vec![call(None)]);
    let ContentBlock::ToolResult(other) = &mut conflict.messages[2].content[0] else {
        panic!("the last message has the result");
    };
    other.provider_call_id = Some(ProviderCallId::new("oms_call_7").unwrap());
    for (request, expected) in [
        (
            history(vec![text("no call")]),
            MalformedCorrelationKind::MissingOrEmptyToolUseId,
        ),
        (conflict, MalformedCorrelationKind::DuplicateToolUseId),
    ] {
        let error = encode_converse_request(&config, &request).unwrap_err();
        let BedrockError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            ..
        } = error
        else {
            panic!("unexpected error: {error:?}");
        };
        assert_eq!(kind, expected);
        assert_eq!(logical_call_ids, [LogicalCallId::new(7)]);
    }
}

fn reply(stop_reason: &str) -> Vec<u8> {
    [
        ("messageStart", json!({ "role": "assistant" })),
        (
            "contentBlockDelta",
            json!({ "contentBlockIndex": 0, "delta": { "reasoningContent": {
                "text": "thought", "signature": "signature"
            } } }),
        ),
        (
            "contentBlockDelta",
            json!({ "contentBlockIndex": 1, "delta": { "text": "partial output" } }),
        ),
        (
            "contentBlockStart",
            json!({ "contentBlockIndex": 2, "start": { "toolUse": {
                "toolUseId": "tooluse_1", "name": "read_file"
            } } }),
        ),
        ("contentBlockStop", json!({ "contentBlockIndex": 2 })),
        ("messageStop", json!({ "stopReason": stop_reason })),
        (
            "metadata",
            json!({ "usage": { "inputTokens": 5, "outputTokens": 3 } }),
        ),
    ]
    .iter()
    .flat_map(|(event, payload)| encode_eventstream_json_event(event, payload).unwrap())
    .collect()
}

#[tokio::test]
async fn refused_and_filtered_replies_leave_no_content_to_replay() {
    let context = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"base"),
        compatibility_key: config("account", MODEL).compatibility_key(),
        now_unix_ms: 1,
        response_id: Some("response".to_owned()),
    };
    for (stop_reason, finish_reason) in [
        ("refusal", ProviderFinishReason::Refusal),
        ("guardrail_intervened", ProviderFinishReason::ContentFilter),
        ("content_filtered", ProviderFinishReason::ContentFilter),
        ("tool_use", ProviderFinishReason::ToolCalls),
    ] {
        let store = InMemoryReplayPayloadStore::new();
        let (event_tx, mut event_rx) = mpsc::channel(32);
        let result = parse_converse_stream_bytes_with_options(
            &reply(stop_reason),
            &context,
            &ParseOptions::default(),
            &LogicalCallIdAllocator::default(),
            Some(&store),
            &event_tx,
        )
        .await
        .unwrap()
        .turn_result;
        drop(event_tx);
        let mut diagnostics = Vec::new();
        let mut completed = 0;
        while let Some(event) = event_rx.recv().await {
            match event {
                ProviderEvent::RefusalDiagnostic { provider_code, .. } => {
                    diagnostics.push(provider_code);
                }
                ProviderEvent::Completed(_) => completed += 1,
                _ => {}
            }
        }

        assert_eq!(result.finish_reason, finish_reason, "{stop_reason}");
        assert_eq!(result.usage.output_tokens, 3);
        assert_eq!(completed, 1);
        if finish_reason == ProviderFinishReason::ToolCalls {
            assert_eq!(diagnostics, []);
            assert_eq!(result.assistant_content.len(), 3);
            assert_eq!(result.tool_calls.len(), 1);
            assert_ne!(result.replay_attachments, []);
        } else {
            assert_eq!(diagnostics, [Some(stop_reason.to_owned())]);
            assert!(result.assistant_content.is_empty(), "{stop_reason}");
            assert!(result.tool_calls.is_empty(), "{stop_reason}");
            assert!(result.replay_attachments.is_empty(), "{stop_reason}");
            assert!(store.is_empty(), "{stop_reason}");
        }
    }
}
