//! Regression suite for `oms-provider-bedrock` pre-delta retries, multimodal image encoding,
//! and capability-aware `ModelRequestOptions`:
//! - Shared pre-delta transient HTTP retries (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`)
//!   with `Retry-After` / `retry-after-ms` honoring and `x-should-retry` / zero-quota guards
//! - Strict post-delta no-retry invariant (`R9`, `R13`) and brokered `RedirectPolicy::DenyAll` (`R19`)
//! - Safe benign empty-completion retry with zero duplicate downstream events, plus prompt
//!   `RequestAcknowledged` and `UsageUpdate` delivery on malformed tool-call responses
//! - Real multimodal `ImageRef` native Bedrock Converse wire encoding (`image/png`, `image/jpeg`,
//!   `image/jpg`, `image/webp`, `image/gif`) with text placeholder fallback for unresolvable
//!   images and fail-closed SHA-256 digest mismatch rejection
//! - Capability-aware `ModelRequestOptions` (`ServiceTier`, `CacheRetention`, `SamplingParams`)
//!   through `Provider::stream_turn_with_options` and `ProviderRequestEnvelope`.

#![forbid(unsafe_code)]
#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use base64::Engine as _;
use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention,
    CanonicalMessage, ContentBlock, ContentDigest, ExecutionOwner, HttpBrokerRequest,
    HttpBrokerResponse, LogicalCallId, MessageRole, ModelRequestOptions, MountMode,
    ProviderAccountAffinity, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, RedirectPolicy, RunId, SamplingParams, SchedulingClass, SecretHandleId,
    ServiceTier, SessionId, SpeculationClass, ToolCallSpec, ToolDescriptor, ToolOutcome,
    ToolOutput, ToolResultBlock, TurnId,
};
use oms_provider_bedrock::{
    AwsBrokerSecretEntry, AwsCredentials, BEDROCK_INTERLEAVED_THINKING_BETA,
    BEDROCK_MAX_INLINE_IMAGE_BYTES, BEDROCK_MAX_REQUEST_IMAGES,
    BEDROCK_THINKING_BINDING_CONTROLS_BETA, BedrockAdaptiveEffort, BedrockAuthMode, BedrockConfig,
    BedrockConverseProvider, BedrockError, BedrockModelCapabilities, BedrockPrefixMismatchBehavior,
    BedrockPromptCacheTtl, BedrockReasoningApiKind, BedrockSamplingCapabilities,
    BedrockThinkingConfig, BedrockToolChoice, EncodeOptions, FixedClock, ImageEncodeError,
    ImagePayloadLookup, ImagePayloadResolver, InMemoryImagePayloadResolver, RetryPolicy,
    ScopedAwsCredentialBroker, bedrock_image_format, bedrock_service_tier_wire,
    encode_converse_request_with_options, encode_eventstream_exception,
    encode_eventstream_json_event, is_retryable_status, resolve_bedrock_converse_endpoint,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ScopedHttpCredentialBroker, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

const CLAUDE_MODEL: &str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0";

#[derive(Debug, Clone)]
struct CapturedRequest {
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let bytes_read = stream.read(&mut tmp).await.expect("read HTTP request");
        if bytes_read == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..bytes_read]);
        if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_text.split("\r\n");
    let _request_line = lines.next();
    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;

    for line in lines {
        if let Some((raw_name, raw_value)) = line.split_once(':') {
            let key = raw_name.trim().to_ascii_lowercase();
            let value = raw_value.trim().to_owned();
            if key == "content-length" {
                content_length = value.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, value);
        }
    }

    let already_read = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_length > already_read {
        let mut rest = vec![0u8; content_length - already_read];
        stream
            .read_exact(&mut rest)
            .await
            .expect("read HTTP request body");
        body.extend_from_slice(&rest);
    }

    CapturedRequest { headers, body }
}

fn user_message(entry_id: u64, turn_id: u64, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(turn_id),
        role: MessageRole::User,
        content,
        created_at_unix_ms: 1_781_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn build_plan(model: &str, messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::initial(),
        attempt_id: AttemptId::initial(),
        model: model.to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-bedrock-tests").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"bedrock-test-plan"),
    }
}

fn text_converse_stream(reply: &str) -> Vec<u8> {
    let mut wire = Vec::new();
    wire.extend(
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
    );
    wire.extend(
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "text": reply } }),
        )
        .unwrap(),
    );
    wire.extend(
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "end_turn" })).unwrap(),
    );
    wire.extend(
        encode_eventstream_json_event(
            "metadata",
            &json!({ "usage": { "inputTokens": 15, "outputTokens": 8 } }),
        )
        .unwrap(),
    );
    wire
}

fn empty_converse_stream(stop_reason: &str, output_tokens: u64) -> Vec<u8> {
    let mut wire = Vec::new();
    wire.extend(
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
    );
    wire.extend(
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": stop_reason }))
            .unwrap(),
    );
    wire.extend(
        encode_eventstream_json_event(
            "metadata",
            &json!({ "usage": { "inputTokens": 10, "outputTokens": output_tokens } }),
        )
        .unwrap(),
    );
    wire
}

async fn drain_events(mut receiver: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(event) = receiver.recv().await {
        events.push(event);
    }
    events
}

fn bearer_broker_and_config(
    base_url: &str,
    model_id: &str,
    handle_name: &str,
    secret_value: &str,
) -> (Arc<ScopedHttpCredentialBroker>, BedrockConfig) {
    let endpoint =
        resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(base_url)).unwrap();
    let parsed = Url::parse(&endpoint).unwrap();
    let origin = canonical_origin(&parsed).unwrap();
    let handle = SecretHandleId::new(handle_name).unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    broker
        .register_secret(
            BrokerSecretEntry::new(
                handle.clone(),
                secret_value,
                vec![origin],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();
    let config = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-bedrock-tests").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: handle,
        },
    )
    .with_base_url(base_url);
    (broker, config)
}

#[tokio::test]
async fn pre_delta_transient_http_statuses_retry_with_retry_after_and_preserve_broker_security() {
    for status in [408u16, 424, 429, 500, 502, 503, 504, 529] {
        assert!(is_retryable_status(status), "status {status}");
    }
    for status in [400u16, 401, 403, 404, 422] {
        assert!(!is_retryable_status(status), "status {status}");
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let captured = Arc::new(Mutex::new(Vec::<CapturedRequest>::new()));
    let captured_srv = Arc::clone(&captured);

    let ok_wire = text_converse_stream("Recovered after 429/529/503!");
    let server = tokio::spawn(async move {
        let mut responses: VecDeque<Vec<u8>> = VecDeque::from([
            b"HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 0.03\r\nContent-Length: 26\r\nConnection: close\r\n\r\n{\"message\":\"rate limited\"}".to_vec(),
            b"HTTP/1.1 529 Overloaded\r\nContent-Type: application/json\r\nretry-after-ms: 25\r\nContent-Length: 24\r\nConnection: close\r\n\r\n{\"message\":\"overloaded\"}".to_vec(),
            b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 25\r\nConnection: close\r\n\r\n{\"message\":\"unavailable\"}".to_vec(),
            {
                let mut resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nx-amzn-requestid: req-final\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    ok_wire.len()
                )
                .into_bytes();
                resp.extend_from_slice(&ok_wire);
                resp
            },
        ]);
        while let Some(response) = responses.pop_front() {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_srv.lock().unwrap().push(req);
            socket.write_all(&response).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (broker, config) = bearer_broker_and_config(
        &base_url,
        CLAUDE_MODEL,
        "bedrock-retry-bearer",
        "secret-bedrock-tok",
    );
    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(5))
        .with_max_delay(Duration::from_millis(100))
        .with_max_total_wait(Duration::from_secs(5));
    let provider = BedrockConverseProvider::new_with_bearer(config, broker)
        .unwrap()
        .with_retry_policy(policy)
        .with_clock(Arc::new(FixedClock::new(1_781_000_000_000)));
    assert_eq!(provider.retry_policy(), policy);

    let plan = build_plan(
        CLAUDE_MODEL,
        vec![user_message(
            1,
            1,
            vec![ContentBlock::Text {
                text: "retry me".to_owned(),
            }],
        )],
    );
    let (event_tx, event_rx) = mpsc::channel(32);
    let started = Instant::now();
    let result = Provider::stream_turn(&provider, plan, event_tx)
        .await
        .unwrap();
    let elapsed = started.elapsed();
    let events = drain_events(event_rx).await;
    server.await.unwrap();

    assert!(
        elapsed >= Duration::from_millis(45),
        "expected Retry-After delays to be honored (elapsed={elapsed:?})"
    );
    assert_eq!(result.response_id.as_deref(), Some("req-final"));
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered after 429/529/503!".to_owned(),
        }]
    );

    let ack_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
        .count();
    let completed_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::Completed(_)))
        .count();
    assert_eq!(ack_count, 1);
    assert_eq!(completed_count, 1);

    {
        let requests = captured.lock().unwrap();
        assert_eq!(requests.len(), 4);
        for request in requests.iter() {
            assert_eq!(
                request.headers.get("authorization").map(String::as_str),
                Some("Bearer secret-bedrock-tok")
            );
        }
    }

    // RedirectPolicy::DenyAll MUST still fail closed on the first attempt without retrying.
    let redirect_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redirect_base = format!("http://{}", redirect_listener.local_addr().unwrap());
    let redirect_hits = Arc::new(AtomicUsize::new(0));
    let redirect_hits_srv = Arc::clone(&redirect_hits);
    let redirect_server = tokio::spawn(async move {
        let (mut socket, _) = redirect_listener.accept().await.unwrap();
        redirect_hits_srv.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut socket).await;
        socket
            .write_all(
                b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:9/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        let _ = socket.shutdown().await;
    });
    let (redirect_broker, redirect_cfg) = bearer_broker_and_config(
        &redirect_base,
        CLAUDE_MODEL,
        "bedrock-redirect-bearer",
        "secret-redirect-tok",
    );
    let redirect_provider = BedrockConverseProvider::new_with_bearer(
        redirect_cfg.with_retry_policy(policy),
        redirect_broker,
    )
    .unwrap();
    let (redirect_tx, _redirect_rx) = mpsc::channel(8);
    let redirect_err = redirect_provider
        .stream_turn_typed(
            build_plan(
                CLAUDE_MODEL,
                vec![user_message(
                    1,
                    1,
                    vec![ContentBlock::Text {
                        text: "deny redirect".to_owned(),
                    }],
                )],
            ),
            redirect_tx,
        )
        .await
        .unwrap_err();
    redirect_server.await.unwrap();
    assert!(matches!(
        redirect_err,
        BedrockError::Broker(SdkError::CapabilityDenied(_))
    ));
    assert_eq!(redirect_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn non_retryable_rate_limit_headers_stop_retries_immediately() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let hit_count = Arc::new(AtomicUsize::new(0));
    let hit_count_srv = Arc::clone(&hit_count);

    let server = tokio::spawn(async move {
        let replies: [&[u8]; 2] = [
            b"HTTP/1.1 503 Service Unavailable\r\nX-Should-Retry: false\r\nContent-Type: application/json\r\nContent-Length: 23\r\nConnection: close\r\n\r\n{\"message\":\"do not try\"}",
            b"HTTP/1.1 429 Too Many Requests\r\nx-ratelimit-limit-requests: 0\r\nRetry-After: 1\r\nContent-Type: application/json\r\nContent-Length: 22\r\nConnection: close\r\n\r\n{\"message\":\"no quota!\"}",
        ];
        for reply in replies {
            let (mut socket, _) = listener.accept().await.unwrap();
            hit_count_srv.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut socket).await;
            socket.write_all(reply).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (broker, config) = bearer_broker_and_config(
        &base_url,
        CLAUDE_MODEL,
        "bedrock-noretry-hdr",
        "secret-noretry-tok",
    );
    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(5));
    let provider =
        BedrockConverseProvider::new_with_bearer(config.with_retry_policy(policy), broker).unwrap();

    let plan = build_plan(
        CLAUDE_MODEL,
        vec![user_message(
            1,
            1,
            vec![ContentBlock::Text {
                text: "probe".to_owned(),
            }],
        )],
    );

    let (tx_first, _rx_first) = mpsc::channel(8);
    let first_err = provider
        .stream_turn_typed(plan.clone(), tx_first)
        .await
        .unwrap_err();
    assert!(matches!(
        first_err,
        BedrockError::HttpStatus {
            status: 503,
            retryable: false,
            ..
        }
    ));

    let (tx_second, _rx_second) = mpsc::channel(8);
    let second_err = provider
        .stream_turn_typed(plan, tx_second)
        .await
        .unwrap_err();
    assert!(matches!(
        second_err,
        BedrockError::HttpStatus {
            status: 429,
            retryable: false,
            ..
        }
    ));

    server.await.unwrap();
    assert_eq!(hit_count.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn mid_stream_retryable_failure_never_retries_after_delta_emitted() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);

    let mut text_then_throttle = Vec::new();
    text_then_throttle.extend(
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
    );
    text_then_throttle.extend(
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "text": "partial output" } }),
        )
        .unwrap(),
    );
    text_then_throttle
        .extend(encode_eventstream_exception("throttlingException", "mid-stream limit").unwrap());

    let mut reasoning_then_eof = Vec::new();
    reasoning_then_eof.extend(
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
    );
    reasoning_then_eof.extend(
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "reasoningContent": { "text": "thinking..." } } }),
        )
        .unwrap(),
    );

    let server = tokio::spawn(async move {
        for payload in [text_then_throttle, reasoning_then_eof] {
            let (mut socket, _) = listener.accept().await.unwrap();
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut socket).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&payload).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (broker, config) = bearer_broker_and_config(
        &base_url,
        CLAUDE_MODEL,
        "bedrock-postdelta-bearer",
        "secret-postdelta-tok",
    );
    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(5));
    let provider =
        BedrockConverseProvider::new_with_bearer(config.with_retry_policy(policy), broker).unwrap();

    let plan = build_plan(
        CLAUDE_MODEL,
        vec![user_message(
            1,
            1,
            vec![ContentBlock::Text {
                text: "stream".to_owned(),
            }],
        )],
    );

    let (tx_text, rx_text) = mpsc::channel(16);
    let err_text = provider
        .stream_turn_typed(plan.clone(), tx_text)
        .await
        .unwrap_err();
    let events_text = drain_events(rx_text).await;
    assert!(matches!(
        err_text,
        BedrockError::StreamException {
            status: 429,
            retryable: true,
            ..
        }
    ));
    assert!(events_text.iter().any(
        |event| matches!(event, ProviderEvent::TextDelta { delta } if delta == "partial output")
    ));

    let (tx_reason, rx_reason) = mpsc::channel(16);
    let err_reason = provider
        .stream_turn_typed(plan, tx_reason)
        .await
        .unwrap_err();
    let events_reason = drain_events(rx_reason).await;
    assert!(matches!(err_reason, BedrockError::IncompleteStream(_)));
    assert!(events_reason.iter().any(
        |event| matches!(event, ProviderEvent::ReasoningDelta { delta } if delta == "thinking...")
    ));

    server.await.unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn benign_empty_completion_retries_without_duplicating_events_and_respects_skip_rules() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);

    let payloads = vec![
        // Turn A: benign empty completion followed by visible reply.
        ("req-empty-a1", empty_converse_stream("end_turn", 0)),
        ("req-empty-a2", text_converse_stream("Recovered reply")),
        // Turn B: two benign empty completions exhausting empty_completion_retries = 1.
        ("req-empty-b1", empty_converse_stream("end_turn", 0)),
        ("req-empty-b2", empty_converse_stream("end_turn", 0)),
        // Turn C: refusal with 0 output tokens MUST NOT retry.
        ("req-refusal", empty_converse_stream("refusal", 0)),
        // Turn D: outputTokens > 1 MUST NOT retry.
        ("req-tokens", empty_converse_stream("end_turn", 5)),
    ];

    let server = tokio::spawn(async move {
        for (req_id, payload) in payloads {
            let (mut socket, _) = listener.accept().await.unwrap();
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut socket).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nx-amzn-requestid: {req_id}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&payload).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (broker, config) = bearer_broker_and_config(
        &base_url,
        CLAUDE_MODEL,
        "bedrock-empty-bearer",
        "secret-empty-tok",
    );
    let policy = RetryPolicy::default()
        .with_max_attempts(1)
        .with_base_delay(Duration::from_millis(5))
        .with_empty_completion_retries(1);
    let provider =
        BedrockConverseProvider::new_with_bearer(config.with_retry_policy(policy), broker).unwrap();

    let plan = build_plan(
        CLAUDE_MODEL,
        vec![user_message(
            1,
            1,
            vec![ContentBlock::Text {
                text: "say something".to_owned(),
            }],
        )],
    );

    // Turn A: recovers on attempt 2 with exactly one Ack, one UsageUpdate, one Completed.
    let (tx_recover, rx_recover) = mpsc::channel(32);
    let res_recover = provider
        .stream_turn_typed(plan.clone(), tx_recover)
        .await
        .unwrap();
    let ev_recover = drain_events(rx_recover).await;
    assert_eq!(res_recover.response_id.as_deref(), Some("req-empty-a2"));
    assert_eq!(
        res_recover.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered reply".to_owned(),
        }]
    );
    assert_eq!(
        ev_recover
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert_eq!(
        ev_recover
            .iter()
            .filter(|event| matches!(event, ProviderEvent::UsageUpdate(_)))
            .count(),
        1
    );
    assert_eq!(
        ev_recover
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // Turn B: exhausts retry budget cleanly, delivering final empty turn once.
    let (tx_exhaust, rx_exhaust) = mpsc::channel(32);
    let res_exhaust = provider
        .stream_turn_typed(plan.clone(), tx_exhaust)
        .await
        .unwrap();
    let ev_exhaust = drain_events(rx_exhaust).await;
    assert_eq!(res_exhaust.response_id.as_deref(), Some("req-empty-b2"));
    assert_eq!(res_exhaust.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(res_exhaust.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(
        ev_exhaust
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert_eq!(
        ev_exhaust
            .iter()
            .filter(|event| matches!(event, ProviderEvent::UsageUpdate(_)))
            .count(),
        1
    );
    assert_eq!(
        ev_exhaust
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // Turn C: refusal is never retried.
    let (tx_refusal, _rx_refusal) = mpsc::channel(16);
    let res_refusal = provider
        .stream_turn_typed(plan.clone(), tx_refusal)
        .await
        .unwrap();
    assert_eq!(res_refusal.response_id.as_deref(), Some("req-refusal"));
    assert_eq!(res_refusal.finish_reason, ProviderFinishReason::Refusal);

    // Turn D: output_tokens > 1 is never retried.
    let (tx_tokens, _rx_tokens) = mpsc::channel(16);
    let res_tokens = provider.stream_turn_typed(plan, tx_tokens).await.unwrap();
    assert_eq!(res_tokens.response_id.as_deref(), Some("req-tokens"));
    assert_eq!(res_tokens.usage.output_tokens, 5);

    server.await.unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 6);
}

#[tokio::test]
async fn multimodal_image_ref_encodes_native_bedrock_blocks_over_wire_and_hoists_error_tool_images()
{
    assert_eq!(bedrock_image_format("image/png"), Some("png"));
    assert_eq!(
        bedrock_image_format("IMAGE/JPEG; charset=binary"),
        Some("jpeg")
    );
    assert_eq!(bedrock_image_format("image/webp"), Some("webp"));
    assert_eq!(bedrock_image_format("image/gif"), Some("gif"));
    assert_eq!(bedrock_image_format("image/svg+xml"), None);
    assert_eq!(bedrock_image_format("image/jpg"), Some("jpeg"));
    assert_eq!(
        bedrock_image_format("image/jpg; charset=binary"),
        Some("jpeg")
    );
    assert_eq!(bedrock_image_format("image/jpg\r\nX-Inject: 1"), None);

    let png_bytes = b"\x89PNG\r\n\x1a\npayload".to_vec();
    let jpeg_bytes = b"\xff\xd8\xff\xe0jpeg".to_vec();
    let webp_bytes = b"RIFF\x00\x00\x00\x00WEBP".to_vec();
    let gif_bytes = b"GIF89a!".to_vec();
    let hoisted_webp_bytes = b"RIFF\x01\x02\x03\x04WEBP".to_vec();

    let png_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&png_bytes));
    let jpeg_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&jpeg_bytes));
    let webp_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&webp_bytes));
    let gif_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&gif_bytes));
    let hoisted_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&hoisted_webp_bytes));

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes.clone());
    resolver.insert(jpeg_ref.clone(), jpeg_bytes.clone());
    resolver.insert(webp_ref.clone(), webp_bytes.clone());
    resolver.insert(gif_ref.clone(), gif_bytes.clone());
    resolver.insert(hoisted_ref.clone(), hoisted_webp_bytes.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let captured_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured_srv = Arc::clone(&captured_bodies);

    let ok_wire = text_converse_stream("Saw all four images.");
    let server = tokio::spawn(async move {
        for _ in 0..2 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_srv
                .lock()
                .unwrap()
                .push(serde_json::from_slice(&req.body).unwrap());
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                ok_wire.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&ok_wire).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (broker, config) = bearer_broker_and_config(
        &base_url,
        CLAUDE_MODEL,
        "bedrock-img-bearer",
        "secret-img-tok",
    );
    let provider =
        BedrockConverseProvider::new_with_bearer(config.clone(), Arc::clone(&broker) as _)
            .unwrap()
            .with_image_payload_resolver(Arc::new(resolver));

    let messages = vec![
        user_message(
            1,
            1,
            vec![
                ContentBlock::Text {
                    text: "Compare these images.".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: png_ref.clone(),
                    media_type: "image/png".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: jpeg_ref,
                    media_type: "image/jpeg".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: webp_ref,
                    media_type: "image/webp".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: gif_ref,
                    media_type: "image/gif".to_owned(),
                },
            ],
        ),
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::Assistant,
            content: vec![ContentBlock::ToolCall(ToolCallSpec {
                logical_call_id: LogicalCallId::new(1),
                provider_call_id: Some(ProviderCallId::new("tu_capture").unwrap()),
                provider_item_id: None,
                execution_owner: ExecutionOwner::Host,
                tool_name: "capture".to_owned(),
                arguments_json: json!({}),
            })],
            created_at_unix_ms: 1_781_000_000_002,
            injection_receipts: Vec::new(),
        },
        CanonicalMessage {
            entry_id: 3,
            parent_entry_id: Some(2),
            turn_id: TurnId::new(1),
            role: MessageRole::Tool,
            content: vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: LogicalCallId::new(1),
                provider_call_id: Some(ProviderCallId::new("tu_capture").unwrap()),
                provider_item_id: None,
                tool_name: "capture".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput {
                        content_blocks: vec![ContentBlock::ImageRef {
                            blob_ref: hoisted_ref,
                            media_type: "image/webp".to_owned(),
                        }],
                        is_error: true,
                        details_json: Value::Null,
                        artifacts: Vec::new(),
                    },
                },
            })],
            created_at_unix_ms: 1_781_000_000_003,
            injection_receipts: Vec::new(),
        },
    ];

    let (tx_img, _rx_img) = mpsc::channel(16);
    provider
        .stream_turn_typed(build_plan(CLAUDE_MODEL, messages), tx_img)
        .await
        .unwrap();

    // Without a resolver configured, valid MIME falls back to explicit text placeholder.
    let no_resolver_provider = BedrockConverseProvider::new_with_bearer(config, broker).unwrap();
    let (tx_placeholder, _rx_placeholder) = mpsc::channel(16);
    no_resolver_provider
        .stream_turn_typed(
            build_plan(
                CLAUDE_MODEL,
                vec![user_message(
                    1,
                    1,
                    vec![ContentBlock::ImageRef {
                        blob_ref: png_ref.clone(),
                        media_type: "image/png".to_owned(),
                    }],
                )],
            ),
            tx_placeholder,
        )
        .await
        .unwrap();

    server.await.unwrap();

    let bodies = captured_bodies.lock().unwrap();
    assert_eq!(bodies.len(), 2);

    let first_user_blocks = bodies[0]["messages"][0]["content"].as_array().unwrap();
    assert_eq!(
        first_user_blocks[0],
        json!({ "text": "Compare these images." })
    );
    assert_eq!(
        first_user_blocks[1],
        json!({
            "image": {
                "format": "png",
                "source": { "bytes": base64::engine::general_purpose::STANDARD.encode(&png_bytes) }
            }
        })
    );
    assert_eq!(
        first_user_blocks[2],
        json!({
            "image": {
                "format": "jpeg",
                "source": { "bytes": base64::engine::general_purpose::STANDARD.encode(&jpeg_bytes) }
            }
        })
    );
    assert_eq!(
        first_user_blocks[3],
        json!({
            "image": {
                "format": "webp",
                "source": { "bytes": base64::engine::general_purpose::STANDARD.encode(&webp_bytes) }
            }
        })
    );
    assert_eq!(
        first_user_blocks[4],
        json!({
            "image": {
                "format": "gif",
                "source": { "bytes": base64::engine::general_purpose::STANDARD.encode(&gif_bytes) }
            }
        })
    );

    let tool_turn_blocks = bodies[0]["messages"][2]["content"].as_array().unwrap();
    assert_eq!(tool_turn_blocks[0]["toolResult"]["status"], "error");
    assert_eq!(
        tool_turn_blocks[1],
        json!({
            "image": {
                "format": "webp",
                "source": { "bytes": base64::engine::general_purpose::STANDARD.encode(&hoisted_webp_bytes) }
            }
        })
    );

    assert_eq!(
        bodies[1]["messages"][0]["content"][0],
        json!({ "text": format!("[image: image/png ({png_ref})]") })
    );
}

struct OversizedStubResolver;

impl ImagePayloadResolver for OversizedStubResolver {
    fn resolve_image_bytes(
        &self,
        _blob_ref: &BlobRef,
        _media_type: &str,
        max_bytes: usize,
    ) -> ImagePayloadLookup {
        ImagePayloadLookup::TooLarge {
            byte_len: max_bytes.saturating_add(1),
        }
    }
}

#[tokio::test]
async fn multimodal_image_ref_degrades_unresolvable_images_to_placeholder_and_fails_closed_on_tampered_digest()
 {
    let config = BedrockConfig::new(
        "us-east-1",
        CLAUDE_MODEL,
        ProviderAccountAffinity::new("acct-img-err").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: SecretHandleId::new("img-err-handle").unwrap(),
        },
    );

    let sample_bytes = b"valid-bytes".to_vec();
    let valid_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&sample_bytes));
    let empty_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b""));
    let missing_ref = BlobRef::new("blob:missing").unwrap();
    let tampered_ref = BlobRef::new(
        "blob:sha256:0000000000000000000000000000000000000000000000000000000000000000",
    )
    .unwrap();

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(valid_ref.clone(), sample_bytes.clone());
    resolver.insert(empty_ref.clone(), Vec::new());
    resolver.insert(tampered_ref.clone(), sample_bytes.clone());

    // `image/jpg` is accepted as canonical JPEG wire format.
    let jpg_encoded = encode_converse_request_with_options(
        &config,
        &build_plan(
            CLAUDE_MODEL,
            vec![user_message(
                1,
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: valid_ref.clone(),
                    media_type: "image/jpg".to_owned(),
                }],
            )],
        ),
        &EncodeOptions::new().with_image_payload_resolver(&resolver),
    )
    .unwrap();
    assert_eq!(
        jpg_encoded.body["messages"][0]["content"][0],
        json!({
            "image": {
                "format": "jpeg",
                "source": { "bytes": base64::engine::general_purpose::STANDARD.encode(&sample_bytes) }
            }
        })
    );

    // Unsupported MIME types degrade to explicit text placeholder BOTH with and without a resolver.
    for bad_mime in [
        "image/svg+xml",
        "image/bmp",
        "text/html",
        "image/png\r\nX-Inject: 1",
    ] {
        let plan = build_plan(
            CLAUDE_MODEL,
            vec![user_message(
                1,
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: valid_ref.clone(),
                    media_type: bad_mime.to_owned(),
                }],
            )],
        );
        let expected_placeholder = json!({ "text": format!("[image: {bad_mime} ({valid_ref})]") });
        let with_res = encode_converse_request_with_options(
            &config,
            &plan,
            &EncodeOptions::new().with_image_payload_resolver(&resolver),
        )
        .unwrap();
        assert_eq!(
            with_res.body["messages"][0]["content"][0],
            expected_placeholder
        );
        let without_res =
            encode_converse_request_with_options(&config, &plan, &EncodeOptions::new()).unwrap();
        assert_eq!(
            without_res.body["messages"][0]["content"][0],
            expected_placeholder
        );
    }

    // Oversized image (> Bedrock 3.75 MB limit) degrades to text placeholder without failing.
    let over_bedrock_limit_bytes = vec![0x89u8; BEDROCK_MAX_INLINE_IMAGE_BYTES + 1];
    let over_bedrock_ref =
        BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&over_bedrock_limit_bytes));
    let mut bedrock_limit_resolver = InMemoryImagePayloadResolver::new();
    bedrock_limit_resolver.insert(over_bedrock_ref.clone(), over_bedrock_limit_bytes);
    let over_bedrock_encoded = encode_converse_request_with_options(
        &config,
        &build_plan(
            CLAUDE_MODEL,
            vec![user_message(
                1,
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: over_bedrock_ref.clone(),
                    media_type: "image/png".to_owned(),
                }],
            )],
        ),
        &EncodeOptions::new().with_image_payload_resolver(&bedrock_limit_resolver),
    )
    .unwrap();
    assert_eq!(
        over_bedrock_encoded.body["messages"][0]["content"][0],
        json!({ "text": format!("[image: image/png ({over_bedrock_ref})]") })
    );

    // Oversized stub resolver also degrades cleanly to text placeholder.
    let oversized_plan = build_plan(
        CLAUDE_MODEL,
        vec![user_message(
            1,
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: valid_ref.clone(),
                media_type: "image/png".to_owned(),
            }],
        )],
    );
    let oversized_encoded = encode_converse_request_with_options(
        &config,
        &oversized_plan,
        &EncodeOptions::new().with_image_payload_resolver(&OversizedStubResolver),
    )
    .unwrap();
    assert_eq!(
        oversized_encoded.body["messages"][0]["content"][0],
        json!({ "text": format!("[image: image/png ({valid_ref})]") })
    );

    // Empty payload degrades to text placeholder.
    let empty_encoded = encode_converse_request_with_options(
        &config,
        &build_plan(
            CLAUDE_MODEL,
            vec![user_message(
                1,
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: empty_ref.clone(),
                    media_type: "image/png".to_owned(),
                }],
            )],
        ),
        &EncodeOptions::new().with_image_payload_resolver(&resolver),
    )
    .unwrap();
    assert_eq!(
        empty_encoded.body["messages"][0]["content"][0],
        json!({ "text": format!("[image: image/png ({empty_ref})]") })
    );

    // Missing payload degrades to text placeholder when resolver is attached.
    let missing_encoded = encode_converse_request_with_options(
        &config,
        &build_plan(
            CLAUDE_MODEL,
            vec![user_message(
                1,
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: missing_ref.clone(),
                    media_type: "image/png".to_owned(),
                }],
            )],
        ),
        &EncodeOptions::new().with_image_payload_resolver(&resolver),
    )
    .unwrap();
    assert_eq!(
        missing_encoded.body["messages"][0]["content"][0],
        json!({ "text": format!("[image: image/png ({missing_ref})]") })
    );

    // Tampered SHA-256 content digest MUST stay fail-closed.
    let tampered_plan = build_plan(
        CLAUDE_MODEL,
        vec![user_message(
            1,
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: tampered_ref,
                media_type: "image/png".to_owned(),
            }],
        )],
    );
    let digest_err = encode_converse_request_with_options(
        &config,
        &tampered_plan,
        &EncodeOptions::new().with_image_payload_resolver(&resolver),
    )
    .unwrap_err();
    assert!(matches!(
        digest_err,
        BedrockError::ImageEncode(ImageEncodeError::DigestMismatch(_))
    ));

    // Provider::stream_turn surfaces DigestMismatch as SdkError::InvalidArgument without hitting HTTP.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let (broker, live_cfg) = bearer_broker_and_config(
        &base_url,
        CLAUDE_MODEL,
        "bedrock-img-fail-bearer",
        "secret-img-fail",
    );
    let provider = BedrockConverseProvider::new_with_bearer(live_cfg, broker)
        .unwrap()
        .with_image_payload_resolver(Arc::new(resolver));
    let (tx_fail, _rx_fail) = mpsc::channel(4);
    let sdk_err = Provider::stream_turn(&provider, tampered_plan, tx_fail)
        .await
        .unwrap_err();
    assert!(matches!(sdk_err, SdkError::InvalidArgument(_)));
}

fn image_block(blob_ref: &BlobRef) -> ContentBlock {
    ContentBlock::ImageRef {
        blob_ref: blob_ref.clone(),
        media_type: "image/png".to_owned(),
    }
}

fn image_limit_config() -> BedrockConfig {
    BedrockConfig::new(
        "us-east-1",
        CLAUDE_MODEL,
        ProviderAccountAffinity::new("acct-image-limits").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: SecretHandleId::new("image-limits-handle").unwrap(),
        },
    )
}

#[test]
fn only_the_newest_images_of_a_long_session_are_sent() {
    let bytes = b"\x89PNG\r\n\x1a\nscreenshot".to_vec();
    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);

    let call_id = LogicalCallId::new(1);
    let native_id = ProviderCallId::new("tu_images").unwrap();
    let call = CanonicalMessage {
        role: MessageRole::Assistant,
        ..user_message(
            2,
            1,
            vec![ContentBlock::ToolCall(ToolCallSpec {
                logical_call_id: call_id,
                provider_call_id: Some(native_id.clone()),
                provider_item_id: None,
                execution_owner: ExecutionOwner::Host,
                tool_name: "capture".to_owned(),
                arguments_json: json!({}),
            })],
        )
    };
    let result = CanonicalMessage {
        role: MessageRole::Tool,
        ..user_message(
            3,
            1,
            vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: call_id,
                provider_call_id: Some(native_id),
                provider_item_id: None,
                tool_name: "capture".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput {
                        content_blocks: vec![image_block(&blob_ref); 10],
                        is_error: false,
                        details_json: Value::Null,
                        artifacts: Vec::new(),
                    },
                },
            })],
        )
    };
    let messages = vec![
        user_message(1, 1, vec![image_block(&blob_ref); 5]),
        call,
        result,
        user_message(4, 2, vec![image_block(&blob_ref); 10]),
    ];
    let body = encode_converse_request_with_options(
        &image_limit_config(),
        &build_plan(CLAUDE_MODEL, messages),
        &EncodeOptions::new().with_image_payload_resolver(&resolver),
    )
    .unwrap()
    .body;

    let sent = body.to_string().matches("\"image\":{").count();
    assert_eq!(sent, BEDROCK_MAX_REQUEST_IMAGES);
    let placeholder = json!({ "text": format!("[image: image/png ({blob_ref})]") });
    let oldest = body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(
        oldest.iter().filter(|block| **block == placeholder).count(),
        5
    );
}

#[test]
fn large_images_stay_within_the_request_size_and_leave_room_for_small_ones() {
    let small = b"\x89PNG\r\n\x1a\nsmall".to_vec();
    let large = vec![0x89u8; BEDROCK_MAX_INLINE_IMAGE_BYTES];
    let small_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&small));
    let large_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&large));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(small_ref.clone(), small);
    resolver.insert(large_ref.clone(), large);

    let mut blocks = vec![image_block(&small_ref)];
    blocks.extend(vec![image_block(&large_ref); 5]);
    let encoded = encode_converse_request_with_options(
        &image_limit_config(),
        &build_plan(CLAUDE_MODEL, vec![user_message(1, 1, blocks)]),
        &EncodeOptions::new().with_image_payload_resolver(&resolver),
    )
    .unwrap();

    assert!(encoded.body_bytes.len() < 20_000_000);
    let content = encoded.body["messages"][0]["content"].as_array().unwrap();
    let is_image: Vec<bool> = content
        .iter()
        .map(|block| block.get("image").is_some())
        .collect();
    assert_eq!(is_image, [true, false, false, true, true, true]);
}

/// Broker that refuses every request and asks for a delay above the limit of the retry policy.
#[derive(Default)]
struct RefusingBroker {
    requests: AtomicUsize,
}

#[async_trait]
impl HttpCredentialBroker for RefusingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        Err(SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(Duration::from_secs(120)),
            context_overflow: false,
            message: "slow down".to_owned(),
        })
    }
}

#[tokio::test]
async fn a_broker_rejection_is_not_repeated_before_its_retry_delay() {
    let broker = Arc::new(RefusingBroker::default());
    let policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_millis(1));
    let provider = BedrockConverseProvider::new_with_bearer(
        image_limit_config().with_retry_policy(policy),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let text = ContentBlock::Text {
        text: "hello".to_owned(),
    };
    let (tx, _rx) = mpsc::channel(4);
    provider
        .stream_turn_typed(
            build_plan(CLAUDE_MODEL, vec![user_message(1, 1, vec![text])]),
            tx,
        )
        .await
        .unwrap_err();

    assert_eq!(broker.requests.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn stream_turn_with_options_maps_sampling_service_tier_and_cache_retention_over_wire() {
    assert_eq!(bedrock_service_tier_wire(ServiceTier::Default), None);
    assert_eq!(
        bedrock_service_tier_wire(ServiceTier::Fast),
        Some("priority")
    );
    assert_eq!(
        bedrock_service_tier_wire(ServiceTier::UltraFast),
        Some("priority")
    );
    assert_eq!(bedrock_service_tier_wire(ServiceTier::Slow), Some("flex"));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let captured_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured_srv = Arc::clone(&captured_bodies);

    let ok_wire = text_converse_stream("Options applied.");
    let server = tokio::spawn(async move {
        for _ in 0..4 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_srv
                .lock()
                .unwrap()
                .push(serde_json::from_slice(&req.body).unwrap());
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                ok_wire.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&ok_wire).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    // SigV4 broker verifying options work identically over SigV4 transport.
    let claude_ep =
        resolve_bedrock_converse_endpoint("us-east-1", CLAUDE_MODEL, Some(&base_url)).unwrap();
    let origin = canonical_origin(&Url::parse(&claude_ep).unwrap()).unwrap();
    let sigv4_handle = SecretHandleId::new("bedrock-opts-sigv4").unwrap();
    let aws_broker = Arc::new(
        ScopedAwsCredentialBroker::with_scoped_http_broker(LiveEpochFence::initial()).unwrap(),
    );
    aws_broker
        .register_credentials(
            AwsBrokerSecretEntry::new(
                sigv4_handle.clone(),
                AwsCredentials::new("AKIABEDROCKTEST00001", "bedrock-secret-key", None),
                vec![origin],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let config = BedrockConfig::new(
        "us-east-1",
        CLAUDE_MODEL,
        ProviderAccountAffinity::new("acct-opts").unwrap(),
        BedrockAuthMode::SigV4 {
            secret_handle: sigv4_handle,
        },
    )
    .with_base_url(&base_url)
    .with_system_override("Follow strict instructions.")
    .with_max_tokens(4096)
    .with_temperature(0.9)
    .with_top_p(0.95)
    .with_cache_ttl(BedrockPromptCacheTtl::Extended1h)
    .with_thinking(BedrockThinkingConfig::Adaptive {
        effort: BedrockAdaptiveEffort::Medium,
        display: None,
    });
    let provider = BedrockConverseProvider::new_with_sigv4(config, aws_broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_781_000_000_000)));

    let base_messages = vec![user_message(
        1,
        1,
        vec![ContentBlock::Text {
            text: "Hello Bedrock".to_owned(),
        }],
    )];

    // 1. Claude turn with adaptive thinking: the sampling defaults of the config and the
    //    unsupported serviceTier (Claude has no Priority/Flex tier on Bedrock) are omitted, while
    //    maxTokens, stopSequences, and Persistent 1h cache are applied.
    let claude_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(
            SamplingParams::new()
                .with_max_output_tokens(1024)
                .unwrap()
                .with_stop_sequences(vec!["END".to_owned(), "STOP".to_owned()])
                .unwrap(),
        )
        .unwrap();
    let (tx_claude, _rx_claude) = mpsc::channel(16);
    Provider::stream_turn_with_options(
        &provider,
        build_plan(CLAUDE_MODEL, base_messages.clone()).with_options(claude_options),
        tx_claude,
    )
    .await
    .unwrap();

    // 2. Amazon Nova Pro turn via ProviderRequestEnvelope: Slow tier + Persistent degrades to 5m TTL
    //    (Nova does not support 1h cache TTL) + topK in Nova shape.
    let nova_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(SamplingParams::new().with_top_k(25).unwrap())
        .unwrap();
    let nova_envelope =
        build_plan("amazon.nova-pro-v1:0", base_messages.clone()).with_options(nova_options);
    let (tx_nova, _rx_nova) = mpsc::channel(16);
    provider
        .stream_envelope_typed(nova_envelope, tx_nova)
        .await
        .unwrap();

    // 3. OpenAI gpt-oss on Bedrock turn: supports Priority & Flex.
    let openai_options = ModelRequestOptions::new().with_service_tier(ServiceTier::UltraFast);
    let (tx_openai, _rx_openai) = mpsc::channel(16);
    Provider::stream_turn_with_options(
        &provider,
        build_plan("openai.gpt-oss-120b-1:0", base_messages.clone()).with_options(openai_options),
        tx_openai,
    )
    .await
    .unwrap();

    // 4. Backwards-compatible Provider::stream_turn uses config defaults and omits serviceTier
    //    and thinking-incompatible sampling fields.
    let (tx_default, _rx_default) = mpsc::channel(16);
    Provider::stream_turn(
        &provider,
        build_plan(CLAUDE_MODEL, base_messages),
        tx_default,
    )
    .await
    .unwrap();

    server.await.unwrap();

    let bodies = captured_bodies.lock().unwrap();
    assert_eq!(bodies.len(), 4);

    // Verify Request 1 (Claude with adaptive thinking: sampling & unsupported serviceTier omitted,
    // maxTokens/stopSequences/1h cache kept)
    assert_eq!(bodies[0]["inferenceConfig"]["maxTokens"], 1024);
    assert!(bodies[0]["inferenceConfig"].get("temperature").is_none());
    assert!(bodies[0]["inferenceConfig"].get("topP").is_none());
    assert_eq!(
        bodies[0]["inferenceConfig"]["stopSequences"],
        json!(["END", "STOP"])
    );
    assert!(bodies[0].get("serviceTier").is_none());
    assert!(
        bodies[0]["additionalModelRequestFields"]
            .get("top_k")
            .is_none()
    );
    assert_eq!(
        bodies[0]["additionalModelRequestFields"]["thinking"]["type"],
        "adaptive"
    );
    assert_eq!(
        bodies[0]["system"][1],
        json!({ "cachePoint": { "type": "default", "ttl": "1h" } })
    );
    assert_eq!(
        bodies[0]["messages"][0]["content"][1],
        json!({ "cachePoint": { "type": "default", "ttl": "1h" } })
    );

    // Verify Request 2 (Nova Pro with Slow + Persistent degraded to default 5m cachePoint + topK)
    assert_eq!(bodies[1]["serviceTier"], json!({ "type": "flex" }));
    assert_eq!(bodies[1]["inferenceConfig"]["maxTokens"], 4096);
    assert_eq!(
        bodies[1]["additionalModelRequestFields"]["inferenceConfig"]["topK"],
        25
    );
    assert_eq!(
        bodies[1]["system"][1],
        json!({ "cachePoint": { "type": "default" } })
    );

    // Verify Request 3 (OpenAI gpt-oss on Bedrock: UltraFast -> priority)
    assert_eq!(bodies[2]["serviceTier"], json!({ "type": "priority" }));

    // Verify Request 4 (Backwards-compatible stream_turn with adaptive thinking)
    assert_eq!(bodies[3]["inferenceConfig"]["maxTokens"], 4096);
    assert!(bodies[3]["inferenceConfig"].get("temperature").is_none());
    assert!(bodies[3]["inferenceConfig"].get("topP").is_none());
    assert!(bodies[3]["inferenceConfig"].get("stopSequences").is_none());
    assert!(bodies[3].get("serviceTier").is_none());
    assert!(
        bodies[3]["additionalModelRequestFields"]
            .get("top_k")
            .is_none()
    );
}

#[test]
fn capability_aware_options_omit_unsupported_defaults_cache_and_service_tiers_and_reject_invalid_budget()
 {
    let base_config = BedrockConfig::new(
        "us-east-1",
        CLAUDE_MODEL,
        ProviderAccountAffinity::new("acct-caps").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: SecretHandleId::new("caps-handle").unwrap(),
        },
    )
    .with_system_override("System prompt.");
    let plan_messages = vec![user_message(
        1,
        1,
        vec![ContentBlock::Text {
            text: "Test capability filtering".to_owned(),
        }],
    )];

    // 1. Claude Sonnet 4.5 without thinking: defaults for both temperature and top_p keep only
    //    temperature so Bedrock does not reject the pair, while allowing top_k.
    let sampling_defaults = base_config.clone().with_temperature(0.4).with_top_p(0.85);
    let top_k_only = ModelRequestOptions::new()
        .with_sampling(SamplingParams::new().with_top_k(32).unwrap())
        .unwrap();
    let claude_no_think = encode_converse_request_with_options(
        &sampling_defaults,
        &build_plan(CLAUDE_MODEL, plan_messages.clone()),
        &EncodeOptions::new().with_request_options(&top_k_only),
    )
    .unwrap();
    assert_eq!(claude_no_think.body["inferenceConfig"]["temperature"], 0.4);
    assert!(
        claude_no_think.body["inferenceConfig"]
            .get("topP")
            .is_none()
    );
    assert_eq!(
        claude_no_think.body["additionalModelRequestFields"]["top_k"],
        32
    );

    // 2. Claude Opus 4.8, Claude Haiku 5.5, Claude Mythos, and Claude Opus 5 all default safely
    //    to adaptive thinking, prompt caching, fixed-only sampling, and no service tiers.
    let fixed_claude_opts = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent);
    for newer_claude in [
        "us.anthropic.claude-opus-4-8-v1:0",
        "us.anthropic.claude-haiku-5-5-v1:0",
        "anthropic.claude-mythos-preview",
        "us.anthropic.claude-opus-5-20260601-v1:0",
    ] {
        let caps = BedrockModelCapabilities::for_model(newer_claude);
        assert_eq!(
            caps.reasoning_api,
            BedrockReasoningApiKind::AnthropicAdaptive
        );
        assert_eq!(caps.sampling, BedrockSamplingCapabilities::ClaudeFixed);
        assert!(caps.supports_prompt_caching);
        assert!(caps.supports_extended_cache_ttl_1h);
        assert!(!caps.service_tiers.supports_priority);
        assert!(!caps.service_tiers.supports_flex);

        let encoded = encode_converse_request_with_options(
            &sampling_defaults,
            &build_plan(newer_claude, plan_messages.clone()),
            &EncodeOptions::new().with_request_options(&fixed_claude_opts),
        )
        .unwrap();
        assert!(encoded.body.get("serviceTier").is_none(), "{newer_claude}");
        assert!(
            encoded
                .body
                .get("inferenceConfig")
                .and_then(|cfg| cfg.get("temperature"))
                .is_none(),
            "{newer_claude}"
        );
        assert!(
            encoded
                .body
                .get("inferenceConfig")
                .and_then(|cfg| cfg.get("topP"))
                .is_none(),
            "{newer_claude}"
        );
        assert!(
            encoded
                .body
                .get("additionalModelRequestFields")
                .and_then(|fields| fields.get("top_k"))
                .is_none(),
            "{newer_claude}"
        );
        assert_eq!(
            encoded.body["system"][1],
            json!({ "cachePoint": { "type": "default", "ttl": "1h" } }),
            "{newer_claude}"
        );
    }

    // 3. AWS Bedrock model-card service tier matrix (priority vs flex).
    for (model_id, expect_priority, expect_flex) in [
        (CLAUDE_MODEL, false, false),
        ("us.anthropic.claude-opus-4-6-v1", false, false),
        ("openai.gpt-5.4-v1:0", false, false),
        ("openai.gpt-oss-120b-1:0", true, true),
        ("amazon.nova-pro-v1:0", true, true),
        ("amazon.nova-2-lite-v1:0", true, true),
        ("amazon.nova-lite-v1:0", false, false),
        ("amazon.nova-micro-v1:0", false, false),
        ("amazon.ergo-v1:0", false, true),
        ("deepseek.v3.2", true, true),
        ("deepseek.r1-v1:0", false, false),
        ("mistral.mistral-large-3-675b-instruct", true, true),
        ("qwen.qwen3-32b-v1:0", true, true),
        ("qwen.qwen3-coder-next", false, false),
        ("meta.llama3-3-70b-instruct-v1:0", false, false),
        ("custom.unknown-model-v1:0", false, false),
    ] {
        let fast_encoded = encode_converse_request_with_options(
            &base_config,
            &build_plan(model_id, plan_messages.clone()),
            &EncodeOptions::new().with_request_options(
                &ModelRequestOptions::new().with_service_tier(ServiceTier::Fast),
            ),
        )
        .unwrap();
        let slow_encoded = encode_converse_request_with_options(
            &base_config,
            &build_plan(model_id, plan_messages.clone()),
            &EncodeOptions::new().with_request_options(
                &ModelRequestOptions::new().with_service_tier(ServiceTier::Slow),
            ),
        )
        .unwrap();
        if expect_priority {
            assert_eq!(
                fast_encoded.body["serviceTier"],
                json!({ "type": "priority" }),
                "{model_id}"
            );
        } else {
            assert!(fast_encoded.body.get("serviceTier").is_none(), "{model_id}");
        }
        if expect_flex {
            assert_eq!(
                slow_encoded.body["serviceTier"],
                json!({ "type": "flex" }),
                "{model_id}"
            );
        } else {
            assert!(slow_encoded.body.get("serviceTier").is_none(), "{model_id}");
        }
    }

    // 4. Llama (no prompt caching, no priority/flex tiers) omits cachePoint and serviceTier.
    let llama_opts = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent);
    let llama_encoded = encode_converse_request_with_options(
        &base_config,
        &build_plan("meta.llama3-3-70b-instruct-v1:0", plan_messages.clone()),
        &EncodeOptions::new().with_request_options(&llama_opts),
    )
    .unwrap();
    assert!(llama_encoded.body.get("serviceTier").is_none());
    assert_eq!(llama_encoded.body["system"].as_array().unwrap().len(), 1);
    assert_eq!(
        llama_encoded.body["messages"][0]["content"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // 4. Fixed-budget thinking rejects max_output_tokens <= budget_tokens without interleaved+tools.
    let thinking_cfg =
        base_config
            .clone()
            .with_max_tokens(16_384)
            .with_thinking(BedrockThinkingConfig::Enabled {
                budget_tokens: 8_192,
                interleaved: false,
                display: None,
            });
    let small_max_opts = ModelRequestOptions::new()
        .with_sampling(SamplingParams::new().with_max_output_tokens(1024).unwrap())
        .unwrap();
    let budget_err = encode_converse_request_with_options(
        &thinking_cfg,
        &build_plan(CLAUDE_MODEL, plan_messages),
        &EncodeOptions::new().with_request_options(&small_max_opts),
    )
    .unwrap_err();
    assert!(matches!(budget_err, BedrockError::InvalidConfig(_)));
}

#[test]
fn requested_sampling_that_the_model_does_not_accept_is_refused() {
    let adaptive = BedrockThinkingConfig::Adaptive {
        effort: BedrockAdaptiveEffort::Medium,
        display: None,
    };
    let fixed_model = "us.anthropic.claude-opus-4-8-v1:0";
    let openai_model = "openai.gpt-oss-120b-1:0";
    let encode = |model: &str, thinking: Option<&BedrockThinkingConfig>, sampling: Value| {
        let mut config = BedrockConfig::new(
            "us-east-1",
            model,
            ProviderAccountAffinity::new("acct-sampling").unwrap(),
            BedrockAuthMode::BearerToken {
                secret_handle: SecretHandleId::new("sampling-handle").unwrap(),
            },
        );
        if let Some(thinking) = thinking {
            config = config.with_thinking(thinking.clone());
        }
        let options = ModelRequestOptions::new()
            .with_sampling(serde_json::from_value(sampling).unwrap())
            .unwrap();
        let text = ContentBlock::Text {
            text: "hello".to_owned(),
        };
        encode_converse_request_with_options(
            &config,
            &build_plan(model, vec![user_message(1, 1, vec![text])]),
            &EncodeOptions::new().with_request_options(&options),
        )
    };

    let thinking = Some(&adaptive);
    for (model, thinking, sampling, refused) in [
        (
            CLAUDE_MODEL,
            thinking,
            json!({ "temperature": 0.0, "top_p": 0.9, "top_k": 5 }),
            "sampling.temperature, sampling.top_p, sampling.top_k",
        ),
        (
            CLAUDE_MODEL,
            None,
            json!({ "temperature": 0.4, "top_p": 0.9 }),
            "sampling.top_p",
        ),
        (
            CLAUDE_MODEL,
            None,
            json!({ "temperature": 1.5 }),
            "sampling.temperature",
        ),
        (
            fixed_model,
            None,
            json!({ "temperature": 0.0, "top_p": 0.9, "top_k": 5 }),
            "sampling.temperature, sampling.top_p, sampling.top_k",
        ),
        // Each value alone is accepted, but the model rejects the pair.
        (
            fixed_model,
            None,
            json!({ "temperature": 1.0, "top_p": 0.99 }),
            "sampling.top_p",
        ),
        (
            openai_model,
            None,
            json!({ "temperature": 1.5, "top_p": 0.9, "top_k": 5 }),
            "sampling.temperature, sampling.top_k",
        ),
    ] {
        let error = SdkError::from(encode(model, thinking, sampling).unwrap_err());
        assert!(matches!(error, SdkError::InvalidArgument(_)), "{error:?}");
        assert!(
            error.to_string().ends_with(&format!(": {refused}")),
            "{model}: {error}"
        );
    }

    for (model, thinking, sampling, inference) in [
        (
            CLAUDE_MODEL,
            None,
            json!({ "temperature": 0.0 }),
            json!({ "temperature": 0.0 }),
        ),
        (
            CLAUDE_MODEL,
            None,
            json!({ "top_p": 0.9 }),
            json!({ "topP": 0.9 }),
        ),
        // The model uses 1.0 anyway, and it must not be sent while thinking is active.
        (
            CLAUDE_MODEL,
            thinking,
            json!({ "temperature": 1.0 }),
            Value::Null,
        ),
        (
            fixed_model,
            None,
            json!({ "top_p": 0.99 }),
            json!({ "topP": 0.99 }),
        ),
        (
            openai_model,
            None,
            json!({ "temperature": 0.2, "top_p": 0.9 }),
            json!({ "temperature": 0.2, "topP": 0.9 }),
        ),
    ] {
        let mut expected = inference;
        let body = encode(model, thinking, sampling).unwrap().body;
        let mut actual = body["inferenceConfig"].clone();
        for config in [&mut expected, &mut actual] {
            if let Some(map) = config.as_object_mut() {
                map.remove("maxTokens");
            }
        }
        if actual == json!({}) {
            actual = Value::Null;
        }
        assert_eq!(actual, expected, "{model}");
    }
}

#[test]
fn interleaved_thinking_without_usable_tools_needs_max_tokens_above_the_budget() {
    let config = BedrockConfig::new(
        "us-east-1",
        CLAUDE_MODEL,
        ProviderAccountAffinity::new("acct-interleaved").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: SecretHandleId::new("interleaved-handle").unwrap(),
        },
    )
    .with_max_tokens(1024)
    .with_thinking(BedrockThinkingConfig::Enabled {
        budget_tokens: 8_192,
        interleaved: true,
        display: None,
    });
    let text = ContentBlock::Text {
        text: "hello".to_owned(),
    };
    let mut plan = build_plan(CLAUDE_MODEL, vec![user_message(1, 1, vec![text])]);
    plan.tools.push(ToolDescriptor {
        tool_id: "read_file".to_owned(),
        description: "Read a file".to_owned(),
        input_schema_json: json!({ "type": "object", "properties": {} }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    });

    let options = EncodeOptions::new();
    encode_converse_request_with_options(&config, &plan, &options).unwrap();

    let without_tools = config.with_tool_choice(BedrockToolChoice::None);
    let error = encode_converse_request_with_options(&without_tools, &plan, &options).unwrap_err();
    assert!(matches!(error, BedrockError::InvalidConfig(_)), "{error:?}");
}

#[tokio::test]
async fn malformed_tool_call_response_still_delivers_request_acknowledged_and_usage_update() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());

    let mut dup_tool_wire = Vec::new();
    dup_tool_wire.extend(
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
    );
    dup_tool_wire.extend(
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({
                "contentBlockIndex": 0,
                "start": { "toolUse": { "toolUseId": "tu_dup", "name": "lookup" } }
            }),
        )
        .unwrap(),
    );
    dup_tool_wire.extend(
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({
                "contentBlockIndex": 1,
                "start": { "toolUse": { "toolUseId": "tu_dup", "name": "lookup" } }
            }),
        )
        .unwrap(),
    );
    dup_tool_wire.extend(
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "tool_use" })).unwrap(),
    );
    dup_tool_wire.extend(
        encode_eventstream_json_event(
            "metadata",
            &json!({ "usage": { "inputTokens": 21, "outputTokens": 9 } }),
        )
        .unwrap(),
    );

    let mut bad_json_wire = Vec::new();
    bad_json_wire.extend(
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
    );
    bad_json_wire.extend(
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({
                "contentBlockIndex": 0,
                "start": { "toolUse": { "toolUseId": "tu_broken", "name": "lookup" } }
            }),
        )
        .unwrap(),
    );
    bad_json_wire.extend(
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({
                "contentBlockIndex": 0,
                "delta": { "toolUse": { "input": "{not-json" } }
            }),
        )
        .unwrap(),
    );
    bad_json_wire.extend(
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "tool_use" })).unwrap(),
    );
    bad_json_wire.extend(
        encode_eventstream_json_event(
            "metadata",
            &json!({ "usage": { "inputTokens": 18, "outputTokens": 7 } }),
        )
        .unwrap(),
    );

    let mut bad_redacted_wire = Vec::new();
    bad_redacted_wire.extend(
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
    );
    bad_redacted_wire.extend(
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({
                "contentBlockIndex": 0,
                "delta": { "reasoningContent": { "redactedContent": "%%%not-valid-base64%%%" } }
            }),
        )
        .unwrap(),
    );
    bad_redacted_wire.extend(
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "end_turn" })).unwrap(),
    );
    bad_redacted_wire.extend(
        encode_eventstream_json_event(
            "metadata",
            &json!({ "usage": { "inputTokens": 15, "outputTokens": 4 } }),
        )
        .unwrap(),
    );

    let server = tokio::spawn(async move {
        for (req_id, payload) in [
            ("req-dup-tool", dup_tool_wire),
            ("req-bad-json", bad_json_wire),
            ("req-bad-redacted", bad_redacted_wire),
        ] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nx-amzn-requestid: {req_id}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&payload).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (broker, config) = bearer_broker_and_config(
        &base_url,
        CLAUDE_MODEL,
        "bedrock-invalid-tool-bearer",
        "secret-invalid-tool-tok",
    );
    let policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_empty_completion_retries(1);
    let provider =
        BedrockConverseProvider::new_with_bearer(config.with_retry_policy(policy), broker).unwrap();
    let plan = build_plan(
        CLAUDE_MODEL,
        vec![user_message(
            1,
            1,
            vec![ContentBlock::Text {
                text: "call tool".to_owned(),
            }],
        )],
    );

    // Case 1: Duplicate toolUseId fails B4 AFTER delivering RequestAcknowledged and UsageUpdate.
    let (tx_dup, rx_dup) = mpsc::channel(16);
    let err_dup = provider
        .stream_turn_typed(plan.clone(), tx_dup)
        .await
        .unwrap_err();
    let events_dup = drain_events(rx_dup).await;
    assert!(matches!(
        err_dup,
        BedrockError::MalformedNativeCorrelation { .. }
    ));
    assert!(events_dup.iter().any(|event| matches!(
        event,
        ProviderEvent::RequestAcknowledged { response_id: Some(id), .. } if id == "req-dup-tool"
    )));
    assert!(events_dup.iter().any(|event| matches!(
        event,
        ProviderEvent::UsageUpdate(usage) if usage.input_tokens == 21 && usage.output_tokens == 9
    )));
    assert!(!events_dup.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Case 2: Malformed JSON tool arguments fails AFTER delivering RequestAcknowledged and UsageUpdate.
    let (tx_bad, rx_bad) = mpsc::channel(16);
    let err_bad = provider
        .stream_turn_typed(plan.clone(), tx_bad)
        .await
        .unwrap_err();
    let events_bad = drain_events(rx_bad).await;
    assert!(matches!(err_bad, BedrockError::MalformedResponse(_)));
    assert!(events_bad.iter().any(|event| matches!(
        event,
        ProviderEvent::RequestAcknowledged { response_id: Some(id), .. } if id == "req-bad-json"
    )));
    assert!(events_bad.iter().any(|event| matches!(
        event,
        ProviderEvent::UsageUpdate(usage) if usage.input_tokens == 18 && usage.output_tokens == 7
    )));
    assert!(!events_bad.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Case 3: Malformed redacted reasoning base64 also flushes RequestAcknowledged and UsageUpdate.
    let (tx_redacted, rx_redacted) = mpsc::channel(16);
    let err_redacted = provider
        .stream_turn_typed(plan, tx_redacted)
        .await
        .unwrap_err();
    let events_redacted = drain_events(rx_redacted).await;
    assert!(matches!(err_redacted, BedrockError::MalformedResponse(_)));
    assert!(events_redacted.iter().any(|event| matches!(
        event,
        ProviderEvent::RequestAcknowledged { response_id: Some(id), .. }
            if id == "req-bad-redacted"
    )));
    assert!(events_redacted.iter().any(|event| matches!(
        event,
        ProviderEvent::UsageUpdate(usage) if usage.input_tokens == 15 && usage.output_tokens == 4
    )));
    assert!(
        !events_redacted
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_)))
    );

    server.await.unwrap();
}

#[test]
fn retry_policy_config_serialization_and_provider_builder_preserve_bounds() {
    let base_config = BedrockConfig::new(
        "us-east-1",
        CLAUDE_MODEL,
        ProviderAccountAffinity::new("acct-serde").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: SecretHandleId::new("serde-handle").unwrap(),
        },
    );
    assert_eq!(
        base_config.effective_retry_policy(),
        RetryPolicy::no_retry()
    );

    let legacy_retry_cfg = base_config
        .clone()
        .with_max_retries(2)
        .with_retry_base_delay_ms(125);
    assert_eq!(legacy_retry_cfg.effective_retry_policy().max_attempts(), 3);
    assert_eq!(
        legacy_retry_cfg.effective_retry_policy().base_delay(),
        Duration::from_millis(125)
    );
    assert_eq!(
        legacy_retry_cfg
            .effective_retry_policy()
            .empty_completion_retries(),
        0
    );

    let explicit_policy = RetryPolicy::new(
        99,
        Duration::from_secs(99),
        Duration::from_secs(999),
        Duration::from_secs(999),
        99,
    );
    let configured = base_config
        .with_retry_policy(explicit_policy)
        .with_service_tier(ServiceTier::Fast);
    assert_eq!(configured.effective_retry_policy(), explicit_policy);
    assert_eq!(configured.service_tier, Some(ServiceTier::Fast));

    let serialized = serde_json::to_string(&configured).unwrap();
    let roundtripped: BedrockConfig = serde_json::from_str(&serialized).unwrap();
    assert_eq!(roundtripped, configured);
    assert_eq!(roundtripped.effective_retry_policy(), explicit_policy);
}

#[tokio::test]
async fn provider_stream_turn_surfaces_http_and_stream_rejections_as_structured_provider_rejected()
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());

    let throttle_frame =
        encode_eventstream_exception("throttlingException", "stream throttled").unwrap();
    let overflow_frame = encode_eventstream_exception(
        "validationException",
        "Input is too long for requested model.",
    )
    .unwrap();

    let server = tokio::spawn(async move {
        let http_429_body = r#"{"__type":"ThrottlingException","message":"slow"}"#;
        let http_400_body = r#"{"__type":"ValidationException","message":"Input is too long for requested model."}"#;
        let replies: Vec<Vec<u8>> = vec![
            format!(
                "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 30\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{http_429_body}",
                http_429_body.len()
            )
            .into_bytes(),
            format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{http_400_body}",
                http_400_body.len()
            )
            .into_bytes(),
            [
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    throttle_frame.len()
                )
                .into_bytes(),
                throttle_frame,
            ]
            .concat(),
            [
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    overflow_frame.len()
                )
                .into_bytes(),
                overflow_frame,
            ]
            .concat(),
        ];
        for reply in replies {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            socket.write_all(&reply).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (broker, config) = bearer_broker_and_config(
        &base_url,
        CLAUDE_MODEL,
        "bedrock-rejected-bearer",
        "secret-rejected-tok",
    );
    let provider = BedrockConverseProvider::new_with_bearer(
        config.with_retry_policy(RetryPolicy::no_retry()),
        broker,
    )
    .unwrap();
    let plan = build_plan(
        CLAUDE_MODEL,
        vec![user_message(
            1,
            1,
            vec![ContentBlock::Text {
                text: "check rejected mapping".to_owned(),
            }],
        )],
    );

    // 1. HTTP 429 with Retry-After -> retryable ProviderRejected with retry_after.
    let (tx, _rx) = mpsc::channel(8);
    match Provider::stream_turn(&provider, plan.clone(), tx)
        .await
        .unwrap_err()
    {
        SdkError::ProviderRejected {
            status,
            retryable,
            retry_after,
            context_overflow,
            ..
        } => {
            assert_eq!(status, 429);
            assert!(retryable);
            assert_eq!(retry_after, Some(Duration::from_secs(30)));
            assert!(!context_overflow);
        }
        other => panic!("expected ProviderRejected for 429, got {other:?}"),
    }

    // 2. HTTP 400 with "Input is too long for requested model." -> context_overflow=true.
    let (tx, _rx) = mpsc::channel(8);
    match Provider::stream_turn(&provider, plan.clone(), tx)
        .await
        .unwrap_err()
    {
        SdkError::ProviderRejected {
            status,
            retryable,
            retry_after,
            context_overflow,
            ..
        } => {
            assert_eq!(status, 400);
            assert!(!retryable);
            assert_eq!(retry_after, None);
            assert!(context_overflow);
        }
        other => panic!("expected ProviderRejected for HTTP overflow, got {other:?}"),
    }

    // 3. In-stream throttlingException -> retryable ProviderRejected (429).
    let (tx, _rx) = mpsc::channel(8);
    match Provider::stream_turn(&provider, plan.clone(), tx)
        .await
        .unwrap_err()
    {
        SdkError::ProviderRejected {
            status,
            retryable,
            retry_after,
            context_overflow,
            ..
        } => {
            assert_eq!(status, 429);
            assert!(retryable);
            assert_eq!(retry_after, None);
            assert!(!context_overflow);
        }
        other => panic!("expected ProviderRejected for stream throttle, got {other:?}"),
    }

    // 4. In-stream validationException with input-too-long -> context_overflow=true.
    let (tx, _rx) = mpsc::channel(8);
    match Provider::stream_turn(&provider, plan, tx)
        .await
        .unwrap_err()
    {
        SdkError::ProviderRejected {
            status,
            retryable,
            retry_after,
            context_overflow,
            ..
        } => {
            assert_eq!(status, 400);
            assert!(!retryable);
            assert_eq!(retry_after, None);
            assert!(context_overflow);
        }
        other => panic!("expected ProviderRejected for stream overflow, got {other:?}"),
    }

    server.await.unwrap();
}

#[tokio::test]
async fn pre_delta_incomplete_stream_retries_consistently_with_is_retryable() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);

    let truncated =
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap();
    let ok_wire = text_converse_stream("Recovered after pre-delta EOF");

    let server = tokio::spawn(async move {
        for (req_id, payload) in [("req-eof-1", truncated), ("req-eof-2", ok_wire)] {
            let (mut socket, _) = listener.accept().await.unwrap();
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut socket).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nx-amzn-requestid: {req_id}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&payload).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (broker, config) = bearer_broker_and_config(
        &base_url,
        CLAUDE_MODEL,
        "bedrock-eof-bearer",
        "secret-eof-tok",
    );
    let provider = BedrockConverseProvider::new_with_bearer(
        config.with_max_retries(2).with_retry_base_delay_ms(5),
        broker,
    )
    .unwrap();
    let plan = build_plan(
        CLAUDE_MODEL,
        vec![user_message(
            1,
            1,
            vec![ContentBlock::Text {
                text: "retry pre-delta eof".to_owned(),
            }],
        )],
    );

    let (tx, rx) = mpsc::channel(16);
    let result = provider.stream_turn_typed(plan, tx).await.unwrap();
    let events = drain_events(rx).await;
    server.await.unwrap();

    assert_eq!(hits.load(Ordering::SeqCst), 2);
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
}

#[test]
fn block_binding_sends_binding_beta_and_preserves_interleaved_beta() {
    let plan_messages = vec![user_message(
        1,
        1,
        vec![ContentBlock::Text {
            text: "check anthropic_beta".to_owned(),
        }],
    )];

    // 1. Models with `supports_prefix_binding` send `thinking-binding-controls-2026-08-01`
    //    whenever `apply_model_capabilities` + adaptive thinking produces `thinking.block_binding`.
    for model_id in [
        "us.anthropic.claude-sonnet-4-6-v1:0",
        "us.anthropic.claude-opus-4-7-v1:0",
        "us.anthropic.claude-haiku-5-5-v1:0",
        "us.anthropic.claude-mythos-5-2-v1:0",
    ] {
        let caps = BedrockModelCapabilities::for_model(model_id);
        let cfg = BedrockConfig::new(
            "us-east-1",
            model_id,
            ProviderAccountAffinity::new("acct-beta").unwrap(),
            BedrockAuthMode::BearerToken {
                secret_handle: SecretHandleId::new("beta-handle").unwrap(),
            },
        )
        .apply_model_capabilities(&caps)
        .with_thinking(caps.thinking_config_for_effort("high").unwrap());
        let encoded = encode_converse_request_with_options(
            &cfg,
            &build_plan(model_id, plan_messages.clone()),
            &EncodeOptions::new(),
        )
        .unwrap();
        assert_eq!(
            encoded.body["additionalModelRequestFields"]["thinking"]["block_binding"]["prefix_mismatch_behavior"],
            "drop_block",
            "{model_id}"
        );
        assert_eq!(
            encoded.body["additionalModelRequestFields"]["anthropic_beta"],
            json!([BEDROCK_THINKING_BINDING_CONTROLS_BETA]),
            "{model_id}"
        );
    }

    // 2. Fixed-budget thinking with BOTH interleaved thinking and block_binding preserves both betas.
    let interleaved_cfg = BedrockConfig::new(
        "us-east-1",
        CLAUDE_MODEL,
        ProviderAccountAffinity::new("acct-beta-both").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: SecretHandleId::new("beta-both-handle").unwrap(),
        },
    )
    .with_thinking(BedrockThinkingConfig::Enabled {
        budget_tokens: 4_096,
        display: None,
        interleaved: true,
    })
    .with_prefix_mismatch_behavior(BedrockPrefixMismatchBehavior::DropBlock);
    let encoded_both = encode_converse_request_with_options(
        &interleaved_cfg,
        &build_plan(CLAUDE_MODEL, plan_messages.clone()),
        &EncodeOptions::new(),
    )
    .unwrap();
    assert_eq!(
        encoded_both.body["additionalModelRequestFields"]["anthropic_beta"],
        json!([
            BEDROCK_INTERLEAVED_THINKING_BETA,
            BEDROCK_THINKING_BINDING_CONTROLS_BETA
        ])
    );

    // 3. Adaptive thinking without `block_binding` does not emit `anthropic_beta`.
    let no_binding_cfg = BedrockConfig::new(
        "us-east-1",
        "us.anthropic.claude-opus-4-7-v1:0",
        ProviderAccountAffinity::new("acct-no-beta").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: SecretHandleId::new("no-beta-handle").unwrap(),
        },
    )
    .with_thinking(BedrockThinkingConfig::Adaptive {
        effort: BedrockAdaptiveEffort::High,
        display: None,
    });
    let encoded_none = encode_converse_request_with_options(
        &no_binding_cfg,
        &build_plan("us.anthropic.claude-opus-4-7-v1:0", plan_messages),
        &EncodeOptions::new(),
    )
    .unwrap();
    assert!(
        encoded_none.body["additionalModelRequestFields"]
            .get("anthropic_beta")
            .is_none()
    );
}

#[test]
fn thinking_off_sends_disabled_only_for_supporting_claude_models_and_effort_low_for_newer_families()
{
    let plan_messages = vec![user_message(
        1,
        1,
        vec![ContentBlock::Text {
            text: "check effort off".to_owned(),
        }],
    )];

    for model_id in [
        "us.anthropic.claude-sonnet-4-6-v1:0",
        "us.anthropic.claude-opus-4-7-v1:0",
        "us.anthropic.claude-opus-4-8-20260501-v1:0",
        "us.anthropic.claude-opus-5-20260601-v1:0",
        "us.anthropic.claude-sonnet-5-v1:0",
        "us.anthropic.claude-haiku-5-5-v1:0",
    ] {
        let caps = BedrockModelCapabilities::for_model(model_id);
        assert!(caps.supports_thinking_disabled, "{model_id}");
        let cfg = BedrockConfig::new(
            "us-east-1",
            model_id,
            ProviderAccountAffinity::new("acct-off-ok").unwrap(),
            BedrockAuthMode::BearerToken {
                secret_handle: SecretHandleId::new("off-ok-handle").unwrap(),
            },
        )
        .apply_model_capabilities(&caps)
        .with_thinking(caps.thinking_config_for_effort("off").unwrap());
        let encoded = encode_converse_request_with_options(
            &cfg,
            &build_plan(model_id, plan_messages.clone()),
            &EncodeOptions::new(),
        )
        .unwrap();
        assert_eq!(
            encoded.body["additionalModelRequestFields"],
            json!({
                "thinking": { "type": "disabled" },
                "output_config": { "effort": "low" }
            }),
            "{model_id}"
        );
    }

    for model_id in [
        "us.anthropic.claude-opus-5-5-v1:0",
        "us.anthropic.claude-opus-5-6-v1:0",
        "us.anthropic.claude-sonnet-5-5-v1:0",
        "us.anthropic.claude-sonnet-5-6-v1:0",
        "us.anthropic.claude-fable-5-2-v1:0",
        "us.anthropic.claude-mythos-5-2-v1:0",
        "us.anthropic.claude-opus-6-v1:0",
    ] {
        let caps = BedrockModelCapabilities::for_model(model_id);
        assert!(!caps.supports_thinking_disabled, "{model_id}");
        let cfg = BedrockConfig::new(
            "us-east-1",
            model_id,
            ProviderAccountAffinity::new("acct-off-low").unwrap(),
            BedrockAuthMode::BearerToken {
                secret_handle: SecretHandleId::new("off-low-handle").unwrap(),
            },
        )
        .apply_model_capabilities(&caps)
        .with_thinking(caps.thinking_config_for_effort("off").unwrap());
        let opts = ModelRequestOptions::new()
            .with_sampling(SamplingParams::new().with_temperature(1.0).unwrap())
            .unwrap();
        let encoded = encode_converse_request_with_options(
            &cfg,
            &build_plan(model_id, plan_messages.clone()),
            &EncodeOptions::new().with_request_options(&opts),
        )
        .unwrap();
        assert_eq!(
            encoded.body["additionalModelRequestFields"],
            json!({ "output_config": { "effort": "low" } }),
            "{model_id}"
        );
        assert!(
            encoded
                .body
                .get("inferenceConfig")
                .and_then(|inf| inf.get("temperature"))
                .is_none(),
            "{model_id}: adaptive-always-on model must omit temperature even at effort=off"
        );
    }
}

#[tokio::test]
async fn nova_in_stream_overflow_and_other_bedrock_overflow_messages_map_to_non_retryable_context_overflow()
 {
    const NOVA_OVERFLOW_MSG: &str = "Input Tokens Exceeded: Number of input tokens exceeds maximum length. Please update the input to try again.";

    // 1. Live mock server verifying Nova's in-stream exception (both `modelStreamErrorException`
    //    (424) and `validationException` (400)) never retries even with max_retries=2 and surfaces
    //    `SdkError::ProviderRejected { context_overflow: true, retryable: false, .. }`.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);

    let nova_model_stream_err =
        encode_eventstream_exception("modelStreamErrorException", NOVA_OVERFLOW_MSG).unwrap();
    let nova_validation_err =
        encode_eventstream_exception("validationException", NOVA_OVERFLOW_MSG).unwrap();

    let server = tokio::spawn(async move {
        for frame in [nova_model_stream_err, nova_validation_err] {
            let (mut socket, _) = listener.accept().await.unwrap();
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut socket).await;
            let reply = [
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    frame.len()
                )
                .into_bytes(),
                frame,
            ]
            .concat();
            socket.write_all(&reply).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (broker, config) = bearer_broker_and_config(
        &base_url,
        "amazon.nova-pro-v1:0",
        "bedrock-nova-overflow-bearer",
        "secret-nova-overflow-tok",
    );
    let provider = BedrockConverseProvider::new_with_bearer(
        config.with_max_retries(2).with_retry_base_delay_ms(5),
        broker,
    )
    .unwrap();
    let plan = build_plan(
        "amazon.nova-pro-v1:0",
        vec![user_message(
            1,
            1,
            vec![ContentBlock::Text {
                text: "very long conversation".to_owned(),
            }],
        )],
    );

    for expected_status in [424u16, 400u16] {
        let (tx, _rx) = mpsc::channel(8);
        match Provider::stream_turn(&provider, plan.clone(), tx)
            .await
            .unwrap_err()
        {
            SdkError::ProviderRejected {
                status,
                retryable,
                context_overflow,
                ..
            } => {
                assert_eq!(status, expected_status);
                assert!(!retryable);
                assert!(context_overflow);
            }
            other => panic!("expected ProviderRejected ({expected_status}), got {other:?}"),
        }
    }
    server.await.unwrap();
    assert_eq!(
        hits.load(Ordering::SeqCst),
        2,
        "in-stream context overflow must not be retried"
    );

    // 2. Cover all additional Bedrock family overflow texts + negative rate-limit checks.
    for (status, code, msg) in [
        (400u16, "ValidationException", NOVA_OVERFLOW_MSG),
        (
            400,
            "ValidationException",
            "prompt tokens (450236) exceed model maximum (262144)",
        ),
        (
            400,
            "ValidationException",
            "Input tokens exceed the configured limit of 272000 tokens.",
        ),
        (400, "ValidationException", "Too many input tokens."),
        (
            400,
            "ValidationException",
            "prompt would exceed context limit for this model",
        ),
    ] {
        let sdk_err: SdkError = BedrockError::HttpStatus {
            status,
            provider_code: Some(code.to_owned()),
            body_excerpt: msg.to_owned(),
            retryable: false,
            retry_after: None,
        }
        .into();
        assert!(
            matches!(
                sdk_err,
                SdkError::ProviderRejected {
                    context_overflow: true,
                    retryable: false,
                    ..
                }
            ),
            "expected context_overflow=true for `{msg}`, got {sdk_err:?}"
        );
    }

    let rate_limit_err: SdkError = BedrockError::HttpStatus {
        status: 429,
        provider_code: Some("ThrottlingException".to_owned()),
        body_excerpt: "Too many input tokens per minute; rate limit exceeded.".to_owned(),
        retryable: true,
        retry_after: None,
    }
    .into();
    assert!(matches!(
        rate_limit_err,
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            context_overflow: false,
            ..
        }
    ));
}
