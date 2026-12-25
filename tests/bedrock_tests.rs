//! Comprehensive integration & security test suite for `oms-provider-bedrock`
//! (RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

#![forbid(unsafe_code)]
#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use base64::Engine as _;
use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, CapabilitySpec,
    ContentBlock, ContentDigest, ContractSlot, MessageRole, ModuleManifest, ModuleTransport,
    MountMode, NetworkProtocol, ProviderAccountAffinity, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, RedirectPolicy, ReplayMode, RunId, SchedulingClass, SecretHandleId,
    SessionId, SpeculationClass, ToolDescriptor, ToolOutcome, ToolOutput, ToolResultBlock,
    TrustClass, TurnId,
};
use oms_provider_bedrock::{
    AwsBrokerSecretEntry, AwsCredentials, BEDROCK_INTERLEAVED_THINKING_BETA, BedrockAdaptiveEffort,
    BedrockAuthMode, BedrockConfig, BedrockConverseProvider, BedrockError, BedrockThinkingConfig,
    BedrockThinkingDisplay, EventStreamDecoder, EventStreamHeaderValue, FixedClock,
    MAX_EVENTSTREAM_FRAME_BYTES, MalformedCorrelationKind, PROVIDER_MODULE_ID,
    ScopedAwsCredentialBroker, SigV4SignRequest, bedrock_stream_exception_status, canonical_query,
    crc32_ieee, decode_eventstream_frame, derive_signing_key, encode_eventstream_exception,
    encode_eventstream_frame, encode_eventstream_json_event, format_amz_date, is_retryable_status,
    resolve_bedrock_converse_endpoint, sanitize_bedrock_caller_headers, sha256_hex, sign_request,
};
use oms_sdk::{Provider, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

// ============================================================================
// Local Tokio HTTP/1.1 Test Server Utilities
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    request_line: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let n = stream.read(&mut tmp).await.expect("read HTTP request");
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("").to_owned();
    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;

    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let key = name.trim().to_ascii_lowercase();
            let val = value.trim().to_owned();
            if key == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, val);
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

    CapturedHttpRequest {
        request_line,
        headers,
        body,
    }
}

fn sample_read_file_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "read_file".to_owned(),
        description: "Read a workspace file via brokered capability".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn mk_msg(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: 1_750_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn mk_plan(
    turn_id: u64,
    model: &str,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: model.to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-bedrock-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("bedrock-plan-{turn_id}").as_bytes()),
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut out = Vec::new();
    while let Some(ev) = rx.recv().await {
        out.push(ev);
    }
    out
}

// ============================================================================
// TEST 1: Official AWS SigV4 Test Vectors + Header Sanitization + Endpoint Builder
// ============================================================================

#[test]
fn credentials_in_the_query_of_the_base_url_are_refused() {
    let resolve = |query: &str| {
        let base_url = format!("https://gateway.example/bedrock?{query}");
        resolve_bedrock_converse_endpoint("us-east-1", "model", Some(&base_url))
    };

    for name in [
        "key",
        "api_key",
        "access%5Ftoken",
        "X-Amz-Security-Token",
        "X-Amz-Signature",
        "X-Amz-Credential",
    ] {
        let error = resolve(&format!("tenant=one&{name}=hunter2")).unwrap_err();
        assert!(matches!(error, BedrockError::InvalidConfig(_)), "{name}");
        assert!(!error.to_string().contains("hunter2"), "{error}");
    }

    assert_eq!(
        resolve("tenant=one").unwrap(),
        "https://gateway.example/bedrock/model/model/converse-stream?tenant=one"
    );
}

#[test]
fn test_1_official_aws_sigv4_vectors_and_header_sanitization() {
    // 2015-08-30T12:36:00Z
    let ts: u64 = 1_440_938_160;
    assert_eq!(
        format_amz_date(ts),
        ("20150830T123600Z".to_owned(), "20150830".to_owned())
    );

    let creds = AwsCredentials::new(
        "AKIDEXAMPLE",
        "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        None,
    );

    // Official AWS General Reference derived signing key vector (IAM, us-east-1, 20150830)
    let derived = derive_signing_key(&creds.secret_access_key, "20150830", "us-east-1", "iam");
    assert_eq!(
        hex::encode(derived),
        "c4afb1cc5771d871763a393e44b703571b55cc28424d1a5e86da6ed3c154a4b9"
    );

    // Official AWS General Reference IAM GET ListUsers vector
    let mut iam_headers = BTreeMap::new();
    iam_headers.insert(
        "Content-Type".to_owned(),
        "application/x-www-form-urlencoded; charset=utf-8".to_owned(),
    );
    let iam_req = SigV4SignRequest::new(
        "GET",
        "iam.amazonaws.com",
        "/",
        Vec::new(),
        "us-east-1",
        "iam",
        ts,
    )
    .with_query(Some("Action=ListUsers&Version=2010-05-08".to_owned()))
    .with_headers(iam_headers)
    .with_include_content_sha256_header(false);
    let iam_signed = sign_request(&iam_req, &creds).unwrap();
    assert_eq!(
        iam_signed.signature,
        "5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
    );
    assert_eq!(
        iam_signed.authorization,
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/iam/aws4_request, SignedHeaders=content-type;host;x-amz-date, Signature=5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
    );

    // Cross-verified @smithy/signature-v4 GET & POST vectors (with x-amz-content-sha256)
    let smithy_get = SigV4SignRequest::new(
        "GET",
        "example.amazonaws.com",
        "/",
        Vec::new(),
        "us-east-1",
        "service",
        ts,
    );
    let smithy_get_signed = sign_request(&smithy_get, &creds).unwrap();
    assert_eq!(
        smithy_get_signed.x_amz_content_sha256,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        smithy_get_signed.signature,
        "726c5c4879a6b4ccbbd3b24edbd6b8826d34f87450fbbf4e85546fc7ba9c1642"
    );

    let mut post_headers = BTreeMap::new();
    post_headers.insert("content-type".to_owned(), "application/json".to_owned());
    let smithy_post = SigV4SignRequest::new(
        "POST",
        "example.amazonaws.com",
        "/",
        br#"{"hello":"world"}"#.to_vec(),
        "us-east-1",
        "service",
        ts,
    )
    .with_headers(post_headers);
    let smithy_post_signed = sign_request(&smithy_post, &creds).unwrap();
    assert_eq!(
        smithy_post_signed.x_amz_content_sha256,
        "93a23971a914e5eacbf0a8d25154cda309c3c1c72fbb9914d47c60f3cb681588"
    );
    assert_eq!(
        smithy_post_signed.signature,
        "e9744044f72be2a6e5082cdcebb673e0a1daf890c82cc130d46abd3769ca15e0"
    );

    // Canonical query encoded-key sort order (`%7B` < `x`)
    assert_eq!(canonical_query(Some("x=1&%7B=2")).unwrap(), "%7B=2&x=1");
    assert_eq!(canonical_query(Some("bar=2&Foo=1")).unwrap(), "Foo=1&bar=2");
    assert_eq!(canonical_query(Some("a=2&a=1")).unwrap(), "a=1&a=2");

    // SIGNER_OWNED_HEADERS & BEDROCK_RESERVED_HEADERS stripping (mixed casing)
    let mut dirty = BTreeMap::new();
    dirty.insert("Host".to_owned(), "evil.attacker.test".to_owned());
    dirty.insert("X-Amz-Date".to_owned(), "19700101T000000Z".to_owned());
    dirty.insert("X-Amz-Content-Sha256".to_owned(), "deadbeef".to_owned());
    dirty.insert("X-Amz-Security-Token".to_owned(), "forged-token".to_owned());
    dirty.insert("Content-Type".to_owned(), "text/plain".to_owned());
    dirty.insert("Accept".to_owned(), "text/plain".to_owned());
    dirty.insert("Authorization".to_owned(), "Bearer forged".to_owned());
    dirty.insert("Content-Length".to_owned(), "9999".to_owned());
    dirty.insert("X-Trace-Id".to_owned(), "trace-keep-me".to_owned());

    let clean = sanitize_bedrock_caller_headers(&dirty);
    assert_eq!(clean.len(), 1);
    assert_eq!(
        clean.get("x-trace-id").map(String::as_str),
        Some("trace-keep-me")
    );

    // Even if passed directly into sign_request, signer-owned headers cannot spoof the signature!
    let mut spoof_req = smithy_post.clone();
    spoof_req
        .headers
        .insert("Host".to_owned(), "evil.example.com".to_owned());
    spoof_req
        .headers
        .insert("x-amz-date".to_owned(), "19990101T000000Z".to_owned());
    let spoof_signed = sign_request(&spoof_req, &creds).unwrap();
    assert_eq!(spoof_signed.signature, smithy_post_signed.signature);

    // Endpoint builder verification: default regional, regional re-point, and verbatim VPC gateway
    assert_eq!(
        resolve_bedrock_converse_endpoint(
            "us-west-2",
            "anthropic.claude-3-5-sonnet-20241022-v2:0",
            None
        )
        .unwrap(),
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/anthropic.claude-3-5-sonnet-20241022-v2%3A0/converse-stream"
    );
    assert_eq!(
        resolve_bedrock_converse_endpoint(
            "eu-west-1",
            "eu.anthropic.claude-sonnet-4-5-v1:0",
            Some("https://bedrock-runtime.us-east-1.amazonaws.com")
        )
        .unwrap(),
        "https://bedrock-runtime.eu-west-1.amazonaws.com/model/eu.anthropic.claude-sonnet-4-5-v1%3A0/converse-stream"
    );
    assert_eq!(
        resolve_bedrock_converse_endpoint(
            "us-east-1",
            "anthropic.claude-sonnet-4-5:0",
            Some("https://vpce-123.bedrock-gateway.internal/proxy?tenant=acme")
        )
        .unwrap(),
        "https://vpce-123.bedrock-gateway.internal/proxy/model/anthropic.claude-sonnet-4-5%3A0/converse-stream?tenant=acme"
    );
}

// ============================================================================
// TEST 2: Binary EventStream 1-byte/7-byte Chunk Splits, Typed Headers & CRC Rejection
// ============================================================================

#[test]
fn test_2_binary_eventstream_chunk_splits_typed_headers_and_crc_corruption() {
    // IEEE CRC-32 standard vector
    assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
    assert_eq!(crc32_ieee(b""), 0);

    let uuid_bytes: [u8; 16] = [
        0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88,
    ];
    let typed_headers = vec![
        ("h_bool_t", EventStreamHeaderValue::Bool(true)),
        ("h_bool_f", EventStreamHeaderValue::Bool(false)),
        ("h_byte", EventStreamHeaderValue::Byte(-42)),
        ("h_short", EventStreamHeaderValue::Short(-12_345)),
        ("h_int", EventStreamHeaderValue::Int(123_456_789)),
        ("h_long", EventStreamHeaderValue::Long(-9_000_000_000_123)),
        (
            "h_bytes",
            EventStreamHeaderValue::Bytes(vec![0xDE, 0xAD, 0xBE, 0xEF]),
        ),
        (
            ":event-type",
            EventStreamHeaderValue::String("customEvent".to_owned()),
        ),
        ("h_ts", EventStreamHeaderValue::Timestamp(1_750_000_000_123)),
        ("h_uuid", EventStreamHeaderValue::Uuid(uuid_bytes)),
    ];

    let frame1 = encode_eventstream_frame(&typed_headers, br#"{"ok":true}"#).unwrap();
    let frame2 =
        encode_eventstream_json_event("contentBlockDelta", &json!({"delta": {"text": "hello 🦀"}}))
            .unwrap();
    let mut combined = Vec::new();
    combined.extend_from_slice(&frame1);
    combined.extend_from_slice(&frame2);

    // 1-byte and 7-byte incremental chunk splits MUST decode identically!
    for split_size in [1usize, 7usize] {
        let mut decoder = EventStreamDecoder::new();
        let mut events = Vec::new();
        for chunk in combined.chunks(split_size) {
            events.extend(decoder.push(chunk).unwrap());
        }
        decoder.finish().unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0].headers.get("h_bool_t"),
            Some(&EventStreamHeaderValue::Bool(true))
        );
        assert_eq!(
            events[0].headers.get("h_bool_f"),
            Some(&EventStreamHeaderValue::Bool(false))
        );
        assert_eq!(
            events[0].headers.get("h_byte"),
            Some(&EventStreamHeaderValue::Byte(-42))
        );
        assert_eq!(
            events[0].headers.get("h_short"),
            Some(&EventStreamHeaderValue::Short(-12_345))
        );
        assert_eq!(
            events[0].headers.get("h_int"),
            Some(&EventStreamHeaderValue::Int(123_456_789))
        );
        assert_eq!(
            events[0].headers.get("h_long"),
            Some(&EventStreamHeaderValue::Long(-9_000_000_000_123))
        );
        assert_eq!(
            events[0].headers.get("h_bytes"),
            Some(&EventStreamHeaderValue::Bytes(vec![0xDE, 0xAD, 0xBE, 0xEF]))
        );
        assert_eq!(events[0].event_type(), Some("customEvent"));
        assert_eq!(
            events[0].headers.get("h_ts"),
            Some(&EventStreamHeaderValue::Timestamp(1_750_000_000_123))
        );
        assert_eq!(
            events[0]
                .headers
                .get("h_uuid")
                .map(EventStreamHeaderValue::to_display_string)
                .as_deref(),
            Some("12345678-9abc-def0-1122-334455667788")
        );
        assert_eq!(events[0].payload, br#"{"ok":true}"#);
        assert_eq!(events[1].event_type(), Some("contentBlockDelta"));
    }

    // Prelude CRC-32 corruption rejected fail-closed
    let mut bad_prelude = frame1.clone();
    bad_prelude[9] ^= 0xFF;
    let err = decode_eventstream_frame(&bad_prelude).unwrap_err();
    assert!(
        matches!(err, BedrockError::EventStreamFrame(ref message) if message.contains("prelude CRC"))
    );

    // Message CRC-32 corruption rejected fail-closed
    let mut bad_msg = frame1.clone();
    let last = bad_msg.len() - 1;
    bad_msg[last] ^= 0xFF;
    let err = decode_eventstream_frame(&bad_msg).unwrap_err();
    assert!(
        matches!(err, BedrockError::EventStreamFrame(ref message) if message.contains("message CRC"))
    );

    // Oversized frame length (> 16 MiB) rejected on prelude BEFORE allocating!
    let oversized_total = u32::try_from(MAX_EVENTSTREAM_FRAME_BYTES).unwrap() + 1;
    let mut oversized_prelude = [0u8; 12];
    oversized_prelude[0..4].copy_from_slice(&oversized_total.to_be_bytes());
    oversized_prelude[4..8].copy_from_slice(&0u32.to_be_bytes());
    let pcrc = crc32_ieee(&oversized_prelude[0..8]);
    oversized_prelude[8..12].copy_from_slice(&pcrc.to_be_bytes());
    let mut dec = EventStreamDecoder::new();
    let err = dec.push(&oversized_prelude).unwrap_err();
    assert!(
        matches!(err, BedrockError::EventStreamFrame(ref message) if message.contains("exceeds maximum"))
    );

    // Truncated trailing bytes rejected on finish()
    let mut trunc_dec = EventStreamDecoder::new();
    trunc_dec.push(&frame2[..15]).unwrap();
    let err = trunc_dec.finish().unwrap_err();
    assert!(
        matches!(err, BedrockError::EventStreamFrame(ref message) if message.contains("truncated"))
    );
}

// ============================================================================
// TEST 3: Live Tokio Server Streaming Real Binary EventStream (SigV4 + Signed Reasoning + Tool Replay)
// ============================================================================

#[tokio::test]
async fn test_3_live_tokio_converse_stream_sigv4_reasoning_replay_and_tool_turn2() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let model_id = "anthropic.claude-sonnet-4-5-20250929-v1:0";
    let expected_endpoint =
        resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&base_url)).unwrap();

    let captured_reqs = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_reqs_srv = Arc::clone(&captured_reqs);

    let sig_literal = "EqoBCgIYAhIMc2lnbmF0dXJlLWJlZHJvY2stdmVyYmF0aW0tMDEyMzQ1Njc4OQ==";

    // Turn 1 binary EventStream response: messageStart -> reasoningContent (text + signature) ->
    // text -> chunked toolUse -> contentBlockStop -> messageStop(tool_use) -> metadata(usage)
    let mut turn1_wire = Vec::new();
    for frame in [
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "reasoningContent": { "text": "Inspecting file path. " } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "reasoningContent": { "signature": sig_literal } } }),
        )
        .unwrap(),
        encode_eventstream_json_event("contentBlockStop", &json!({ "contentBlockIndex": 0 })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 1, "delta": { "text": "Reading Cargo.toml now." } }),
        )
        .unwrap(),
        encode_eventstream_json_event("contentBlockStop", &json!({ "contentBlockIndex": 1 })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({
                "contentBlockIndex": 2,
                "start": { "toolUse": { "toolUseId": "tooluse_bdrk_01", "name": "read_file" } }
            }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 2, "delta": { "toolUse": { "input": "{\"pa" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 2, "delta": { "toolUse": { "input": "th\":\"Cargo.toml\"}" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event("contentBlockStop", &json!({ "contentBlockIndex": 2 })).unwrap(),
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "tool_use" })).unwrap(),
        encode_eventstream_json_event(
            "metadata",
            &json!({
                "usage": {
                    "inputTokens": 120,
                    "outputTokens": 45,
                    "cacheReadInputTokens": 80,
                    "cacheWriteInputTokens": 20
                }
            }),
        )
        .unwrap(),
    ] {
        turn1_wire.extend_from_slice(&frame);
    }

    // Turn 2 binary EventStream response: final answer after toolResult replay
    let mut turn2_wire = Vec::new();
    for frame in [
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "text": "Package name is oms-provider-bedrock." } }),
        )
        .unwrap(),
        encode_eventstream_json_event("contentBlockStop", &json!({ "contentBlockIndex": 0 })).unwrap(),
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "end_turn" })).unwrap(),
        encode_eventstream_json_event(
            "metadata",
            &json!({ "usage": { "inputTokens": 180, "outputTokens": 12, "cacheReadInputTokens": 100 } }),
        )
        .unwrap(),
    ] {
        turn2_wire.extend_from_slice(&frame);
    }

    let server_task = tokio::spawn(async move {
        for (turn_idx, wire_body) in [turn1_wire, turn2_wire].into_iter().enumerate() {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_reqs_srv.lock().unwrap().push(req);

            let resp_head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nx-amzn-requestid: req-bedrock-turn-{}\r\nConnection: close\r\n\r\n",
                turn_idx + 1
            );
            socket.write_all(resp_head.as_bytes()).await.unwrap();
            // Fragment TCP stream into 7-byte chunks to exercise real streaming transport!
            for chunk in wire_body.chunks(7) {
                socket.write_all(chunk).await.unwrap();
                socket.flush().await.unwrap();
            }
            let _ = socket.shutdown().await;
        }
    });

    // Configure ScopedAwsCredentialBroker behind opaque SecretHandleId
    let parsed_ep = Url::parse(&expected_endpoint).unwrap();
    let origin = canonical_origin(&parsed_ep).unwrap();
    let secret_handle = SecretHandleId::new("aws-bedrock-sigv4-test").unwrap();
    let aws_broker = Arc::new(
        ScopedAwsCredentialBroker::with_scoped_http_broker(LiveEpochFence::initial()).unwrap(),
    );
    aws_broker
        .register_credentials(
            AwsBrokerSecretEntry::new(
                secret_handle.clone(),
                AwsCredentials::new(
                    "AKIAIOSFODNN7EXAMPLE",
                    "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                    Some("AQoDYXdzEJr-synthetic-session-token".to_owned()),
                ),
                vec![origin],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let config = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-aws-prod").unwrap(),
        BedrockAuthMode::SigV4 { secret_handle },
    )
    .with_base_url(&base_url)
    .with_system_override("You are a concise Rust engineer.")
    .with_max_tokens(4096)
    .with_prompt_caching(true)
    .with_thinking(BedrockThinkingConfig::Enabled {
        budget_tokens: 2048,
        display: Some(BedrockThinkingDisplay::Summarized),
        interleaved: true,
    })
    .with_custom_header("X-Trace-Id", "oms-trace-42")
    .with_custom_header("Host", "spoofed.attacker.invalid")
    .with_custom_header("X-Amz-Date", "19700101T000000Z");

    let provider = BedrockConverseProvider::new_with_sigv4(config, aws_broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_750_000_000_000)));

    // Execute Turn 1 via oms_sdk::Provider trait!
    let turn1_msgs = vec![mk_msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Read Cargo.toml and tell me the package name.".to_owned(),
        }],
    )];
    let plan1 = mk_plan(
        1,
        model_id,
        turn1_msgs.clone(),
        vec![sample_read_file_tool()],
    );

    let (tx1, rx1) = mpsc::channel(64);
    let res1 = Provider::stream_turn(&provider, plan1, tx1).await.unwrap();
    let events1 = drain_events(rx1).await;

    assert_eq!(res1.response_id.as_deref(), Some("req-bedrock-turn-1"));
    assert_eq!(res1.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(res1.usage.input_tokens, 220); // 120 + 80 + 20
    assert_eq!(res1.usage.output_tokens, 45);
    assert_eq!(res1.usage.cached_input_tokens, 80);
    assert_eq!(res1.tool_calls.len(), 1);
    assert_eq!(
        res1.tool_calls[0]
            .provider_call_id
            .as_ref()
            .map(oms_contracts::ProviderCallId::as_str),
        Some("tooluse_bdrk_01")
    );
    assert_eq!(
        res1.tool_calls[0].arguments_json,
        json!({ "path": "Cargo.toml" })
    );

    // Verify ReplayAttachment captured signed reasoning verbatim!
    let signed_att = res1
        .replay_attachments
        .iter()
        .find(|attachment| attachment.replay_mode == ReplayMode::SignedBlock)
        .expect("Turn 1 must emit SignedBlock ReplayAttachment");
    assert_eq!(signed_att.owner.as_str(), PROVIDER_MODULE_ID);
    assert!(events1
        .iter()
        .any(|event| matches!(event, ProviderEvent::ReasoningDelta { delta } if delta == "Inspecting file path. ")));
    assert!(events1.iter().any(
        |event| matches!(event, ProviderEvent::TextDelta { delta } if delta == "Reading Cargo.toml now.")
    ));

    // Execute Turn 2 replaying Turn 1 assistant content + ReplayAttachment + ToolResult!
    let mut turn2_msgs = turn1_msgs;
    turn2_msgs.push(mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        res1.assistant_content.clone(),
    ));
    turn2_msgs.push(mk_msg(
        3,
        Some(2),
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: res1.tool_calls[0].logical_call_id,
            provider_call_id: res1.tool_calls[0].provider_call_id.clone(),
            provider_item_id: None,
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text("[package]\nname = \"oms-provider-bedrock\""),
            },
        })],
    ));
    let mut plan2 = mk_plan(2, model_id, turn2_msgs, vec![sample_read_file_tool()]);
    plan2.replay_attachments = res1.replay_attachments.clone();

    let (tx2, rx2) = mpsc::channel(64);
    let res2 = Provider::stream_turn(&provider, plan2, tx2).await.unwrap();
    let _events2 = drain_events(rx2).await;
    server_task.await.unwrap();

    assert_eq!(res2.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        res2.assistant_content,
        vec![ContentBlock::Text {
            text: "Package name is oms-provider-bedrock.".to_owned()
        }]
    );

    // Inspect both captured wire HTTP requests!
    let reqs = captured_reqs.lock().unwrap();
    assert_eq!(reqs.len(), 2);

    // Turn 1 wire checks: SigV4 headers, payload hash, sanitized custom headers, thinking beta & cachePoint
    let r1 = &reqs[0];
    assert!(
        r1.request_line.starts_with(
            "POST /model/anthropic.claude-sonnet-4-5-20250929-v1%3A0/converse-stream "
        )
    );
    assert_eq!(
        r1.headers.get("x-amz-content-sha256").map(String::as_str),
        Some(sha256_hex(&r1.body).as_str())
    );
    assert_eq!(
        r1.headers.get("x-amz-security-token").map(String::as_str),
        Some("AQoDYXdzEJr-synthetic-session-token")
    );
    assert_eq!(
        r1.headers.get("x-trace-id").map(String::as_str),
        Some("oms-trace-42")
    );
    assert!(
        r1.headers
            .get("authorization")
            .unwrap()
            .starts_with("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/")
    );
    let body1: Value = serde_json::from_slice(&r1.body).unwrap();
    assert_eq!(
        body1["additionalModelRequestFields"]["anthropic_beta"],
        json!([BEDROCK_INTERLEAVED_THINKING_BETA])
    );
    assert_eq!(body1["system"][1]["cachePoint"]["type"], "default");
    assert_eq!(
        body1["messages"][0]["content"][1]["cachePoint"]["type"],
        "default"
    );

    // Turn 2 wire checks: verbatim signed reasoningContent + toolUse + toolResult replay!
    let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    let asst_blocks = body2["messages"][1]["content"].as_array().unwrap();
    assert_eq!(
        asst_blocks[0]["reasoningContent"]["reasoningText"]["signature"],
        sig_literal
    );
    assert_eq!(
        asst_blocks[0]["reasoningContent"]["reasoningText"]["text"],
        "Inspecting file path. "
    );
    assert_eq!(asst_blocks[2]["toolUse"]["toolUseId"], "tooluse_bdrk_01");
    let tool_res_msg = &body2["messages"][2];
    assert_eq!(tool_res_msg["role"], "user");
    assert_eq!(
        tool_res_msg["content"][0]["toolResult"]["toolUseId"],
        "tooluse_bdrk_01"
    );
    assert_eq!(
        tool_res_msg["content"][0]["toolResult"]["status"],
        "success"
    );
}

// ============================================================================
// TEST 4: Brokered Bedrock Bearer Token + Redacted Reasoning + Projection Constraints
// ============================================================================

#[tokio::test]
async fn test_4_bearer_token_redacted_reasoning_and_projection_constraints() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let model_id = "us.anthropic.claude-opus-4-6-v1:0";
    let expected_endpoint =
        resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&base_url)).unwrap();

    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = Arc::clone(&captured);

    let chunk_a = base64::engine::general_purpose::STANDARD.encode(b"encrypted-part-1-");
    let chunk_b = base64::engine::general_purpose::STANDARD.encode(b"encrypted-part-2");
    let expected_joined =
        base64::engine::general_purpose::STANDARD.encode(b"encrypted-part-1-encrypted-part-2");

    let mut wire = Vec::new();
    for frame in [
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "reasoningContent": { "redactedContent": chunk_a } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "reasoningContent": { "redactedContent": chunk_b } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 1, "delta": { "text": "Done." } }),
        )
        .unwrap(),
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "end_turn" })).unwrap(),
    ] {
        wire.extend_from_slice(&frame);
    }

    let wire2 = wire.clone();
    let server_task = tokio::spawn(async move {
        for body in [wire, wire2] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_srv.lock().unwrap().push(req);
            let head = "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nConnection: close\r\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&body).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let parsed = Url::parse(&expected_endpoint).unwrap();
    let origin = canonical_origin(&parsed).unwrap();
    let bearer_handle = SecretHandleId::new("aws-bedrock-bearer-token").unwrap();
    let bearer_secret = "bedrock-api-key-synthetic-bearer-998877";
    let http_broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    http_broker
        .register_secret(
            BrokerSecretEntry::new(
                bearer_handle.clone(),
                bearer_secret,
                vec![origin],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let cfg = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-bearer").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: bearer_handle,
        },
    )
    .with_base_url(&base_url)
    .with_thinking(BedrockThinkingConfig::Adaptive {
        effort: BedrockAdaptiveEffort::High,
        display: Some(BedrockThinkingDisplay::Summarized),
    });

    let provider = BedrockConverseProvider::new_with_bearer(cfg, http_broker).unwrap();
    assert_eq!(Provider::provider_id(&provider), PROVIDER_MODULE_ID);

    let plan1 = mk_plan(
        1,
        model_id,
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Think privately".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (tx1, _rx1) = mpsc::channel(32);
    let r1 = provider.stream_turn_typed(plan1, tx1).await.unwrap();

    // Replay redactedContent verbatim on Turn 2 and check projection_constraints!
    let mut plan2 = mk_plan(
        2,
        model_id,
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Think privately".to_owned(),
                }],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                r1.assistant_content.clone(),
            ),
            mk_msg(
                3,
                Some(2),
                2,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Continue".to_owned(),
                }],
            ),
        ],
        Vec::new(),
    );
    plan2.replay_attachments = r1.replay_attachments.clone();

    let constraints = Provider::projection_constraints(&provider, &plan2)
        .await
        .unwrap();
    assert_ne!(
        constraints.protected_spans,
        [] as [oms_contracts::SpanRange; 0]
    );

    let (tx2, _rx2) = mpsc::channel(32);
    let _r2 = provider.stream_turn_typed(plan2, tx2).await.unwrap();
    server_task.await.unwrap();

    let reqs = captured.lock().unwrap();
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some("Bearer bedrock-api-key-synthetic-bearer-998877")
    );
    let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert_eq!(
        body2["messages"][1]["content"][0]["reasoningContent"]["redactedContent"],
        expected_joined
    );
    assert_eq!(
        body2["additionalModelRequestFields"]["thinking"]["type"],
        "adaptive"
    );
    assert_eq!(
        body2["additionalModelRequestFields"]["output_config"]["effort"],
        "high"
    );
}

// ============================================================================
// TEST 5: In-Stream Exception Classification (500/429 Retryable vs 400/403 Deterministic)
// ============================================================================

#[tokio::test]
async fn test_5_in_stream_exception_classification_retryable_vs_deterministic() {
    // Exhaustive status mapping table verification
    assert_eq!(bedrock_stream_exception_status("throttlingException"), 429);
    assert_eq!(bedrock_stream_exception_status("ThrottlingException"), 429);
    assert_eq!(
        bedrock_stream_exception_status("internalServerException"),
        500
    );
    assert_eq!(
        bedrock_stream_exception_status("accessDeniedException"),
        403
    );
    assert_eq!(
        bedrock_stream_exception_status("serviceUnavailableException"),
        503
    );
    assert_eq!(bedrock_stream_exception_status("validationException"), 400);
    assert_eq!(
        bedrock_stream_exception_status("unknownFutureException"),
        400
    );
    assert!(is_retryable_status(500));
    assert!(is_retryable_status(429));
    assert!(is_retryable_status(503));
    assert!(!is_retryable_status(400));
    assert!(!is_retryable_status(403));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let model_id = "anthropic.claude-sonnet-4-5:0";
    let expected_endpoint =
        resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&base_url)).unwrap();

    let cases = [
        (
            "internalServerException",
            "Transient backend hiccup",
            500u16,
            true,
        ),
        ("throttlingException", "Rate limit exceeded", 429u16, true),
        ("validationException", "Invalid input schema", 400u16, false),
        (
            "accessDeniedException",
            "Missing IAM permission",
            403u16,
            false,
        ),
        (
            "someFutureCustomException",
            "Unrecognized failure",
            400u16,
            false,
        ),
    ];

    let frames: Vec<Vec<u8>> = cases
        .iter()
        .map(|(code, msg, _, _)| encode_eventstream_exception(code, msg).unwrap())
        .collect();

    let server_task = tokio::spawn(async move {
        for frame in frames {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            let head = "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nConnection: close\r\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&frame).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let parsed = Url::parse(&expected_endpoint).unwrap();
    let handle = SecretHandleId::new("exc-bearer").unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    broker
        .register_secret(
            BrokerSecretEntry::new(
                handle.clone(),
                "tok-exc-test",
                vec![canonical_origin(&parsed).unwrap()],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let cfg = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-exc").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: handle,
        },
    )
    .with_base_url(&base_url);
    let provider = BedrockConverseProvider::new_with_bearer(cfg, broker).unwrap();

    for (code, expected_msg, expected_status, expected_retryable) in cases {
        let plan = mk_plan(
            1,
            model_id,
            vec![mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "trigger".to_owned(),
                }],
            )],
            Vec::new(),
        );
        let (tx, _rx) = mpsc::channel(16);
        let err = provider
            .stream_turn_typed(plan, tx)
            .await
            .expect_err("in-stream exception MUST fail turn");
        match err {
            BedrockError::StreamException {
                code: got_code,
                status,
                message,
                retryable,
            } => {
                assert_eq!(got_code, code);
                assert_eq!(status, expected_status);
                assert_eq!(retryable, expected_retryable);
                assert_eq!(message, expected_msg);
            }
            other => panic!("expected StreamException for {code}, got {other:?}"),
        }
    }

    server_task.await.unwrap();
}

// ============================================================================
// TEST 6 (B4): Duplicate / Empty toolUseId Rejected Fail-Closed
// ============================================================================

#[tokio::test]
async fn test_6_b4_duplicate_and_empty_tool_use_id_rejected_fail_closed() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let model_id = "anthropic.claude-sonnet-4-5:0";
    let expected_endpoint =
        resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&base_url)).unwrap();

    // Case A: Duplicate toolUseId in the same batch
    let mut dup_wire = Vec::new();
    for frame in [
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({ "contentBlockIndex": 0, "start": { "toolUse": { "toolUseId": "tooluse_dup", "name": "read_file" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "toolUse": { "input": "{\"path\":\"a.rs\"}" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({ "contentBlockIndex": 1, "start": { "toolUse": { "toolUseId": "tooluse_dup", "name": "read_file" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 1, "delta": { "toolUse": { "input": "{\"path\":\"b.rs\"}" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "tool_use" })).unwrap(),
    ] {
        dup_wire.extend_from_slice(&frame);
    }

    // Case B: Empty/whitespace toolUseId
    let mut empty_wire = Vec::new();
    for frame in [
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({ "contentBlockIndex": 0, "start": { "toolUse": { "toolUseId": "   ", "name": "read_file" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "toolUse": { "input": "{\"path\":\"a.rs\"}" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "tool_use" })).unwrap(),
    ] {
        empty_wire.extend_from_slice(&frame);
    }

    let server_task = tokio::spawn(async move {
        for wire in [dup_wire, empty_wire] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            let head = "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nConnection: close\r\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&wire).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let parsed = Url::parse(&expected_endpoint).unwrap();
    let handle = SecretHandleId::new("b4-bearer").unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    broker
        .register_secret(
            BrokerSecretEntry::new(
                handle.clone(),
                "tok-b4-test",
                vec![canonical_origin(&parsed).unwrap()],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let cfg = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-b4").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: handle,
        },
    )
    .with_base_url(&base_url);
    let provider = BedrockConverseProvider::new_with_bearer(cfg, broker).unwrap();

    let plan = mk_plan(
        1,
        model_id,
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "read files".to_owned(),
            }],
        )],
        vec![sample_read_file_tool()],
    );

    // Case A: Duplicate toolUseId rejected with distinct LogicalCallIds & ZERO ToolCallProposed!
    let (tx_dup, rx_dup) = mpsc::channel(32);
    let err_dup = provider
        .stream_turn_typed(plan.clone(), tx_dup)
        .await
        .expect_err("duplicate toolUseId MUST fail closed");
    let ev_dup = drain_events(rx_dup).await;
    match err_dup {
        BedrockError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::DuplicateToolUseId);
            assert_eq!(native_call_id.as_deref(), Some("tooluse_dup"));
            assert_eq!(logical_call_ids.len(), 2);
            assert_ne!(logical_call_ids[0], logical_call_ids[1]);
        }
        other => panic!("expected MalformedNativeCorrelation(DuplicateToolUseId), got {other:?}"),
    }
    assert!(!ev_dup.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Case B: Empty toolUseId rejected fail-closed with ZERO ToolCallProposed!
    let (tx_empty, rx_empty) = mpsc::channel(32);
    let err_empty = provider
        .stream_turn_typed(plan, tx_empty)
        .await
        .expect_err("empty toolUseId MUST fail closed");
    let ev_empty = drain_events(rx_empty).await;
    assert!(matches!(
        err_empty,
        BedrockError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
            ..
        }
    ));
    assert!(!ev_empty.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    server_task.await.unwrap();
}

// ============================================================================
// TEST 7 (B5): HTTP 302 Redirect Rejected Fail-Closed & Zero Secret Leakage
// ============================================================================

#[tokio::test]
async fn test_7_b5_http_302_redirect_rejected_fail_closed_and_debug_redacted() {
    let canary_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let canary_addr = canary_listener.local_addr().unwrap();
    let canary_hits = Arc::new(AtomicUsize::new(0));
    let canary_hits_srv = Arc::clone(&canary_hits);

    let _canary_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = canary_listener.accept().await {
            canary_hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = sock.shutdown().await;
        }
    });

    let origin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin_addr = origin_listener.local_addr().unwrap();
    let origin_base = format!("http://{origin_addr}");
    let model_id = "anthropic.claude-sonnet-4-5:0";
    let origin_endpoint =
        resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&origin_base)).unwrap();
    let cross_origin_target = format!("http://{canary_addr}/steal-aws-creds");

    let origin_task = tokio::spawn(async move {
        for _ in 0..2 {
            let (mut socket, _) = origin_listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: {cross_origin_target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let raw_secret_key = "SUPER_SECRET_AWS_KEY_NEVER_LEAK_991122";
    let raw_session_token = "SUPER_SECRET_AWS_SESSION_TOKEN_887766";
    let raw_bearer_token = "SUPER_SECRET_BEDROCK_BEARER_776655";

    let parsed = Url::parse(&origin_endpoint).unwrap();
    let origin = canonical_origin(&parsed).unwrap();

    // 7A: SigV4 mode through ScopedAwsCredentialBroker
    let sigv4_handle = SecretHandleId::new("b5-aws-sigv4").unwrap();
    let aws_creds = AwsCredentials::new(
        "AKIA_B5_TEST",
        raw_secret_key,
        Some(raw_session_token.to_owned()),
    );
    let aws_entry = AwsBrokerSecretEntry::new(
        sigv4_handle.clone(),
        aws_creds.clone(),
        vec![origin.clone()],
        vec!["/model/".to_owned()],
    )
    .unwrap();
    let aws_broker = Arc::new(
        ScopedAwsCredentialBroker::with_scoped_http_broker(LiveEpochFence::initial()).unwrap(),
    );
    aws_broker.register_credentials(aws_entry.clone()).unwrap();

    let sigv4_cfg = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-b5-sigv4").unwrap(),
        BedrockAuthMode::SigV4 {
            secret_handle: sigv4_handle,
        },
    )
    .with_base_url(&origin_base);
    assert_eq!(sigv4_cfg.redirect_policy, RedirectPolicy::DenyAll);

    // Verify Debug redaction across config, creds, entry, and broker!
    let debug_blob = format!("{sigv4_cfg:?} | {aws_creds:?} | {aws_entry:?} | {aws_broker:?}");
    assert!(!debug_blob.contains(raw_secret_key));
    assert!(!debug_blob.contains(raw_session_token));
    assert!(debug_blob.contains("<REDACTED>"));

    let sigv4_provider = BedrockConverseProvider::new_with_sigv4(sigv4_cfg, aws_broker).unwrap();
    let plan = mk_plan(
        1,
        model_id,
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "test redirect".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx1, _rx1) = mpsc::channel(16);
    let err1 = sigv4_provider
        .stream_turn_typed(plan.clone(), tx1)
        .await
        .expect_err("HTTP 302 MUST be rejected fail-closed in SigV4 mode");
    assert!(matches!(
        err1,
        BedrockError::Broker(SdkError::CapabilityDenied(_))
    ));
    let err1_str = format!("{err1:?} {err1}");
    assert!(!err1_str.contains(raw_secret_key));
    assert!(!err1_str.contains(raw_session_token));

    // 7B: Bearer token mode through ScopedHttpCredentialBroker
    let bearer_handle = SecretHandleId::new("b5-aws-bearer").unwrap();
    let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        "b5-aws-bearer",
        raw_bearer_token.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    )])
    .unwrap();
    let http_broker = Arc::new(
        ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
            .unwrap()
            .with_redactor(redactor)
            .unwrap(),
    );
    http_broker
        .register_secret(
            BrokerSecretEntry::new(
                bearer_handle.clone(),
                raw_bearer_token,
                vec![origin],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let bearer_cfg = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-b5-bearer").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: bearer_handle,
        },
    )
    .with_base_url(&origin_base);
    let bearer_provider =
        BedrockConverseProvider::new_with_bearer(bearer_cfg, http_broker).unwrap();

    let (tx2, _rx2) = mpsc::channel(16);
    let err2 = bearer_provider
        .stream_turn_typed(plan, tx2)
        .await
        .expect_err("HTTP 302 MUST be rejected fail-closed in Bearer mode");
    assert!(matches!(
        err2,
        BedrockError::Broker(SdkError::CapabilityDenied(_))
    ));
    assert!(!format!("{err2:?} {err2}").contains(raw_bearer_token));

    origin_task.await.unwrap();
    assert_eq!(
        canary_hits.load(Ordering::SeqCst),
        0,
        "canary redirect target MUST receive zero requests"
    );
}

// ============================================================================
// TEST 8: `oms-module.toml` Contract Manifest Validation
// ============================================================================

#[test]
fn test_8_oms_module_toml_contract_validation() {
    let manifest_toml = include_str!("../oms-module.toml");
    let manifest = ModuleManifest::from_toml_str(manifest_toml)
        .expect("oms-module.toml must parse and pass ModuleManifest::validate");

    assert_eq!(manifest.module_id.as_str(), PROVIDER_MODULE_ID);
    assert_eq!(manifest.transport, ModuleTransport::StaticRust);
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.interfaces.len(), 1);

    let iface = &manifest.interfaces[0];
    assert_eq!(iface.slot, ContractSlot::Provider);
    assert!(
        iface
            .negotiated_features
            .iter()
            .any(|feature| feature == "streaming_eventstream")
    );
    assert!(
        iface
            .negotiated_features
            .iter()
            .any(|feature| feature == "aws_sigv4_brokered")
    );
    assert!(
        iface
            .negotiated_features
            .iter()
            .any(|feature| feature == "aws_bearer_token")
    );

    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::NetworkConnect {
            protocol: NetworkProtocol::Https,
            redirect_policy: RedirectPolicy::DenyAll,
            ..
        }
    )));
    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::SecretUse {
            secret_handle,
            operation,
            ..
        } if secret_handle.as_str() == "aws-bedrock-sigv4" && operation == "aws_sigv4_sign"
    )));
    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::SecretUse {
            secret_handle,
            operation,
            ..
        } if secret_handle.as_str() == "aws-bedrock-bearer-token" && operation == "http_bearer_auth"
    )));
}
