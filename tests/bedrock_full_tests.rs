//! Comprehensive offline test suite covering full Amazon Bedrock parity:
//! - AWS shared INI profile parsing & recursive credential probing
//! - 5-tier AWS credential chain (env, Web Identity STS, static+5m TTL, SSO+OIDC refresh,
//!   recursive `role_arn` STS `AssumeRole` + cycle/MFA errors, gated `credential_process`,
//!   ECS relative/full URI + security checks, EC2 `IMDSv2` IPv4/IPv6, single-flight coalescing)
//! - Geo-aware inference profile routing & per-model capability profiles
//! - Control-plane model & inference profile discovery (`SigV4` + Bearer + pagination)
//! - Full Converse encoding & parsing (guardrails, requestMetadata sanitization, toolChoice +
//!   thinking conflicts, __`no_tools`__ sentinel, `ReasoningEffort`, prefix-binding controls &
//!   auto-retry, multimodal images + error/model image hoisting, dual-form reasoning replay,
//!   consecutive user merging, cache checkpoint budget, cacheWriteInputTokens, `IncompleteStream`)
//! - Runtime resilience (`DynamicAwsCredentialBroker` 401/403 refresh retry, transient pre-delta
//!   retry, post-delta no-retry, AWS secret scrubbing).

#![forbid(unsafe_code)]
#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{
    collections::{BTreeMap, VecDeque},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use base64::Engine as _;
use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage,
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, MessageRole, ModuleId, MountMode,
    ProviderAccountAffinity, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, ReplayAttachment, ReplayMode, RunId, SchedulingClass, SecretHandleId,
    SessionId, SpeculationClass, ToolCallSpec, ToolDescriptor, ToolOutcome, ToolOutput,
    ToolResultBlock, TurnId,
};
use oms_provider_bedrock::{
    AwsBrokerSecretEntry, AwsCredentialChain, AwsCredentialChainOptions, AwsCredentials,
    AwsHttpRequest, AwsHttpResponse, AwsHttpTransport, AwsSigningBroker, BEDROCK_NO_TOOLS_SENTINEL,
    BEDROCK_THINKING_BINDING_CONTROLS_BETA, BedrockAdaptiveEffort, BedrockAuthMode, BedrockConfig,
    BedrockConverseProvider, BedrockDiscoveryAuth, BedrockDiscoveryClient, BedrockError,
    BedrockGeoScope, BedrockGuardrailConfig, BedrockGuardrailTrace, BedrockModelCapabilities,
    BedrockPrefixMismatchBehavior, BedrockReasoningApiKind, BedrockReasoningBlockKind,
    BedrockReasoningBlockRecord, BedrockReasoningSummary, BedrockRegionResolveInput,
    BedrockSignedReasoningPayload, BedrockThinkingConfig, BedrockThinkingDisplay,
    BedrockToolChoice, DynamicAwsCredentialBroker, EncodeOptions, EventStreamHeaderValue,
    FILE_SESSION_CREDS_TTL_MS, FixedClock, InMemoryImageBlobResolver, LogicalCallIdAllocator,
    MapAwsEnv, PROVIDER_MODULE_ID, ParseContext, ParseOptions, ScopedAwsCredentialBroker,
    bedrock_foundation_key, bedrock_profile_name, bedrock_profile_rank, encode_converse_request,
    encode_converse_request_with_options, encode_eventstream_exception, encode_eventstream_frame,
    encode_eventstream_json_event, extract_xml_tag, has_configured_aws_profile_with_env,
    is_bedrock_request_metadata_value, parse_aws_ini, parse_converse_stream_bytes_with_options,
    parse_iso8601_utc_ms, parse_posix_command, resolve_aws_ambient_region_with_env,
    resolve_bedrock_converse_endpoint, resolve_bedrock_region_with_env, sanitize_request_metadata,
    scrub_aws_secrets_in_text, should_load_aws_shared_config_with_env, store_verified_payload,
    sts_endpoint_url,
};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ScopedHttpCredentialBroker, canonical_origin,
};
use serde_json::{Value, json};
use sha1::{Digest as _, Sha1};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

// ============================================================================
// Mock AwsHttpTransport & Test Helpers
// ============================================================================

type MockResponder =
    Box<dyn Fn(&AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> + Send + Sync>;

struct MockAwsTransport {
    requests: Arc<Mutex<Vec<AwsHttpRequest>>>,
    responder: MockResponder,
}

impl MockAwsTransport {
    fn new<F>(respond: F) -> (Self, Arc<Mutex<Vec<AwsHttpRequest>>>)
    where
        F: Fn(&AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> + Send + Sync + 'static,
    {
        let requests = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                requests: Arc::clone(&requests),
                responder: Box::new(respond),
            },
            requests,
        )
    }
}

#[async_trait]
impl AwsHttpTransport for MockAwsTransport {
    async fn send(&self, req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> {
        self.requests.lock().unwrap().push(req.clone());
        (self.responder)(&req)
    }
}

fn ok_response(body: impl Into<Vec<u8>>) -> AwsHttpResponse {
    AwsHttpResponse {
        status: 200,
        headers: BTreeMap::new(),
        body: body.into(),
    }
}

fn sample_tool(name: &str) -> ToolDescriptor {
    ToolDescriptor {
        tool_id: name.to_owned(),
        description: format!("Tool {name}"),
        input_schema_json: json!({
            "type": "object",
            "properties": { "q": { "type": "string" } }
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
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::new(1),
        model: model.to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("test-domain").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

async fn read_http_request(stream: &mut TcpStream) -> (String, BTreeMap<String, String>, Vec<u8>) {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let n = stream.read(&mut tmp).await.expect("read req");
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let req_line = lines.next().unwrap_or("").to_owned();
    let mut headers = BTreeMap::new();
    let mut content_len = 0usize;
    for line in lines {
        if let Some((raw_name, raw_value)) = line.split_once(':') {
            let lk = raw_name.trim().to_ascii_lowercase();
            let val = raw_value.trim().to_owned();
            if lk == "content-length" {
                content_len = val.parse().unwrap_or(0);
            }
            headers.insert(lk, val);
        }
    }
    let already = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_len > already {
        let mut rest = vec![0u8; content_len - already];
        stream.read_exact(&mut rest).await.expect("read body");
        body.extend_from_slice(&rest);
    }
    (req_line, headers, body)
}

fn minimal_ok_converse_stream(reply_text: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
    );
    out.extend(
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "text": reply_text } }),
        )
        .unwrap(),
    );
    out.extend(
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "end_turn" })).unwrap(),
    );
    out.extend(
        encode_eventstream_json_event(
            "metadata",
            &json!({ "usage": { "inputTokens": 12, "outputTokens": 7, "cacheReadInputTokens": 4, "cacheWriteInputTokens": 9 } }),
        )
        .unwrap(),
    );
    out
}

// ============================================================================
// 1. AWS INI Parser & Shared Profile Probing
// ============================================================================

#[test]
fn test_aws_ini_parsing_and_profile_probing() {
    let ini = parse_aws_ini(
        r"
# leading comment
; another comment
[default]
region = us-west-2

[profile dev]
sso_session = corp
sso_account_id = 111122223333
sso_role_name = BedrockDev
region = eu-central-1

[sso-session corp]
sso_start_url = https://d-12345.awsapps.com/start#?a=b
sso_region = us-east-1

[profile chained]
role_arn = arn:aws:iam::222233334444:role/BedrockRole
source_profile = base

[profile base]
aws_access_key_id = AKIAEXAMPLEBASEKEY01
aws_secret_access_key = secret-with=equals=inside

[profile cycle-a]
role_arn = arn:aws:iam::1:role/A
source_profile = cycle-b

[profile cycle-b]
role_arn = arn:aws:iam::1:role/B
source_profile = cycle-a

[profile mfa-role]
role_arn = arn:aws:iam::1:role/Mfa
source_profile = base
mfa_serial = arn:aws:iam::1:mfa/user
",
    );

    assert_eq!(ini["default"]["region"], "us-west-2");
    assert_eq!(ini["dev"]["sso_session"], "corp");
    assert_eq!(
        ini["sso-session:corp"]["sso_start_url"],
        "https://d-12345.awsapps.com/start#?a=b"
    );
    assert_eq!(
        ini["base"]["aws_secret_access_key"],
        "secret-with=equals=inside"
    );

    let tmp = tempfile::tempdir().unwrap();
    let aws_dir = tmp.path().join(".aws");
    std::fs::create_dir_all(&aws_dir).unwrap();
    std::fs::write(
        aws_dir.join("config"),
        r"
[default]
region = us-west-2

[profile dev]
sso_session = corp
sso_account_id = 111122223333
sso_role_name = BedrockDev
region = eu-central-1

[sso-session corp]
sso_start_url = https://corp.awsapps.com/start
sso_region = us-east-1

[profile chained]
role_arn = arn:aws:iam::222233334444:role/BedrockRole
source_profile = base

[profile cycle-a]
role_arn = arn:aws:iam::1:role/A
source_profile = cycle-b

[profile cycle-b]
role_arn = arn:aws:iam::1:role/B
source_profile = cycle-a

[profile mfa-role]
role_arn = arn:aws:iam::1:role/Mfa
source_profile = base
mfa_serial = arn:aws:iam::1:mfa/user
",
    )
    .unwrap();
    std::fs::write(
        aws_dir.join("credentials"),
        r"
[base]
aws_access_key_id = AKIAEXAMPLEBASEKEY01
aws_secret_access_key = supersecret
",
    )
    .unwrap();

    let env = MapAwsEnv::new().with_home(tmp.path());
    assert!(!should_load_aws_shared_config_with_env(None, &env));
    assert!(should_load_aws_shared_config_with_env(Some("dev"), &env));
    assert!(has_configured_aws_profile_with_env(Some("dev"), &env));
    assert!(has_configured_aws_profile_with_env(Some("chained"), &env));
    assert!(has_configured_aws_profile_with_env(Some("base"), &env));
    assert!(!has_configured_aws_profile_with_env(Some("cycle-a"), &env));
    assert!(!has_configured_aws_profile_with_env(Some("mfa-role"), &env));
    assert_eq!(
        resolve_aws_ambient_region_with_env(Some("dev"), &env).as_deref(),
        Some("eu-central-1")
    );

    let env_sdk = MapAwsEnv::new()
        .with_home(tmp.path())
        .with_var("AWS_SDK_LOAD_CONFIG", "1");
    assert_eq!(
        resolve_aws_ambient_region_with_env(None, &env_sdk).as_deref(),
        Some("us-west-2")
    );
}

// ============================================================================
// 2. 5-Tier AWS Credential Chain & Single-Flight Coalescing
// ============================================================================

#[tokio::test]
async fn test_credential_chain_env_web_identity_and_single_flight() {
    assert_eq!(
        parse_iso8601_utc_ms("2026-06-15T12:30:45Z"),
        Some(1_781_526_645_000)
    );
    assert_eq!(
        parse_iso8601_utc_ms("2026-06-15T14:30:45.250+02:00"),
        Some(1_781_526_645_250)
    );
    assert_eq!(
        extract_xml_tag("<Root><Secret>a&amp;b&lt;c</Secret></Root>", "Secret").as_deref(),
        Some("a&b<c")
    );
    assert_eq!(
        sts_endpoint_url("cn-north-1"),
        "https://sts.cn-north-1.amazonaws.com.cn/"
    );

    // Tier 1: Static env
    let env = Arc::new(
        MapAwsEnv::new()
            .with_var("AWS_ACCESS_KEY_ID", "AKIAENVTEST000000001")
            .with_var("AWS_SECRET_ACCESS_KEY", "env-secret-key")
            .with_var("AWS_SESSION_TOKEN", "env-session-tok"),
    );
    let (transport, reqs) = MockAwsTransport::new(|_| panic!("env creds should not hit network"));
    let chain = AwsCredentialChain::new(
        env,
        Arc::new(transport),
        Arc::new(FixedClock::new(1_780_000_000_000)),
        AwsCredentialChainOptions::default(),
    );
    let resolved = chain.resolve(None, Some("us-east-1")).await.unwrap();
    assert_eq!(resolved.credentials.access_key_id, "AKIAENVTEST000000001");
    assert_eq!(
        resolved.credentials.session_token.as_deref(),
        Some("env-session-tok")
    );
    assert_eq!(resolved.source, "env");
    assert!(reqs.lock().unwrap().is_empty());
    assert!(!format!("{resolved:?}").contains("env-secret-key"));

    // Tier 2: Web Identity (EKS IRSA) + Single-Flight Coalescing (8 concurrent calls -> 1 STS call)
    let tmp = tempfile::tempdir().unwrap();
    let token_path = tmp.path().join("oidc-token");
    std::fs::write(&token_path, "eyJhbGciOiJSUzI1NiJ9.payload.sig\n").unwrap();

    let sts_hits = Arc::new(AtomicUsize::new(0));
    let sts_hits_c = Arc::clone(&sts_hits);
    let (transport2, reqs2) = MockAwsTransport::new(move |req| {
        sts_hits_c.fetch_add(1, Ordering::SeqCst);
        let body = String::from_utf8_lossy(&req.body);
        assert!(body.contains("Action=AssumeRoleWithWebIdentity"));
        assert!(body.contains("WebIdentityToken=eyJhbGciOiJSUzI1NiJ9"));
        Ok(ok_response(
            r"<AssumeRoleWithWebIdentityResponse>
  <AssumeRoleWithWebIdentityResult>
    <Credentials>
      <AccessKeyId>ASIAWEBIDENTITY00001</AccessKeyId>
      <SecretAccessKey>web-id-secret&amp;key</SecretAccessKey>
      <SessionToken>web-id-token</SessionToken>
      <Expiration>2026-06-15T14:00:00Z</Expiration>
    </Credentials>
  </AssumeRoleWithWebIdentityResult>
</AssumeRoleWithWebIdentityResponse>",
        ))
    });

    let env2 = Arc::new(
        MapAwsEnv::new()
            .with_home(tmp.path())
            .with_var(
                "AWS_WEB_IDENTITY_TOKEN_FILE",
                token_path.to_string_lossy().as_ref(),
            )
            .with_var("AWS_ROLE_ARN", "arn:aws:iam::123456789012:role/EksBedrock")
            .with_var("AWS_REGION", "cn-northwest-1"),
    );
    let chain2 = Arc::new(AwsCredentialChain::new(
        env2,
        Arc::new(transport2),
        Arc::new(FixedClock::new(1_781_520_000_000)),
        AwsCredentialChainOptions::default(),
    ));

    let mut handles = Vec::new();
    for _ in 0..8 {
        let shared_chain = Arc::clone(&chain2);
        handles.push(tokio::spawn(async move {
            shared_chain.resolve(None, None).await.unwrap()
        }));
    }
    for handle in handles {
        let resolved = handle.await.unwrap();
        assert_eq!(resolved.credentials.access_key_id, "ASIAWEBIDENTITY00001");
        assert_eq!(resolved.credentials.secret_access_key, "web-id-secret&key");
    }
    assert_eq!(
        sts_hits.load(Ordering::SeqCst),
        1,
        "8 concurrent calls must coalesce into 1 STS call"
    );
    assert_eq!(
        reqs2.lock().unwrap()[0].url,
        "https://sts.cn-northwest-1.amazonaws.com.cn/"
    );
}

/// A command line that prints a file with a program that every system has.
fn print_file_command(path: &Path) -> String {
    let program = if cfg!(windows) {
        "cmd.exe /d /c type"
    } else {
        "/bin/cat"
    };
    format!("{program} \"{}\"", path.display())
}

#[tokio::test]
async fn test_credential_chain_file_session_5m_ttl_sso_refresh_role_chain_and_process() {
    let tmp = tempfile::tempdir().unwrap();
    let process_output = tmp.path().join("process-credentials.json");
    std::fs::write(
        &process_output,
        r#"{"Version":1,"AccessKeyId":"AKIAEXTERNALPROC0001","SecretAccessKey":"proc-secret","SessionToken":"proc-tok","Expiration":"2026-07-01T00:00:00Z"}"#,
    )
    .unwrap();
    let aws_dir = tmp.path().join(".aws");
    let sso_cache_dir = aws_dir.join("sso").join("cache");
    std::fs::create_dir_all(&sso_cache_dir).unwrap();

    // 3a. File session token 5-minute TTL cap (aws-vault / saml2aws rotation)
    let creds_path = aws_dir.join("credentials");
    std::fs::write(
        &creds_path,
        "[rotating]\naws_access_key_id = ASIAROTATE0000000001\naws_secret_access_key = sec1\naws_session_token = tok1\n",
    )
    .unwrap();

    let clock = Arc::new(FixedClock::new(1_780_000_000_000));
    let env = Arc::new(MapAwsEnv::new().with_home(tmp.path()));
    let (transport, _) = MockAwsTransport::new(|_| panic!("static profile should not call HTTP"));
    let chain = AwsCredentialChain::new(
        env,
        Arc::new(transport),
        Arc::clone(&clock) as _,
        AwsCredentialChainOptions::default(),
    );

    let r1 = chain
        .resolve(Some("rotating"), Some("us-east-1"))
        .await
        .unwrap();
    assert_eq!(r1.credentials.access_key_id, "ASIAROTATE0000000001");
    assert_eq!(
        r1.expires_at_unix_ms,
        Some(1_780_000_000_000 + FILE_SESSION_CREDS_TTL_MS)
    );

    // Rewrite credentials on disk and advance clock past 5 minutes
    std::fs::write(
        &creds_path,
        "[rotating]\naws_access_key_id = ASIAROTATE0000000002\naws_secret_access_key = sec2\naws_session_token = tok2\n",
    )
    .unwrap();
    clock.advance_ms(FILE_SESSION_CREDS_TTL_MS + 1_000);
    let r2 = chain
        .resolve(Some("rotating"), Some("us-east-1"))
        .await
        .unwrap();
    assert_eq!(r2.credentials.access_key_id, "ASIAROTATE0000000002");

    // 3b. AWS SSO with expired accessToken -> OIDC refresh_token exchange + atomic cache rewrite -> federation credentials
    std::fs::write(
        aws_dir.join("config"),
        r"
[profile sso-dev]
sso_session = corp-sso
sso_account_id = 123456789012
sso_role_name = BedrockEngineer
region = us-west-2

[sso-session corp-sso]
sso_start_url = https://corp.awsapps.com/start
sso_region = us-east-1

[profile assume-b]
role_arn = arn:aws:iam::222233334444:role/RoleB
source_profile = assume-a
external_id = ext-42
duration_seconds = 900

[profile assume-a]
role_arn = arn:aws:iam::111122223333:role/RoleA
source_profile = base-static

[profile cycle-1]
role_arn = arn:aws:iam::1:role/C1
source_profile = cycle-2

[profile cycle-2]
role_arn = arn:aws:iam::1:role/C2
source_profile = cycle-1

[profile mfa-blocked]
role_arn = arn:aws:iam::1:role/Mfa
source_profile = base-static
mfa_serial = arn:aws:iam::1:mfa/totp

[profile proc-profile]
credential_process = @PRINT_FILE@
"
        .replace("@PRINT_FILE@", &print_file_command(&process_output)),
    )
    .unwrap();
    std::fs::write(
        &creds_path,
        "[base-static]\naws_access_key_id = AKIABASESTATIC000001\naws_secret_access_key = base-secret\n",
    )
    .unwrap();

    let sso_hash = hex::encode(Sha1::digest(b"corp-sso"));
    let sso_cache_file = sso_cache_dir.join(format!("{sso_hash}.json"));
    std::fs::write(
        &sso_cache_file,
        serde_json::to_string(&json!({
            "startUrl": "https://corp.awsapps.com/start",
            "region": "us-east-1",
            "accessToken": "expired-token",
            "expiresAt": "2026-01-01T00:00:00Z",
            "clientId": "cid-123",
            "clientSecret": "csec-456",
            "refreshToken": "rt-old"
        }))
        .unwrap(),
    )
    .unwrap();

    let (sso_transport, sso_reqs) = MockAwsTransport::new(|req| {
        if req.url == "https://oidc.us-east-1.amazonaws.com/token" {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            assert_eq!(body["grantType"], "refresh_token");
            assert_eq!(body["refreshToken"], "rt-old");
            return Ok(ok_response(
                serde_json::to_vec(&json!({
                    "accessToken": "fresh-sso-bearer",
                    "expiresIn": 3600,
                    "refreshToken": "rt-new"
                }))
                .unwrap(),
            ));
        }
        if req
            .url
            .starts_with("https://portal.sso.us-east-1.amazonaws.com/federation/credentials?")
        {
            assert_eq!(
                req.headers
                    .get("x-amz-sso_bearer_token")
                    .map(String::as_str),
                Some("fresh-sso-bearer")
            );
            return Ok(ok_response(
                serde_json::to_vec(&json!({
                    "roleCredentials": {
                        "accessKeyId": "ASIASSOFRESH00000001",
                        "secretAccessKey": "sso-secret",
                        "sessionToken": "sso-session-tok",
                        "expiration": 1_785_000_000_000u64
                    }
                }))
                .unwrap(),
            ));
        }
        if req.url.starts_with("https://sts.") {
            assert!(req.headers.contains_key("authorization"));
            let body = String::from_utf8_lossy(&req.body);
            if body.contains("role%2FRoleA") {
                return Ok(ok_response(
                    r"<AssumeRoleResponse><AssumeRoleResult><Credentials>
                        <AccessKeyId>ASIAROLEA00000000001</AccessKeyId>
                        <SecretAccessKey>role-a-secret</SecretAccessKey>
                        <SessionToken>role-a-tok</SessionToken>
                        <Expiration>2026-07-01T00:00:00Z</Expiration>
                    </Credentials></AssumeRoleResult></AssumeRoleResponse>",
                ));
            }
            if body.contains("role%2FRoleB") {
                assert!(body.contains("ExternalId=ext-42"));
                assert!(body.contains("DurationSeconds=900"));
                return Ok(ok_response(
                    r"<AssumeRoleResponse><AssumeRoleResult><Credentials>
                        <AccessKeyId>ASIAROLEB00000000002</AccessKeyId>
                        <SecretAccessKey>role-b-secret</SecretAccessKey>
                        <SessionToken>role-b-tok</SessionToken>
                        <Expiration>2026-07-01T00:00:00Z</Expiration>
                    </Credentials></AssumeRoleResult></AssumeRoleResponse>",
                ));
            }
        }
        panic!("unexpected AWS HTTP call: {}", req.url);
    });

    let env_sso = Arc::new(MapAwsEnv::new().with_home(tmp.path()));
    let sso_chain = AwsCredentialChain::new(
        Arc::clone(&env_sso) as _,
        Arc::new(sso_transport),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    );

    let sso_creds = sso_chain.resolve(Some("sso-dev"), None).await.unwrap();
    assert_eq!(sso_creds.credentials.access_key_id, "ASIASSOFRESH00000001");
    assert_eq!(sso_reqs.lock().unwrap().len(), 2);

    // Verify SSO cache was atomically updated with fresh token & refreshToken
    let updated_cache: Value =
        serde_json::from_str(&std::fs::read_to_string(&sso_cache_file).unwrap()).unwrap();
    assert_eq!(updated_cache["accessToken"], "fresh-sso-bearer");
    assert_eq!(updated_cache["refreshToken"], "rt-new");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&sso_cache_file)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    // 3c. Recursive role_arn chaining (assume-b -> assume-a -> base-static), cycle error, MFA error
    let chained = sso_chain
        .resolve(Some("assume-b"), Some("us-east-1"))
        .await
        .unwrap();
    assert_eq!(chained.credentials.access_key_id, "ASIAROLEB00000000002");

    let cycle_err = sso_chain
        .resolve(Some("cycle-1"), Some("us-east-1"))
        .await
        .unwrap_err();
    assert!(cycle_err.to_string().contains("cycle"));

    let mfa_err = sso_chain
        .resolve(Some("mfa-blocked"), Some("us-east-1"))
        .await
        .unwrap_err();
    assert!(mfa_err.to_string().contains("MFA"));

    // 3d. POSIX tokenizer + gated credential_process
    assert_eq!(
        parse_posix_command(r#"aws-vault exec 'my profile' -- "arg \"two\"" foo\ bar"#).unwrap(),
        vec![
            "aws-vault",
            "exec",
            "my profile",
            "--",
            "arg \"two\"",
            "foo bar"
        ]
    );
    assert!(parse_posix_command(r#"aws-vault "unclosed"#).is_err());

    // Blocked when allow_credential_process == false
    let denied_proc = sso_chain
        .resolve(Some("proc-profile"), Some("us-east-1"))
        .await
        .unwrap_err();
    assert!(denied_proc.to_string().contains("disabled by default"));

    // Succeeds when explicitly enabled
    let (noop_transport, _) = MockAwsTransport::new(|_| panic!("no HTTP expected"));
    let proc_chain = AwsCredentialChain::new(
        env_sso,
        Arc::new(noop_transport),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default().with_allow_credential_process(true),
    );
    let proc_creds = proc_chain
        .resolve(Some("proc-profile"), Some("us-east-1"))
        .await
        .unwrap();
    assert_eq!(proc_creds.credentials.access_key_id, "AKIAEXTERNALPROC0001");
    assert_eq!(
        proc_creds.credentials.session_token.as_deref(),
        Some("proc-tok")
    );
}

#[tokio::test]
async fn test_credential_chain_ecs_security_and_ec2_imdsv2() {
    // Tier 4a: Reject cleartext remote HTTP AWS_CONTAINER_CREDENTIALS_FULL_URI fail-closed!
    let bad_ecs_env = Arc::new(
        MapAwsEnv::new()
            .with_var(
                "AWS_CONTAINER_CREDENTIALS_FULL_URI",
                "http://evil.example.com/creds",
            )
            .with_var("AWS_EC2_METADATA_DISABLED", "true"),
    );
    let (t_bad, _) = MockAwsTransport::new(|_| panic!("must not call insecure remote HTTP"));
    let bad_chain = AwsCredentialChain::new(
        bad_ecs_env,
        Arc::new(t_bad),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    );
    let err = bad_chain
        .resolve(None, Some("us-east-1"))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("refusing insecure cleartext"));

    // Tier 4b: ECS relative URI + token file
    let tmp = tempfile::tempdir().unwrap();
    let tok_file = tmp.path().join("ecs-auth.tok");
    std::fs::write(&tok_file, "Basic ecs-secret-auth\n").unwrap();
    let ecs_env = Arc::new(
        MapAwsEnv::new()
            .with_var(
                "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
                "/v2/credentials/abc",
            )
            .with_var(
                "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
                tok_file.to_string_lossy().as_ref(),
            )
            .with_var("AWS_EC2_METADATA_DISABLED", "true"),
    );
    let (t_ecs, ecs_reqs) = MockAwsTransport::new(|req| {
        assert_eq!(req.url, "http://169.254.170.2/v2/credentials/abc");
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some("Basic ecs-secret-auth")
        );
        Ok(ok_response(
            serde_json::to_vec(&json!({
                "AccessKeyId": "ASIAECSCONTAINER0001",
                "SecretAccessKey": "ecs-secret",
                "Token": "ecs-tok",
                "Expiration": "2026-07-01T00:00:00Z"
            }))
            .unwrap(),
        ))
    });
    let ecs_chain = AwsCredentialChain::new(
        ecs_env,
        Arc::new(t_ecs),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    );
    let ecs_creds = ecs_chain.resolve(None, Some("us-east-1")).await.unwrap();
    assert_eq!(ecs_creds.credentials.access_key_id, "ASIAECSCONTAINER0001");
    assert_eq!(ecs_reqs.lock().unwrap().len(), 1);

    // Tier 5: EC2 IMDSv2 IPv6 mode
    let imds_env =
        Arc::new(MapAwsEnv::new().with_var("AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE", "IPv6"));
    let (t_imds, imds_reqs) = MockAwsTransport::new(|req| {
        match (req.method.as_str(), req.url.as_str()) {
            ("PUT", "http://[fd00:ec2::254]/latest/api/token") => Ok(ok_response("imds-v2-token")),
            ("GET", "http://[fd00:ec2::254]/latest/meta-data/iam/security-credentials/") => {
                assert_eq!(
                    req.headers
                        .get("x-aws-ec2-metadata-token")
                        .map(String::as_str),
                    Some("imds-v2-token")
                );
                Ok(ok_response("BedrockInstanceRole\n"))
            }
            (
                "GET",
                "http://[fd00:ec2::254]/latest/meta-data/iam/security-credentials/BedrockInstanceRole",
            ) => Ok(ok_response(
                serde_json::to_vec(&json!({
                    "AccessKeyId": "ASIAEC2IMDSV20000001",
                    "SecretAccessKey": "imds-secret",
                    "Token": "imds-tok",
                    "Expiration": "2026-07-01T00:00:00Z"
                }))
                .unwrap(),
            )),
            other => panic!("unexpected IMDSv2 request: {other:?}"),
        }
    });
    let imds_chain = AwsCredentialChain::new(
        imds_env,
        Arc::new(t_imds),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    );
    let imds_creds = imds_chain.resolve(None, Some("us-east-1")).await.unwrap();
    assert_eq!(imds_creds.credentials.access_key_id, "ASIAEC2IMDSV20000001");
    assert_eq!(imds_creds.source, "imds:BedrockInstanceRole");
    assert_eq!(imds_reqs.lock().unwrap().len(), 3);
}

// ============================================================================
// 3. Geo-Aware Inference Profile Routing & Model Capabilities
// ============================================================================

#[test]
fn test_geo_region_routing_and_model_capabilities() {
    let env_eu = MapAwsEnv::new().with_var("AWS_REGION", "eu-central-1");
    let env_us_west = MapAwsEnv::new().with_var("AWS_REGION", "us-west-2");
    let env_australia = MapAwsEnv::new().with_var("AWS_REGION", "ap-southeast-2");
    let env_jp = MapAwsEnv::new().with_var("AWS_REGION", "ap-northeast-1");
    let env_gov = MapAwsEnv::new().with_var("AWS_REGION", "us-gov-east-1");
    let env_empty = MapAwsEnv::new();

    // Explicit region always wins
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "eu.anthropic.claude-sonnet-4-20250514-v1:0",
                explicit_region: Some("us-east-2"),
                ..Default::default()
            },
            &env_eu,
        ),
        "us-east-2"
    );

    // Model ARN region overrides ambient region
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "arn:aws:bedrock:ap-northeast-1:123456789012:inference-profile/jp.anthropic.claude-sonnet-4-5-v1:0",
                ..Default::default()
            },
            &env_eu,
        ),
        "ap-northeast-1"
    );

    // Geo matching: us. keeps us-west-2, rejects eu-central-1 & us-gov-east-1
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "us.anthropic.claude-sonnet-4-20250514-v1:0",
                ..Default::default()
            },
            &env_us_west,
        ),
        "us-west-2"
    );
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "us.anthropic.claude-sonnet-4-20250514-v1:0",
                ..Default::default()
            },
            &env_eu,
        ),
        "us-east-1"
    );
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "us.anthropic.claude-sonnet-4-20250514-v1:0",
                ..Default::default()
            },
            &env_gov,
        ),
        "us-east-1"
    );
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "us-gov.anthropic.claude-sonnet-4-20250514-v1:0",
                ..Default::default()
            },
            &env_gov,
        ),
        "us-gov-east-1"
    );

    // AU & JP geo-specific matching
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "au.anthropic.claude-sonnet-4-5-v1:0",
                ..Default::default()
            },
            &env_australia,
        ),
        "ap-southeast-2"
    );
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "au.anthropic.claude-sonnet-4-5-v1:0",
                ..Default::default()
            },
            &env_jp,
        ),
        "ap-southeast-2"
    );
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "jp.anthropic.claude-sonnet-4-5-v1:0",
                ..Default::default()
            },
            &env_jp,
        ),
        "ap-northeast-1"
    );

    // Guardrail ARN region fallback for same geo & global.
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "eu.anthropic.claude-sonnet-4-20250514-v1:0",
                guardrail_id: Some("arn:aws:bedrock:eu-north-1:123456789012:guardrail/abc"),
                ..Default::default()
            },
            &env_empty,
        ),
        "eu-north-1"
    );
    assert_eq!(
        resolve_bedrock_region_with_env(
            &BedrockRegionResolveInput {
                model_id: "global.anthropic.claude-sonnet-4-6-v1:0",
                base_url: Some("https://bedrock-runtime.ap-south-1.amazonaws.com"),
                ..Default::default()
            },
            &env_empty,
        ),
        "ap-south-1"
    );

    // Ranking & naming helpers
    assert_eq!(
        bedrock_foundation_key("us.anthropic.claude-sonnet-4-20250514-v1:0"),
        "anthropic.claude-sonnet-4-20250514-v1:0"
    );
    assert!(
        bedrock_profile_rank("global.anthropic.claude-sonnet-4")
            < bedrock_profile_rank("us.anthropic.claude-sonnet-4")
    );
    assert!(
        bedrock_profile_rank("us.anthropic.claude-sonnet-4")
            < bedrock_profile_rank("anthropic.claude-sonnet-4")
    );
    assert_eq!(
        bedrock_profile_name("us.anthropic.claude-sonnet-4-20250514-v1:0"),
        "Claude Sonnet 4 (US)"
    );
    assert_eq!(BedrockGeoScope::Au.display_label(), "AU");

    // Per-model capability profiles
    let c47 = BedrockModelCapabilities::for_model("us.anthropic.claude-opus-4-7-v1:0");
    assert_eq!(
        c47.reasoning_api,
        BedrockReasoningApiKind::AnthropicAdaptive
    );
    assert!(c47.supports_thinking_display);
    assert_eq!(
        c47.default_thinking_display,
        Some(BedrockThinkingDisplay::Summarized)
    );
    assert!(c47.supports_prefix_binding);
    assert!(!c47.supports_forced_tool_choice);
    assert_eq!(
        c47.thinking_config_for_effort("high"),
        Some(BedrockThinkingConfig::Adaptive {
            effort: BedrockAdaptiveEffort::High,
            display: Some(BedrockThinkingDisplay::Summarized),
        })
    );

    let c46 = BedrockModelCapabilities::for_model("global.anthropic.claude-sonnet-4-6-v1:0");
    assert_eq!(
        c46.reasoning_api,
        BedrockReasoningApiKind::AnthropicAdaptive
    );
    assert!(!c46.supports_thinking_display);
    assert!(c46.supports_prefix_binding);

    let gpt5 = BedrockModelCapabilities::for_model("openai.gpt-5-2025-08-07-v1:0");
    assert_eq!(
        gpt5.reasoning_api,
        BedrockReasoningApiKind::OpenAiReasoningEffort
    );
    assert!(gpt5.requires_tool_result_image_hoisting);
    assert_eq!(
        gpt5.thinking_config_for_effort("high"),
        Some(BedrockThinkingConfig::ReasoningEffort {
            effort: "high".to_owned(),
            summary: None,
        })
    );

    let ergo = BedrockModelCapabilities::for_model("amazon.ergo-v1:0");
    assert_eq!(
        ergo.reasoning_api,
        BedrockReasoningApiKind::AmazonErgoReasoningEffort
    );
    assert_eq!(
        ergo.thinking_config_for_effort("medium"),
        Some(BedrockThinkingConfig::ReasoningEffort {
            effort: "medium".to_owned(),
            summary: Some(BedrockReasoningSummary::Auto),
        })
    );

    let nova = BedrockModelCapabilities::for_model("amazon.nova-pro-v1:0");
    assert_eq!(
        nova.reasoning_api,
        BedrockReasoningApiKind::AmazonNovaTextOnly
    );
    assert!(nova.requires_tool_result_image_hoisting);
    assert_eq!(nova.thinking_config_for_effort("high"), None);
}

// ============================================================================
// 4. Control-Plane Discovery (SigV4 + Bearer + Pagination)
// ============================================================================

#[tokio::test]
async fn test_bedrock_control_plane_discovery_sigv4_and_pagination() {
    let env = Arc::new(
        MapAwsEnv::new()
            .with_var("AWS_ACCESS_KEY_ID", "AKIADISCOVERY0000001")
            .with_var("AWS_SECRET_ACCESS_KEY", "disc-secret-key"),
    );
    let (chain_transport, _) = MockAwsTransport::new(|_| panic!("env creds"));
    let chain = Arc::new(AwsCredentialChain::new(
        env,
        Arc::new(chain_transport),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    ));

    let (disc_transport, disc_reqs) = MockAwsTransport::new(|req| {
        let auth = req.headers.get("authorization").expect("SigV4 auth header");
        assert!(auth.contains("AWS4-HMAC-SHA256"));
        assert!(auth.contains("/us-west-2/bedrock/aws4_request"));

        if req.url == "https://bedrock.us-west-2.amazonaws.com/inference-profiles" {
            return Ok(ok_response(
                serde_json::to_vec(&json!({
                    "inferenceProfileSummaries": [{
                        "inferenceProfileId": "us.anthropic.claude-sonnet-4-20250514-v1:0",
                        "inferenceProfileArn": "arn:aws:bedrock:us-west-2:123:inference-profile/us.anthropic.claude-sonnet-4-20250514-v1:0",
                        "inferenceProfileName": "US Claude Sonnet 4",
                        "status": "ACTIVE"
                    }],
                    "nextToken": "page-2"
                }))
                .unwrap(),
            ));
        }
        if req.url == "https://bedrock.us-west-2.amazonaws.com/inference-profiles?nextToken=page-2"
        {
            return Ok(ok_response(
                serde_json::to_vec(&json!({
                    "inferenceProfileSummaries": [{
                        "inferenceProfileId": "global.anthropic.claude-opus-4-7-v1:0",
                        "status": "ACTIVE"
                    }]
                }))
                .unwrap(),
            ));
        }
        if req.url == "https://bedrock.us-west-2.amazonaws.com/foundation-models" {
            return Ok(ok_response(
                serde_json::to_vec(&json!({
                    "modelSummaries": [{
                        "modelId": "amazon.nova-pro-v1:0",
                        "modelName": "Nova Pro",
                        "providerName": "Amazon",
                        "responseStreamingSupported": true,
                        "inputModalities": ["TEXT", "IMAGE"],
                        "outputModalities": ["TEXT"],
                        "modelLifecycle": { "status": "ACTIVE" }
                    }]
                }))
                .unwrap(),
            ));
        }
        panic!("unexpected discovery URL: {}", req.url);
    });

    let client = BedrockDiscoveryClient::new(
        BedrockDiscoveryAuth::SigV4 {
            chain,
            profile: None,
        },
        Arc::new(disc_transport),
        Arc::new(FixedClock::new(1_781_000_000_000)),
    );

    let all = client.discover_all("us-west-2").await.unwrap();
    assert_eq!(all.len(), 3);
    // Ranked: global. (0) -> us. (1) -> foundation (2)
    assert_eq!(all[0].id, "global.anthropic.claude-opus-4-7-v1:0");
    assert!(all[0].is_inference_profile);
    assert!(all[0].capabilities.supports_thinking_display);
    assert_eq!(all[1].id, "us.anthropic.claude-sonnet-4-20250514-v1:0");
    assert_eq!(all[2].id, "amazon.nova-pro-v1:0");
    assert!(!all[2].is_inference_profile);
    assert_eq!(disc_reqs.lock().unwrap().len(), 3);
}

// ============================================================================
// 5. Guardrails, Metadata Sanitization, ToolChoice, __no_tools__ Sentinel,
//    Images & Hoisting, Dual-Form Reasoning, User Merging, Cache Budget
// ============================================================================

#[tokio::test]
async fn test_encode_and_parse_full_converse_parity() {
    // Metadata sanitization
    assert!(is_bedrock_request_metadata_value(
        "user_id:abc-123@org.com/v1+2"
    ));
    assert!(!is_bedrock_request_metadata_value("bad!value?"));
    let mut raw_meta = BTreeMap::new();
    raw_meta.insert(String::new(), "drop-empty-key".to_owned());
    raw_meta.insert("bad!key".to_owned(), "ok".to_owned());
    raw_meta.insert("valid_bad_val".to_owned(), "bad?val".to_owned());
    for i in 0..20 {
        raw_meta.insert(format!("k{i:02}"), format!("v{i:02}"));
    }
    let clean = sanitize_request_metadata(&raw_meta);
    assert_eq!(clean.len(), 16);
    assert!(!clean.contains_key(""));
    assert!(!clean.contains_key("bad!key"));
    assert!(!clean.contains_key("valid_bad_val"));

    // Guardrails + metadata + ReasoningEffort + toolChoice conflict resolution
    let handle = SecretHandleId::new("encode-test").unwrap();
    let cfg = BedrockConfig::new(
        "us-east-1",
        "openai.gpt-5-v1:0",
        ProviderAccountAffinity::new("acct-1").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: handle.clone(),
        },
    )
    .with_guardrail(
        BedrockGuardrailConfig::new("gr-12345")
            .with_version("2")
            .with_trace(BedrockGuardrailTrace::EnabledFull),
    )
    .with_request_metadata_entry("env", "prod")
    .with_request_metadata_entry("invalid!", "dropped")
    .with_thinking(BedrockThinkingConfig::ReasoningEffort {
        effort: "high".to_owned(),
        summary: Some(BedrockReasoningSummary::Auto),
    })
    .with_tool_choice(BedrockToolChoice::Any)
    .with_supports_forced_tool_choice(true);

    let plan = mk_plan(
        1,
        "openai.gpt-5-v1:0",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "run search".to_owned(),
            }],
        )],
        vec![sample_tool("search")],
    );
    let encoded = encode_converse_request(&cfg, &plan).unwrap();
    assert_eq!(
        encoded.body["guardrailConfig"]["guardrailIdentifier"],
        "gr-12345"
    );
    assert_eq!(encoded.body["guardrailConfig"]["guardrailVersion"], "2");
    assert_eq!(encoded.body["guardrailConfig"]["trace"], "enabled_full");
    assert_eq!(encoded.body["requestMetadata"], json!({ "env": "prod" }));
    // Forced tool choice drops thinking on standard models
    assert_eq!(
        encoded.body["toolConfig"]["toolChoice"],
        json!({ "any": {} })
    );
    assert!(encoded.body.get("additionalModelRequestFields").is_none());

    // Prefix-bound model downgrades forced toolChoice -> auto and keeps thinking + block_binding
    let cfg_pb = BedrockConfig::new(
        "us-east-1",
        "us.anthropic.claude-opus-4-7-v1:0",
        ProviderAccountAffinity::new("acct-1").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: handle.clone(),
        },
    )
    .with_thinking(BedrockThinkingConfig::Adaptive {
        effort: BedrockAdaptiveEffort::High,
        display: Some(BedrockThinkingDisplay::Summarized),
    })
    .with_prefix_mismatch_behavior(BedrockPrefixMismatchBehavior::DropBlock)
    .with_tool_choice(BedrockToolChoice::Tool {
        name: "search".to_owned(),
    })
    .with_supports_forced_tool_choice(false);

    let encoded_pb = encode_converse_request(&cfg_pb, &plan).unwrap();
    assert!(encoded_pb.thinking_prefix_binding_active);
    assert_eq!(
        encoded_pb.body["toolConfig"]["toolChoice"],
        json!({ "auto": {} })
    );
    assert_eq!(
        encoded_pb.body["additionalModelRequestFields"]["thinking"]["block_binding"]["prefix_mismatch_behavior"],
        "drop_block"
    );
    assert_eq!(
        encoded_pb.body["additionalModelRequestFields"]["anthropic_beta"],
        json!([BEDROCK_THINKING_BINDING_CONTROLS_BETA])
    );
    assert_eq!(
        encoded_pb.body["additionalModelResponseFieldPaths"],
        json!(["/input_transformations"])
    );

    // Multimodal images + error toolResult hoisting + consecutive user merging + __no_tools__ sentinel + cache budget=1
    let mut img_resolver = InMemoryImageBlobResolver::new();
    let png_bytes = vec![0x89, b'P', b'N', b'G'];
    let jpeg_bytes = vec![0xFF, 0xD8, 0xFF];
    let img_ref_ok = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&png_bytes));
    let img_ref_err = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&jpeg_bytes));
    img_resolver.insert(img_ref_ok.clone(), png_bytes);
    img_resolver.insert(img_ref_err.clone(), jpeg_bytes);

    let history_plan = mk_plan(
        2,
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![
                    ContentBlock::Text {
                        text: "look at this".to_owned(),
                    },
                    ContentBlock::ImageRef {
                        blob_ref: img_ref_ok,
                        media_type: "image/png".to_owned(),
                    },
                ],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                vec![ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: LogicalCallId::new(1),
                    provider_call_id: Some(ProviderCallId::new("tooluse_err_img").unwrap()),
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: "screenshot".to_owned(),
                    arguments_json: json!({}),
                })],
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: LogicalCallId::new(1),
                    provider_call_id: Some(ProviderCallId::new("tooluse_err_img").unwrap()),
                    provider_item_id: None,
                    tool_name: "screenshot".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![ContentBlock::ImageRef {
                                blob_ref: img_ref_err,
                                media_type: "image/jpeg".to_owned(),
                            }],
                            is_error: true,
                            details_json: Value::Null,
                            artifacts: Vec::new(),
                        },
                    },
                })],
            ),
            // Consecutive User message right after Tool message -> MUST merge into one `user` turn!
            mk_msg(
                4,
                Some(3),
                2,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "now answer without tools".to_owned(),
                }],
            ),
        ],
        Vec::new(), // Zero active tools on turn 2 -> triggers __no_tools__ sentinel!
    );

    let cfg_sentinel = BedrockConfig::new(
        "us-east-1",
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        ProviderAccountAffinity::new("acct-1").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: handle,
        },
    )
    .with_system_override("Be helpful.")
    .with_force_prompt_caching(true)
    .with_max_cache_checkpoints(1);

    let opts = EncodeOptions::new().with_image_resolver(&img_resolver);
    let enc = encode_converse_request_with_options(&cfg_sentinel, &history_plan, &opts).unwrap();
    assert!(enc.sentinel_injected);
    assert_eq!(
        enc.body["toolConfig"]["tools"][0]["toolSpec"]["name"],
        BEDROCK_NO_TOOLS_SENTINEL
    );
    // Consecutive Tool + User merged: total 3 alternating messages (user, assistant, user)
    let wire_msgs = enc.body["messages"].as_array().unwrap();
    assert_eq!(wire_msgs.len(), 3);
    assert_eq!(wire_msgs[0]["role"], "user");
    assert_eq!(wire_msgs[0]["content"][1]["image"]["format"], "png");
    assert_eq!(wire_msgs[1]["role"], "assistant");
    assert_eq!(wire_msgs[2]["role"], "user");
    // Error toolResult hoisted JPEG image to sibling block & kept "(see attached image)" text
    let last_content = wire_msgs[2]["content"].as_array().unwrap();
    assert_eq!(last_content[0]["toolResult"]["status"], "error");
    assert_eq!(
        last_content[0]["toolResult"]["content"],
        json!([{ "text": "(see attached image)" }])
    );
    assert_eq!(last_content[1]["image"]["format"], "jpeg");
    assert_eq!(last_content[2]["text"], "now answer without tools");
    // Budget=1 prioritizes final user cachePoint over system
    assert!(last_content[3].get("cachePoint").is_some());
    assert_eq!(enc.body["system"].as_array().unwrap().len(), 1);

    // Parser: suppresses hallucinated `__no_tools__` toolUse & normalizes tool_use -> Stop,
    // captures dual-form summary+redacted reasoning, input_transformations, cacheWriteInputTokens
    let redacted_b64 = base64::engine::general_purpose::STANDARD.encode(b"opaque-ergo-state");
    let mut stream = Vec::new();
    stream.extend(
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
    );
    // Dual-form reasoning on block 0: readable summary text + encrypted redactedContent
    stream.extend(
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "reasoningContent": { "text": "Summary thought." } } }),
        )
        .unwrap(),
    );
    stream.extend(
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "reasoningContent": { "redactedContent": redacted_b64 } } }),
        )
        .unwrap(),
    );
    // Hallucinated __no_tools__ toolUse on block 1
    stream.extend(
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({ "contentBlockIndex": 1, "start": { "toolUse": { "toolUseId": "tu_sentinel", "name": "__no_tools__" } } }),
        )
        .unwrap(),
    );
    stream.extend(
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 2, "delta": { "text": "Direct answer." } }),
        )
        .unwrap(),
    );
    stream.extend(
        encode_eventstream_json_event(
            "messageStop",
            &json!({
                "stopReason": "tool_use",
                "additionalModelResponseFields": {
                    "input_transformations": { "dropped_thinking_blocks": 1 }
                }
            }),
        )
        .unwrap(),
    );
    stream.extend(
        encode_eventstream_json_event(
            "metadata",
            &json!({ "usage": { "inputTokens": 50, "outputTokens": 20, "cacheReadInputTokens": 10, "cacheWriteInputTokens": 30 } }),
        )
        .unwrap(),
    );

    let store = oms_provider_bedrock::InMemoryReplayPayloadStore::new();
    let ctx = ParseContext {
        turn_id: TurnId::new(2),
        covered_entries: vec![1, 2, 3, 4],
        base_projection_digest: enc.next_projection_digest.clone(),
        compatibility_key: enc.compatibility_key.clone(),
        now_unix_ms: 1_781_000_000_000,
        response_id: Some("req-dual".to_owned()),
    };
    let (tx, mut rx) = mpsc::channel(32);
    let alloc = LogicalCallIdAllocator::default();
    let parsed = parse_converse_stream_bytes_with_options(
        &stream,
        &ctx,
        &ParseOptions {
            sentinel_injected: true,
        },
        &alloc,
        Some(&store),
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let mut saw_reasoning_delta = false;
    while let Some(ev) = rx.recv().await {
        if matches!(ev, ProviderEvent::ReasoningDelta { delta } if delta == "Summary thought.") {
            saw_reasoning_delta = true;
        }
    }
    assert!(saw_reasoning_delta);
    assert!(
        parsed.turn_result.tool_calls.is_empty(),
        "__no_tools__ must be suppressed"
    );
    assert_eq!(parsed.turn_result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(parsed.cache_write_input_tokens, 30);
    assert_eq!(
        parsed.input_transformations,
        Some(json!({ "dropped_thinking_blocks": 1 }))
    );

    // Replay turn 3: verify ONLY canonical `redactedContent` is replayed (no unsigned summary echo!)
    let mut turn3_plan = mk_plan(
        3,
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        vec![
            mk_msg(
                10,
                None,
                2,
                MessageRole::Assistant,
                parsed.turn_result.assistant_content.clone(),
            ),
            mk_msg(
                11,
                Some(10),
                3,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "follow up".to_owned(),
                }],
            ),
        ],
        Vec::new(),
    );
    turn3_plan.replay_attachments = parsed.turn_result.replay_attachments.clone();
    let enc3 = encode_converse_request_with_options(
        &cfg_sentinel,
        &turn3_plan,
        &EncodeOptions::new().with_replay_store(&store),
    )
    .unwrap();
    let asst_blocks = enc3.body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(asst_blocks.len(), 2); // redactedContent + "Direct answer."
    assert_eq!(
        asst_blocks[0]["reasoningContent"]["redactedContent"],
        redacted_b64
    );
    assert_eq!(asst_blocks[1]["text"], "Direct answer.");

    // Incomplete stream before messageStop -> retryable IncompleteStream
    let truncated =
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap();
    let (tx2, _rx2) = mpsc::channel(8);
    let inc_err = parse_converse_stream_bytes_with_options(
        &truncated,
        &ctx,
        &ParseOptions::default(),
        &alloc,
        None,
        &tx2,
    )
    .await
    .unwrap_err();
    assert!(matches!(inc_err, BedrockError::IncompleteStream(_)));
    assert!(inc_err.is_retryable());

    // The same when the connection ends inside a frame.
    for length in [5, truncated.len() - 1] {
        let cut_err = parse_converse_stream_bytes_with_options(
            &truncated[..length],
            &ctx,
            &ParseOptions::default(),
            &alloc,
            None,
            &tx2,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(cut_err, BedrockError::IncompleteStream(_)),
            "{cut_err:?}"
        );
    }
}

const SCRUB_SECRET_KEY: &str = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYsecretkey0";
const SCRUB_SESSION_TOKEN: &str = "FwoGZXIvYXdzEsessiontokenvalue/abc+def==";

/// Run one signed turn against a server that answers with `status_line` and `body`, once with a
/// broker that holds static credentials and once with one that resolves them.
async fn signed_turn_errors(status_line: &str, body: &[u8]) -> Vec<BedrockError> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let mut resp = format!(
        "HTTP/1.1 {status_line}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    resp.extend_from_slice(body);
    let server = tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            read_http_request(&mut sock).await;
            sock.write_all(&resp).await.unwrap();
            let _ = sock.shutdown().await;
        }
    });

    let model_id = "us.anthropic.claude-sonnet-4-6-v1:0";
    let endpoint =
        resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&base_url)).unwrap();
    let origin = canonical_origin(&Url::parse(&endpoint).unwrap()).unwrap();
    let handle = SecretHandleId::new("scrub-handle").unwrap();

    let scoped =
        ScopedAwsCredentialBroker::with_scoped_http_broker(LiveEpochFence::initial()).unwrap();
    scoped
        .register_credentials(
            AwsBrokerSecretEntry::new(
                handle.clone(),
                AwsCredentials::new(
                    "AKIASCRUBTEST0000001",
                    SCRUB_SECRET_KEY,
                    Some(SCRUB_SESSION_TOKEN.to_owned()),
                ),
                vec![origin.clone()],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let (transport, _) = MockAwsTransport::new(|_| panic!("env credentials need no HTTP"));
    let chain = Arc::new(AwsCredentialChain::new(
        Arc::new(
            MapAwsEnv::new()
                .with_var("AWS_ACCESS_KEY_ID", "AKIASCRUBTEST0000001")
                .with_var("AWS_SECRET_ACCESS_KEY", SCRUB_SECRET_KEY)
                .with_var("AWS_SESSION_TOKEN", SCRUB_SESSION_TOKEN),
        ),
        Arc::new(transport),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    ));
    let dynamic = DynamicAwsCredentialBroker::with_scoped_http_broker(
        LiveEpochFence::initial(),
        chain,
        handle.clone(),
        None,
        vec![origin],
        vec!["/model/".to_owned()],
    )
    .unwrap();

    let brokers: [Arc<dyn AwsSigningBroker>; 2] = [Arc::new(scoped), Arc::new(dynamic)];
    let mut errors = Vec::new();
    for broker in brokers {
        let cfg = BedrockConfig::new(
            "us-east-1",
            model_id,
            ProviderAccountAffinity::new("acct-scrub").unwrap(),
            BedrockAuthMode::SigV4 {
                secret_handle: handle.clone(),
            },
        )
        .with_base_url(&base_url)
        .with_max_retries(0);
        let provider = BedrockConverseProvider::new_with_sigv4(cfg, broker).unwrap();
        let plan = mk_plan(
            1,
            model_id,
            vec![mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "hello".to_owned(),
                }],
            )],
            Vec::new(),
        );
        let (tx, _rx) = mpsc::channel(16);
        errors.push(provider.stream_turn_typed(plan, tx).await.unwrap_err());
    }
    server.abort();
    errors
}

#[tokio::test]
async fn test_upstream_error_text_is_scrubbed_and_bounded() {
    // HTTP error code and message.
    let body = json!({
        "__type": "Denied AKIAIOSFODNN7EXAMPLE",
        "message": format!(
            "key {SCRUB_SECRET_KEY} token {SCRUB_SESSION_TOKEN} other Bearer secret_tok_99 end"
        )
    });
    for err in signed_turn_errors("400 Bad Request", body.to_string().as_bytes()).await {
        assert_eq!(
            err,
            BedrockError::HttpStatus {
                status: 400,
                provider_code: Some("Denied [REDACTED_AWS_KEY]".to_owned()),
                body_excerpt: "key [REDACTED] token [REDACTED] other Bearer [REDACTED] end"
                    .to_owned(),
                retryable: false,
                retry_after: None,
            }
        );
    }

    // Secrets across the 512-byte limit, in a JSON message and in a raw body.
    let pad = "x ".repeat(250);
    for secret in [
        SCRUB_SECRET_KEY,
        SCRUB_SESSION_TOKEN,
        "AKIAIOSFODNN7EXAMPLE",
    ] {
        let text = format!("{pad}{secret} tail");
        for body in [json!({ "message": text }).to_string(), text.clone()] {
            for err in signed_turn_errors("400 Bad Request", body.as_bytes()).await {
                let BedrockError::HttpStatus { body_excerpt, .. } = err else {
                    panic!("expected HttpStatus, got {err:?}");
                };
                assert!(
                    !body_excerpt.contains(secret.split_at(4).0),
                    "{body_excerpt}"
                );
                assert!(body_excerpt.len() <= 515);
            }
        }
    }

    // In-stream exception and error frames.
    let long_message = format!(
        "key {SCRUB_SECRET_KEY} Bearer secret_tok_99 {}",
        "y ".repeat(600)
    );
    let exception = encode_eventstream_exception("validationException", &long_message).unwrap();
    let error_frame = encode_eventstream_frame(
        &[
            (
                ":message-type",
                EventStreamHeaderValue::String("error".to_owned()),
            ),
            (
                ":error-code",
                EventStreamHeaderValue::String("AKIAIOSFODNN7EXAMPLE".to_owned()),
            ),
            (
                ":error-message",
                EventStreamHeaderValue::String(long_message),
            ),
        ],
        b"",
    )
    .unwrap();
    for (frame, expected_code) in [
        (exception, "validationException"),
        (error_frame, "[REDACTED_AWS_KEY]"),
    ] {
        for err in signed_turn_errors("200 OK", &frame).await {
            let BedrockError::StreamException { code, message, .. } = err else {
                panic!("expected StreamException, got {err:?}");
            };
            assert_eq!(code, expected_code);
            assert!(
                message.starts_with("key [REDACTED] Bearer [REDACTED] y"),
                "{message}"
            );
            assert!(message.len() <= 515);
        }
    }

    // Bedrock API keys have no broker that can name them, so they are matched by pattern.
    assert_eq!(
        scrub_aws_secrets_in_text(
            "bad ABSKQmVkcm9jaw==, bedrock-api-key-YmVkcm9jaw== or Bearer  spaced_tok"
        ),
        "bad [REDACTED], [REDACTED] or Bearer [REDACTED]"
    );
    assert_eq!(
        scrub_aws_secrets_in_text(r#"{"x-amz-security-token": "FwoGZXIv123", "status": 403}"#),
        r#"{"x-amz-security-token": "[REDACTED]", "status": 403}"#
    );
}

#[tokio::test]
async fn test_credential_and_discovery_errors_hide_the_secrets_they_sent() {
    let error_transport = |body: String| {
        MockAwsTransport::new(move |_| {
            Ok(AwsHttpResponse {
                status: 400,
                headers: BTreeMap::new(),
                body: body.clone().into_bytes(),
            })
        })
        .0
    };
    let resolve_error =
        |env: MapAwsEnv, transport: MockAwsTransport, profile: Option<&'static str>| async move {
            AwsCredentialChain::new(
                Arc::new(env),
                Arc::new(transport),
                Arc::new(FixedClock::new(1_781_000_000_000)),
                AwsCredentialChainOptions::default(),
            )
            .resolve(profile, Some("us-east-1"))
            .await
            .unwrap_err()
            .to_string()
        };
    let long_tail = "y ".repeat(600);

    let tmp = tempfile::tempdir().unwrap();
    let aws_dir = tmp.path().join(".aws");
    let sso_cache_dir = aws_dir.join("sso").join("cache");
    std::fs::create_dir_all(&sso_cache_dir).unwrap();
    std::fs::write(
        aws_dir.join("config"),
        "[profile sso-dev]\nsso_session = corp-sso\nsso_account_id = 123456789012\nsso_role_name = Dev\n\n[sso-session corp-sso]\nsso_start_url = https://corp.awsapps.com/start\nsso_region = us-east-1\n\n[profile assumed]\nrole_arn = arn:aws:iam::111122223333:role/RoleA\nsource_profile = base\n",
    )
    .unwrap();
    std::fs::write(
        aws_dir.join("credentials"),
        "[base]\naws_access_key_id = AKIABASESTATIC000001\naws_secret_access_key = base_secret_value\n",
    )
    .unwrap();
    let sso_cache_file =
        sso_cache_dir.join(format!("{}.json", hex::encode(Sha1::digest(b"corp-sso"))));
    let write_sso_cache = |expires_at: &str| {
        std::fs::write(
            &sso_cache_file,
            json!({
                "accessToken": "sso_access_value",
                "expiresAt": expires_at,
                "clientId": "cid-123",
                "clientSecret": "sso_client_value",
                "refreshToken": "sso_refresh_value"
            })
            .to_string(),
        )
        .unwrap();
    };

    // SSO token refresh.
    write_sso_cache("2026-01-01T00:00:00Z");
    let err = resolve_error(
        MapAwsEnv::new().with_home(tmp.path()),
        error_transport(format!(
            "bad sso_client_value sso_refresh_value {long_tail}"
        )),
        Some("sso-dev"),
    )
    .await;
    assert!(err.contains("bad [REDACTED] [REDACTED] y"), "{err}");
    assert!(err.len() < 1_000, "{err}");

    // SSO role credentials.
    write_sso_cache("2027-01-01T00:00:00Z");
    let err = resolve_error(
        MapAwsEnv::new().with_home(tmp.path()),
        error_transport(format!("bad sso_access_value {long_tail}")),
        Some("sso-dev"),
    )
    .await;
    assert!(err.contains("bad [REDACTED] y"), "{err}");
    assert!(err.len() < 1_000, "{err}");

    // STS AssumeRole.
    let err = resolve_error(
        MapAwsEnv::new().with_home(tmp.path()),
        error_transport(format!(
            "<Error><Code>Denied</Code><Message>bad base_secret_value {long_tail}</Message></Error>"
        )),
        Some("assumed"),
    )
    .await;
    assert!(err.contains("Denied): bad [REDACTED] y"), "{err}");
    assert!(err.len() < 1_000, "{err}");

    // STS AssumeRoleWithWebIdentity.
    let token_path = tmp.path().join("oidc-token");
    std::fs::write(&token_path, "web_identity_value\n").unwrap();
    let err = resolve_error(
        MapAwsEnv::new()
            .with_var(
                "AWS_WEB_IDENTITY_TOKEN_FILE",
                token_path.to_string_lossy().as_ref(),
            )
            .with_var("AWS_ROLE_ARN", "arn:aws:iam::123456789012:role/Eks"),
        error_transport(format!("bad web_identity_value {long_tail}")),
        None,
    )
    .await;
    assert!(err.contains("bad [REDACTED] y"), "{err}");
    assert!(err.len() < 1_000, "{err}");

    // ECS container credentials.
    let err = resolve_error(
        MapAwsEnv::new()
            .with_home(tmp.path())
            .with_var("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/creds")
            .with_var("AWS_CONTAINER_AUTHORIZATION_TOKEN", "ecs_auth_value"),
        error_transport(format!("bad ecs_auth_value {long_tail}")),
        None,
    )
    .await;
    assert!(err.contains("bad [REDACTED] y"), "{err}");
    assert!(err.len() < 1_000, "{err}");

    // Model discovery.
    let client = BedrockDiscoveryClient::new(
        BedrockDiscoveryAuth::BearerToken("discovery_value".to_owned()),
        Arc::new(error_transport(format!("bad discovery_value {long_tail}"))),
        Arc::new(FixedClock::new(1_781_000_000_000)),
    );
    let err = client
        .list_foundation_models("us-east-1")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("bad [REDACTED] y"), "{err}");
    assert!(err.len() < 1_000, "{err}");
}

// ============================================================================
// 6. Live Runtime Resilience: 403 Refresh, 400 Prefix-Binding Retry,
//    Transient Pre-Delta Retry, Post-Delta No-Retry, Error Scrubbing
// ============================================================================

#[tokio::test]
async fn test_dynamic_broker_403_refresh_and_prefix_binding_and_transient_retries() {
    // Scrubbing check
    let raw = "Upstream failed for AKIAIOSFODNN7EXAMPLE with Bearer secret_tok_99, x-amz-security-token: FwoGZXIv123, Credential=ASIA0123456789ABCDEF/20260101, Signature=0123456789abcdef";
    let scrubbed = scrub_aws_secrets_in_text(raw);
    assert!(!scrubbed.contains("AKIAIOSFODNN7EXAMPLE"));
    assert!(!scrubbed.contains("secret_tok_99"));
    assert!(!scrubbed.contains("FwoGZXIv123"));
    assert!(!scrubbed.contains("ASIA0123456789ABCDEF"));
    assert!(!scrubbed.contains("0123456789abcdef"));

    // --- 6a. DynamicAwsCredentialBroker 403 invalidation + single refresh retry ---
    let tmp = tempfile::tempdir().unwrap();
    let aws_dir = tmp.path().join(".aws");
    std::fs::create_dir_all(&aws_dir).unwrap();
    let creds_file = aws_dir.join("credentials");
    std::fs::write(
        &creds_file,
        "[dyn]\naws_access_key_id = AKIASTALEKEY00000001\naws_secret_access_key = stale-secret\n",
    )
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let model_id = "us.anthropic.claude-sonnet-4-6-v1:0";
    let endpoint =
        resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&base_url)).unwrap();

    let creds_file_clone = creds_file.clone();
    let captured_auths = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured_auths_srv = Arc::clone(&captured_auths);
    let srv = tokio::spawn(async move {
        for attempt in 0..2 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let (_line, headers, _body) = read_http_request(&mut sock).await;
            captured_auths_srv
                .lock()
                .unwrap()
                .push(headers.get("authorization").cloned().unwrap_or_default());
            if attempt == 0 {
                // Rotate credentials on disk before returning 403 so refresh picks up new key!
                std::fs::write(
                    &creds_file_clone,
                    "[dyn]\naws_access_key_id = AKIAFRESHKEY00000002\naws_secret_access_key = fresh-secret\n",
                )
                .unwrap();
                let resp = "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: 43\r\nConnection: close\r\n\r\n{\"message\":\"The security token is expired\"}";
                sock.write_all(resp.as_bytes()).await.unwrap();
            } else {
                let payload = minimal_ok_converse_stream("Refreshed OK!");
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                );
                sock.write_all(head.as_bytes()).await.unwrap();
                sock.write_all(&payload).await.unwrap();
            }
            let _ = sock.shutdown().await;
        }
    });

    let env = Arc::new(MapAwsEnv::new().with_home(tmp.path()));
    let (noop_t, _) = MockAwsTransport::new(|_| panic!("no external HTTP"));
    let chain = Arc::new(AwsCredentialChain::new(
        env,
        Arc::new(noop_t),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    ));
    let handle = SecretHandleId::new("dyn-handle").unwrap();
    let parsed_ep = Url::parse(&endpoint).unwrap();
    let dyn_broker = Arc::new(
        DynamicAwsCredentialBroker::with_scoped_http_broker(
            LiveEpochFence::initial(),
            chain,
            handle.clone(),
            Some("dyn".to_owned()),
            vec![canonical_origin(&parsed_ep).unwrap()],
            vec!["/model/".to_owned()],
        )
        .unwrap(),
    );
    let cfg = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-dyn").unwrap(),
        BedrockAuthMode::SigV4 {
            secret_handle: handle,
        },
    )
    .with_base_url(&base_url);
    let provider = BedrockConverseProvider::new_with_sigv4(cfg, dyn_broker).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let result = provider
        .stream_turn_typed(
            mk_plan(
                1,
                model_id,
                vec![mk_msg(
                    1,
                    None,
                    1,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "hello".to_owned(),
                    }],
                )],
                Vec::new(),
            ),
            tx,
        )
        .await
        .unwrap();
    srv.await.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    {
        let auths = captured_auths.lock().unwrap();
        assert_eq!(auths.len(), 2);
        assert!(auths[0].contains("AKIASTALEKEY00000001"));
        assert!(auths[1].contains("AKIAFRESHKEY00000002"));
    }

    // --- 6b. HTTP 400 thinking prefix-binding mismatch -> single strip-and-retry ---
    let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let base_url2 = format!("http://{addr2}");
    let ep2 = resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&base_url2)).unwrap();
    let seen_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_bodies_srv = Arc::clone(&seen_bodies);

    let srv2 = tokio::spawn(async move {
        let mut replies: VecDeque<(u16, Vec<u8>)> = VecDeque::from([
            (
                400,
                br#"{"message":"thinking block signature mismatch in prefix"}"#.to_vec(),
            ),
            (
                429,
                br#"{"message":"Rate exceeded for AKIAIOSFODNN7EXAMPLE"}"#.to_vec(),
            ),
            (
                200,
                minimal_ok_converse_stream("Recovered after strip+retry!"),
            ),
        ]);
        while let Some((status, body)) = replies.pop_front() {
            let (mut sock, _) = listener2.accept().await.unwrap();
            let (_line, _headers, req_body) = read_http_request(&mut sock).await;
            seen_bodies_srv
                .lock()
                .unwrap()
                .push(serde_json::from_slice(&req_body).unwrap());
            let ct = if status == 200 {
                "application/vnd.amazon.eventstream"
            } else {
                "application/json"
            };
            let head = format!(
                "HTTP/1.1 {status} OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            sock.write_all(head.as_bytes()).await.unwrap();
            sock.write_all(&body).await.unwrap();
            let _ = sock.shutdown().await;
        }
    });

    let h2 = SecretHandleId::new("bearer-retry").unwrap();
    let http_broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    http_broker
        .register_secret(
            BrokerSecretEntry::new(
                h2.clone(),
                "bearer-tok",
                vec![canonical_origin(&Url::parse(&ep2).unwrap()).unwrap()],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let cfg2 = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-pb").unwrap(),
        BedrockAuthMode::BearerToken { secret_handle: h2 },
    )
    .with_base_url(&base_url2)
    .with_prefix_mismatch_behavior(BedrockPrefixMismatchBehavior::DropBlock)
    .with_max_retries(2)
    .with_retry_base_delay_ms(5);

    let prov2 =
        BedrockConverseProvider::new_with_bearer(cfg2, Arc::clone(&http_broker) as _).unwrap();
    let mut plan_with_reasoning = mk_plan(
        2,
        model_id,
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "first".to_owned(),
                }],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                vec![
                    ContentBlock::Reasoning {
                        text: "old thought".to_owned(),
                        signature: Some("stale-sig".to_owned()),
                    },
                    ContentBlock::Text {
                        text: "first reply".to_owned(),
                    },
                ],
            ),
            mk_msg(
                3,
                Some(2),
                2,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "second".to_owned(),
                }],
            ),
        ],
        Vec::new(),
    );
    let payload = BedrockSignedReasoningPayload {
        response_id: None,
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        blocks: vec![BedrockReasoningBlockRecord {
            block_index: 0,
            kind: BedrockReasoningBlockKind::SignedText {
                text: "old thought".to_owned(),
                signature: "stale-sig".to_owned(),
            },
        }],
    };
    plan_with_reasoning.replay_attachments = vec![ReplayAttachment {
        owner: ModuleId::new(PROVIDER_MODULE_ID).unwrap(),
        format_version: semver::Version::new(1, 0, 0),
        scope: "turn:1".to_owned(),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"turn-1"),
        compatibility_key: prov2.config().compatibility_key(),
        payload_ref: store_verified_payload(
            Some(prov2.replay_store().as_ref()),
            serde_json::to_vec(&payload).unwrap(),
        )
        .unwrap(),
        replay_mode: ReplayMode::SignedBlock,
    }];
    let (tx2, _rx2) = mpsc::channel(16);
    let res2 = prov2
        .stream_turn_typed(plan_with_reasoning, tx2)
        .await
        .unwrap();
    srv2.await.unwrap();
    assert_eq!(res2.finish_reason, ProviderFinishReason::Stop);

    {
        let bodies = seen_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 3);
        // Attempt 0 still had reasoningContent
        assert!(
            bodies[0]["messages"][1]["content"][0]
                .get("reasoningContent")
                .is_some()
        );
        // Attempt 1 (after 400 strip) and Attempt 2 (after 429 retry) had reasoningContent stripped
        assert!(
            bodies[1]["messages"][1]["content"][0]
                .get("reasoningContent")
                .is_none()
        );
        assert_eq!(
            bodies[1]["messages"][1]["content"][0]["text"],
            "first reply"
        );
        assert!(
            bodies[2]["messages"][1]["content"][0]
                .get("reasoningContent")
                .is_none()
        );
    }

    // --- 6c. Post-delta in-stream throttlingException MUST NOT retry ---
    let listener3 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr3 = listener3.local_addr().unwrap();
    let base_url3 = format!("http://{addr3}");
    let ep3 = resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&base_url3)).unwrap();
    let req_count3 = Arc::new(AtomicUsize::new(0));
    let req_count3_srv = Arc::clone(&req_count3);

    let srv3 = tokio::spawn(async move {
        let (mut sock, _) = listener3.accept().await.unwrap();
        req_count3_srv.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        let mut payload = Vec::new();
        payload.extend(
            encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
        );
        payload.extend(
            encode_eventstream_json_event(
                "contentBlockDelta",
                &json!({ "contentBlockIndex": 0, "delta": { "text": "partial " } }),
            )
            .unwrap(),
        );
        payload.extend(
            encode_eventstream_exception("throttlingException", "throttled mid-stream").unwrap(),
        );
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        sock.write_all(head.as_bytes()).await.unwrap();
        sock.write_all(&payload).await.unwrap();
        let _ = sock.shutdown().await;
    });

    let h3 = SecretHandleId::new("bearer-nodup").unwrap();
    let http_broker3 =
        Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    http_broker3
        .register_secret(
            BrokerSecretEntry::new(
                h3.clone(),
                "bearer-tok3",
                vec![canonical_origin(&Url::parse(&ep3).unwrap()).unwrap()],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();
    let cfg3 = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-nodup").unwrap(),
        BedrockAuthMode::BearerToken { secret_handle: h3 },
    )
    .with_base_url(&base_url3)
    .with_max_retries(3)
    .with_retry_base_delay_ms(5);
    let prov3 = BedrockConverseProvider::new_with_bearer(cfg3, http_broker3).unwrap();
    let (tx3, _rx3) = mpsc::channel(16);
    let err3 = prov3
        .stream_turn_typed(
            mk_plan(
                1,
                model_id,
                vec![mk_msg(
                    1,
                    None,
                    1,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "go".to_owned(),
                    }],
                )],
                Vec::new(),
            ),
            tx3,
        )
        .await
        .unwrap_err();
    srv3.await.unwrap();
    assert!(matches!(
        err3,
        BedrockError::StreamException { status: 429, .. }
    ));
    assert_eq!(
        req_count3.load(Ordering::SeqCst),
        1,
        "post-delta exception must NEVER retry"
    );
}

// ============================================================================
// 7. Cache Keys, SSO Locking, Discovery Metadata, Block Order & Live Streaming
// ============================================================================

#[tokio::test]
async fn test_cache_key_sso_lock_probe_capabilities_and_discovery() {
    let tmp = tempfile::tempdir().unwrap();
    let aws_dir = tmp.path().join(".aws");
    let sso_cache_dir = aws_dir.join("sso").join("cache");
    std::fs::create_dir_all(&sso_cache_dir).unwrap();

    std::fs::write(
        aws_dir.join("config"),
        r"
[profile dev]
region = us-west-2

[profile sso-a]
sso_session = shared-corp
sso_account_id = 111111111111
sso_role_name = RoleA

[profile sso-b]
sso_session = shared-corp
sso_account_id = 222222222222
sso_role_name = RoleB

[sso-session shared-corp]
sso_start_url = https://shared.awsapps.com/start
sso_region = us-east-1

[profile proc-only]
credential_process = /bin/true

[profile mfa-and-web]
role_arn = arn:aws:iam::1:role/Both
web_identity_token_file = /tmp/tok
mfa_serial = arn:aws:iam::1:mfa/user
",
    )
    .unwrap();
    std::fs::write(
        aws_dir.join("credentials"),
        "[dev]\naws_access_key_id = AKIADEVPROFILE000001\naws_secret_access_key = dev-sec\n",
    )
    .unwrap();

    // The probe matches the resolver on credential_process gating & mfa_serial precedence
    let env_probe = MapAwsEnv::new().with_home(tmp.path());
    assert!(!has_configured_aws_profile_with_env(
        Some("proc-only"),
        &env_probe
    ));
    assert!(
        oms_provider_bedrock::has_configured_aws_profile_with_options(
            Some("proc-only"),
            oms_provider_bedrock::AwsProfileProbeOptions::default()
                .with_allow_credential_process(true),
            &env_probe,
        )
    );
    assert!(!has_configured_aws_profile_with_env(
        Some("mfa-and-web"),
        &env_probe
    ));

    // resolve(None, ...) and resolve(Some("dev"), ...) do not share a cache entry (AWS_PROFILE=dev + static env)
    let env_both = Arc::new(
        MapAwsEnv::new()
            .with_home(tmp.path())
            .with_var("AWS_PROFILE", "dev")
            .with_var("AWS_ACCESS_KEY_ID", "AKIAENVSTATIC0000001")
            .with_var("AWS_SECRET_ACCESS_KEY", "env-sec"),
    );
    let (noop, _) = MockAwsTransport::new(|_| panic!("no HTTP expected"));
    let chain = AwsCredentialChain::new(
        env_both,
        Arc::new(noop),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    );
    let ambient = chain.resolve(None, Some("us-east-1")).await.unwrap();
    let explicit = chain.resolve(Some("dev"), Some("us-east-1")).await.unwrap();
    assert_eq!(ambient.credentials.access_key_id, "AKIAENVSTATIC0000001");
    assert_eq!(explicit.credentials.access_key_id, "AKIADEVPROFILE000001");

    // Concurrent SSO refreshes from two different profiles sharing [sso-session]
    // serialize on the SSO cache file and invoke OIDC /token ONLY ONCE!
    let sso_hash = hex::encode(Sha1::digest(b"shared-corp"));
    let cache_path = sso_cache_dir.join(format!("{sso_hash}.json"));
    std::fs::write(
        &cache_path,
        serde_json::to_string(&json!({
            "accessToken": "stale-tok",
            "expiresAt": "2026-01-01T00:00:00Z",
            "clientId": "c1",
            "clientSecret": "s1",
            "refreshToken": "rt-once"
        }))
        .unwrap(),
    )
    .unwrap();

    let oidc_hits = Arc::new(AtomicUsize::new(0));
    let oidc_hits_c = Arc::clone(&oidc_hits);
    let (sso_t, _) = MockAwsTransport::new(move |req| {
        if req.url == "https://oidc.us-east-1.amazonaws.com/token" {
            oidc_hits_c.fetch_add(1, Ordering::SeqCst);
            return Ok(ok_response(
                serde_json::to_vec(&json!({
                    "accessToken": "fresh-shared-bearer",
                    "expiresIn": 3600,
                    "refreshToken": "rt-rotated"
                }))
                .unwrap(),
            ));
        }
        if req.url.contains("account_id=111111111111") {
            return Ok(ok_response(
                serde_json::to_vec(&json!({
                    "roleCredentials": {
                        "accessKeyId": "ASIASSOA000000000001",
                        "secretAccessKey": "sa",
                        "sessionToken": "ta",
                        "expiration": 1_785_000_000_000u64
                    }
                }))
                .unwrap(),
            ));
        }
        if req.url.contains("account_id=222222222222") {
            return Ok(ok_response(
                serde_json::to_vec(&json!({
                    "roleCredentials": {
                        "accessKeyId": "ASIASSOB000000000002",
                        "secretAccessKey": "sb",
                        "sessionToken": "tb",
                        "expiration": 1_785_000_000_000u64
                    }
                }))
                .unwrap(),
            ));
        }
        panic!("unexpected SSO URL: {}", req.url);
    });
    let sso_chain = Arc::new(AwsCredentialChain::new(
        Arc::new(MapAwsEnv::new().with_home(tmp.path())),
        Arc::new(sso_t),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    ));
    let (ra, rb) = tokio::join!(
        sso_chain.resolve(Some("sso-a"), Some("us-east-1")),
        sso_chain.resolve(Some("sso-b"), Some("us-west-2")),
    );
    assert_eq!(
        ra.unwrap().credentials.access_key_id,
        "ASIASSOA000000000001"
    );
    assert_eq!(
        rb.unwrap().credentials.access_key_id,
        "ASIASSOB000000000002"
    );
    assert_eq!(
        oidc_hits.load(Ordering::SeqCst),
        1,
        "shared SSO session must serialize OIDC refresh to 1 call"
    );

    // Claude 3.7 thinking/effort gating & model-specific context windows
    let c37 = BedrockModelCapabilities::for_model("us.anthropic.claude-3-7-sonnet-20250219-v1:0");
    assert!(!c37.supports_interleaved_thinking_beta);
    assert!(!c37.supports_output_config_effort);
    let c37_cfg = BedrockConfig::new(
        "us-east-1",
        "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
        ProviderAccountAffinity::new("acct-37").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: SecretHandleId::new("h37").unwrap(),
        },
    )
    .apply_model_capabilities(&c37)
    .with_thinking(BedrockThinkingConfig::Disabled);
    let enc37 = encode_converse_request(
        &c37_cfg,
        &mk_plan(
            1,
            "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
            vec![mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "hi".to_owned(),
                }],
            )],
            Vec::new(),
        ),
    )
    .unwrap();
    assert_eq!(
        enc37.body["additionalModelRequestFields"],
        json!({ "thinking": { "type": "disabled" } }),
        "Claude 3.7 must not receive unsupported output_config.effort"
    );
    assert_eq!(
        BedrockModelCapabilities::for_model("openai.gpt-oss-120b-1:0").default_context_window,
        128_000
    );
    assert_eq!(
        BedrockModelCapabilities::for_model("amazon.nova-micro-v1:0").default_context_window,
        128_000
    );

    // Opaque application inference profile resolves capabilities from models[].modelArn
    // and discover_all_detailed surfaces partial failure warnings explicitly.
    let (disc_t, _) = MockAwsTransport::new(|req| {
        if req.url.ends_with("/inference-profiles") {
            return Ok(ok_response(
                serde_json::to_vec(&json!({
                    "inferenceProfileSummaries": [{
                        "inferenceProfileId": "app-profile-opaque-99",
                        "inferenceProfileName": "My App Profile",
                        "models": [{
                            "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-opus-4-7-v1:0"
                        }]
                    }]
                }))
                .unwrap(),
            ));
        }
        Ok(AwsHttpResponse {
            status: 403,
            headers: BTreeMap::new(),
            body: b"AccessDeniedException".to_vec(),
        })
    });
    let disc_client = BedrockDiscoveryClient::new(
        BedrockDiscoveryAuth::BearerToken("tok".to_owned()),
        Arc::new(disc_t),
        Arc::new(FixedClock::new(1_781_000_000_000)),
    );
    let detailed = disc_client
        .discover_all_detailed("us-east-1")
        .await
        .unwrap();
    assert!(detailed.incomplete);
    assert_ne!(detailed.warnings, [] as [String; 0]);
    assert_eq!(detailed.models.len(), 1);
    assert_eq!(
        detailed.models[0].underlying_model_id.as_deref(),
        Some("anthropic.claude-opus-4-7-v1:0")
    );
    assert_eq!(
        detailed.models[0].capabilities.reasoning_api,
        BedrockReasoningApiKind::AnthropicAdaptive
    );
    assert!(detailed.models[0].capabilities.supports_thinking_display);
    assert!(!detailed.models[0].response_streaming_supported);
}

#[tokio::test]
async fn test_interleaved_reasoning_order_truncated_tool_live_stream_and_no_dup_ack() {
    // Interleaved [SignedReasoning_0, Text_1, SignedReasoning_2, ToolCall_3] preserves exact order!
    let store = oms_provider_bedrock::InMemoryReplayPayloadStore::new();
    let model_id = "us.anthropic.claude-sonnet-4-20250514-v1:0";
    let handle = SecretHandleId::new("interleaved-h").unwrap();
    let cfg = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-order").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: handle,
        },
    );
    let mut compat = cfg.compatibility_key();
    compat.endpoint = cfg.endpoint_url_for_model(model_id).unwrap();

    let mut interleaved_wire = Vec::new();
    for frame in [
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "reasoningContent": { "text": "Thought A", "signature": "sig-A" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event("contentBlockStop", &json!({ "contentBlockIndex": 0 })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 1, "delta": { "text": "Between text" } }),
        )
        .unwrap(),
        encode_eventstream_json_event("contentBlockStop", &json!({ "contentBlockIndex": 1 })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 2, "delta": { "reasoningContent": { "text": "Thought B", "signature": "sig-B" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event("contentBlockStop", &json!({ "contentBlockIndex": 2 })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({ "contentBlockIndex": 3, "start": { "toolUse": { "toolUseId": "tu_after_b", "name": "search" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 3, "delta": { "toolUse": { "input": "{\"q\":\"x\"}" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event("contentBlockStop", &json!({ "contentBlockIndex": 3 })).unwrap(),
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "tool_use" })).unwrap(),
    ] {
        interleaved_wire.extend(frame);
    }

    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"d1"),
        compatibility_key: compat,
        now_unix_ms: 1_781_000_000_000,
        response_id: Some("resp-order".to_owned()),
    };
    let (tx, _rx) = mpsc::channel(32);
    let alloc = LogicalCallIdAllocator::default();
    let parsed = parse_converse_stream_bytes_with_options(
        &interleaved_wire,
        &ctx,
        &ParseOptions::default(),
        &alloc,
        Some(&store),
        &tx,
    )
    .await
    .unwrap();

    let mut replay_plan = mk_plan(
        2,
        model_id,
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "go".to_owned(),
                }],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                parsed.turn_result.assistant_content.clone(),
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: parsed.turn_result.tool_calls[0].logical_call_id,
                    provider_call_id: parsed.turn_result.tool_calls[0].provider_call_id.clone(),
                    provider_item_id: None,
                    tool_name: "search".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![ContentBlock::Text {
                                text: "done".to_owned(),
                            }],
                            is_error: false,
                            details_json: Value::Null,
                            artifacts: Vec::new(),
                        },
                    },
                })],
            ),
        ],
        vec![sample_tool("search")],
    );
    replay_plan.replay_attachments = parsed.turn_result.replay_attachments.clone();

    let encoded = encode_converse_request_with_options(
        &cfg,
        &replay_plan,
        &EncodeOptions::new().with_replay_store(&store),
    )
    .unwrap();
    let blocks = encoded.body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 4);
    assert_eq!(
        blocks[0]["reasoningContent"]["reasoningText"]["signature"],
        "sig-A"
    );
    assert_eq!(blocks[1]["text"], "Between text");
    assert_eq!(
        blocks[2]["reasoningContent"]["reasoningText"]["signature"],
        "sig-B"
    );
    assert_eq!(blocks[3]["toolUse"]["toolUseId"], "tu_after_b");

    // Truncated tool call under stopReason="max_tokens" returns Length with 0 tool calls
    let mut truncated_tool_wire = Vec::new();
    for frame in [
        encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" })).unwrap(),
        encode_eventstream_json_event(
            "contentBlockStart",
            &json!({ "contentBlockIndex": 0, "start": { "toolUse": { "toolUseId": "tu_trunc", "name": "search" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "toolUse": { "input": "{\"q\":\"unterminated" } } }),
        )
        .unwrap(),
        encode_eventstream_json_event("messageStop", &json!({ "stopReason": "max_tokens" })).unwrap(),
    ] {
        truncated_tool_wire.extend(frame);
    }
    let (tx_trunc, _rx_trunc) = mpsc::channel(16);
    let trunc_res = parse_converse_stream_bytes_with_options(
        &truncated_tool_wire,
        &ctx,
        &ParseOptions::default(),
        &alloc,
        None,
        &tx_trunc,
    )
    .await
    .unwrap();
    assert_eq!(
        trunc_res.turn_result.finish_reason,
        ProviderFinishReason::Length
    );
    assert_eq!(trunc_res.turn_result.tool_calls, [] as [ToolCallSpec; 0]);

    // True live incremental streaming (delta 1 arrives BEFORE server sends delta 2!)
    // + messageStart -> throttlingException retry emits RequestAcknowledged EXACTLY ONCE!
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let endpoint =
        resolve_bedrock_converse_endpoint("us-east-1", model_id, Some(&base_url)).unwrap();
    let (release_chunk2_tx, release_chunk2_rx) = tokio::sync::oneshot::channel::<()>();

    let srv = tokio::spawn(async move {
        // Attempt 0: messageStart immediately followed by retryable throttlingException
        {
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut sock).await;
            let mut body = Vec::new();
            body.extend(
                encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" }))
                    .unwrap(),
            );
            body.extend(encode_eventstream_exception("throttlingException", "try again").unwrap());
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nx-amzn-requestid: req-attempt-0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            sock.write_all(head.as_bytes()).await.unwrap();
            sock.write_all(&body).await.unwrap();
            let _ = sock.shutdown().await;
        }
        // Attempt 1: Chunked HTTP response that pauses between Frame 1 and Frame 2 until client
        // confirms it ALREADY received TextDelta("live-1 ")!
        {
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut sock).await;
            let head = "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nx-amzn-requestid: req-attempt-1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            sock.write_all(head.as_bytes()).await.unwrap();

            let mut part1 = Vec::new();
            part1.extend(
                encode_eventstream_json_event("messageStart", &json!({ "role": "assistant" }))
                    .unwrap(),
            );
            part1.extend(
                encode_eventstream_json_event(
                    "contentBlockDelta",
                    &json!({ "contentBlockIndex": 0, "delta": { "text": "live-1 " } }),
                )
                .unwrap(),
            );
            let chunk1 = format!("{:x}\r\n", part1.len());
            sock.write_all(chunk1.as_bytes()).await.unwrap();
            sock.write_all(&part1).await.unwrap();
            sock.write_all(b"\r\n").await.unwrap();
            sock.flush().await.unwrap();

            // Wait until the consumer task actually received "live-1 " mid-stream!
            release_chunk2_rx
                .await
                .expect("consumer should receive live-1 before chunk 2");

            let mut part2 = Vec::new();
            part2.extend(
                encode_eventstream_json_event(
                    "contentBlockDelta",
                    &json!({ "contentBlockIndex": 0, "delta": { "text": "live-2" } }),
                )
                .unwrap(),
            );
            part2.extend(
                encode_eventstream_json_event("messageStop", &json!({ "stopReason": "end_turn" }))
                    .unwrap(),
            );
            let chunk2 = format!("{:x}\r\n", part2.len());
            sock.write_all(chunk2.as_bytes()).await.unwrap();
            sock.write_all(&part2).await.unwrap();
            sock.write_all(b"\r\n0\r\n\r\n").await.unwrap();
            let _ = sock.shutdown().await;
        }
    });

    let h_live = SecretHandleId::new("live-stream-h").unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    broker
        .register_secret(
            BrokerSecretEntry::new(
                h_live.clone(),
                "live-tok",
                vec![canonical_origin(&Url::parse(&endpoint).unwrap()).unwrap()],
                vec!["/model/".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();
    let live_cfg = BedrockConfig::new(
        "us-east-1",
        model_id,
        ProviderAccountAffinity::new("acct-live").unwrap(),
        BedrockAuthMode::BearerToken {
            secret_handle: h_live,
        },
    )
    .with_base_url(&base_url)
    .with_max_retries(2)
    .with_retry_base_delay_ms(5);
    let prov = BedrockConverseProvider::new_with_bearer(live_cfg, broker).unwrap();

    let (ev_tx, mut ev_rx) = mpsc::channel(32);
    let consumer = tokio::spawn(async move {
        let mut release = Some(release_chunk2_tx);
        let mut ack_ids = Vec::new();
        let mut deltas = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                ProviderEvent::RequestAcknowledged { response_id, .. } => {
                    ack_ids.push(response_id);
                }
                ProviderEvent::TextDelta { delta } => {
                    if delta == "live-1 " {
                        if let Some(tx) = release.take() {
                            let _ = tx.send(());
                        }
                    }
                    deltas.push(delta);
                }
                _ => {}
            }
        }
        (ack_ids, deltas)
    });

    let res = prov
        .stream_turn_typed(
            mk_plan(
                1,
                model_id,
                vec![mk_msg(
                    1,
                    None,
                    1,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "stream please".to_owned(),
                    }],
                )],
                Vec::new(),
            ),
            ev_tx,
        )
        .await
        .unwrap();
    let (ack_ids, deltas) = consumer.await.unwrap();
    srv.await.unwrap();

    assert_eq!(res.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(deltas, vec!["live-1 ", "live-2"]);
    // ONLY 1 RequestAcknowledged (emitted promptly on attempt 0; deduplicated on retried attempt 1)!
    assert_eq!(ack_ids, vec![Some("req-attempt-0".to_owned())]);
}
