//! Limits on the use of AWS credentials, and their redaction from session output
//! (RFC-0001 §4.3).

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, HttpBrokerResponse, ProviderAccountAffinity,
    RedirectPolicy, SecretHandleId,
};
use oms_provider_bedrock::{
    AwsBrokerSecretEntry, AwsCredentialChain, AwsCredentialChainOptions, AwsCredentials, AwsEnv,
    AwsHttpRequest, AwsHttpResponse, AwsHttpTransport, AwsSignedHttpRequest, AwsSigningBroker,
    BedrockError, DynamicAwsCredentialBroker, FixedClock, MapAwsEnv, PROVIDER_MODULE_ID,
    ScopedAwsCredentialBroker,
};
use oms_sdk::{HttpCredentialBroker, SdkError};
use oms_security_runtime::{
    LiveEpochFence, LiveEpochs, MAX_PROTECTED_SECRET_BYTES, StreamingLiteralRedactor,
};

const SOURCE_KEY: &str = "source-profile-secret-key-0123456789abcd";
const ENDPOINT: &str = "https://bedrock-runtime.us-east-1.amazonaws.com";

fn hides(redactor: &StreamingLiteralRedactor, secret: &str) -> bool {
    redactor.redact_bytes(secret.as_bytes()) == b"[REDACTED]"
}

/// STS that returns new credentials for each request, after checking that the credentials which
/// signed the request are already protected.
struct RotatingSts {
    session: StreamingLiteralRedactor,
    requests: AtomicUsize,
}

fn assumed_key(number: usize) -> String {
    format!("assumed-role-secret-key-{number}-abcdefgh")
}

fn assumed_token(number: usize) -> String {
    // Longer than the default pattern limit of the redactor.
    format!("assumed-role-session-token-{number}-").repeat(40)
}

#[async_trait]
impl AwsHttpTransport for RotatingSts {
    async fn send(&self, _req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> {
        assert!(hides(&self.session, SOURCE_KEY));
        let number = self.requests.fetch_add(1, Ordering::SeqCst);
        Ok(AwsHttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: format!(
                "<Credentials><AccessKeyId>ASIAASSUMEDROLE00001</AccessKeyId>\
                 <SecretAccessKey>{}</SecretAccessKey><SessionToken>{}</SessionToken>\
                 <Expiration>2030-01-01T00:00:00Z</Expiration></Credentials>",
                assumed_key(number),
                assumed_token(number)
            )
            .into_bytes(),
        })
    }
}

#[tokio::test]
async fn resolved_credentials_are_hidden_from_the_session_before_first_use_and_after_rotation() {
    let home = tempfile::tempdir().unwrap();
    std::fs::create_dir(home.path().join(".aws")).unwrap();
    std::fs::write(
        home.path().join(".aws/credentials"),
        format!(
            "[base]\naws_access_key_id = AKIASOURCEPROFILE001\naws_secret_access_key = {SOURCE_KEY}\n\n\
             [work]\nrole_arn = arn:aws:iam::123456789012:role/Work\nsource_profile = base\n"
        ),
    )
    .unwrap();

    let session = StreamingLiteralRedactor::with_default_limit(Vec::new()).unwrap();
    let chain = AwsCredentialChain::new(
        Arc::new(MapAwsEnv::new().with_home(home.path())),
        Arc::new(RotatingSts {
            session: session.clone(),
            requests: AtomicUsize::new(0),
        }),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    )
    .with_secret_redactor(session.clone());
    assert!(!hides(&session, SOURCE_KEY));

    for number in 0..2 {
        let resolved = chain
            .resolve(Some("work"), Some("us-east-1"))
            .await
            .unwrap();
        assert_eq!(resolved.credentials.secret_access_key, assumed_key(number));
        assert!(hides(&session, &assumed_key(number)));
        assert!(hides(&session, &assumed_token(number)));
        assert!(chain.invalidate(None, None).await);
    }
    // Replaced credentials stay hidden.
    assert!(hides(&session, &assumed_key(0)));
    assert!(hides(&session, &assumed_token(0)));
}

#[tokio::test]
async fn a_secret_that_cannot_be_protected_is_not_used() {
    let session = StreamingLiteralRedactor::with_default_limit(Vec::new()).unwrap();
    let oversized = "k".repeat(MAX_PROTECTED_SECRET_BYTES + 1);
    let chain = AwsCredentialChain::new(
        Arc::new(
            MapAwsEnv::new()
                .with_var("AWS_ACCESS_KEY_ID", "AKIAOVERSIZED0000001")
                .with_var("AWS_SECRET_ACCESS_KEY", &oversized),
        ),
        Arc::new(NoHttp),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    )
    .with_secret_redactor(session);
    let error = chain.resolve(None, Some("us-east-1")).await.unwrap_err();
    assert!(matches!(error, BedrockError::CredentialResolution(_)));
    assert!(!error.to_string().contains("kkkk"));
}

struct NoHttp;

#[async_trait]
impl AwsHttpTransport for NoHttp {
    async fn send(&self, req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> {
        panic!("unexpected request to {}", req.url);
    }
}

/// Environment that counts the lookups of the secret key.
struct CountingEnv {
    inner: MapAwsEnv,
    key_reads: Arc<AtomicUsize>,
}

impl AwsEnv for CountingEnv {
    fn get(&self, key: &str) -> Option<String> {
        if key == "AWS_SECRET_ACCESS_KEY" {
            self.key_reads.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.get(key)
    }

    fn home_dir(&self) -> Option<PathBuf> {
        self.inner.home_dir()
    }
}

#[derive(Default)]
struct RecordingHttp {
    requests: Mutex<Vec<HttpBrokerRequest>>,
}

#[async_trait]
impl HttpCredentialBroker for RecordingHttp {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        let final_url = req.url.clone();
        self.requests.lock().unwrap().push(req);
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Vec::new(),
            final_url,
            redirect_count: 0,
        })
    }
}

fn scope(account: &str) -> CredentialScope {
    CredentialScope {
        provider_instance: PROVIDER_MODULE_ID.to_owned(),
        account: ProviderAccountAffinity::new(account).unwrap(),
    }
}

fn signed_request(handle: &SecretHandleId) -> AwsSignedHttpRequest {
    let epochs = LiveEpochs::initial();
    AwsSignedHttpRequest {
        method: "POST".to_owned(),
        url: format!("{ENDPOINT}/model/m/converse-stream"),
        headers: BTreeMap::new(),
        body: b"{}".to_vec(),
        secret_handle: handle.clone(),
        credential_scope: Some(scope("account-1")),
        region: "us-east-1".to_owned(),
        service: "bedrock".to_owned(),
        timestamp_unix_secs: 1_781_000_000,
        redirect_policy: RedirectPolicy::SameOriginOnly,
        timeout_ms: 1_000,
        lease_epoch: epochs.lease_epoch,
        policy_epoch: epochs.policy_epoch,
        capability_epoch: epochs.capability_epoch,
    }
}

#[tokio::test]
async fn aws_credentials_are_used_only_for_their_account_method_and_lifetime() {
    let handle = SecretHandleId::new("aws").unwrap();
    let origins = vec![ENDPOINT.to_owned()];
    let paths = vec!["/model/m/converse-stream".to_owned()];

    let scoped = |expires_at: u64, http: Arc<RecordingHttp>| -> Box<dyn AwsSigningBroker> {
        let broker = ScopedAwsCredentialBroker::new(LiveEpochFence::initial(), http);
        broker
            .register_credentials(
                AwsBrokerSecretEntry::new(
                    handle.clone(),
                    AwsCredentials::new("AKIASCOPED0000000001", SOURCE_KEY, None),
                    origins.clone(),
                    paths.clone(),
                )
                .unwrap()
                .with_credential_scope(scope("account-1"))
                .with_allowed_methods(["POST"])
                .with_expires_at_unix_ms(expires_at),
            )
            .unwrap();
        Box::new(broker)
    };
    let key_reads = Arc::new(AtomicUsize::new(0));
    let dynamic = |expires_at: u64, http: Arc<RecordingHttp>| -> Box<dyn AwsSigningBroker> {
        let env = CountingEnv {
            inner: MapAwsEnv::new()
                .with_var("AWS_ACCESS_KEY_ID", "AKIADYNAMIC000000001")
                .with_var("AWS_SECRET_ACCESS_KEY", SOURCE_KEY),
            key_reads: Arc::clone(&key_reads),
        };
        let chain = AwsCredentialChain::new(
            Arc::new(env),
            Arc::new(NoHttp),
            Arc::new(FixedClock::new(1_781_000_000_000)),
            AwsCredentialChainOptions::default(),
        );
        Box::new(
            DynamicAwsCredentialBroker::new(
                LiveEpochFence::initial(),
                Arc::new(chain),
                http,
                handle.clone(),
                None,
                origins.clone(),
                paths.clone(),
            )
            .unwrap()
            .with_credential_scope(scope("account-1"))
            .with_allowed_methods(["POST"])
            .with_expires_at_unix_ms(expires_at),
        )
    };

    let refused = [
        AwsSignedHttpRequest {
            credential_scope: None,
            ..signed_request(&handle)
        },
        AwsSignedHttpRequest {
            credential_scope: Some(scope("account-2")),
            ..signed_request(&handle)
        },
        AwsSignedHttpRequest {
            method: "DELETE".to_owned(),
            ..signed_request(&handle)
        },
        AwsSignedHttpRequest {
            url: format!("{ENDPOINT}/model/other/converse-stream"),
            ..signed_request(&handle)
        },
    ];
    let http = Arc::new(RecordingHttp::default());
    for broker in [
        scoped(u64::MAX, Arc::clone(&http)),
        dynamic(u64::MAX, Arc::clone(&http)),
    ] {
        for request in &refused {
            let error = broker.sign_and_execute(request.clone()).await.unwrap_err();
            assert!(matches!(error, SdkError::CapabilityDenied(_)), "{error:?}");
        }
    }
    for broker in [scoped(1, Arc::clone(&http)), dynamic(1, Arc::clone(&http))] {
        let error = broker
            .sign_and_execute(signed_request(&handle))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("has expired"), "{error}");
    }
    assert!(http.requests.lock().unwrap().is_empty());
    assert_eq!(key_reads.load(Ordering::SeqCst), 0);

    for broker in [
        scoped(u64::MAX, Arc::clone(&http)),
        dynamic(u64::MAX, Arc::clone(&http)),
    ] {
        broker
            .sign_and_execute(signed_request(&handle))
            .await
            .unwrap();
    }
    let sent = http.requests.lock().unwrap();
    assert_eq!(sent.len(), 2);
    for request in sent.iter() {
        assert!(request.headers.contains_key("authorization"));
        // A signature is not valid for a redirect target.
        assert_eq!(request.redirect_policy, RedirectPolicy::DenyAll);
    }
}

/// Container credentials endpoint that calls `on_request` before it answers.
struct ContainerEndpoint<F> {
    on_request: F,
}

#[async_trait]
impl<F: Fn() + Send + Sync> AwsHttpTransport for ContainerEndpoint<F> {
    async fn send(&self, _req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> {
        (self.on_request)();
        Ok(AwsHttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: br#"{"AccessKeyId":"ASIACONTAINER0000001","SecretAccessKey":"container-secret",
                "Token":"container-token","Expiration":"2030-01-01T00:00:00Z"}"#
                .to_vec(),
        })
    }
}

fn container_broker<F: Fn() + Send + Sync + 'static>(
    fence: LiveEpochFence,
    on_request: F,
    http: Arc<RecordingHttp>,
    handle: &SecretHandleId,
) -> DynamicAwsCredentialBroker {
    let chain = AwsCredentialChain::new(
        Arc::new(MapAwsEnv::new().with_var("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/creds")),
        Arc::new(ContainerEndpoint { on_request }),
        Arc::new(FixedClock::new(1_781_000_000_000)),
        AwsCredentialChainOptions::default(),
    );
    DynamicAwsCredentialBroker::new(
        fence,
        Arc::new(chain),
        http,
        handle.clone(),
        None,
        vec![ENDPOINT.to_owned()],
        Vec::new(),
    )
    .unwrap()
}

#[tokio::test]
async fn a_revocation_during_the_credential_lookup_stops_the_request() {
    let handle = SecretHandleId::new("aws").unwrap();
    let http = Arc::new(RecordingHttp::default());

    let allowed = container_broker(LiveEpochFence::initial(), || {}, Arc::clone(&http), &handle);
    allowed
        .sign_and_execute(signed_request(&handle))
        .await
        .unwrap();
    assert_eq!(http.requests.lock().unwrap().len(), 1);

    let fence = LiveEpochFence::initial();
    let revoking = fence.clone();
    let revoked = container_broker(
        fence,
        move || {
            revoking.bump_capability().unwrap();
        },
        Arc::clone(&http),
        &handle,
    );
    let error = revoked
        .sign_and_execute(signed_request(&handle))
        .await
        .unwrap_err();
    assert!(matches!(error, SdkError::StaleEpoch(_)), "{error:?}");
    assert_eq!(http.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn every_turn_that_was_refused_may_retry_with_new_credentials() {
    let handle = SecretHandleId::new("aws").unwrap();
    let lookups = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&lookups);
    let broker = container_broker(
        LiveEpochFence::initial(),
        move || {
            counted.fetch_add(1, Ordering::SeqCst);
        },
        Arc::new(RecordingHttp::default()),
        &handle,
    );
    broker
        .sign_and_execute(signed_request(&handle))
        .await
        .unwrap();

    // Two turns were signed with these credentials, and AWS refuses both.
    assert!(broker.invalidate_credentials(&handle, "us-east-1").await);
    assert!(broker.invalidate_credentials(&handle, "us-east-1").await);
    let other = SecretHandleId::new("other").unwrap();
    assert!(!broker.invalidate_credentials(&other, "us-east-1").await);

    broker
        .sign_and_execute(signed_request(&handle))
        .await
        .unwrap();
    assert_eq!(lookups.load(Ordering::SeqCst), 2);
}
