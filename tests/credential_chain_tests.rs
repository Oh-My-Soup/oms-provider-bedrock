//! Behaviour of the AWS credential chain with unusual configuration, servers and cancelled turns.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_provider_bedrock::{
    AwsCredentialChain, AwsCredentialChainOptions, AwsHttpRequest, AwsHttpResponse,
    AwsHttpTransport, BedrockDiscoveryAuth, BedrockDiscoveryClient, BedrockError, FixedClock,
    MapAwsEnv, ReqwestAwsTransport, canonical_query, has_configured_aws_profile_with_env,
    resolve_bedrock_converse_endpoint,
};
use serde_json::json;
use sha1::{Digest as _, Sha1};
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::TcpListener,
    sync::Notify,
};

const NOW_MS: u64 = 1_781_000_000_000;

/// Transport that records the URL of each request and answers with `respond`.
struct Server<F> {
    urls: Arc<Mutex<Vec<String>>>,
    respond: F,
}

#[async_trait]
impl<F> AwsHttpTransport for Server<F>
where
    F: Fn(&AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> + Send + Sync,
{
    async fn send(&self, req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> {
        self.urls.lock().unwrap().push(req.url.clone());
        (self.respond)(&req)
    }
}

fn response(status: u16, body: impl Into<Vec<u8>>) -> AwsHttpResponse {
    AwsHttpResponse {
        status,
        headers: BTreeMap::new(),
        body: body.into(),
    }
}

fn chain<F>(env: MapAwsEnv, respond: F) -> (AwsCredentialChain, Arc<Mutex<Vec<String>>>)
where
    F: Fn(&AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> + Send + Sync + 'static,
{
    let urls = Arc::new(Mutex::new(Vec::new()));
    let server = Server {
        urls: Arc::clone(&urls),
        respond,
    };
    let chain = AwsCredentialChain::new(
        Arc::new(env.with_var("AWS_EC2_METADATA_DISABLED", "true")),
        Arc::new(server),
        Arc::new(FixedClock::new(NOW_MS)),
        AwsCredentialChainOptions::default(),
    );
    (chain, urls)
}

/// Write `~/.aws/config` and `~/.aws/credentials` below `home`.
fn write_aws_files(home: &Path, config: &[u8], credentials: &[u8]) {
    let aws_dir = home.join(".aws");
    std::fs::create_dir_all(&aws_dir).unwrap();
    std::fs::write(aws_dir.join("config"), config).unwrap();
    std::fs::write(aws_dir.join("credentials"), credentials).unwrap();
}

fn write_sso_cache(home: &Path, session: &str, expires_at: &str) -> std::path::PathBuf {
    let cache_dir = home.join(".aws/sso/cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let file = cache_dir.join(format!("{}.json", hex::encode(Sha1::digest(session))));
    let cache = json!({
        "accessToken": "sso-access",
        "expiresAt": expires_at,
        "clientId": "client",
        "clientSecret": "client-secret",
        "refreshToken": "refresh-old"
    });
    std::fs::write(&file, cache.to_string()).unwrap();
    file
}

fn sso_config(region: &str) -> String {
    format!(
        "[profile sso]\nsso_session = corp\nsso_account_id = 123456789012\nsso_role_name = Dev\n\n\
         [sso-session corp]\nsso_start_url = https://corp.awsapps.com/start\nsso_region = {region}\n"
    )
}

fn sso_answer(req: &AwsHttpRequest) -> AwsHttpResponse {
    if req.url.ends_with("/token") {
        let tokens = json!({
            "accessToken": "sso-access-new",
            "expiresIn": 3600,
            "refreshToken": "refresh-new"
        });
        return response(200, tokens.to_string());
    }
    let credentials = json!({
        "roleCredentials": {
            "accessKeyId": "ASIASSO0000000000001",
            "secretAccessKey": "sso-secret",
            "sessionToken": "sso-token",
            "expiration": NOW_MS + 3_600_000
        }
    });
    response(200, credentials.to_string())
}

#[tokio::test]
async fn sso_in_china_uses_the_hosts_of_that_partition() {
    let home = tempfile::tempdir().unwrap();
    write_aws_files(home.path(), sso_config("cn-north-1").as_bytes(), b"");
    write_sso_cache(home.path(), "corp", "2020-01-01T00:00:00Z");

    let (chain, urls) = chain(MapAwsEnv::new().with_home(home.path()), |req| {
        Ok(sso_answer(req))
    });
    chain
        .resolve(Some("sso"), Some("cn-north-1"))
        .await
        .unwrap();
    assert_eq!(
        *urls.lock().unwrap(),
        [
            "https://oidc.cn-north-1.amazonaws.com.cn/token",
            "https://portal.sso.cn-north-1.amazonaws.com.cn/federation/credentials\
             ?account_id=123456789012&role_name=Dev",
        ]
    );
}

#[tokio::test]
async fn a_region_cannot_send_credentials_to_another_host() {
    const HOSTILE: &str = "us-east-1.example.com/";
    let home = tempfile::tempdir().unwrap();
    let config = format!(
        "{}\n[profile role]\nrole_arn = arn:aws:iam::1:role/R\nsource_profile = base\n",
        sso_config(HOSTILE)
    );
    write_aws_files(
        home.path(),
        config.as_bytes(),
        b"[base]\naws_access_key_id = AKIABASE000000000001\naws_secret_access_key = base-secret\n",
    );
    write_sso_cache(home.path(), "corp", "2030-01-01T00:00:00Z");
    let token_file = home.path().join("token");
    std::fs::write(&token_file, "web-identity-token").unwrap();

    let env = MapAwsEnv::new()
        .with_home(home.path())
        .with_var("AWS_WEB_IDENTITY_TOKEN_FILE", token_file.to_string_lossy())
        .with_var("AWS_ROLE_ARN", "arn:aws:iam::1:role/R");
    let (chain, urls) = chain(env, |req| Ok(sso_answer(req)));
    for profile in [None, Some("role"), Some("sso")] {
        let error = chain.resolve(profile, Some(HOSTILE)).await.unwrap_err();
        assert!(error.to_string().contains("invalid AWS region"), "{error}");
    }
    assert!(urls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn an_endless_response_body_is_refused() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/creds", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        // Until the client hangs up.
        while socket.write_all(&[b' '; 8 * 1024]).await.is_ok() {}
    });

    let request = AwsHttpRequest {
        method: "GET".to_owned(),
        url,
        headers: BTreeMap::new(),
        body: Vec::new(),
        timeout_ms: 60_000,
    };
    let transport = ReqwestAwsTransport::new().unwrap();
    let error = transport.send(request).await.unwrap_err();
    assert!(error.to_string().contains("is longer than"), "{error}");
    server.await.unwrap();
}

#[tokio::test]
async fn too_much_output_of_a_credential_process_is_refused() {
    let home = tempfile::tempdir().unwrap();
    let print = if cfg!(windows) {
        "cmd.exe /d /c type"
    } else {
        "/bin/cat"
    };
    for (padding, expected) in [(0, None), (1024 * 1024, Some("wrote more than"))] {
        let output = home.path().join("output.json");
        let credentials = r#"{"Version":1,"AccessKeyId":"AKIAPROCESS000000001","SecretAccessKey":"process-secret"}"#;
        std::fs::write(&output, format!("{credentials}{}", " ".repeat(padding))).unwrap();
        let config = format!(
            "[profile process]\ncredential_process = {print} \"{}\"\n",
            output.display()
        );
        write_aws_files(home.path(), config.as_bytes(), b"");

        let chain = AwsCredentialChain::new(
            Arc::new(MapAwsEnv::new().with_home(home.path())),
            Arc::new(ReqwestAwsTransport::new().unwrap()),
            Arc::new(FixedClock::new(NOW_MS)),
            AwsCredentialChainOptions::default().with_allow_credential_process(true),
        );
        let result = chain.resolve(Some("process"), Some("us-east-1")).await;
        match expected {
            None => assert!(result.is_ok(), "{result:?}"),
            Some(text) => {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(text), "{error}");
            }
        }
    }
}

#[tokio::test]
async fn the_error_output_of_a_failed_credential_process_is_shortened() {
    let home = tempfile::tempdir().unwrap();
    let output = home.path().join("stderr.txt");
    std::fs::write(&output, "access denied ".repeat(10_000)).unwrap();
    let (shell, script, content) = if cfg!(windows) {
        (
            "cmd.exe /d /c",
            "fail.cmd",
            "@type \"%~dp0stderr.txt\" 1>&2\r\n@exit /b 3\r\n",
        )
    } else {
        (
            "/bin/sh",
            "fail.sh",
            "cat \"$(dirname \"$0\")/stderr.txt\" >&2\nexit 3\n",
        )
    };
    let script = home.path().join(script);
    std::fs::write(&script, content).unwrap();
    let config = format!(
        "[profile process]\ncredential_process = {shell} \"{}\"\n",
        script.display()
    );
    write_aws_files(home.path(), config.as_bytes(), b"");

    let chain = AwsCredentialChain::new(
        Arc::new(MapAwsEnv::new().with_home(home.path())),
        Arc::new(ReqwestAwsTransport::new().unwrap()),
        Arc::new(FixedClock::new(NOW_MS)),
        AwsCredentialChainOptions::default().with_allow_credential_process(true),
    );
    let error = chain
        .resolve(Some("process"), Some("us-east-1"))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("access denied"), "{error}");
    assert!(error.len() < 1024, "{} bytes", error.len());
}

/// SSO server that holds back the answer to a token request.
#[derive(Default)]
struct SlowTokenServer {
    token_requests: Mutex<Vec<String>>,
    received: Notify,
    release: Notify,
}

#[async_trait]
impl AwsHttpTransport for SlowTokenServer {
    async fn send(&self, req: AwsHttpRequest) -> Result<AwsHttpResponse, BedrockError> {
        if req.url.ends_with("/token") {
            let body = String::from_utf8(req.body.clone()).unwrap();
            self.token_requests.lock().unwrap().push(body);
            self.received.notify_one();
            self.release.notified().await;
        }
        Ok(sso_answer(&req))
    }
}

#[tokio::test]
async fn a_cancelled_turn_does_not_lose_the_new_sso_refresh_token() {
    let home = tempfile::tempdir().unwrap();
    write_aws_files(home.path(), sso_config("us-east-1").as_bytes(), b"");
    let cache_file = write_sso_cache(home.path(), "corp", "2020-01-01T00:00:00Z");
    let server = Arc::new(SlowTokenServer::default());
    let chain = Arc::new(AwsCredentialChain::new(
        Arc::new(MapAwsEnv::new().with_home(home.path())),
        Arc::clone(&server) as _,
        Arc::new(FixedClock::new(NOW_MS)),
        AwsCredentialChainOptions::default(),
    ));

    let turn = tokio::spawn({
        let chain = Arc::clone(&chain);
        async move { chain.resolve(Some("sso"), Some("us-east-1")).await }
    });
    server.received.notified().await;
    turn.abort();
    assert!(turn.await.unwrap_err().is_cancelled());
    // One permit for the answer. A second token request would have to wait for ever.
    server.release.notify_one();

    let next_turn = chain.resolve(Some("sso"), Some("us-east-1"));
    let resolved = tokio::select! {
        resolved = next_turn => resolved.unwrap(),
        () = server.received.notified() => panic!("the refresh token was sent a second time"),
    };
    assert_eq!(resolved.credentials.secret_access_key, "sso-secret");
    assert_eq!(server.token_requests.lock().unwrap().len(), 1);
    let cache = std::fs::read_to_string(cache_file).unwrap();
    assert!(cache.contains("refresh-new"), "{cache}");
}

const STATIC_KEYS: &str =
    "aws_access_key_id = AKIAFILE000000000001\naws_secret_access_key = file-secret\n";

#[tokio::test]
async fn profile_names_with_spaces_and_a_byte_order_mark_are_found() {
    let home = tempfile::tempdir().unwrap();
    let config = format!(
        "[profile \"my team\"]\n{STATIC_KEYS}\n[profile 'other team']\n{STATIC_KEYS}\n\
         [profile plain]\n{STATIC_KEYS}"
    );
    let credentials = format!("\u{feff}[first]\n{STATIC_KEYS}");
    write_aws_files(home.path(), config.as_bytes(), credentials.as_bytes());

    let (chain, _) = chain(MapAwsEnv::new().with_home(home.path()), |req| {
        panic!("unexpected request to {}", req.url)
    });
    for profile in ["my team", "other team", "plain", "first"] {
        let resolved = chain
            .resolve(Some(profile), Some("us-east-1"))
            .await
            .unwrap();
        assert_eq!(resolved.credentials.secret_access_key, "file-secret");
    }
}

#[tokio::test]
async fn an_unreadable_file_does_not_replace_the_chosen_profile_by_another_identity() {
    let home = tempfile::tempdir().unwrap();
    // A comment in Latin-1.
    let credentials = [b"# caf\xe9\n[prod]\n", STATIC_KEYS.as_bytes()].concat();
    write_aws_files(home.path(), b"", &credentials);
    let env = MapAwsEnv::new()
        .with_home(home.path())
        .with_var("AWS_ACCESS_KEY_ID", "AKIAENVIRONMENT00001")
        .with_var("AWS_SECRET_ACCESS_KEY", "environment-secret");
    let (chain, _) = chain(env, |req| panic!("unexpected request to {}", req.url));

    let error = chain
        .resolve(Some("prod"), Some("us-east-1"))
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("cannot read the AWS file"),
        "{error}"
    );
    // Nobody chose a profile here, so the file does not matter.
    let resolved = chain.resolve(None, Some("us-east-1")).await.unwrap();
    assert_eq!(resolved.source, "env");
}

#[tokio::test]
async fn a_profile_can_assume_its_role_with_its_own_keys() {
    let home = tempfile::tempdir().unwrap();
    let config = b"[profile own]\nrole_arn = arn:aws:iam::1:role/R\nsource_profile = own\n\n\
        [profile empty]\nrole_arn = arn:aws:iam::1:role/R\nsource_profile = empty\n";
    let credentials = format!("[own]\n{STATIC_KEYS}");
    write_aws_files(home.path(), config, credentials.as_bytes());

    let env = MapAwsEnv::new().with_home(home.path());
    assert!(has_configured_aws_profile_with_env(Some("own"), &env));
    assert!(!has_configured_aws_profile_with_env(Some("empty"), &env));
    let (chain, urls) = chain(env, |req| {
        assert!(req.headers["authorization"].contains("Credential=AKIAFILE000000000001/"));
        Ok(response(
            200,
            "<Credentials><AccessKeyId>ASIAROLE000000000001</AccessKeyId>\
             <SecretAccessKey>role-secret</SecretAccessKey><SessionToken>role-token</SessionToken>\
             <Expiration>2030-01-01T00:00:00Z</Expiration></Credentials>",
        ))
    });
    let resolved = chain.resolve(Some("own"), Some("us-east-1")).await.unwrap();
    assert_eq!(resolved.credentials.secret_access_key, "role-secret");
    assert_eq!(
        *urls.lock().unwrap(),
        ["https://sts.us-east-1.amazonaws.com/"]
    );

    let error = chain
        .resolve(Some("empty"), Some("us-east-1"))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("cycle"), "{error}");
}

#[tokio::test]
async fn a_failing_instance_metadata_service_is_not_reported_as_missing_credentials() {
    for (status, expected) in [
        (503, "role list returned HTTP 503"),
        (404, "Unable to resolve"),
    ] {
        let server = Server {
            urls: Arc::default(),
            respond: move |req: &AwsHttpRequest| {
                if req.method == "PUT" {
                    Ok(response(200, "metadata-token"))
                } else {
                    Ok(response(status, "unavailable"))
                }
            },
        };
        let chain = AwsCredentialChain::new(
            Arc::new(MapAwsEnv::new()),
            Arc::new(server),
            Arc::new(FixedClock::new(NOW_MS)),
            AwsCredentialChainOptions::default(),
        );
        let error = chain.resolve(None, Some("us-east-1")).await.unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[tokio::test]
async fn errors_about_a_url_do_not_show_the_url() {
    // The slash ends the host, so the rest of the password is read as a port.
    const INVALID: &str = "https://user:hunter2/x@llm.example.com";
    let endpoint = resolve_bedrock_converse_endpoint("us-east-1", "m", Some(INVALID));
    let query = canonical_query(Some("token=hunter2%"));
    let mut errors = vec![endpoint.unwrap_err(), query.unwrap_err()];

    for url in [INVALID, "http://user:hunter2@llm.example.com/creds"] {
        let env = MapAwsEnv::new().with_var("AWS_CONTAINER_CREDENTIALS_FULL_URI", url);
        let (chain, urls) = chain(env, |req| Ok(sso_answer(req)));
        errors.push(chain.resolve(None, Some("us-east-1")).await.unwrap_err());
        assert!(urls.lock().unwrap().is_empty());
    }
    let request = AwsHttpRequest {
        method: "GET".to_owned(),
        url: INVALID.to_owned(),
        headers: BTreeMap::new(),
        body: Vec::new(),
        timeout_ms: 1_000,
    };
    let transport = ReqwestAwsTransport::new().unwrap();
    errors.push(transport.send(request).await.unwrap_err());

    for error in errors {
        assert!(!error.to_string().contains("hunter2"), "{error}");
    }
}

#[tokio::test]
async fn disabled_ec2_metadata_blocks_profile_credential_source_and_fallback() {
    let home = tempfile::tempdir().unwrap();
    let config = b"[profile imds-role]\n\
        role_arn = arn:aws:iam::123456789012:role/Test\n\
        credential_source = Ec2InstanceMetadata\n\n\
        [profile chained]\n\
        role_arn = arn:aws:iam::123456789012:role/Chained\n\
        source_profile = imds-role\n";
    write_aws_files(home.path(), config, b"");

    let respond = |req: &AwsHttpRequest| {
        if req.url.ends_with("/latest/api/token") {
            Ok(response(200, "imds-token"))
        } else if req
            .url
            .ends_with("/latest/meta-data/iam/security-credentials/")
        {
            Ok(response(200, "InstanceRole\n"))
        } else if req
            .url
            .ends_with("/latest/meta-data/iam/security-credentials/InstanceRole")
        {
            Ok(response(
                200,
                json!({
                    "AccessKeyId": "ASIAIMDS000000000001",
                    "SecretAccessKey": "imds-secret",
                    "Token": "imds-session",
                    "Expiration": "2030-01-01T00:00:00Z"
                })
                .to_string(),
            ))
        } else {
            Ok(response(
                200,
                "<Credentials><AccessKeyId>ASIAROLE000000000001</AccessKeyId>\
                 <SecretAccessKey>assumed-secret</SecretAccessKey><SessionToken>assumed-token</SessionToken>\
                 <Expiration>2030-01-01T00:00:00Z</Expiration></Credentials>",
            ))
        }
    };

    for disabled_value in ["true", "TRUE"] {
        let env = MapAwsEnv::new()
            .with_home(home.path())
            .with_var("AWS_EC2_METADATA_DISABLED", disabled_value);
        assert!(!has_configured_aws_profile_with_env(
            Some("imds-role"),
            &env
        ));
        assert!(!has_configured_aws_profile_with_env(Some("chained"), &env));

        let urls = Arc::new(Mutex::new(Vec::new()));
        let server = Server {
            urls: Arc::clone(&urls),
            respond,
        };
        let chain = AwsCredentialChain::new(
            Arc::new(env),
            Arc::new(server),
            Arc::new(FixedClock::new(NOW_MS)),
            AwsCredentialChainOptions::default(),
        );

        for (profile, expected) in [
            (Some("imds-role"), "AWS_EC2_METADATA_DISABLED"),
            (Some("chained"), "AWS_EC2_METADATA_DISABLED"),
            (None, "Unable to resolve"),
        ] {
            let error = chain.resolve(profile, Some("us-east-1")).await.unwrap_err();
            assert!(
                matches!(error, BedrockError::CredentialResolution(_)),
                "{error}"
            );
            assert!(error.to_string().contains(expected), "{error}");
        }
        assert!(
            urls.lock().unwrap().is_empty(),
            "IMDS or STS was contacted despite AWS_EC2_METADATA_DISABLED={disabled_value}: {:?}",
            urls.lock().unwrap()
        );
    }

    // Without the kill-switch, the same profile uses IMDSv2 and assumes the role.
    let enabled_env = MapAwsEnv::new()
        .with_home(home.path())
        .with_var("AWS_EC2_METADATA_DISABLED", "false");
    assert!(has_configured_aws_profile_with_env(
        Some("imds-role"),
        &enabled_env
    ));
    let urls = Arc::new(Mutex::new(Vec::new()));
    let server = Server {
        urls: Arc::clone(&urls),
        respond,
    };
    let enabled_chain = AwsCredentialChain::new(
        Arc::new(enabled_env),
        Arc::new(server),
        Arc::new(FixedClock::new(NOW_MS)),
        AwsCredentialChainOptions::default(),
    );
    let resolved = enabled_chain
        .resolve(Some("imds-role"), Some("us-east-1"))
        .await
        .unwrap();
    assert_eq!(resolved.credentials.secret_access_key, "assumed-secret");
    assert_eq!(urls.lock().unwrap().len(), 4);
}

#[tokio::test]
async fn transport_errors_do_not_leak_url_secrets_on_send_or_body_read() {
    // Bind and drop a loopback socket to obtain a port that refuses connections deterministically.
    let closed_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed_port = closed_listener.local_addr().unwrap().port();
    drop(closed_listener);

    let transport = Arc::new(ReqwestAwsTransport::new().unwrap());
    let closed_url =
        format!("https://127.0.0.1:{closed_port}/creds?api_key=hunter2&token=secret_query_tok");

    // 1. Direct ReqwestAwsTransport::send connection failure.
    let direct_err = transport
        .send(AwsHttpRequest {
            method: "GET".to_owned(),
            url: closed_url.clone(),
            headers: BTreeMap::new(),
            body: Vec::new(),
            timeout_ms: 1_000,
        })
        .await
        .unwrap_err();

    // 2. ECS container credentials endpoint connection failure via AwsCredentialChain.
    let ecs_chain = AwsCredentialChain::new(
        Arc::new(
            MapAwsEnv::new()
                .with_var("AWS_CONTAINER_CREDENTIALS_FULL_URI", &closed_url)
                .with_var("AWS_EC2_METADATA_DISABLED", "true"),
        ),
        Arc::clone(&transport) as _,
        Arc::new(FixedClock::new(NOW_MS)),
        AwsCredentialChainOptions::default(),
    );
    let ecs_err = ecs_chain
        .resolve(None, Some("us-east-1"))
        .await
        .unwrap_err();

    // 3. BedrockDiscoveryClient::list_foundation_models connection failure.
    let discovery_client = BedrockDiscoveryClient::new(
        BedrockDiscoveryAuth::BearerToken("discovery-bearer-token".to_owned()),
        Arc::clone(&transport) as _,
        Arc::new(FixedClock::new(NOW_MS)),
    )
    .with_base_url_override(format!(
        "https://127.0.0.1:{closed_port}/prefix?api_key=hunter2&token=secret_query_tok"
    ));
    let discovery_err = discovery_client
        .list_foundation_models("us-east-1")
        .await
        .unwrap_err();

    // 4. Premature EOF during resp.chunk().await with secrets in the request URL.
    let trunc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let trunc_port = trunc_listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let (mut socket, _) = trunc_listener.accept().await.unwrap();
        let mut req_buf = [0u8; 1024];
        assert!(socket.read(&mut req_buf).await.unwrap() > 0);
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4096\r\n\r\npartial")
            .await
            .unwrap();
        socket.shutdown().await.unwrap();
    });
    let chunk_err = transport
        .send(AwsHttpRequest {
            method: "GET".to_owned(),
            url: format!(
                "http://127.0.0.1:{trunc_port}/creds?api_key=hunter2&token=secret_query_tok"
            ),
            headers: BTreeMap::new(),
            body: Vec::new(),
            timeout_ms: 5_000,
        })
        .await
        .unwrap_err();
    server.await.unwrap();
    assert!(
        chunk_err
            .to_string()
            .contains("failed reading AWS HTTP response body"),
        "{chunk_err}"
    );

    for error in [direct_err, ecs_err, discovery_err, chunk_err] {
        let rendered = error.to_string();
        assert!(!rendered.contains("hunter2"), "{rendered}");
        assert!(!rendered.contains("secret_query_tok"), "{rendered}");
    }
}

#[tokio::test]
async fn endpoints_reject_embedded_userinfo_and_unsupported_schemes() {
    let userinfo_urls = [
        "https://user:hunter2@127.0.0.1:1/creds",
        "https://:hunter2@127.0.0.1:1/creds",
        "https://hunter2@127.0.0.1:1/creds",
        "http://user:hunter2@127.0.0.1:1/creds",
    ];
    let bad_scheme_urls = ["ftp://127.0.0.1:1/creds", "file:///etc/passwd"];

    // 1. ECS AWS_CONTAINER_CREDENTIALS_FULL_URI
    for url in userinfo_urls.iter().chain(bad_scheme_urls.iter()) {
        let env = MapAwsEnv::new().with_var("AWS_CONTAINER_CREDENTIALS_FULL_URI", *url);
        let (chain, urls) = chain(env, |req| panic!("unexpected request to {}", req.url));
        let error = chain.resolve(None, Some("us-east-1")).await.unwrap_err();
        assert!(urls.lock().unwrap().is_empty());
        assert!(!error.to_string().contains("hunter2"), "{error}");
    }

    // 2. EC2 AWS_EC2_METADATA_SERVICE_ENDPOINT (without AWS_EC2_METADATA_DISABLED)
    for url in userinfo_urls
        .iter()
        .chain(bad_scheme_urls.iter())
        .chain(["https://user:hunter2/x@127.0.0.1:1"].iter())
    {
        let urls = Arc::new(Mutex::new(Vec::new()));
        let server = Server {
            urls: Arc::clone(&urls),
            respond: |req: &AwsHttpRequest| panic!("unexpected request to {}", req.url),
        };
        let imds_chain = AwsCredentialChain::new(
            Arc::new(MapAwsEnv::new().with_var("AWS_EC2_METADATA_SERVICE_ENDPOINT", *url)),
            Arc::new(server),
            Arc::new(FixedClock::new(NOW_MS)),
            AwsCredentialChainOptions::default(),
        );
        let error = imds_chain
            .resolve(None, Some("us-east-1"))
            .await
            .unwrap_err();
        assert!(urls.lock().unwrap().is_empty());
        let rendered = error.to_string();
        assert!(!rendered.contains("hunter2"), "{rendered}");
        assert!(
            rendered.contains("AWS_EC2_METADATA_SERVICE_ENDPOINT"),
            "expected explicit endpoint validation error, got: {rendered}"
        );
    }

    // 3. BedrockDiscoveryClient::with_base_url_override
    for url in userinfo_urls.iter().chain(bad_scheme_urls.iter()) {
        let urls = Arc::new(Mutex::new(Vec::new()));
        let server = Server {
            urls: Arc::clone(&urls),
            respond: |req: &AwsHttpRequest| panic!("unexpected request to {}", req.url),
        };
        let client = BedrockDiscoveryClient::new(
            BedrockDiscoveryAuth::BearerToken("tok".to_owned()),
            Arc::new(server),
            Arc::new(FixedClock::new(NOW_MS)),
        )
        .with_base_url_override(*url);
        let error = client
            .list_foundation_models("us-east-1")
            .await
            .unwrap_err();
        assert!(urls.lock().unwrap().is_empty());
        assert!(matches!(error, BedrockError::InvalidConfig(_)), "{error}");
        assert!(!error.to_string().contains("hunter2"), "{error}");
    }

    // 4. ReqwestAwsTransport::send directly
    let transport = ReqwestAwsTransport::new().unwrap();
    for url in userinfo_urls.iter().chain(bad_scheme_urls.iter()) {
        let error = transport
            .send(AwsHttpRequest {
                method: "GET".to_owned(),
                url: (*url).to_owned(),
                headers: BTreeMap::new(),
                body: Vec::new(),
                timeout_ms: 1_000,
            })
            .await
            .unwrap_err();
        assert!(!error.to_string().contains("hunter2"), "{error}");
    }

    // 5. Valid http:// overrides without userinfo remain accepted.
    let imds_urls = Arc::new(Mutex::new(Vec::new()));
    let imds_server = Server {
        urls: Arc::clone(&imds_urls),
        respond: |req: &AwsHttpRequest| {
            if req.url.ends_with("/latest/api/token") {
                Ok(response(200, "imds-token"))
            } else if req
                .url
                .ends_with("/latest/meta-data/iam/security-credentials/")
            {
                Ok(response(200, "CustomRole\n"))
            } else {
                Ok(response(
                    200,
                    json!({
                        "AccessKeyId": "ASIAIMDS000000000002",
                        "SecretAccessKey": "imds-secret",
                        "Token": "imds-session",
                        "Expiration": "2030-01-01T00:00:00Z"
                    })
                    .to_string(),
                ))
            }
        },
    };
    let valid_imds = AwsCredentialChain::new(
        Arc::new(MapAwsEnv::new().with_var(
            "AWS_EC2_METADATA_SERVICE_ENDPOINT",
            "http://127.0.0.1:1338/",
        )),
        Arc::new(imds_server),
        Arc::new(FixedClock::new(NOW_MS)),
        AwsCredentialChainOptions::default(),
    );
    let resolved = valid_imds.resolve(None, Some("us-east-1")).await.unwrap();
    assert_eq!(resolved.credentials.access_key_id, "ASIAIMDS000000000002");
    assert_eq!(
        imds_urls.lock().unwrap()[0],
        "http://127.0.0.1:1338/latest/api/token"
    );

    let disc_urls = Arc::new(Mutex::new(Vec::new()));
    let disc_server = Server {
        urls: Arc::clone(&disc_urls),
        respond: |_req: &AwsHttpRequest| Ok(response(200, r#"{"modelSummaries":[]}"#)),
    };
    let valid_disc = BedrockDiscoveryClient::new(
        BedrockDiscoveryAuth::BearerToken("tok".to_owned()),
        Arc::new(disc_server),
        Arc::new(FixedClock::new(NOW_MS)),
    )
    .with_base_url_override("http://127.0.0.1:8080/");
    let models = valid_disc
        .list_foundation_models("us-east-1")
        .await
        .unwrap();
    assert_eq!(models, Vec::new());
    assert_eq!(
        disc_urls.lock().unwrap()[0],
        "http://127.0.0.1:8080/foundation-models"
    );
}
