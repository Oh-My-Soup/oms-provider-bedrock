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
    AwsHttpTransport, BedrockError, FixedClock, MapAwsEnv,
};
use serde_json::json;
use sha1::{Digest as _, Sha1};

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
