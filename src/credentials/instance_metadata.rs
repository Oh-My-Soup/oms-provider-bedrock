//! Credentials from the ECS container endpoint and EC2 `IMDSv2`.

use std::{collections::BTreeMap, net::IpAddr};

use serde_json::Value;
use url::Url;

use super::{
    chain::{AwsCredentialChain, ResolvedAwsCredentials},
    http_transport::AwsHttpRequest,
    iso8601::parse_iso8601_utc_ms,
};
use crate::{
    error::{BedrockError, scrub_error_label, upstream_body_excerpt},
    profile::is_ec2_metadata_disabled,
    sigv4::{AwsCredentials, encode_rfc3986},
};

impl AwsCredentialChain {
    pub(super) async fn read_container_credentials(
        &self,
    ) -> Result<Option<ResolvedAwsCredentials>, BedrockError> {
        let url_str = if let Some(rel) = self.env.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") {
            let normalized = if rel.starts_with('/') {
                rel
            } else {
                format!("/{rel}")
            };
            format!("http://169.254.170.2{normalized}")
        } else if let Some(full) = self.env.get("AWS_CONTAINER_CREDENTIALS_FULL_URI") {
            let parsed = validate_http_endpoint_url(&full, "AWS_CONTAINER_CREDENTIALS_FULL_URI")?;
            if parsed.scheme() == "http" && !is_allowed_ecs_http_host(&parsed) {
                return Err(BedrockError::CredentialResolution(
                    "refusing insecure cleartext AWS_CONTAINER_CREDENTIALS_FULL_URI (must use HTTPS, loopback, or AWS link-local metadata host)".to_owned(),
                ));
            }
            full
        } else {
            return Ok(None);
        };

        let mut headers = BTreeMap::new();
        headers.insert("accept".to_owned(), "application/json".to_owned());
        if let Some(auth_file) = self.env.get("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE") {
            let tok = std::fs::read_to_string(&auth_file).map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "failed reading AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE `{auth_file}`: {error}"
                ))
            })?;
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                headers.insert("authorization".to_owned(), trimmed.to_owned());
            }
        } else if let Some(tok) = self.env.get("AWS_CONTAINER_AUTHORIZATION_TOKEN") {
            headers.insert("authorization".to_owned(), tok);
        }
        let auth_token = headers.get("authorization").cloned().unwrap_or_default();
        self.protect_secret("aws_container_authorization_token", &auth_token)?;

        let resp = self
            .transport
            .send(AwsHttpRequest {
                method: "GET".to_owned(),
                url: url_str,
                headers,
                body: Vec::new(),
                timeout_ms: self.options.sts_timeout_ms,
            })
            .await?;

        if !(200..300).contains(&resp.status) {
            return Err(BedrockError::CredentialResolution(format!(
                "ECS container credential endpoint returned HTTP {}: {}",
                resp.status,
                upstream_body_excerpt(&resp.body, &[&auth_token])
            )));
        }

        let creds = parse_aws_metadata_json(&resp.body, "ECS container credentials", "ecs")?;
        Ok(Some(creds))
    }

    pub(super) async fn read_imds_credentials(
        &self,
    ) -> Result<Option<ResolvedAwsCredentials>, BedrockError> {
        if is_ec2_metadata_disabled(self.env.as_ref()) {
            return Ok(None);
        }

        let base = if let Some(explicit) = self.env.get("AWS_EC2_METADATA_SERVICE_ENDPOINT") {
            let _ = validate_http_endpoint_url(&explicit, "AWS_EC2_METADATA_SERVICE_ENDPOINT")?;
            explicit.trim_end_matches('/').to_owned()
        } else if matches!(
            self.env
                .get("AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE")
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("ipv6")
        ) {
            "http://[fd00:ec2::254]".to_owned()
        } else {
            "http://169.254.169.254".to_owned()
        };

        // 1. Obtain IMDSv2 session token.
        let mut token_headers = BTreeMap::new();
        token_headers.insert(
            "x-aws-ec2-metadata-token-ttl-seconds".to_owned(),
            "21600".to_owned(),
        );
        let token_resp = match self
            .transport
            .send(AwsHttpRequest {
                method: "PUT".to_owned(),
                url: format!("{base}/latest/api/token"),
                headers: token_headers,
                body: Vec::new(),
                timeout_ms: self.options.imds_timeout_ms,
            })
            .await
        {
            Ok(response) if (200..300).contains(&response.status) => response,
            _ => return Ok(None),
        };
        let imds_token = String::from_utf8_lossy(&token_resp.body).trim().to_owned();
        if imds_token.is_empty() {
            return Ok(None);
        }
        self.protect_secret("aws_instance_metadata_token", &imds_token)?;

        // 2. Discover IAM role name attached to instance.
        let mut role_headers = BTreeMap::new();
        role_headers.insert("x-aws-ec2-metadata-token".to_owned(), imds_token.clone());
        let roles_resp = self
            .transport
            .send(AwsHttpRequest {
                method: "GET".to_owned(),
                url: format!("{base}/latest/meta-data/iam/security-credentials/"),
                headers: role_headers.clone(),
                body: Vec::new(),
                timeout_ms: self.options.imds_timeout_ms,
            })
            .await?;
        match roles_resp.status {
            200..300 => {}
            // The instance has no role.
            404 => return Ok(None),
            status => {
                return Err(BedrockError::CredentialResolution(format!(
                    "EC2 IMDSv2 role list returned HTTP {status}"
                )));
            }
        }
        let role_list = String::from_utf8_lossy(&roles_resp.body);
        let Some(role_name) = role_list
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
        else {
            return Ok(None);
        };

        // 3. Fetch role credentials.
        let creds_resp = self
            .transport
            .send(AwsHttpRequest {
                method: "GET".to_owned(),
                url: format!(
                    "{base}/latest/meta-data/iam/security-credentials/{}",
                    encode_rfc3986(role_name)
                ),
                headers: role_headers,
                body: Vec::new(),
                timeout_ms: self.options.imds_timeout_ms,
            })
            .await?;

        if !(200..300).contains(&creds_resp.status) {
            return Err(BedrockError::CredentialResolution(format!(
                "EC2 IMDSv2 role `{}` credentials returned HTTP {}",
                scrub_error_label(role_name),
                creds_resp.status
            )));
        }

        let creds =
            parse_aws_metadata_json(&creds_resp.body, "EC2 IMDSv2", &format!("imds:{role_name}"))?;
        Ok(Some(creds))
    }
}

fn validate_http_endpoint_url(raw: &str, setting: &str) -> Result<Url, BedrockError> {
    let parsed = Url::parse(raw).map_err(|error| {
        BedrockError::CredentialResolution(format!("invalid {setting}: {error}"))
    })?;
    if !matches!(parsed.scheme(), "https" | "http") {
        return Err(BedrockError::CredentialResolution(format!(
            "unsupported {setting} scheme `{}`; expected http or https",
            parsed.scheme()
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(BedrockError::CredentialResolution(format!(
            "{setting} must not contain embedded userinfo"
        )));
    }
    if parsed.host_str().is_none() {
        return Err(BedrockError::CredentialResolution(format!(
            "{setting} missing host"
        )));
    }
    Ok(parsed)
}

fn is_allowed_ecs_http_host(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let normalized = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if normalized == "localhost" {
        return true;
    }
    if let Ok(ip) = normalized.parse::<IpAddr>() {
        if ip.is_loopback() {
            return true;
        }
        match ip {
            IpAddr::V4(v4) => {
                let octets = v4.octets();
                octets == [169, 254, 170, 2] || octets == [169, 254, 170, 23]
            }
            IpAddr::V6(v6) => {
                let segments = v6.segments();
                segments == [0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0023]
            }
        }
    } else {
        false
    }
}

fn parse_aws_metadata_json(
    body: &[u8],
    op_name: &str,
    source: &str,
) -> Result<ResolvedAwsCredentials, BedrockError> {
    let doc: Value = serde_json::from_slice(body).map_err(|error| {
        BedrockError::CredentialResolution(format!("{op_name} returned invalid JSON: {error}"))
    })?;
    let access_key_id = doc
        .get("AccessKeyId")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!("{op_name} missing `AccessKeyId`"))
        })?
        .to_owned();
    let secret_access_key = doc
        .get("SecretAccessKey")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!("{op_name} missing `SecretAccessKey`"))
        })?
        .to_owned();
    let session_token = doc
        .get("Token")
        .or_else(|| doc.get("SessionToken"))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
    let expires_at = doc
        .get("Expiration")
        .and_then(Value::as_str)
        .and_then(parse_iso8601_utc_ms)
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!(
                "{op_name} response has missing or invalid `Expiration`"
            ))
        })?;

    Ok(ResolvedAwsCredentials {
        credentials: AwsCredentials::new(access_key_id, secret_access_key, session_token),
        expires_at_unix_ms: Some(expires_at),
        source: source.to_owned(),
    })
}
