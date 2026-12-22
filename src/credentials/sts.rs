//! STS `AssumeRole` and `AssumeRoleWithWebIdentity` exchanges and their XML responses.

use std::collections::BTreeMap;

use url::Url;

use super::{
    chain::{AwsCredentialChain, ResolvedAwsCredentials},
    http_transport::{AwsHttpRequest, AwsHttpResponse},
    iso8601::parse_iso8601_utc_ms,
};
use crate::{
    error::{BedrockError, scrub_error_label, scrub_error_message, scrub_literals},
    sigv4::{AwsCredentials, SigV4SignRequest, encode_rfc3986, sign_request},
};

impl AwsCredentialChain {
    pub(super) async fn assume_role_with_web_identity(
        &self,
        role_arn: &str,
        token_file: &str,
        session_name: &str,
        duration_seconds: Option<u32>,
        region: &str,
    ) -> Result<ResolvedAwsCredentials, BedrockError> {
        let token = std::fs::read_to_string(token_file).map_err(|error| {
            BedrockError::CredentialResolution(format!(
                "failed reading AWS web identity token file `{token_file}`: {error}"
            ))
        })?;
        let token = token.trim();
        if token.is_empty() {
            return Err(BedrockError::CredentialResolution(format!(
                "AWS web identity token file `{token_file}` is empty"
            )));
        }
        self.protect_secret("aws_web_identity_token", token)?;

        let mut form = format!(
            "Action=AssumeRoleWithWebIdentity&Version=2011-06-15&RoleArn={}&RoleSessionName={}&WebIdentityToken={}",
            encode_rfc3986(role_arn),
            encode_rfc3986(session_name),
            encode_rfc3986(token),
        );
        if let Some(dur) = duration_seconds {
            form.push_str("&DurationSeconds=");
            form.push_str(&dur.to_string());
        }

        let sts_url = sts_endpoint_url(region);
        let mut headers = BTreeMap::new();
        headers.insert(
            "content-type".to_owned(),
            "application/x-www-form-urlencoded; charset=utf-8".to_owned(),
        );
        headers.insert("accept".to_owned(), "application/xml".to_owned());

        let resp = self
            .transport
            .send(AwsHttpRequest {
                method: "POST".to_owned(),
                url: sts_url,
                headers,
                body: form.into_bytes(),
                timeout_ms: self.options.sts_timeout_ms,
            })
            .await?;

        parse_sts_credentials_xml(
            &resp,
            "STS AssumeRoleWithWebIdentity",
            "web_identity",
            &[token],
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "private helper taking the independent STS AssumeRole parameters"
    )]
    pub(super) async fn assume_role(
        &self,
        source_creds: &AwsCredentials,
        role_arn: &str,
        session_name: &str,
        external_id: Option<&str>,
        duration_seconds: Option<u32>,
        region: &str,
        profile: &str,
    ) -> Result<ResolvedAwsCredentials, BedrockError> {
        self.protect_credentials(source_creds)?;
        let mut form = format!(
            "Action=AssumeRole&Version=2011-06-15&RoleArn={}&RoleSessionName={}",
            encode_rfc3986(role_arn),
            encode_rfc3986(session_name),
        );
        if let Some(ext) = external_id {
            form.push_str("&ExternalId=");
            form.push_str(&encode_rfc3986(ext));
        }
        if let Some(dur) = duration_seconds {
            form.push_str("&DurationSeconds=");
            form.push_str(&dur.to_string());
        }

        let sts_url = sts_endpoint_url(region);
        let parsed = Url::parse(&sts_url).map_err(|error| {
            BedrockError::CredentialResolution(format!("invalid STS URL `{sts_url}`: {error}"))
        })?;
        let host = parsed.host_str().unwrap_or("sts.amazonaws.com").to_owned();
        let body_bytes = form.into_bytes();

        let mut base_headers = BTreeMap::new();
        base_headers.insert(
            "content-type".to_owned(),
            "application/x-www-form-urlencoded; charset=utf-8".to_owned(),
        );
        base_headers.insert("accept".to_owned(), "application/xml".to_owned());

        let sign_req = SigV4SignRequest::new(
            "POST",
            &host,
            parsed.path(),
            body_bytes.clone(),
            region,
            "sts",
            self.clock.now_unix_secs(),
        )
        .with_headers(base_headers.clone());

        let signed = sign_request(&sign_req, source_creds)?;
        let mut wire_headers = base_headers;
        wire_headers.insert("x-amz-date".to_owned(), signed.x_amz_date);
        wire_headers.insert(
            "x-amz-content-sha256".to_owned(),
            signed.x_amz_content_sha256,
        );
        wire_headers.insert("authorization".to_owned(), signed.authorization);
        if let Some(token) = signed.x_amz_security_token {
            wire_headers.insert("x-amz-security-token".to_owned(), token);
        }

        let resp = self
            .transport
            .send(AwsHttpRequest {
                method: "POST".to_owned(),
                url: sts_url,
                headers: wire_headers,
                body: body_bytes,
                timeout_ms: self.options.sts_timeout_ms,
            })
            .await?;

        parse_sts_credentials_xml(
            &resp,
            "STS AssumeRole",
            &format!("profile:{profile}(assume_role)"),
            &[
                &source_creds.secret_access_key,
                source_creds.session_token.as_deref().unwrap_or_default(),
            ],
        )
    }
}

/// Resolve the regional STS endpoint URL (honoring `cn-*` partition suffix).
pub fn sts_endpoint_url(region: &str) -> String {
    let trimmed = region.trim();
    if trimmed.starts_with("cn-") {
        format!("https://sts.{trimmed}.amazonaws.com.cn/")
    } else {
        format!("https://sts.{trimmed}.amazonaws.com/")
    }
}

/// Parse an STS response. `sent_secrets` are the secrets its request carried, which are
/// removed from error text.
fn parse_sts_credentials_xml(
    resp: &AwsHttpResponse,
    op_name: &str,
    source: &str,
    sent_secrets: &[&str],
) -> Result<ResolvedAwsCredentials, BedrockError> {
    let xml = String::from_utf8_lossy(&resp.body);
    if !(200..300).contains(&resp.status) {
        let code = extract_xml_tag(&xml, "Code").unwrap_or_else(|| "StsError".to_owned());
        let msg = extract_xml_tag(&xml, "Message").unwrap_or_else(|| xml.trim().to_owned());
        return Err(BedrockError::CredentialResolution(format!(
            "{op_name} failed (HTTP {}, {}): {}",
            resp.status,
            scrub_error_label(&scrub_literals(&code, sent_secrets)),
            scrub_error_message(&scrub_literals(&msg, sent_secrets))
        )));
    }

    let access_key_id = extract_xml_tag(&xml, "AccessKeyId")
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!("{op_name} XML missing `<AccessKeyId>`"))
        })?;
    let secret_access_key = extract_xml_tag(&xml, "SecretAccessKey")
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!("{op_name} XML missing `<SecretAccessKey>`"))
        })?;
    let session_token = extract_xml_tag(&xml, "SessionToken").filter(|value| !value.is_empty());
    let exp_raw = extract_xml_tag(&xml, "Expiration");
    let expires_at = exp_raw
        .as_deref()
        .and_then(parse_iso8601_utc_ms)
        .ok_or_else(|| {
            BedrockError::CredentialResolution(format!(
                "{op_name} XML response has missing or invalid `<Expiration>`"
            ))
        })?;

    Ok(ResolvedAwsCredentials {
        credentials: AwsCredentials::new(access_key_id, secret_access_key, session_token),
        expires_at_unix_ms: Some(expires_at),
        source: source.to_owned(),
    })
}

/// Extract text inside `<tag>...</tag>` (or `<tag attr=...>...</tag>`) and unescape basic XML entities.
pub fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let mut rest = xml;
    while let Some((_, after_name)) = rest.split_once(open_prefix.as_str()) {
        if !after_name.starts_with(['>', ' ', '\t', '\r', '\n']) {
            rest = after_name;
            continue;
        }
        let (_, content) = after_name.split_once('>')?;
        let (raw, _) = content.split_once(close_tag.as_str())?;
        return Some(unescape_xml_entities(raw.trim()));
    }
    None
}

fn unescape_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(ch) = rest.chars().next() {
        if let Some((entity, tail)) = rest
            .strip_prefix('&')
            .and_then(|after| after.split_once(';'))
        {
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => entity
                    .strip_prefix('#')
                    .and_then(|number| match number.strip_prefix(['x', 'X']) {
                        Some(hex_digits) => u32::from_str_radix(hex_digits, 16).ok(),
                        None => number.parse::<u32>().ok(),
                    })
                    .and_then(char::from_u32),
            };
            if let Some(unescaped) = decoded {
                out.push(unescaped);
                rest = tail;
                continue;
            }
        }
        out.push(ch);
        rest = rest.split_at(ch.len_utf8()).1;
    }
    out
}
