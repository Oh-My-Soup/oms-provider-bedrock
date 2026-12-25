//! Removal of AWS credentials from error and diagnostic text.

use super::signature::AwsCredentials;
use crate::error::scrub_literals;

/// Scrub AWS access keys (`AKIA*`/`ASIA*`/`ABIA*`/`ACCA*`), Bedrock API keys
/// (`ABSK*`/`bedrock-api-key-*`), `Bearer` tokens, `SigV4` `Credential=`/`Signature=`
/// clauses, and `x-amz-security-token` header values from error excerpts or diagnostic
/// strings.
pub fn scrub_aws_secrets_in_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(ch) = rest.chars().next() {
        // 1. AWS Access Key IDs (20-char prefix AKIA/ASIA/ABIA/ACCA followed by 16 upper alnum).
        if let Some((key, tail)) = rest.split_at_checked(20) {
            if (key.starts_with("AKIA")
                || key.starts_with("ASIA")
                || key.starts_with("ABIA")
                || key.starts_with("ACCA"))
                && key
                    .bytes()
                    .skip(4)
                    .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit())
            {
                out.push_str("[REDACTED_AWS_KEY]");
                rest = tail;
                continue;
            }
        }

        // Bedrock API keys, at the start of a word.
        if !out.ends_with(|prev: char| prev.is_ascii_alphanumeric()) {
            if let Some(tail) = rest
                .strip_prefix("ABSK")
                .or_else(|| rest.strip_prefix("bedrock-api-key-"))
            {
                let after = tail.trim_start_matches(|next: char| {
                    next.is_ascii_alphanumeric() || matches!(next, '+' | '/' | '=' | '-' | '_')
                });
                if after.len() < tail.len() {
                    out.push_str("[REDACTED]");
                    rest = after;
                    continue;
                }
            }
        }

        // 2. Bearer <token> (case-insensitive prefix)
        if let Some((prefix, tail)) = split_prefix_ignore_ascii_case(rest, "bearer ") {
            out.push_str(prefix);
            out.push_str("[REDACTED]");
            rest = tail
                .trim_start_matches(' ')
                .trim_start_matches(|next: char| {
                    !(next.is_ascii_whitespace() || matches!(next, '"' | '\'' | ',' | '}' | ')'))
                });
            continue;
        }

        // 3. SigV4 Signature=<hex>
        if let Some((prefix, tail)) = split_prefix_ignore_ascii_case(rest, "signature=") {
            out.push_str(prefix);
            out.push_str("[REDACTED]");
            rest = tail.trim_start_matches(|next: char| next.is_ascii_hexdigit());
            continue;
        }

        // 4. SigV4 Credential=<akid>/...
        if let Some((prefix, tail)) = split_prefix_ignore_ascii_case(rest, "credential=") {
            out.push_str(prefix);
            out.push_str("[REDACTED]");
            rest = tail.trim_start_matches(|next: char| {
                !(next == '/' || next.is_ascii_whitespace() || matches!(next, ',' | '"' | '\''))
            });
            continue;
        }

        // 5. x-amz-security-token: <val>, x-amz-security-token=<val> or the same as a JSON field
        if let Some((name, after)) = split_prefix_ignore_ascii_case(rest, "x-amz-security-token") {
            let is_filler = |next: char| matches!(next, ' ' | '"' | '\'' | '\\');
            if let Some(value) = after.trim_start_matches(is_filler).strip_prefix([':', '=']) {
                let value = value.trim_start_matches(is_filler);
                out.push_str(name);
                out.push_str(after.strip_suffix(value).unwrap_or_default());
                out.push_str("[REDACTED]");
                rest = value.trim_start_matches(|next: char| {
                    !(next.is_ascii_whitespace()
                        || matches!(next, '"' | '\'' | '\\' | ',' | '&' | '}'))
                });
                continue;
            }
        }

        out.push(ch);
        rest = rest.split_at(ch.len_utf8()).1;
    }

    out
}

/// Replace the secret keys and session tokens of `credentials` in `text`.
///
/// Takes all of them at once, because one can start with another.
pub(crate) fn scrub_aws_credentials<'a>(
    credentials: impl IntoIterator<Item = &'a AwsCredentials>,
    text: &str,
) -> String {
    let secrets: Vec<&str> = credentials
        .into_iter()
        .flat_map(|creds| [Some(&creds.secret_access_key), creds.session_token.as_ref()])
        .flatten()
        .map(String::as_str)
        .collect();
    scrub_literals(text, &secrets)
}

/// Split `text` after `prefix.len()` bytes when those bytes equal `prefix` ignoring ASCII case.
fn split_prefix_ignore_ascii_case<'a>(text: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    text.split_at_checked(prefix.len())
        .filter(|(head, _)| head.eq_ignore_ascii_case(prefix))
}
