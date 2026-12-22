//! Names of AWS regions and the hosts of regional AWS services.

use crate::error::BedrockError;

/// Whether `text` has the form of a region name, such as `us-east-1`.
pub(crate) fn is_region_name(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// Domain of the AWS partition that `region` is in.
pub(crate) fn dns_suffix(region: &str) -> &'static str {
    if region.starts_with("cn-") {
        "amazonaws.com.cn"
    } else {
        "amazonaws.com"
    }
}

/// Check that `region` is a single part of a host name, and return it without surrounding space.
///
/// Requests to regional hosts carry credentials. A region such as `us-east-1.example.com/` would
/// send them somewhere else.
pub(crate) fn require_host_label(region: &str) -> Result<&str, BedrockError> {
    let region = region.trim();
    let is_label = !region.is_empty()
        && region
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-');
    if is_label {
        Ok(region)
    } else {
        Err(BedrockError::InvalidConfig(format!(
            "invalid AWS region `{region}`; expected a name such as `us-east-1`"
        )))
    }
}

/// Host of `service` in `region`.
pub(crate) fn regional_host(service: &str, region: &str) -> Result<String, BedrockError> {
    let region = require_host_label(region)?;
    Ok(format!("{service}.{region}.{}", dns_suffix(region)))
}
