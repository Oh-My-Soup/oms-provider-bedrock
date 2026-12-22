//! Registration of resolved AWS secrets with the redactor of the session (RFC-0001 §4.3).

use oms_security_runtime::{MIN_REDACTED_KEY_BYTES, ProtectedSecret, StreamingLiteralRedactor};

use super::chain::AwsCredentialChain;
use crate::{error::BedrockError, sigv4::AwsCredentials};

impl AwsCredentialChain {
    /// Hide every secret that this chain resolves or sends from the output of `redactor` and all
    /// of its clones. Pass a clone of the session redactor.
    ///
    /// A secret is registered before it is first used, and stays registered after it is replaced.
    pub fn with_secret_redactor(mut self, redactor: StreamingLiteralRedactor) -> Self {
        self.secret_redactor = Some(redactor);
        self
    }

    /// Register the secret key and session token of `credentials`.
    pub(super) fn protect_credentials(
        &self,
        credentials: &AwsCredentials,
    ) -> Result<(), BedrockError> {
        self.protect_secret("aws_secret_access_key", &credentials.secret_access_key)?;
        match &credentials.session_token {
            Some(token) => self.protect_secret("aws_session_token", token),
            None => Ok(()),
        }
    }

    /// Register one secret. If that fails, the caller must not use the secret.
    pub(super) fn protect_secret(&self, id: &str, secret: &str) -> Result<(), BedrockError> {
        let Some(redactor) = &self.secret_redactor else {
            return Ok(());
        };
        if secret.len() < MIN_REDACTED_KEY_BYTES {
            return Ok(());
        }
        redactor
            .protect(ProtectedSecret::new(id, secret, b"[REDACTED]".to_vec()))
            .map_err(|error| {
                BedrockError::CredentialResolution(format!(
                    "an AWS secret cannot be protected from output, so it is not used: {error}"
                ))
            })
    }
}
