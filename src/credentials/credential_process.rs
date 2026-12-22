//! Credentials from an external `credential_process` command.

use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt as _};

use super::{
    chain::{AwsCredentialChain, ResolvedAwsCredentials},
    iso8601::parse_iso8601_utc_ms,
};
use crate::{
    error::BedrockError,
    sigv4::{AwsCredentials, scrub_aws_secrets_in_text},
};

/// Most output that is read from each pipe of a `credential_process`.
const MAX_PROCESS_OUTPUT_BYTES: u64 = 1024 * 1024;

impl AwsCredentialChain {
    #[expect(
        clippy::let_underscore_must_use,
        reason = "killing and reaping the child is best-effort; the original failure is returned"
    )]
    pub(super) async fn run_credential_process(
        &self,
        profile: &str,
        cmd_line: &str,
    ) -> Result<ResolvedAwsCredentials, BedrockError> {
        let argv = parse_command_line(cmd_line)?;
        let Some((program, program_args)) = argv.split_first() else {
            return Err(BedrockError::CredentialResolution(
                "credential_process command is empty".to_owned(),
            ));
        };
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(program_args);
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        cmd.kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|error| {
            BedrockError::CredentialResolution(format!(
                "failed executing credential_process `{program}` for profile `{profile}`: {error}"
            ))
        })?;

        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();
        let wait_fut = async {
            // An error of a reader must not wait for the process, which can block on a full pipe.
            let (status, stdout, stderr) = tokio::try_join!(
                child.wait(),
                read_output(stdout_pipe.as_mut()),
                read_output(stderr_pipe.as_mut())
            )?;
            Ok::<std::process::Output, std::io::Error>(std::process::Output {
                status,
                stdout,
                stderr,
            })
        };

        let output = match tokio::time::timeout(
            Duration::from_millis(self.options.credential_process_timeout_ms),
            wait_fut,
        )
        .await
        {
            Ok(Ok(out)) => out,
            Ok(Err(error)) => {
                let _ = child.start_kill();
                let _ = child.wait().await;
                return Err(BedrockError::CredentialResolution(format!(
                    "failed waiting on credential_process `{program}` for profile `{profile}`: {error}"
                )));
            }
            Err(_) => {
                // Explicitly kill and reap timed-out child process so overlapping processes never leak.
                let _ = child.start_kill();
                let _ = child.wait().await;
                return Err(BedrockError::CredentialResolution(format!(
                    "credential_process timed out after {}ms for profile `{profile}`",
                    self.options.credential_process_timeout_ms
                )));
            }
        };

        if !output.status.success() {
            let stderr = scrub_aws_secrets_in_text(&String::from_utf8_lossy(&output.stderr));
            return Err(BedrockError::CredentialResolution(format!(
                "credential_process exited with {} for profile `{profile}`: {}",
                output.status,
                stderr.trim()
            )));
        }

        let doc: Value = serde_json::from_slice(&output.stdout).map_err(|error| {
            BedrockError::CredentialResolution(format!(
                "credential_process returned invalid JSON for profile `{profile}`: {error}"
            ))
        })?;
        let version = doc.get("Version").and_then(Value::as_u64).unwrap_or(0);
        if version != 1 {
            return Err(BedrockError::CredentialResolution(format!(
                "credential_process for profile `{profile}` returned unsupported Version={version} (expected 1)"
            )));
        }
        let access_key_id = doc
            .get("AccessKeyId")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                BedrockError::CredentialResolution(
                    "credential_process response missing `AccessKeyId`".to_owned(),
                )
            })?
            .to_owned();
        let secret_access_key = doc
            .get("SecretAccessKey")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                BedrockError::CredentialResolution(
                    "credential_process response missing `SecretAccessKey`".to_owned(),
                )
            })?
            .to_owned();
        let session_token = doc
            .get("SessionToken")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned);
        // Optional Expiration: when absent or malformed, set expires_at to now so we don't cache indefinitely.
        let expires_at_unix_ms = doc
            .get("Expiration")
            .and_then(Value::as_str)
            .and_then(parse_iso8601_utc_ms)
            .or_else(|| Some(self.clock.now_unix_ms()));

        Ok(ResolvedAwsCredentials {
            credentials: AwsCredentials::new(access_key_id, secret_access_key, session_token),
            expires_at_unix_ms,
            source: format!("profile:{profile}(credential_process)"),
        })
    }
}

/// Read an output pipe to its end, or fail when it has more than [`MAX_PROCESS_OUTPUT_BYTES`].
async fn read_output(pipe: Option<&mut (impl AsyncRead + Unpin)>) -> std::io::Result<Vec<u8>> {
    let mut output = Vec::new();
    if let Some(pipe) = pipe {
        pipe.take(MAX_PROCESS_OUTPUT_BYTES + 1)
            .read_to_end(&mut output)
            .await?;
    }
    if output.len() as u64 > MAX_PROCESS_OUTPUT_BYTES {
        return Err(std::io::Error::other(format!(
            "it wrote more than {MAX_PROCESS_OUTPUT_BYTES} bytes"
        )));
    }
    Ok(output)
}

/// Split a `credential_process` command by the rules of this system, as botocore does.
fn parse_command_line(command: &str) -> Result<Vec<String>, BedrockError> {
    if cfg!(windows) {
        parse_windows_command(command)
    } else {
        parse_posix_command(command)
    }
}

/// Split a command by the rules of `CommandLineToArgvW`: only double quotes group words, and a
/// backslash is an ordinary character unless a double quote follows it.
pub fn parse_windows_command(command: &str) -> Result<Vec<String>, BedrockError> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_quotes = false;
    let mut backslashes = 0_usize;

    for character in command.chars() {
        if character == '\\' {
            backslashes += 1;
            in_token = true;
            continue;
        }
        let before_quote = character == '"';
        let kept = if before_quote {
            backslashes / 2
        } else {
            backslashes
        };
        current.extend(std::iter::repeat_n('\\', kept));
        let is_escaped = before_quote && !backslashes.is_multiple_of(2);
        backslashes = 0;

        match character {
            '"' if is_escaped => current.push('"'),
            '"' => {
                in_quotes = !in_quotes;
                in_token = true;
            }
            space if space.is_ascii_whitespace() && !in_quotes => {
                if in_token {
                    args.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            other => {
                current.push(other);
                in_token = true;
            }
        }
    }

    if in_quotes {
        return Err(BedrockError::CredentialResolution(
            "unclosed quote in credential_process command".to_owned(),
        ));
    }
    current.extend(std::iter::repeat_n('\\', backslashes));
    if in_token {
        args.push(current);
    }
    if args.is_empty() {
        return Err(BedrockError::CredentialResolution(
            "credential_process command is empty".to_owned(),
        ));
    }
    Ok(args)
}

/// Pure-Rust POSIX command tokenizer matching botocore's `credential_process` parser.
pub fn parse_posix_command(command: &str) -> Result<Vec<String>, BedrockError> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = command.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            continue;
        }
        if in_double {
            match ch {
                '"' => in_double = false,
                '\\' => {
                    if let Some(next) =
                        chars.next_if(|&next| matches!(next, '"' | '\\' | '$' | '`' | '\n'))
                    {
                        current.push(next);
                    } else if chars.peek().is_some() {
                        current.push('\\');
                    } else {
                        return Err(BedrockError::CredentialResolution(
                            "unterminated escape inside double-quoted credential_process"
                                .to_owned(),
                        ));
                    }
                }
                _ => current.push(ch),
            }
            continue;
        }

        match ch {
            '\'' => {
                in_single = true;
                in_token = true;
            }
            '"' => {
                in_double = true;
                in_token = true;
            }
            '\\' => {
                let escaped = chars.next().ok_or_else(|| {
                    BedrockError::CredentialResolution(
                        "dangling trailing backslash in credential_process".to_owned(),
                    )
                })?;
                current.push(escaped);
                in_token = true;
            }
            space if space.is_ascii_whitespace() => {
                if in_token {
                    args.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            other => {
                current.push(other);
                in_token = true;
            }
        }
    }

    if in_single || in_double {
        return Err(BedrockError::CredentialResolution(
            "unclosed quote in credential_process command".to_owned(),
        ));
    }
    if in_token {
        args.push(current);
    }
    if args.is_empty() {
        return Err(BedrockError::CredentialResolution(
            "credential_process command is empty".to_owned(),
        ));
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_commands_keep_backslashes_in_paths() {
        for (command, expected) in [
            (
                r"C:\tools\aws.exe  creds\file",
                &[r"C:\tools\aws.exe", r"creds\file"][..],
            ),
            (
                r#""C:\Program Files\Vault\aws-vault.exe" exec --json "my profile""#,
                &[
                    r"C:\Program Files\Vault\aws-vault.exe",
                    "exec",
                    "--json",
                    "my profile",
                ][..],
            ),
            (
                r#"tool "dir\\" \"quoted\" a\\\"b "" it's "#,
                &["tool", r"dir\", r#""quoted""#, r#"a\"b"#, "", "it's"][..],
            ),
            (r"tool trailing\", &["tool", r"trailing\"][..]),
        ] {
            assert_eq!(parse_windows_command(command).unwrap(), expected);
        }
        assert!(parse_windows_command(r#"tool "open"#).is_err());
        assert!(parse_windows_command("  ").is_err());
    }
}
