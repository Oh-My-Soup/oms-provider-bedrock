# oms-provider-bedrock

Amazon Bedrock Converse Stream API provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It does not depend on the AWS SDK.

## Use

```bash
oms-next module enable bedrock --apply
```

Select it with `--provider bedrock`. The default model is `us.anthropic.claude-sonnet-4-20250514-v1:0`.

If `AWS_BEARER_TOKEN_BEDROCK` is set, it is used as the credential. Otherwise requests are signed with SigV4, using the first source that is configured:

1. `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (plus `AWS_SESSION_TOKEN` if set)
2. Web identity: `AWS_WEB_IDENTITY_TOKEN_FILE` and `AWS_ROLE_ARN`
3. A profile in `~/.aws/credentials` or `~/.aws/config` (static keys, assumed role, SSO or `credential_process`). `~/.aws/config` is read only if you name a profile or set `AWS_SDK_LOAD_CONFIG=1`
4. ECS container credentials
5. EC2 instance role (IMDSv2)

If you name a profile and its file cannot be read, the lookup stops there with an error.

Setting `AWS_PROFILE` or `AWS_DEFAULT_PROFILE` moves that profile ahead of 1 and 2. `credential_process` runs only when `OMS_AWS_ALLOW_CREDENTIAL_PROCESS` is `1` or `true`. On Windows its command follows Windows rules: backslashes in paths need no quotes, only double quotes group words, and a script needs its extension, such as `.cmd`.

| Variable | Purpose |
| --- | --- |
| `AWS_REGION` or `AWS_DEFAULT_REGION` | Optional. Region. A region in an AWS endpoint URL or model ARN wins. Otherwise geo-prefixed model IDs stay within their geography |
| `AWS_BEDROCK_ENDPOINT` or `BEDROCK_BASE_URL` | Optional. Custom endpoint URL. A URL with credentials in it is refused |
| `BEDROCK_GUARDRAIL_ID`, `BEDROCK_GUARDRAIL_VERSION`, `BEDROCK_GUARDRAIL_TRACE` | Optional. Apply a guardrail |
| `AWS_BEDROCK_FORCE_CACHE` | Optional. `1` or `true` forces prompt caching |

List the foundation models and inference profiles available in a region:

```bash
oms-next bedrock models --region us-east-1 --profile default
```

Here, only `--profile` puts a profile ahead of environment keys. `AWS_PROFILE` does not.

## What is sent and kept

- Prompt text from memory and other modules is sent in a fixed order. Only system instructions go into the system prompt. Text recalled for the current turn follows your last message, the rest goes into the first user message. If the text of one is missing, the request is not sent.
- Signed reasoning is sent back only to the account, endpoint and model family that produced it. Otherwise it is left out.
- A reply that the model refuses or that a guardrail stops adds no text and no tool calls to the session. The reason is shown.
- A tool call from a provider that has no call IDs is sent with an ID derived for that request, so a session can switch to Bedrock. A reply from Bedrock without a call ID, and a tool result without a call, are errors.
- One request has at most 20 images, 3.75 MB for each and 16 MiB for all of them after base64 encoding. The newest images are sent first. For the others, the model gets a line of text that names the image.
- If a request asks for a temperature, `top_p` or `top_k` that the model does not accept, it is not sent and the error names the option. Defaults in `BedrockConfig` that the model does not accept are left out.

## Permissions

- Network: `https://bedrock-runtime.us-east-1.amazonaws.com`
- Secret: `aws-bedrock-sigv4`, for `https://bedrock-runtime.us-east-1.amazonaws.com`
- Secret: `aws-bedrock-bearer-token`, for `https://bedrock-runtime.us-east-1.amazonaws.com`

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there. Credential lookup can also contact AWS STS, SSO, ECS or instance metadata endpoints. Signed requests never follow a redirect. Every secret key and token that is looked up is hidden from the session output before it is first used.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-engine` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
