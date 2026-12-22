//! Immutable content-addressed replay payload storage for Bedrock Converse
//! signed `reasoningContent` (`reasoningText.signature` & `redactedContent`) and
//! tool call correlation metadata (RFC-0001 v5 §4.4 Slot 1, R9).

use oms_contracts::{ExecutionOwner, LogicalCallId, ProviderCallId, TurnId};
pub use oms_provider_support::{
    InMemoryReplayPayloadStore, ReplayPayloadStore, load_verified_payload, store_verified_payload,
};
use serde::{Deserialize, Serialize};

/// Variant of immutable Bedrock Converse `reasoningContent` preserved verbatim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BedrockReasoningBlockKind {
    /// Signed reasoning text (`reasoningContent.reasoningText.{text, signature}`).
    SignedText { text: String, signature: String },
    /// Opaque encrypted reasoning blob (`reasoningContent.redactedContent`, base64).
    Redacted { redacted_content: String },
}

/// One preserved Bedrock `reasoningContent` block with its original stream block index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockReasoningBlockRecord {
    pub block_index: usize,
    #[serde(flatten)]
    pub kind: BedrockReasoningBlockKind,
}

/// Durable payload for `ReplayMode::SignedBlock` attachments produced by `oms/provider-bedrock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockSignedReasoningPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    #[serde(default)]
    pub covered_entries: Vec<u64>,
    pub blocks: Vec<BedrockReasoningBlockRecord>,
}

/// Native tool-call correlation entry persisted inside `ReplayMode::CorrelationMetadata`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockCallCorrelation {
    pub logical_call_id: LogicalCallId,
    pub provider_call_id: ProviderCallId,
    pub execution_owner: ExecutionOwner,
    pub tool_name: String,
}

/// Durable payload for `ReplayMode::CorrelationMetadata` attachments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockCorrelationPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    #[serde(default)]
    pub covered_entries: Vec<u64>,
    pub correlations: Vec<BedrockCallCorrelation>,
}
