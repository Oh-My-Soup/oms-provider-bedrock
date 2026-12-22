//! Immutable content-addressed replay payload storage for Bedrock Converse
//! signed `reasoningContent` (`reasoningText.signature` & `redactedContent`) and
//! tool call correlation metadata (RFC-0001 v5 §4.4 Slot 1, R9).

use std::{collections::BTreeMap, sync::RwLock};

use oms_contracts::{
    BlobRef, ContentDigest, ExecutionOwner, LogicalCallId, ProviderCallId, TurnId,
};
use serde::{Deserialize, Serialize};

use crate::error::BedrockError;

/// Content-addressed blob store persisting immutable [`oms_contracts::ReplayAttachment`]
/// payloads referenced by [`BlobRef`].
pub trait ReplayPayloadStore: Send + Sync {
    fn store_bytes(&self, blob_ref: BlobRef, bytes: Vec<u8>);
    fn load_bytes(&self, blob_ref: &BlobRef) -> Option<Vec<u8>>;
}

/// Thread-safe in-memory [`ReplayPayloadStore`] keyed by content-addressed [`BlobRef`].
#[derive(Debug, Default)]
pub struct InMemoryReplayPayloadStore {
    blobs: RwLock<BTreeMap<BlobRef, Vec<u8>>>,
}

impl InMemoryReplayPayloadStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.blobs.read().map_or(0, |guard| guard.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains(&self, blob_ref: &BlobRef) -> bool {
        self.blobs
            .read()
            .is_ok_and(|guard| guard.contains_key(blob_ref))
    }
}

impl ReplayPayloadStore for InMemoryReplayPayloadStore {
    fn store_bytes(&self, blob_ref: BlobRef, bytes: Vec<u8>) {
        if let Ok(mut guard) = self.blobs.write() {
            guard.insert(blob_ref, bytes);
        }
    }

    fn load_bytes(&self, blob_ref: &BlobRef) -> Option<Vec<u8>> {
        self.blobs
            .read()
            .ok()
            .and_then(|guard| guard.get(blob_ref).cloned())
    }
}

/// Content-address `bytes` with SHA-256 (`blob:sha256:<hex>`) and store in `store`.
pub fn store_verified_payload(
    store: Option<&dyn ReplayPayloadStore>,
    bytes: Vec<u8>,
) -> Result<BlobRef, BedrockError> {
    let digest = ContentDigest::sha256_of(&bytes);
    let blob_ref = BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))?;
    if let Some(payload_store) = store {
        payload_store.store_bytes(blob_ref.clone(), bytes);
    }
    Ok(blob_ref)
}

/// Load `blob_ref` from `store` and verify its SHA-256 content digest before returning.
pub fn load_verified_payload(
    store: &dyn ReplayPayloadStore,
    blob_ref: &BlobRef,
) -> Result<Option<Vec<u8>>, BedrockError> {
    let Some(bytes) = store.load_bytes(blob_ref) else {
        return Ok(None);
    };
    if let Some(expected_hex) = blob_ref.as_str().strip_prefix("blob:sha256:") {
        let actual = ContentDigest::sha256_of(&bytes);
        if actual.as_hex() != expected_hex {
            return Err(BedrockError::ReplayIntegrityError(format!(
                "digest mismatch for {blob_ref}: expected {expected_hex}, got {}",
                actual.as_hex()
            )));
        }
    }
    Ok(Some(bytes))
}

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
