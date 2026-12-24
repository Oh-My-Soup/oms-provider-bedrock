//! Multimodal `ImageRef` resolution, MIME/size/digest validation, and Amazon Bedrock Converse
//! wire block encoding (`{"image": {"format": ..., "source": {"bytes": "<base64>"}}}`).

use std::collections::BTreeMap;

use oms_contracts::BlobRef;
use oms_provider_support::media::{
    AllowedImageMime, resolve_and_encode_image_ref, validate_image_media_type,
};
pub use oms_provider_support::media::{
    EncodedImageBlock, ImageDetail, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryImagePayloadResolver, MAX_INLINE_IMAGE_BYTES,
};
use serde_json::Value;

use crate::error::BedrockError;

/// Optional legacy resolver loading raw image bytes for [`oms_contracts::ContentBlock::ImageRef`]
/// attachments.
///
/// Prefer [`ImagePayloadResolver`] from `oms-provider-support`, which enforces size bounds before
/// allocating payload bytes.
pub trait ImageBlobResolver: Send + Sync {
    fn resolve_image(&self, blob_ref: &BlobRef, media_type: &str) -> Option<Vec<u8>>;
}

/// Simple in-memory [`ImageBlobResolver`] keyed by [`BlobRef`].
#[derive(Debug, Default, Clone)]
pub struct InMemoryImageBlobResolver {
    blobs: BTreeMap<BlobRef, Vec<u8>>,
}

impl InMemoryImageBlobResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, blob_ref: BlobRef, bytes: Vec<u8>) {
        self.blobs.insert(blob_ref, bytes);
    }
}

impl ImageBlobResolver for InMemoryImageBlobResolver {
    fn resolve_image(&self, blob_ref: &BlobRef, _media_type: &str) -> Option<Vec<u8>> {
        self.blobs.get(blob_ref).cloned()
    }
}

struct LegacyImageBlobAdapter<'a>(&'a dyn ImageBlobResolver);

impl ImagePayloadResolver for LegacyImageBlobAdapter<'_> {
    fn resolve_image_bytes(
        &self,
        blob_ref: &BlobRef,
        media_type: &str,
        max_bytes: usize,
    ) -> ImagePayloadLookup {
        let Some(bytes) = self.0.resolve_image(blob_ref, media_type) else {
            return ImagePayloadLookup::Missing;
        };
        if bytes.len() > max_bytes {
            return ImagePayloadLookup::TooLarge {
                byte_len: bytes.len(),
            };
        }
        ImagePayloadLookup::Found(bytes)
    }
}

#[derive(Clone, Copy)]
pub(super) enum ActiveImageResolver<'a> {
    Payload(&'a dyn ImagePayloadResolver),
    Legacy(&'a dyn ImageBlobResolver),
    None,
}

/// Map a canonical raster MIME media type (`image/png`, `image/jpeg`, `image/webp`, `image/gif`)
/// to a Bedrock Converse `image.format` string.
pub fn bedrock_image_format(media_type: &str) -> Option<&'static str> {
    validate_image_media_type(media_type)
        .ok()
        .map(AllowedImageMime::short_format)
}

/// Resolve and encode an [`oms_contracts::ContentBlock::ImageRef`] into a native Bedrock Converse
/// `image` block via [`resolve_and_encode_image_ref`].
///
/// Fails closed with [`BedrockError::ImageEncode`] on invalid MIME types (even without a
/// resolver), empty or oversized payloads, missing blobs when a resolver is configured, or
/// SHA-256 content digest mismatches. Returns `Ok(None)` **only** when no resolver is configured
/// and `media_type` is allowlisted, so callers can emit an explicit text placeholder.
pub(super) fn encode_image_ref_block(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: ActiveImageResolver<'_>,
) -> Result<Option<Value>, BedrockError> {
    match resolver {
        ActiveImageResolver::Payload(payload_resolver) => {
            let encoded =
                resolve_and_encode_image_ref(blob_ref, media_type, payload_resolver, None)?;
            Ok(Some(encoded.to_bedrock_image_block()))
        }
        ActiveImageResolver::Legacy(legacy_resolver) => {
            let adapter = LegacyImageBlobAdapter(legacy_resolver);
            let encoded = resolve_and_encode_image_ref(blob_ref, media_type, &adapter, None)?;
            Ok(Some(encoded.to_bedrock_image_block()))
        }
        ActiveImageResolver::None => {
            let _ = validate_image_media_type(media_type)?;
            Ok(None)
        }
    }
}
