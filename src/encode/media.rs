//! Multimodal `ImageRef` resolution, MIME/size/digest validation, and Amazon Bedrock Converse
//! wire block encoding (`{"image": {"format": ..., "source": {"bytes": "<base64>"}}}`).

use std::collections::BTreeMap;

use oms_contracts::BlobRef;
use oms_provider_support::media::{
    AllowedImageMime, resolve_and_encode_image_ref_with_limit, validate_image_media_type,
};
pub use oms_provider_support::media::{
    EncodedImageBlock, ImageDetail, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryImagePayloadResolver, MAX_INLINE_IMAGE_BYTES,
};
use serde_json::Value;

use crate::error::BedrockError;

/// Maximum raw byte size for an inline Amazon Bedrock Converse image (`3.75 MB`), keeping
/// base64-encoded image payloads within both the Bedrock Converse 3.75 MB raw limit and
/// Anthropic-on-Bedrock's 5 MB encoded image limit.
pub const BEDROCK_MAX_INLINE_IMAGE_BYTES: usize = 3_750_000;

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

fn normalize_bedrock_media_type(media_type: &str) -> &str {
    let trimmed = media_type.trim();
    if trimmed.eq_ignore_ascii_case("image/jpg") {
        "image/jpeg"
    } else {
        trimmed
    }
}

/// Map a canonical raster MIME media type (`image/png`, `image/jpeg`, `image/jpg`, `image/webp`,
/// `image/gif`) to a Bedrock Converse `image.format` string.
pub fn bedrock_image_format(media_type: &str) -> Option<&'static str> {
    validate_image_media_type(normalize_bedrock_media_type(media_type))
        .ok()
        .map(AllowedImageMime::short_format)
}

/// Resolve and encode an [`oms_contracts::ContentBlock::ImageRef`] into a native Bedrock Converse
/// `image` block via [`resolve_and_encode_image_ref_with_limit`] bounded to
/// [`BEDROCK_MAX_INLINE_IMAGE_BYTES`].
///
/// Returns `Ok(None)` so callers emit an explicit text placeholder when no resolver is configured,
/// when the media type is unsupported, or when the payload is missing, empty, or exceeds the size
/// limit — preventing historical images from blocking subsequent turns of a session. SHA-256
/// content digest mismatches still fail closed with [`BedrockError::ImageEncode`].
pub(super) fn encode_image_ref_block(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: ActiveImageResolver<'_>,
) -> Result<Option<Value>, BedrockError> {
    let normalized_media_type = normalize_bedrock_media_type(media_type);
    let encoded_result = match resolver {
        ActiveImageResolver::Payload(payload_resolver) => resolve_and_encode_image_ref_with_limit(
            blob_ref,
            normalized_media_type,
            payload_resolver,
            BEDROCK_MAX_INLINE_IMAGE_BYTES,
            None,
        ),
        ActiveImageResolver::Legacy(legacy_resolver) => {
            let adapter = LegacyImageBlobAdapter(legacy_resolver);
            resolve_and_encode_image_ref_with_limit(
                blob_ref,
                normalized_media_type,
                &adapter,
                BEDROCK_MAX_INLINE_IMAGE_BYTES,
                None,
            )
        }
        ActiveImageResolver::None => return Ok(None),
    };
    match encoded_result {
        Ok(encoded) => Ok(Some(encoded.to_bedrock_image_block())),
        Err(ImageEncodeError::DigestMismatch(mismatch)) => Err(BedrockError::ImageEncode(
            ImageEncodeError::DigestMismatch(mismatch),
        )),
        Err(
            ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. }
            | ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::NotContentAddressed { .. },
        ) => Ok(None),
    }
}
