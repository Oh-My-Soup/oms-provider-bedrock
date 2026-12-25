//! Multimodal `ImageRef` resolution, MIME/size/digest validation, and Amazon Bedrock Converse
//! wire block encoding (`{"image": {"format": ..., "source": {"bytes": "<base64>"}}}`).

use std::collections::{BTreeMap, HashMap};

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, MessageRole, ToolOutcome, ToolResultBlock,
};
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

/// Maximum number of images in one Converse request (`CS-37`).
///
/// The Converse reference gives this limit for a message. It is used for the whole request,
/// because Claude accepts only smaller images in a request with more than 20 of them.
pub const BEDROCK_MAX_REQUEST_IMAGES: usize = 20;

/// Maximum base64 size of all images in one Converse request (`CS-37`).
///
/// Claude on Bedrock accepts requests of up to 20 MB, so more than 3.2 MB stay free for text and
/// tools.
pub const BEDROCK_MAX_REQUEST_IMAGE_BASE64_BYTES: usize = 16 * 1024 * 1024;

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

/// Replace the alias `image/jpg`, also with MIME parameters. Everything else, including a type with
/// control characters, is left to the shared check.
fn normalize_bedrock_media_type(media_type: &str) -> &str {
    let essence = media_type.split(';').next().unwrap_or_default().trim();
    let is_jpg = essence.eq_ignore_ascii_case("image/jpg");
    if is_jpg && !media_type.contains(|next: char| next.is_ascii_control()) {
        "image/jpeg"
    } else {
        media_type
    }
}

/// Map a canonical raster MIME media type (`image/png`, `image/jpeg`, `image/jpg`, `image/webp`,
/// `image/gif`) to a Bedrock Converse `image.format` string.
pub fn bedrock_image_format(media_type: &str) -> Option<&'static str> {
    validate_image_media_type(normalize_bedrock_media_type(media_type))
        .ok()
        .map(AllowedImageMime::short_format)
}

/// Position of an image in the messages of a plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ImageSlotKey {
    pub(super) message: usize,
    pub(super) block: usize,
    pub(super) tool_result_part: Option<usize>,
}

/// Native Converse `image` blocks of the images that fit into one request.
#[derive(Debug, Default)]
pub(super) struct ResolvedImages {
    blocks: HashMap<ImageSlotKey, Value>,
}

impl ResolvedImages {
    /// Encode the images of `messages`, newest first, within [`BEDROCK_MAX_REQUEST_IMAGES`] and
    /// [`BEDROCK_MAX_REQUEST_IMAGE_BASE64_BYTES`].
    ///
    /// An image that cannot be sent is left out, so that the caller sends placeholder text and the
    /// image does not block the later turns of the session. A SHA-256 digest mismatch is an error.
    pub(super) fn resolve(
        messages: &[CanonicalMessage],
        resolver: ActiveImageResolver<'_>,
    ) -> Result<Self, BedrockError> {
        match resolver {
            ActiveImageResolver::Payload(resolver) => Self::resolve_newest(messages, resolver),
            ActiveImageResolver::Legacy(resolver) => {
                Self::resolve_newest(messages, &LegacyImageBlobAdapter(resolver))
            }
            ActiveImageResolver::None => Ok(Self::default()),
        }
    }

    fn resolve_newest(
        messages: &[CanonicalMessage],
        resolver: &dyn ImagePayloadResolver,
    ) -> Result<Self, BedrockError> {
        let mut blocks = HashMap::new();
        let mut remaining_base64 = BEDROCK_MAX_REQUEST_IMAGE_BASE64_BYTES;

        for (key, blob_ref, media_type) in image_slots(messages).into_iter().rev() {
            if blocks.len() >= BEDROCK_MAX_REQUEST_IMAGES {
                break;
            }

            let max_raw_bytes = BEDROCK_MAX_INLINE_IMAGE_BYTES.min(remaining_base64 / 4 * 3);
            let Some(encoded) = encode_image_ref(blob_ref, media_type, resolver, max_raw_bytes)?
            else {
                continue;
            };

            remaining_base64 = remaining_base64.saturating_sub(encoded.base64_data().len());
            blocks.insert(key, encoded.to_bedrock_image_block());
        }

        Ok(Self { blocks })
    }

    /// Remove and return the block of the image at `key`, if it is sent.
    pub(super) fn take(&mut self, key: ImageSlotKey) -> Option<Value> {
        self.blocks.remove(&key)
    }
}

/// Images that the request encoder sends, oldest first.
fn image_slots(messages: &[CanonicalMessage]) -> Vec<(ImageSlotKey, &BlobRef, &str)> {
    let mut slots = Vec::new();
    for (message, msg) in messages.iter().enumerate() {
        for (block, content) in msg.content.iter().enumerate() {
            let key = ImageSlotKey {
                message,
                block,
                tool_result_part: None,
            };
            push_image_slots(msg.role, content, key, &mut slots);
        }
    }
    slots
}

fn push_image_slots<'a>(
    role: MessageRole,
    content: &'a ContentBlock,
    key: ImageSlotKey,
    slots: &mut Vec<(ImageSlotKey, &'a BlobRef, &'a str)>,
) {
    match (role, content) {
        (
            MessageRole::User,
            ContentBlock::ImageRef {
                blob_ref,
                media_type,
            },
        ) => slots.push((key, blob_ref, media_type)),
        (
            MessageRole::Tool,
            ContentBlock::ToolResult(ToolResultBlock {
                outcome: ToolOutcome::Completed { output },
                ..
            }),
        ) => {
            for (part, block) in output.content_blocks.iter().enumerate() {
                if let ContentBlock::ImageRef {
                    blob_ref,
                    media_type,
                } = block
                {
                    let key = ImageSlotKey {
                        tool_result_part: Some(part),
                        ..key
                    };
                    slots.push((key, blob_ref, media_type));
                }
            }
        }
        _ => {}
    }
}

/// Load and encode one image of at most `max_raw_bytes`.
///
/// Returns `None` when the media type is unsupported, or when the payload is missing, empty, too
/// large or not content-addressed.
fn encode_image_ref(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: &dyn ImagePayloadResolver,
    max_raw_bytes: usize,
) -> Result<Option<EncodedImageBlock>, BedrockError> {
    let encoded = resolve_and_encode_image_ref_with_limit(
        blob_ref,
        normalize_bedrock_media_type(media_type),
        resolver,
        max_raw_bytes,
        None,
    );
    match encoded {
        Ok(encoded) => Ok(Some(encoded)),
        Err(error @ ImageEncodeError::DigestMismatch(_)) => Err(BedrockError::ImageEncode(error)),
        Err(
            ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. }
            | ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::NotContentAddressed { .. },
        ) => Ok(None),
    }
}
