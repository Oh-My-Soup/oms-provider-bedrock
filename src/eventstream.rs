//! Pure-Rust binary `application/vnd.amazon.eventstream` encoder and streaming
//! decoder (zero `unsafe`, zero external CRC crates).
//!
//! Wire format (all integers big-endian):
//!
//! ```text
//! [total_len:     u32_be]
//! [headers_len:   u32_be]
//! [prelude_crc32: u32_be]  <- IEEE CRC-32 over first 8 bytes
//! [headers:       headers_len bytes]
//! [payload:       total_len - headers_len - 16 bytes]
//! [message_crc32: u32_be]  <- IEEE CRC-32 over bytes [0..total_len - 4]
//! ```
//!
//! Prelude CRC-32 and `MAX_EVENTSTREAM_FRAME_BYTES` (16 MiB) are validated BEFORE
//! allocating any per-frame buffer so hostile or corrupted length prefixes can never
//! trigger unbounded allocations.

use std::collections::BTreeMap;

use base64::Engine as _;
use serde_json::Value;

use crate::error::{BedrockError, scrub_error_label};

/// Prelude byte length (`total_len` + `headers_len`).
pub const PRELUDE_LEN: usize = 8;
/// Prelude CRC-32 field length.
pub const PRELUDE_CRC_LEN: usize = 4;
/// Offset where the header block starts (12 bytes).
pub const HEADER_BLOCK_OFFSET: usize = PRELUDE_LEN + PRELUDE_CRC_LEN;
/// Trailing message CRC-32 field length.
pub const MESSAGE_CRC_LEN: usize = 4;
/// Minimum valid eventstream frame size (prelude + prelude CRC + message CRC = 16 bytes).
pub const MIN_EVENTSTREAM_FRAME_BYTES: usize = HEADER_BLOCK_OFFSET + MESSAGE_CRC_LEN;
/// Default pre-allocation maximum eventstream frame size (16 MiB).
pub const MAX_EVENTSTREAM_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Encoded header-block limit from the Amazon Event Stream specification (128 KiB).
pub const MAX_EVENTSTREAM_HEADERS_BYTES: usize = 128 * 1024;

/// Pure-Rust IEEE 802.3 / zlib CRC-32 table (polynomial `0xEDB8_8320`).
#[expect(
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    reason = "`i` stays below 256, the table length"
)]
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute IEEE / zlib CRC-32 (`0xEDB8_8320`) matching `@aws-crypto/crc32`.
#[expect(
    clippy::indexing_slicing,
    reason = "the index is masked to 0..=255 and the table has 256 entries"
)]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

/// Typed header value defined by the AWS `application/vnd.amazon.eventstream` spec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EventStreamHeaderValue {
    /// Wire type `0` (`true`) or `1` (`false`).
    Bool(bool),
    /// Wire type `2`: signed 8-bit integer.
    Byte(i8),
    /// Wire type `3`: big-endian signed 16-bit integer.
    Short(i16),
    /// Wire type `4`: big-endian signed 32-bit integer.
    Int(i32),
    /// Wire type `5`: big-endian signed 64-bit integer.
    Long(i64),
    /// Wire type `6`: `u16_be` length-prefixed raw byte slice.
    Bytes(Vec<u8>),
    /// Wire type `7`: `u16_be` length-prefixed UTF-8 string.
    String(String),
    /// Wire type `8`: big-endian signed 64-bit milliseconds since Unix epoch.
    Timestamp(i64),
    /// Wire type `9`: 16-byte UUID.
    Uuid([u8; 16]),
}

impl EventStreamHeaderValue {
    /// Borrow the underlying UTF-8 string if this header has wire type `String`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text.as_str()),
            _ => None,
        }
    }

    /// Surface any typed header value as a string matching upstream `aws-eventstream.ts`.
    #[expect(
        clippy::string_slice,
        reason = "hex of 16 bytes is exactly 32 ASCII characters"
    )]
    pub fn to_display_string(&self) -> String {
        match self {
            Self::Bool(flag) => flag.to_string(),
            Self::Byte(value) => value.to_string(),
            Self::Short(value) => value.to_string(),
            Self::Int(value) => value.to_string(),
            Self::Long(value) => value.to_string(),
            Self::Bytes(bytes) => base64::engine::general_purpose::STANDARD.encode(bytes),
            Self::String(text) => text.clone(),
            Self::Timestamp(ms) => ms.to_string(),
            Self::Uuid(raw) => {
                let digits = hex::encode(raw);
                format!(
                    "{}-{}-{}-{}-{}",
                    &digits[0..8],
                    &digits[8..12],
                    &digits[12..16],
                    &digits[16..20],
                    &digits[20..32]
                )
            }
        }
    }

    fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), BedrockError> {
        match self {
            Self::Bool(true) => out.push(0),
            Self::Bool(false) => out.push(1),
            Self::Byte(value) => {
                out.push(2);
                out.extend_from_slice(&value.to_be_bytes());
            }
            Self::Short(value) => {
                out.push(3);
                out.extend_from_slice(&value.to_be_bytes());
            }
            Self::Int(value) => {
                out.push(4);
                out.extend_from_slice(&value.to_be_bytes());
            }
            Self::Long(value) => {
                out.push(5);
                out.extend_from_slice(&value.to_be_bytes());
            }
            Self::Bytes(bytes) => {
                let len = u16::try_from(bytes.len()).map_err(|_| {
                    BedrockError::EventStreamFrame(format!(
                        "byte-array header length {} exceeds u16::MAX",
                        bytes.len()
                    ))
                })?;
                out.push(6);
                out.extend_from_slice(&len.to_be_bytes());
                out.extend_from_slice(bytes);
            }
            Self::String(text) => {
                let len = u16::try_from(text.len()).map_err(|_| {
                    BedrockError::EventStreamFrame(format!(
                        "string header length {} exceeds u16::MAX",
                        text.len()
                    ))
                })?;
                out.push(7);
                out.extend_from_slice(&len.to_be_bytes());
                out.extend_from_slice(text.as_bytes());
            }
            Self::Timestamp(ms) => {
                out.push(8);
                out.extend_from_slice(&ms.to_be_bytes());
            }
            Self::Uuid(raw) => {
                out.push(9);
                out.extend_from_slice(raw);
            }
        }
        Ok(())
    }
}

/// Decoded binary `application/vnd.amazon.eventstream` message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventStreamMessage {
    /// Header names preserve exact AWS casing (e.g. `:message-type`, `:event-type`).
    pub headers: BTreeMap<String, EventStreamHeaderValue>,
    /// Raw payload bytes (UTF-8 JSON for Bedrock Converse Stream events).
    pub payload: Vec<u8>,
}

impl EventStreamMessage {
    /// Look up a string-valued header by exact name.
    pub fn header_str(&self, name: &str) -> Option<&str> {
        self.headers
            .get(name)
            .and_then(EventStreamHeaderValue::as_str)
    }

    pub fn message_type(&self) -> Option<&str> {
        self.header_str(":message-type")
    }

    pub fn event_type(&self) -> Option<&str> {
        self.header_str(":event-type")
    }

    pub fn exception_type(&self) -> Option<&str> {
        self.header_str(":exception-type")
    }

    pub fn error_code(&self) -> Option<&str> {
        self.header_str(":error-code")
    }

    pub fn error_message(&self) -> Option<&str> {
        self.header_str(":error-message")
    }
}

/// Encode a single binary `application/vnd.amazon.eventstream` frame with valid
/// big-endian lengths, prelude CRC-32, typed headers, payload, and trailing message CRC-32.
pub fn encode_eventstream_frame<K: AsRef<str>>(
    headers: &[(K, EventStreamHeaderValue)],
    payload: &[u8],
) -> Result<Vec<u8>, BedrockError> {
    let mut header_bytes = Vec::new();
    for (name, value) in headers {
        let name_bytes = name.as_ref().as_bytes();
        let Some(name_len) = u8::try_from(name_bytes.len()).ok().filter(|len| *len > 0) else {
            return Err(BedrockError::EventStreamFrame(format!(
                "invalid eventstream header name length: {}",
                name_bytes.len()
            )));
        };
        header_bytes.push(name_len);
        header_bytes.extend_from_slice(name_bytes);
        value.encode_into(&mut header_bytes)?;
    }

    if header_bytes.len() > MAX_EVENTSTREAM_HEADERS_BYTES {
        return Err(BedrockError::EventStreamFrame(format!(
            "encoded headers length {} exceeds maximum {MAX_EVENTSTREAM_HEADERS_BYTES}",
            header_bytes.len()
        )));
    }

    let total_len = MIN_EVENTSTREAM_FRAME_BYTES
        .checked_add(header_bytes.len())
        .and_then(|n| n.checked_add(payload.len()))
        .ok_or_else(|| BedrockError::EventStreamFrame("frame length overflow".to_owned()))?;
    if total_len > MAX_EVENTSTREAM_FRAME_BYTES {
        return Err(BedrockError::EventStreamFrame(format!(
            "frame length {total_len} exceeds maximum {MAX_EVENTSTREAM_FRAME_BYTES}"
        )));
    }

    let total_u32 = u32::try_from(total_len)
        .map_err(|_| BedrockError::EventStreamFrame("frame length exceeds u32::MAX".to_owned()))?;
    let headers_u32 = u32::try_from(header_bytes.len()).map_err(|_| {
        BedrockError::EventStreamFrame("headers length exceeds u32::MAX".to_owned())
    })?;

    let mut frame = Vec::with_capacity(total_len);
    frame.extend_from_slice(&total_u32.to_be_bytes());
    frame.extend_from_slice(&headers_u32.to_be_bytes());
    let prelude_crc = crc32_ieee(&frame);
    frame.extend_from_slice(&prelude_crc.to_be_bytes());
    frame.extend_from_slice(&header_bytes);
    frame.extend_from_slice(payload);
    let message_crc = crc32_ieee(&frame);
    frame.extend_from_slice(&message_crc.to_be_bytes());
    debug_assert_eq!(frame.len(), total_len);
    Ok(frame)
}

/// Convenience helper encoding a Bedrock Converse Stream JSON event frame.
pub fn encode_eventstream_json_event(
    event_type: &str,
    payload: &Value,
) -> Result<Vec<u8>, BedrockError> {
    let payload_bytes =
        serde_json::to_vec(payload).map_err(|error| BedrockError::Json(error.to_string()))?;
    encode_eventstream_frame(
        &[
            (
                ":message-type",
                EventStreamHeaderValue::String("event".to_owned()),
            ),
            (
                ":event-type",
                EventStreamHeaderValue::String(event_type.to_owned()),
            ),
            (
                ":content-type",
                EventStreamHeaderValue::String("application/json".to_owned()),
            ),
        ],
        &payload_bytes,
    )
}

/// Convenience helper encoding a Bedrock in-stream `:message-type = "exception"` frame.
pub fn encode_eventstream_exception(
    exception_type: &str,
    message: &str,
) -> Result<Vec<u8>, BedrockError> {
    let payload_bytes = serde_json::to_vec(&serde_json::json!({ "message": message }))
        .map_err(|error| BedrockError::Json(error.to_string()))?;
    encode_eventstream_frame(
        &[
            (
                ":message-type",
                EventStreamHeaderValue::String("exception".to_owned()),
            ),
            (
                ":exception-type",
                EventStreamHeaderValue::String(exception_type.to_owned()),
            ),
            (
                ":content-type",
                EventStreamHeaderValue::String("application/json".to_owned()),
            ),
        ],
        &payload_bytes,
    )
}

/// Validate a 12-byte prelude (CRC-32 first, then frame & header bounds) and return
/// `(total_len, headers_len)` before any frame allocation occurs.
fn validate_prelude(
    prelude: &[u8],
    max_frame_bytes: usize,
) -> Result<(usize, usize), BedrockError> {
    let Some(&[t0, t1, t2, t3, h0, h1, h2, h3, c0, c1, c2, c3]) =
        prelude.first_chunk::<HEADER_BLOCK_OFFSET>()
    else {
        return Err(BedrockError::EventStreamFrame(
            "prelude shorter than 12 bytes".to_owned(),
        ));
    };
    let declared_prelude_crc = u32::from_be_bytes([c0, c1, c2, c3]);
    let computed_prelude_crc = crc32_ieee(&[t0, t1, t2, t3, h0, h1, h2, h3]);
    if computed_prelude_crc != declared_prelude_crc {
        return Err(BedrockError::EventStreamFrame(format!(
            "prelude CRC mismatch: expected 0x{declared_prelude_crc:08x}, computed 0x{computed_prelude_crc:08x}"
        )));
    }

    let total_len = u32::from_be_bytes([t0, t1, t2, t3]) as usize;
    if total_len < MIN_EVENTSTREAM_FRAME_BYTES {
        return Err(BedrockError::EventStreamFrame(format!(
            "total length {total_len} below minimum {MIN_EVENTSTREAM_FRAME_BYTES}"
        )));
    }
    if total_len > max_frame_bytes {
        return Err(BedrockError::EventStreamFrame(format!(
            "total length {total_len} exceeds maximum {max_frame_bytes}"
        )));
    }

    let headers_len = u32::from_be_bytes([h0, h1, h2, h3]) as usize;
    if headers_len > MAX_EVENTSTREAM_HEADERS_BYTES {
        return Err(BedrockError::EventStreamFrame(format!(
            "headers length {headers_len} exceeds maximum {MAX_EVENTSTREAM_HEADERS_BYTES}"
        )));
    }
    if headers_len > total_len - MIN_EVENTSTREAM_FRAME_BYTES {
        return Err(BedrockError::EventStreamFrame(format!(
            "headers length {headers_len} exceeds message length {total_len}"
        )));
    }

    Ok((total_len, headers_len))
}

fn require_header_bytes<'a>(
    buf: &'a [u8],
    offset: usize,
    len: usize,
    field: &str,
) -> Result<&'a [u8], BedrockError> {
    let end = offset.checked_add(len).ok_or_else(|| {
        BedrockError::EventStreamFrame(format!("header {field} length overflow at offset {offset}"))
    })?;
    buf.get(offset..end).ok_or_else(|| {
        BedrockError::EventStreamFrame(format!(
            "header {field} overruns header block at offset {offset}"
        ))
    })
}

fn require_header_array<const N: usize>(
    buf: &[u8],
    offset: usize,
    field: &str,
) -> Result<[u8; N], BedrockError> {
    require_header_bytes(buf, offset, N, field)?
        .first_chunk::<N>()
        .copied()
        .ok_or_else(|| {
            BedrockError::EventStreamFrame(format!(
                "header {field} overruns header block at offset {offset}"
            ))
        })
}

fn parse_headers(buf: &[u8]) -> Result<BTreeMap<String, EventStreamHeaderValue>, BedrockError> {
    let mut out = BTreeMap::new();
    let mut pos = 0usize;
    while let Some(&name_len_byte) = buf.get(pos) {
        let name_len = usize::from(name_len_byte);
        pos += 1;
        if name_len == 0 {
            return Err(BedrockError::EventStreamFrame(format!(
                "empty header name at offset {}",
                pos - 1
            )));
        }
        let name_slice = require_header_bytes(buf, pos, name_len, "name")?;
        let name = std::str::from_utf8(name_slice)
            .map_err(|error| {
                BedrockError::EventStreamFrame(format!("invalid UTF-8 header name: {error}"))
            })?
            .to_owned();
        pos += name_len;

        let [value_type]: [u8; 1] = require_header_array(buf, pos, "value type")?;
        pos += 1;

        let value = match value_type {
            0 => EventStreamHeaderValue::Bool(true),
            1 => EventStreamHeaderValue::Bool(false),
            2 => {
                let raw = require_header_array(buf, pos, "byte value")?;
                pos += 1;
                EventStreamHeaderValue::Byte(i8::from_be_bytes(raw))
            }
            3 => {
                let raw = require_header_array(buf, pos, "short value")?;
                pos += 2;
                EventStreamHeaderValue::Short(i16::from_be_bytes(raw))
            }
            4 => {
                let raw = require_header_array(buf, pos, "integer value")?;
                pos += 4;
                EventStreamHeaderValue::Int(i32::from_be_bytes(raw))
            }
            5 => {
                let raw = require_header_array(buf, pos, "long value")?;
                pos += 8;
                EventStreamHeaderValue::Long(i64::from_be_bytes(raw))
            }
            6 => {
                let len_bytes = require_header_array(buf, pos, "byte-array length")?;
                pos += 2;
                let len = usize::from(u16::from_be_bytes(len_bytes));
                let data = require_header_bytes(buf, pos, len, "byte-array value")?;
                pos += len;
                EventStreamHeaderValue::Bytes(data.to_vec())
            }
            7 => {
                let len_bytes = require_header_array(buf, pos, "string length")?;
                pos += 2;
                let len = usize::from(u16::from_be_bytes(len_bytes));
                let data = require_header_bytes(buf, pos, len, "string value")?;
                pos += len;
                let text = std::str::from_utf8(data).map_err(|error| {
                    BedrockError::EventStreamFrame(format!(
                        "invalid UTF-8 string value for header `{}`: {error}",
                        scrub_error_label(&name)
                    ))
                })?;
                EventStreamHeaderValue::String(text.to_owned())
            }
            8 => {
                let raw = require_header_array(buf, pos, "timestamp value")?;
                pos += 8;
                EventStreamHeaderValue::Timestamp(i64::from_be_bytes(raw))
            }
            9 => {
                let uuid = require_header_array(buf, pos, "uuid value")?;
                pos += 16;
                EventStreamHeaderValue::Uuid(uuid)
            }
            other => {
                return Err(BedrockError::EventStreamFrame(format!(
                    "unknown header value type {other}"
                )));
            }
        };

        out.insert(name, value);
    }
    Ok(out)
}

fn decode_validated_frame(
    frame: &[u8],
    headers_len: usize,
) -> Result<EventStreamMessage, BedrockError> {
    let total_len = frame.len();
    let Some((body, crc_bytes)) = frame.split_last_chunk::<MESSAGE_CRC_LEN>() else {
        return Err(BedrockError::EventStreamFrame(format!(
            "frame too short: {total_len} bytes (min {MIN_EVENTSTREAM_FRAME_BYTES})"
        )));
    };
    let declared_msg_crc = u32::from_be_bytes(*crc_bytes);
    let computed_msg_crc = crc32_ieee(body);
    if computed_msg_crc != declared_msg_crc {
        return Err(BedrockError::EventStreamFrame(format!(
            "message CRC mismatch: expected 0x{declared_msg_crc:08x}, computed 0x{computed_msg_crc:08x}"
        )));
    }

    let Some((header_block, payload_bytes)) = body
        .get(HEADER_BLOCK_OFFSET..)
        .and_then(|rest| rest.split_at_checked(headers_len))
    else {
        return Err(BedrockError::EventStreamFrame(format!(
            "headers length {headers_len} exceeds message length {total_len}"
        )));
    };
    let headers = parse_headers(header_block)?;
    let payload = payload_bytes.to_vec();
    Ok(EventStreamMessage { headers, payload })
}

/// Decode a single complete binary `application/vnd.amazon.eventstream` frame.
pub fn decode_eventstream_frame(frame: &[u8]) -> Result<EventStreamMessage, BedrockError> {
    if frame.len() < MIN_EVENTSTREAM_FRAME_BYTES {
        return Err(BedrockError::EventStreamFrame(format!(
            "frame too short: {} bytes (min {MIN_EVENTSTREAM_FRAME_BYTES})",
            frame.len()
        )));
    }
    let (total_len, headers_len) = validate_prelude(frame, MAX_EVENTSTREAM_FRAME_BYTES)?;
    if total_len != frame.len() {
        return Err(BedrockError::EventStreamFrame(format!(
            "framed length {total_len} != buffer length {}",
            frame.len()
        )));
    }
    decode_validated_frame(frame, headers_len)
}

/// Incremental, chunk-boundary-agnostic `application/vnd.amazon.eventstream` decoder.
///
/// Handles arbitrary chunk splits (down to 1 byte at a time) as well as multiple frames
/// packed inside a single chunk, enforcing prelude CRC-32 and `max_frame_bytes` BEFORE
/// allocating any frame buffer.
#[derive(Debug, Clone)]
pub struct EventStreamDecoder {
    max_frame_bytes: usize,
    prelude: [u8; HEADER_BLOCK_OFFSET],
    prelude_filled: usize,
    pending_frame: Option<Vec<u8>>,
    pending_target_len: usize,
    pending_headers_len: usize,
}

impl Default for EventStreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl EventStreamDecoder {
    /// Construct a decoder with the default [`MAX_EVENTSTREAM_FRAME_BYTES`] (16 MiB) cap.
    pub const fn new() -> Self {
        Self::with_max_frame_bytes(MAX_EVENTSTREAM_FRAME_BYTES)
    }

    /// Construct a decoder with an explicit pre-allocation frame byte ceiling.
    pub const fn with_max_frame_bytes(max_frame_bytes: usize) -> Self {
        Self {
            max_frame_bytes,
            prelude: [0u8; HEADER_BLOCK_OFFSET],
            prelude_filled: 0,
            pending_frame: None,
            pending_target_len: 0,
            pending_headers_len: 0,
        }
    }

    /// Feed an arbitrary byte slice and return every complete, CRC-verified frame decoded.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<EventStreamMessage>, BedrockError> {
        let mut decoded = Vec::new();
        let mut rest = chunk;

        while !rest.is_empty() {
            if let Some(ref mut pending) = self.pending_frame {
                let needed = self.pending_target_len - pending.len();
                let (head, tail) = rest.split_at(needed.min(rest.len()));
                pending.extend_from_slice(head);
                rest = tail;
                if pending.len() < self.pending_target_len {
                    break;
                }
                let frame = self.pending_frame.take().unwrap_or_default();
                let headers_len = self.pending_headers_len;
                self.pending_target_len = 0;
                self.pending_headers_len = 0;
                decoded.push(decode_validated_frame(&frame, headers_len)?);
                continue;
            }

            let available = rest.len();
            if self.prelude_filled > 0 || available < HEADER_BLOCK_OFFSET {
                let take = (HEADER_BLOCK_OFFSET - self.prelude_filled).min(available);
                let (head, tail) = rest.split_at(take);
                for (slot, byte) in self.prelude.iter_mut().skip(self.prelude_filled).zip(head) {
                    *slot = *byte;
                }
                self.prelude_filled += take;
                rest = tail;
                if self.prelude_filled < HEADER_BLOCK_OFFSET {
                    break;
                }
                self.prelude_filled = 0;
                let (total_len, headers_len) =
                    validate_prelude(&self.prelude, self.max_frame_bytes)?;
                let mut frame = Vec::with_capacity(total_len);
                frame.extend_from_slice(&self.prelude);
                self.pending_frame = Some(frame);
                self.pending_target_len = total_len;
                self.pending_headers_len = headers_len;
                continue;
            }

            let (total_len, headers_len) = validate_prelude(rest, self.max_frame_bytes)?;
            if let Some((frame_bytes, tail)) = rest.split_at_checked(total_len) {
                decoded.push(decode_validated_frame(frame_bytes, headers_len)?);
                rest = tail;
            } else {
                let mut frame = Vec::with_capacity(total_len);
                frame.extend_from_slice(rest);
                self.pending_frame = Some(frame);
                self.pending_target_len = total_len;
                self.pending_headers_len = headers_len;
                rest = &[];
            }
        }

        Ok(decoded)
    }

    /// Verify that no truncated trailing frame bytes remain at stream EOF.
    pub fn finish(&mut self) -> Result<(), BedrockError> {
        if self.prelude_filled > 0 || self.pending_frame.is_some() {
            return Err(BedrockError::EventStreamFrame(
                "truncated eventstream message at end of stream".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Decode a complete byte slice containing zero or more binary eventstream frames.
pub fn decode_eventstream_bytes(bytes: &[u8]) -> Result<Vec<EventStreamMessage>, BedrockError> {
    let mut decoder = EventStreamDecoder::new();
    let messages = decoder.push(bytes)?;
    decoder.finish()?;
    Ok(messages)
}
