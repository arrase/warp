use std::io::Cursor;

use image::codecs::bmp::BmpDecoder;
use image::codecs::gif::GifDecoder;
use image::codecs::jpeg::JpegDecoder;
use image::codecs::png::PngDecoder;
use image::codecs::webp::WebPDecoder;
use image::error::LimitErrorKind;
use image::metadata::Orientation;
use image::{DynamicImage, GenericImageView, ImageDecoder, ImageError, ImageFormat, Limits};

use crate::{AlphaPolicy, ImageDspError};

pub const MAX_INPUT_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_IMAGE_DIMENSION: u32 = 65_536;
pub const MAX_IMAGE_PIXELS: u64 = 64_000_000;
pub const MAX_ALLOC_BYTES: u64 = 512 * 1024 * 1024;

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
const EXIF_TAG_ORIENTATION: u16 = 0x0112;
const TIFF_TYPE_SHORT: u16 = 3;

pub(crate) struct DecodedRgb8 {
    pub width: u32,
    pub height: u32,
    pub rgb8: Vec<u8>,
}

pub(crate) fn decode_to_rgb8(
    bytes: &[u8],
    alpha_policy: AlphaPolicy,
) -> Result<DecodedRgb8, ImageDspError> {
    if bytes.is_empty() {
        return Err(ImageDspError::EmptyInput);
    }
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(ImageDspError::InputTooLarge {
            actual: bytes.len(),
            max: MAX_INPUT_BYTES,
        });
    }

    let format = detect_allowed_format(bytes)?;
    let mut img = match format {
        ImageFormat::Jpeg => {
            let decoder = JpegDecoder::new(Cursor::new(bytes))
                .map_err(|err| ImageDspError::Decode(err.to_string()))?;
            decode_with_decoder(decoder, bytes, false)?
        }
        ImageFormat::Png => {
            let decoder = PngDecoder::with_limits(Cursor::new(bytes), build_decoder_limits())
                .map_err(|err| map_png_open_error(err, bytes))?;
            decode_with_decoder(decoder, bytes, true)?
        }
        ImageFormat::Bmp => {
            let decoder = BmpDecoder::new(Cursor::new(bytes))
                .map_err(|err| ImageDspError::Decode(err.to_string()))?;
            decode_with_decoder(decoder, bytes, false)?
        }
        ImageFormat::Gif => {
            let decoder = GifDecoder::new(Cursor::new(bytes))
                .map_err(|err| ImageDspError::Decode(err.to_string()))?;
            decode_with_decoder(decoder, bytes, false)?
        }
        ImageFormat::WebP => {
            let decoder = WebPDecoder::new(Cursor::new(bytes))
                .map_err(|err| ImageDspError::Decode(err.to_string()))?;
            decode_with_decoder(decoder, bytes, false)?
        }
        other => {
            return Err(ImageDspError::UnsupportedCodec(format!("{other:?}")));
        }
    };

    let (width, height) = img.dimensions();
    check_image_dimensions(width, height)?;

    // Apply alpha policy after EXIF orientation so geometry and pixels are finalized.
    let rgb8 = match alpha_policy {
        AlphaPolicy::CompositeWhite => flatten_alpha_over_white(&mut img),
        AlphaPolicy::DiscardRgb8 => discard_alpha_to_rgb8(&mut img),
    };

    Ok(DecodedRgb8 {
        width,
        height,
        rgb8,
    })
}

fn detect_allowed_format(bytes: &[u8]) -> Result<ImageFormat, ImageDspError> {
    match image::guess_format(bytes) {
        Ok(
            fmt @ (ImageFormat::Jpeg
            | ImageFormat::Png
            | ImageFormat::Bmp
            | ImageFormat::Gif
            | ImageFormat::WebP),
        ) => Ok(fmt),
        Ok(other) => Err(ImageDspError::UnsupportedCodec(format!("{other:?}"))),
        Err(_) => Err(ImageDspError::UnsupportedCodec(
            "unrecognized or disabled image format".to_owned(),
        )),
    }
}

fn check_image_dimensions(width: u32, height: u32) -> Result<(), ImageDspError> {
    if width == 0
        || height == 0
        || width > MAX_IMAGE_DIMENSION
        || height > MAX_IMAGE_DIMENSION
        || u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS
    {
        return Err(ImageDspError::DimensionsOutOfBounds {
            width,
            height,
            max_pixels: MAX_IMAGE_PIXELS,
        });
    }
    Ok(())
}

fn build_decoder_limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
    limits.max_alloc = Some(MAX_ALLOC_BYTES);
    limits
}

fn map_png_open_error(err: ImageError, bytes: &[u8]) -> ImageDspError {
    if let ImageError::Limits(ref limit_err) = err
        && limit_err.kind() == LimitErrorKind::DimensionError
        && bytes.len() >= 24
        && &bytes[12..16] == b"IHDR"
    {
        let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        return ImageDspError::DimensionsOutOfBounds {
            width,
            height,
            max_pixels: MAX_IMAGE_PIXELS,
        };
    }
    ImageDspError::Decode(err.to_string())
}

fn decode_with_decoder<D: ImageDecoder>(
    mut decoder: D,
    raw_bytes: &[u8],
    is_png: bool,
) -> Result<DynamicImage, ImageDspError> {
    let (w, h) = decoder.dimensions();
    check_image_dimensions(w, h)?;

    decoder
        .set_limits(build_decoder_limits())
        .map_err(|err| ImageDspError::Decode(err.to_string()))?;

    let mut exif_payload = decoder
        .exif_metadata()
        .map_err(|err| ImageDspError::CorruptExif(err.to_string()))?;
    if exif_payload.is_none() && is_png {
        exif_payload = scan_png_exif_chunk(raw_bytes)?;
    }

    let orientation = match exif_payload {
        Some(ref exif) => parse_exif_orientation(exif)?,
        None => Orientation::NoTransforms,
    };

    let mut img = DynamicImage::from_decoder(decoder)
        .map_err(|err| ImageDspError::Decode(err.to_string()))?;
    if orientation != Orientation::NoTransforms {
        img.apply_orientation(orientation);
    }
    Ok(img)
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn scan_png_exif_chunk(bytes: &[u8]) -> Result<Option<Vec<u8>>, ImageDspError> {
    if bytes.len() < PNG_SIGNATURE.len() || bytes[..8] != PNG_SIGNATURE {
        return Err(ImageDspError::Decode("invalid PNG signature".to_owned()));
    }

    let mut offset = 8usize;
    while offset < bytes.len() {
        if bytes.len() - offset < 12 {
            return Err(ImageDspError::Decode(
                "truncated PNG chunk header".to_owned(),
            ));
        }
        let len = u32::from_be_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let chunk_type = &bytes[offset + 4..offset + 8];
        let data_start = offset + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| ImageDspError::Decode("PNG chunk length overflow".to_owned()))?;
        let chunk_end = data_end
            .checked_add(4)
            .ok_or_else(|| ImageDspError::Decode("PNG chunk CRC overflow".to_owned()))?;
        if chunk_end > bytes.len() {
            return Err(ImageDspError::Decode("truncated PNG chunk body".to_owned()));
        }

        if chunk_type == b"eXIf" {
            let expected_crc = u32::from_be_bytes([
                bytes[data_end],
                bytes[data_end + 1],
                bytes[data_end + 2],
                bytes[data_end + 3],
            ]);
            let actual_crc = crc32_ieee(&bytes[offset + 4..data_end]);
            if actual_crc != expected_crc {
                return Err(ImageDspError::CorruptExif(format!(
                    "PNG eXIf chunk CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
                )));
            }
            return Ok(Some(bytes[data_start..data_end].to_vec()));
        }
        if chunk_type == b"IEND" {
            break;
        }
        offset = chunk_end;
    }

    Ok(None)
}

fn read_u16_endian(le: bool, bytes: &[u8]) -> u16 {
    if le {
        u16::from_le_bytes([bytes[0], bytes[1]])
    } else {
        u16::from_be_bytes([bytes[0], bytes[1]])
    }
}

fn read_u32_endian(le: bool, bytes: &[u8]) -> u32 {
    if le {
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    } else {
        u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}

pub(crate) fn parse_exif_orientation(raw_exif: &[u8]) -> Result<Orientation, ImageDspError> {
    // Some WebP encoders embed the 6-byte "Exif\0\0" APP1 prefix inside the EXIF chunk.
    let exif = raw_exif.strip_prefix(b"Exif\0\0").unwrap_or(raw_exif);
    if exif.len() < 8 {
        return Err(ImageDspError::CorruptExif(
            "EXIF TIFF header shorter than 8 bytes".to_owned(),
        ));
    }

    let little_endian = match &exif[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => {
            return Err(ImageDspError::CorruptExif(
                "invalid EXIF TIFF byte-order marker".to_owned(),
            ));
        }
    };

    let magic = read_u16_endian(little_endian, &exif[2..4]);
    if magic != 0x002A {
        return Err(ImageDspError::CorruptExif(format!(
            "invalid EXIF TIFF magic: 0x{magic:04x}"
        )));
    }

    let ifd0_offset = read_u32_endian(little_endian, &exif[4..8]) as usize;
    if ifd0_offset < 8
        || ifd0_offset
            .checked_add(2)
            .is_none_or(|end| end > exif.len())
    {
        return Err(ImageDspError::CorruptExif(format!(
            "IFD0 offset {ifd0_offset} out of bounds for EXIF payload of {} bytes",
            exif.len()
        )));
    }

    let entry_count = usize::from(read_u16_endian(
        little_endian,
        &exif[ifd0_offset..ifd0_offset + 2],
    ));
    let entries_start = ifd0_offset + 2;
    let entries_bytes = entry_count
        .checked_mul(12)
        .ok_or_else(|| ImageDspError::CorruptExif("IFD0 entry table size overflow".to_owned()))?;
    let entries_end = entries_start
        .checked_add(entries_bytes)
        .ok_or_else(|| ImageDspError::CorruptExif("IFD0 entry table end overflow".to_owned()))?;
    if entries_end > exif.len() {
        return Err(ImageDspError::CorruptExif(format!(
            "IFD0 entry table ({entry_count} entries) exceeds EXIF payload length {}",
            exif.len()
        )));
    }

    for i in 0..entry_count {
        let base = entries_start + i * 12;
        let tag = read_u16_endian(little_endian, &exif[base..base + 2]);
        if tag != EXIF_TAG_ORIENTATION {
            continue;
        }
        let field_type = read_u16_endian(little_endian, &exif[base + 2..base + 4]);
        let count = read_u32_endian(little_endian, &exif[base + 4..base + 8]);
        if field_type != TIFF_TYPE_SHORT || count != 1 {
            return Err(ImageDspError::CorruptExif(format!(
                "orientation tag has invalid type={field_type} count={count}"
            )));
        }
        let raw_val = read_u16_endian(little_endian, &exif[base + 8..base + 10]);
        let orientation_byte = u8::try_from(raw_val).map_err(|_| {
            ImageDspError::CorruptExif(format!("invalid EXIF orientation value {raw_val}"))
        })?;
        return Orientation::from_exif(orientation_byte).ok_or_else(|| {
            ImageDspError::CorruptExif(format!("invalid EXIF orientation value {raw_val}"))
        });
    }

    Ok(Orientation::NoTransforms)
}

#[inline]
fn composite_channel_white(fg: u8, alpha: u8) -> u8 {
    let f = u32::from(fg);
    let a = u32::from(alpha);
    ((f * a + 255 * (255 - a) + 127) / 255) as u8
}

fn composite_rgba8_over_white(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for px in rgba.chunks_exact(4) {
        let a = px[3];
        rgb.push(composite_channel_white(px[0], a));
        rgb.push(composite_channel_white(px[1], a));
        rgb.push(composite_channel_white(px[2], a));
    }
    rgb
}

fn flatten_alpha_over_white(img: &mut DynamicImage) -> Vec<u8> {
    match img {
        DynamicImage::ImageRgba8(rgba) => composite_rgba8_over_white(rgba.as_raw()),
        DynamicImage::ImageLumaA8(la) => {
            let raw = la.as_raw();
            let mut rgb = Vec::with_capacity((raw.len() / 2) * 3);
            for px in raw.chunks_exact(2) {
                let v = composite_channel_white(px[0], px[1]);
                rgb.push(v);
                rgb.push(v);
                rgb.push(v);
            }
            rgb
        }
        // Pillow strips 16-bit PNG channels by taking the top byte (v >> 8) before compositing.
        DynamicImage::ImageRgba16(rgba16) => {
            let raw = rgba16.as_raw();
            let mut rgb = Vec::with_capacity((raw.len() / 4) * 3);
            for px in raw.chunks_exact(4) {
                let a = (px[3] >> 8) as u8;
                rgb.push(composite_channel_white((px[0] >> 8) as u8, a));
                rgb.push(composite_channel_white((px[1] >> 8) as u8, a));
                rgb.push(composite_channel_white((px[2] >> 8) as u8, a));
            }
            rgb
        }
        DynamicImage::ImageLumaA16(la16) => {
            let raw = la16.as_raw();
            let mut rgb = Vec::with_capacity((raw.len() / 2) * 3);
            for px in raw.chunks_exact(2) {
                let v = composite_channel_white((px[0] >> 8) as u8, (px[1] >> 8) as u8);
                rgb.push(v);
                rgb.push(v);
                rgb.push(v);
            }
            rgb
        }
        DynamicImage::ImageRgb16(rgb16) => rgb16.as_raw().iter().map(|&v| (v >> 8) as u8).collect(),
        DynamicImage::ImageLuma16(l16) => {
            let raw = l16.as_raw();
            let mut rgb = Vec::with_capacity(raw.len() * 3);
            for &px in raw {
                let v = (px >> 8) as u8;
                rgb.push(v);
                rgb.push(v);
                rgb.push(v);
            }
            rgb
        }
        DynamicImage::ImageRgb8(_) => std::mem::take(img).into_rgb8().into_raw(),
        _ => std::mem::take(img).into_rgb8().into_raw(),
    }
}

fn discard_alpha_to_rgb8(img: &mut DynamicImage) -> Vec<u8> {
    match img {
        DynamicImage::ImageRgba16(rgba16) => {
            let raw = rgba16.as_raw();
            let mut rgb = Vec::with_capacity((raw.len() / 4) * 3);
            for px in raw.chunks_exact(4) {
                rgb.push((px[0] >> 8) as u8);
                rgb.push((px[1] >> 8) as u8);
                rgb.push((px[2] >> 8) as u8);
            }
            rgb
        }
        DynamicImage::ImageLumaA16(la16) => {
            let raw = la16.as_raw();
            let mut rgb = Vec::with_capacity((raw.len() / 2) * 3);
            for px in raw.chunks_exact(2) {
                let v = (px[0] >> 8) as u8;
                rgb.push(v);
                rgb.push(v);
                rgb.push(v);
            }
            rgb
        }
        DynamicImage::ImageRgb16(rgb16) => rgb16.as_raw().iter().map(|&v| (v >> 8) as u8).collect(),
        DynamicImage::ImageLuma16(l16) => {
            let raw = l16.as_raw();
            let mut rgb = Vec::with_capacity(raw.len() * 3);
            for &px in raw {
                let v = (px >> 8) as u8;
                rgb.push(v);
                rgb.push(v);
                rgb.push(v);
            }
            rgb
        }
        _ => std::mem::take(img).into_rgb8().into_raw(),
    }
}
