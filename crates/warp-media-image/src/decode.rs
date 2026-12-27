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
    let rgb8 = convert_to_rgb8(&mut img, alpha_policy);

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

fn expand_luma_to_rgb8<T: Copy>(
    raw: &[T],
    stride: usize,
    pixel_fn: impl Fn(&[T]) -> u8,
) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((raw.len() / stride) * 3);
    for px in raw.chunks_exact(stride) {
        let v = pixel_fn(px);
        rgb.extend_from_slice(&[v, v, v]);
    }
    rgb
}

fn convert_rgba16_to_rgb8(raw: &[u16], composite_white: bool) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((raw.len() / 4) * 3);
    for px in raw.chunks_exact(4) {
        let (r, g, b) = ((px[0] >> 8) as u8, (px[1] >> 8) as u8, (px[2] >> 8) as u8);
        if composite_white {
            let a = (px[3] >> 8) as u8;
            rgb.extend_from_slice(&[
                composite_channel_white(r, a),
                composite_channel_white(g, a),
                composite_channel_white(b, a),
            ]);
        } else {
            rgb.extend_from_slice(&[r, g, b]);
        }
    }
    rgb
}

fn convert_to_rgb8(img: &mut DynamicImage, alpha_policy: AlphaPolicy) -> Vec<u8> {
    let composite_white = alpha_policy == AlphaPolicy::CompositeWhite;
    match img {
        DynamicImage::ImageRgba8(rgba) if composite_white => {
            composite_rgba8_over_white(rgba.as_raw())
        }
        DynamicImage::ImageLumaA8(la) if composite_white => {
            expand_luma_to_rgb8(la.as_raw(), 2, |px| composite_channel_white(px[0], px[1]))
        }
        // Pillow strips 16-bit PNG channels by taking the top byte (v >> 8) before compositing.
        DynamicImage::ImageRgba16(rgba16) => {
            convert_rgba16_to_rgb8(rgba16.as_raw(), composite_white)
        }
        DynamicImage::ImageLumaA16(la16) => expand_luma_to_rgb8(la16.as_raw(), 2, |px| {
            let luma = (px[0] >> 8) as u8;
            if composite_white {
                composite_channel_white(luma, (px[1] >> 8) as u8)
            } else {
                luma
            }
        }),
        DynamicImage::ImageRgb16(rgb16) => rgb16.as_raw().iter().map(|&v| (v >> 8) as u8).collect(),
        DynamicImage::ImageLuma16(l16) => {
            expand_luma_to_rgb8(l16.as_raw(), 1, |px| (px[0] >> 8) as u8)
        }
        _ => std::mem::take(img).into_rgb8().into_raw(),
    }
}

#[cfg(test)]
mod tests {
    use image::{ImageBuffer, Luma, LumaA, Rgb, Rgba};

    use super::*;

    fn build_tiff_exif(
        big_endian: bool,
        entries: &[(u16, u16, u32, u16)],
        with_app1_prefix: bool,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        if with_app1_prefix {
            buf.extend_from_slice(b"Exif\0\0");
        }
        let push_u16 = |out: &mut Vec<u8>, v: u16| {
            out.extend_from_slice(&if big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            });
        };
        let push_u32 = |out: &mut Vec<u8>, v: u32| {
            out.extend_from_slice(&if big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            });
        };

        buf.extend_from_slice(if big_endian { b"MM" } else { b"II" });
        push_u16(&mut buf, 0x002A);
        push_u32(&mut buf, 8);
        push_u16(&mut buf, entries.len() as u16);
        for &(tag, field_type, count, value) in entries {
            push_u16(&mut buf, tag);
            push_u16(&mut buf, field_type);
            push_u32(&mut buf, count);
            push_u16(&mut buf, value);
            push_u16(&mut buf, 0);
        }
        push_u32(&mut buf, 0);
        buf
    }

    #[test]
    fn check_image_dimensions_rejects_zero_and_oversized() {
        assert!(check_image_dimensions(1, 1).is_ok());
        assert!(check_image_dimensions(8000, 8000).is_ok());
        for (w, h) in [
            (0, 10),
            (10, 0),
            (MAX_IMAGE_DIMENSION + 1, 1),
            (1, MAX_IMAGE_DIMENSION + 1),
            (8001, 8000),
        ] {
            assert!(matches!(
                check_image_dimensions(w, h),
                Err(ImageDspError::DimensionsOutOfBounds { .. })
            ));
        }
    }

    #[test]
    fn scan_png_exif_chunk_handles_malformed_and_absent_chunks() {
        assert!(matches!(
            scan_png_exif_chunk(b"not-a-png"),
            Err(ImageDspError::Decode(_))
        ));

        let mut trunc_hdr = PNG_SIGNATURE.to_vec();
        trunc_hdr.extend_from_slice(&[0, 0, 0, 1]);
        assert!(matches!(
            scan_png_exif_chunk(&trunc_hdr),
            Err(ImageDspError::Decode(_))
        ));

        let mut trunc_body = PNG_SIGNATURE.to_vec();
        trunc_body.extend_from_slice(&100u32.to_be_bytes());
        trunc_body.extend_from_slice(b"IHDR");
        trunc_body.extend_from_slice(&[0; 8]);
        assert!(matches!(
            scan_png_exif_chunk(&trunc_body),
            Err(ImageDspError::Decode(_))
        ));

        let mut iend_only = PNG_SIGNATURE.to_vec();
        iend_only.extend_from_slice(&0u32.to_be_bytes());
        iend_only.extend_from_slice(b"IEND");
        iend_only.extend_from_slice(&crc32_ieee(b"IEND").to_be_bytes());
        assert_eq!(scan_png_exif_chunk(&iend_only).unwrap(), None);
    }

    #[test]
    fn parse_exif_orientation_covers_endianness_prefix_and_errors() {
        for big_endian in [false, true] {
            for orient in 1u16..=8 {
                let exif = build_tiff_exif(
                    big_endian,
                    &[
                        (0x010F, TIFF_TYPE_SHORT, 1, 0),
                        (EXIF_TAG_ORIENTATION, TIFF_TYPE_SHORT, 1, orient),
                    ],
                    big_endian,
                );
                let parsed = parse_exif_orientation(&exif).unwrap();
                assert_eq!(parsed, Orientation::from_exif(orient as u8).unwrap());
            }

            // IFD0 without an Orientation tag yields NoTransforms.
            let no_orient = build_tiff_exif(big_endian, &[(0x010F, TIFF_TYPE_SHORT, 1, 0)], false);
            assert_eq!(
                parse_exif_orientation(&no_orient).unwrap(),
                Orientation::NoTransforms
            );
        }

        // IFD0 offset < 8.
        let low_offset = b"II*\x00\x04\x00\x00\x00\x00\x00";
        assert!(matches!(
            parse_exif_orientation(low_offset),
            Err(ImageDspError::CorruptExif(_))
        ));

        // Invalid field_type, count, u16 > 255, and orientation == 0.
        for bad_entry in [
            (EXIF_TAG_ORIENTATION, 4, 1, 1),
            (EXIF_TAG_ORIENTATION, TIFF_TYPE_SHORT, 2, 1),
            (EXIF_TAG_ORIENTATION, TIFF_TYPE_SHORT, 1, 0x0100),
            (EXIF_TAG_ORIENTATION, TIFF_TYPE_SHORT, 1, 0),
        ] {
            let exif = build_tiff_exif(false, &[bad_entry], false);
            assert!(matches!(
                parse_exif_orientation(&exif),
                Err(ImageDspError::CorruptExif(_))
            ));
        }
    }

    #[test]
    fn convert_to_rgb8_matches_exact_alpha_and_16bit_semantics() {
        let comp = |fg: u8, a: u8| composite_channel_white(fg, a);

        // RGBA8: half-transparent pixel.
        let mut rgba8 =
            DynamicImage::ImageRgba8(ImageBuffer::from_pixel(1, 1, Rgba([10, 100, 200, 128])));
        assert_eq!(
            convert_to_rgb8(&mut rgba8, AlphaPolicy::CompositeWhite),
            vec![comp(10, 128), comp(100, 128), comp(200, 128)]
        );
        let mut rgba8_discard =
            DynamicImage::ImageRgba8(ImageBuffer::from_pixel(1, 1, Rgba([10, 100, 200, 128])));
        assert_eq!(
            convert_to_rgb8(&mut rgba8_discard, AlphaPolicy::DiscardRgb8),
            vec![10, 100, 200]
        );

        // LumaA8.
        let mut la8 = DynamicImage::ImageLumaA8(ImageBuffer::from_pixel(1, 1, LumaA([40, 128])));
        let v_la8 = comp(40, 128);
        assert_eq!(
            convert_to_rgb8(&mut la8, AlphaPolicy::CompositeWhite),
            vec![v_la8, v_la8, v_la8]
        );
        let mut la8_discard =
            DynamicImage::ImageLumaA8(ImageBuffer::from_pixel(1, 1, LumaA([40, 128])));
        assert_eq!(
            convert_to_rgb8(&mut la8_discard, AlphaPolicy::DiscardRgb8),
            vec![40, 40, 40]
        );

        // RGBA16 (top-byte shift before compositing/discarding).
        let px16 = Rgba([0x12FF, 0x3480, 0x5600, 0x8000]);
        let mut rgba16 = DynamicImage::ImageRgba16(ImageBuffer::from_pixel(1, 1, px16));
        assert_eq!(
            convert_to_rgb8(&mut rgba16, AlphaPolicy::CompositeWhite),
            vec![comp(0x12, 0x80), comp(0x34, 0x80), comp(0x56, 0x80)]
        );
        let mut rgba16_discard = DynamicImage::ImageRgba16(ImageBuffer::from_pixel(1, 1, px16));
        assert_eq!(
            convert_to_rgb8(&mut rgba16_discard, AlphaPolicy::DiscardRgb8),
            vec![0x12, 0x34, 0x56]
        );

        // LumaA16.
        let mut la16 =
            DynamicImage::ImageLumaA16(ImageBuffer::from_pixel(1, 1, LumaA([0x20FF, 0x8000])));
        let v_la16 = comp(0x20, 0x80);
        assert_eq!(
            convert_to_rgb8(&mut la16, AlphaPolicy::CompositeWhite),
            vec![v_la16, v_la16, v_la16]
        );
        let mut la16_discard =
            DynamicImage::ImageLumaA16(ImageBuffer::from_pixel(1, 1, LumaA([0x20FF, 0x8000])));
        assert_eq!(
            convert_to_rgb8(&mut la16_discard, AlphaPolicy::DiscardRgb8),
            vec![0x20, 0x20, 0x20]
        );

        // RGB16 & Luma16 & RGB8 & Luma8.
        let mut rgb16 =
            DynamicImage::ImageRgb16(ImageBuffer::from_pixel(1, 1, Rgb([0xAA00, 0xBB11, 0xCC22])));
        assert_eq!(
            convert_to_rgb8(&mut rgb16, AlphaPolicy::CompositeWhite),
            vec![0xAA, 0xBB, 0xCC]
        );
        let mut luma16 = DynamicImage::ImageLuma16(ImageBuffer::from_pixel(1, 1, Luma([0x7F99])));
        assert_eq!(
            convert_to_rgb8(&mut luma16, AlphaPolicy::DiscardRgb8),
            vec![0x7F, 0x7F, 0x7F]
        );
        let mut rgb8 = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(1, 1, Rgb([1, 2, 3])));
        assert_eq!(
            convert_to_rgb8(&mut rgb8, AlphaPolicy::CompositeWhite),
            vec![1, 2, 3]
        );
        let mut luma8 = DynamicImage::ImageLuma8(ImageBuffer::from_pixel(1, 1, Luma([99])));
        assert_eq!(
            convert_to_rgb8(&mut luma8, AlphaPolicy::CompositeWhite),
            vec![99, 99, 99]
        );
    }
}
