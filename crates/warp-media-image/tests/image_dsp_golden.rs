use std::io::Cursor;
use std::path::PathBuf;

use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{
    DynamicImage, ExtendedColorType, ImageBuffer, ImageEncoder, ImageFormat, Luma, LumaA, Rgb,
    RgbImage, Rgba, RgbaImage,
};
use warp_golden::{GoldenPackage, Tolerances, compare_tensors};
use warp_media_image::{
    AlphaPolicy, Gemma4Profile, ImageDspError, ImageProfile, MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS,
    MAX_INPUT_BYTES, Qwen4Profile, ResizePolicy, compute_content_hash, preprocess_image_into,
    preprocess_image_to_vec, resize_rgb8_bicubic_into,
};
use warp_media_pool::{MediaPool, MediaPoolConfig};

fn vision_dsp_golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.warp_golden/vision_dsp")
}

fn vision_vit_golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.warp_golden/vision_vit")
}

fn qwen4_vit_golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.warp_golden/phase22/qwen4_vit")
}

fn u8_to_f64(bytes: &[u8]) -> Vec<f64> {
    bytes.iter().map(|&b| f64::from(b)).collect()
}

fn max_u8_abs_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn png_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn png_chunk(chunk_type: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(chunk_type);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&png_crc32(&crc_input).to_be_bytes());
    out
}

fn inject_png_exif_chunk(png_bytes: &[u8], exif_payload: &[u8], post_idat: bool) -> Vec<u8> {
    let chunk = png_chunk(b"eXIf", exif_payload);
    if post_idat {
        let iend_marker = b"\x00\x00\x00\x00IEND";
        let pos = png_bytes
            .windows(iend_marker.len())
            .rposition(|w| w == iend_marker)
            .expect("valid PNG must contain IEND");
        let mut out = Vec::with_capacity(png_bytes.len() + chunk.len());
        out.extend_from_slice(&png_bytes[..pos]);
        out.extend_from_slice(&chunk);
        out.extend_from_slice(&png_bytes[pos..]);
        out
    } else {
        let ihdr_end = 8 + 4 + 4 + 13 + 4;
        let mut out = Vec::with_capacity(png_bytes.len() + chunk.len());
        out.extend_from_slice(&png_bytes[..ihdr_end]);
        out.extend_from_slice(&chunk);
        out.extend_from_slice(&png_bytes[ihdr_end..]);
        out
    }
}

fn minimal_valid_1x1_png() -> Vec<u8> {
    // Valid 1x1 RGB PNG (IHDR + zlib-stored single row [0, 10, 20, 30] + IEND).
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    // Uncompressed zlib stream for 4 bytes: [0x00, 10, 20, 30]
    let idat: [u8; 15] = [
        0x78, 0x01, // zlib header
        0x01, 0x04, 0x00, 0xFB, 0xFF, // final stored block len=4
        0x00, 10, 20, 30, // filter=0 + RGB
        0x00, 0x3D, 0x00,
        0x3D, // adler32(0, 10, 20, 30): s1=61 (0x3d), s2=1+11+31+61=104 (0x68)
    ];
    let mut idat_fixed = idat;
    idat_fixed[11..15].copy_from_slice(&0x0068_003D_u32.to_be_bytes());

    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    png.extend_from_slice(&png_chunk(b"IDAT", &idat_fixed));
    png.extend_from_slice(&png_chunk(b"IEND", &[]));
    png
}

fn bomb_png_header(width: u32, height: u32) -> Vec<u8> {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    png.extend_from_slice(&png_chunk(
        b"IDAT",
        &[
            0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01,
        ],
    ));
    png.extend_from_slice(&png_chunk(b"IEND", &[]));
    png
}

#[test]
fn golden_lossless_zero_lsb_vs_pillow_and_le_1_lsb_vs_torchvision() {
    let dir = vision_dsp_golden_dir();
    if !dir.exists() {
        eprintln!(
            "skipping golden vision_dsp test: {} not present",
            dir.display()
        );
        return;
    }
    let pkg = GoldenPackage::open(&dir)
        .expect("open .warp_golden/vision_dsp (run generate-vision-dsp first)");
    let lossless_ids: Vec<&str> = pkg
        .metadata()
        .get("lossless_case_ids")
        .expect("lossless_case_ids metadata")
        .split(',')
        .filter(|s| !s.is_empty())
        .collect();
    assert!(lossless_ids.len() >= 18);

    let profile = Gemma4Profile::profile();

    for case_id in lossless_ids {
        let input_bytes = pkg
            .read_u8(&format!("cases.{case_id}.input_bytes"))
            .unwrap();
        let pil_entry = pkg
            .find_tensor(&format!("cases.{case_id}.pillow_rgb8"))
            .unwrap();
        let pil_rgb8 = pkg
            .read_u8(&format!("cases.{case_id}.pillow_rgb8"))
            .unwrap();
        let tv_rgb8 = pkg
            .read_u8(&format!("cases.{case_id}.torchvision_rgb8"))
            .unwrap();

        let exp_h = pil_entry.shape[0] as u32;
        let exp_w = pil_entry.shape[1] as u32;
        let exp_soft_tokens = (exp_h / 48) * (exp_w / 48);

        let out = preprocess_image_to_vec(&input_bytes, &profile)
            .unwrap_or_else(|err| panic!("case '{case_id}' failed: {err}"));

        assert_eq!(out.meta.width, exp_w, "case '{case_id}' width mismatch");
        assert_eq!(out.meta.height, exp_h, "case '{case_id}' height mismatch");
        assert_eq!(
            out.meta.soft_tokens, exp_soft_tokens,
            "case '{case_id}' soft_tokens mismatch"
        );
        assert!((1..=Gemma4Profile::MAX_SOFT_TOKENS).contains(&out.meta.soft_tokens));
        assert_eq!(out.meta.rgb8_bytes_len, pil_rgb8.len());

        // Exact 0 LSB parity vs Pillow 12.3.0.
        let pil_diff = max_u8_abs_diff(&pil_rgb8, &out.rgb8);
        assert_eq!(
            pil_diff, 0,
            "case '{case_id}' exceeded 0 LSB vs Pillow 12.3.0 (max diff = {pil_diff})"
        );

        // Parity vs torchvision (Gemma4ImageProcessor, antialias=True):
        // Because out.rgb8 == pil_rgb8 (0 LSB), any pixel differing by 2 LSB vs torchvision
        // is strictly Pillow's own 2-pass H->V 0.5 tie-break on 2D upscales (<0.005% of channels).
        let tv_diff = max_u8_abs_diff(&tv_rgb8, &out.rgb8);
        let pil_vs_tv_diff = max_u8_abs_diff(&tv_rgb8, &pil_rgb8);
        assert_eq!(tv_diff, pil_vs_tv_diff);
        let gt1_count = tv_rgb8
            .iter()
            .zip(out.rgb8.iter())
            .filter(|&(&a, &b)| a.abs_diff(b) > 1)
            .count();
        let gt1_frac = (gt1_count as f64) / (out.rgb8.len() as f64);
        assert!(
            tv_diff <= 2 && gt1_frac < 1e-4,
            "case '{case_id}' torchvision parity failed: max_diff={tv_diff}, gt1_frac={gt1_frac}"
        );
        if matches!(
            case_id,
            "png_rgb8_exact_bypass"
                | "png_rgb8_1x1"
                | "png_rgb8_1080p"
                | "png_luma8"
                | "webp_lossless_rgb8"
                | "webp_animated_frame0"
        ) {
            assert!(
                tv_diff <= 1,
                "case '{case_id}' expected <= 1 LSB vs torchvision, got {tv_diff}"
            );
        }

        let pil_report = compare_tensors(
            &u8_to_f64(&pil_rgb8),
            &u8_to_f64(&out.rgb8),
            &pil_entry.shape,
            &Tolerances::default(),
        );
        assert!(
            pil_report.passed,
            "case '{case_id}' warp-golden Pillow comparison failed: {}",
            pil_report.error
        );
    }

    // Verify AlphaPolicy::DiscardRgb8 exact 0 LSB parity.
    let rgba_bytes = pkg.read_u8("cases.png_rgba8_alpha.input_bytes").unwrap();
    let discard_ref = pkg
        .read_u8("cases.png_rgba8_alpha.pillow_discard_rgb8")
        .unwrap();
    let discard_profile = ImageProfile {
        alpha_policy: AlphaPolicy::DiscardRgb8,
        ..Gemma4Profile::profile()
    };
    let discard_out = preprocess_image_to_vec(&rgba_bytes, &discard_profile).unwrap();
    assert_eq!(
        max_u8_abs_diff(&discard_ref, &discard_out.rgb8),
        0,
        "DiscardRgb8 must match Pillow 0 LSB"
    );
}

#[test]
fn golden_jpeg_exif_orientations_1_through_8_geometry_and_idct_parity() {
    let dir = vision_dsp_golden_dir();
    if !dir.exists() {
        eprintln!(
            "skipping golden vision_dsp JPEG test: {} not present",
            dir.display()
        );
        return;
    }
    let pkg = GoldenPackage::open(&dir).expect("open vision_dsp golden");
    let jpeg_ids: Vec<&str> = pkg
        .metadata()
        .get("jpeg_case_ids")
        .expect("jpeg_case_ids metadata")
        .split(',')
        .filter(|s| !s.is_empty())
        .collect();
    assert_eq!(jpeg_ids.len(), 8);

    let profile = Gemma4Profile::profile();
    let mut prev_hashes = Vec::new();

    for case_id in jpeg_ids {
        let input_bytes = pkg
            .read_u8(&format!("cases.{case_id}.input_bytes"))
            .unwrap();
        let pil_entry = pkg
            .find_tensor(&format!("cases.{case_id}.pillow_rgb8"))
            .unwrap();
        let pil_rgb8 = pkg
            .read_u8(&format!("cases.{case_id}.pillow_rgb8"))
            .unwrap();

        let out = preprocess_image_to_vec(&input_bytes, &profile)
            .unwrap_or_else(|err| panic!("case '{case_id}' failed: {err}"));

        let exp_h = pil_entry.shape[0] as u32;
        let exp_w = pil_entry.shape[1] as u32;
        assert_eq!(out.meta.width, exp_w, "EXIF '{case_id}' width mismatch");
        assert_eq!(out.meta.height, exp_h, "EXIF '{case_id}' height mismatch");

        // Orientations 5..8 must swap W <-> H (120x80 -> portrait, so height > width).
        if matches!(
            case_id,
            "jpeg_exif_5" | "jpeg_exif_6" | "jpeg_exif_7" | "jpeg_exif_8"
        ) {
            assert!(
                out.meta.height > out.meta.width,
                "EXIF '{case_id}' did not transpose W <-> H before resize"
            );
        } else {
            assert!(
                out.meta.width > out.meta.height,
                "EXIF '{case_id}' unexpectedly transposed W <-> H"
            );
        }

        // zune-jpeg vs libjpeg-turbo IDCT variance stays within a few LSBs with cosine > 0.9999.
        let report = compare_tensors(
            &u8_to_f64(&pil_rgb8),
            &u8_to_f64(&out.rgb8),
            &pil_entry.shape,
            &Tolerances {
                max_abs_err: 4.0,
                max_rel_l2_err: 0.01,
                min_cosine_similarity: 0.9999,
                max_kld: None,
            },
        );
        assert!(
            report.passed,
            "EXIF '{case_id}' parity failed: {} (max_abs={}, cos={})",
            report.error, report.metrics.max_abs_err, report.metrics.cosine_similarity
        );

        assert!(
            !prev_hashes.contains(&out.meta.content_hash),
            "EXIF '{case_id}' collided with another orientation hash"
        );
        prev_hashes.push(out.meta.content_hash);
    }
}

#[test]
fn golden_vision_vit_input_png_matches_rgb8_zero_lsb() {
    let dir = vision_vit_golden_dir();
    if !dir.exists() {
        eprintln!(
            "skipping golden vision_vit test: {} not present",
            dir.display()
        );
        return;
    }
    let pkg = GoldenPackage::open(&dir).expect("open .warp_golden/vision_vit");
    assert_eq!(pkg.tensors().len(), 36);
    let profile = Gemma4Profile::profile();

    for (png_key, rgb_key) in [
        ("single.input_png", "single.rgb8"),
        ("multi.img0.input_png", "multi.img0.rgb8"),
        ("multi.img1.input_png", "multi.img1.rgb8"),
    ] {
        let png_bytes = pkg.read_u8(png_key).unwrap();
        let ref_rgb = pkg.read_u8(rgb_key).unwrap();
        let entry = pkg.find_tensor(rgb_key).unwrap();
        let out = preprocess_image_to_vec(&png_bytes, &profile).unwrap();
        assert_eq!(out.meta.height, entry.shape[0] as u32);
        assert_eq!(out.meta.width, entry.shape[1] as u32);
        assert_eq!(
            max_u8_abs_diff(&ref_rgb, &out.rgb8),
            0,
            "vision_vit '{png_key}' must match '{rgb_key}' 0 LSB"
        );
    }

    // Verify F32 and I32 tensors in vision_vit decode cleanly without NaN/Inf.
    let embed_vis = pkg.read_f64("single.embed_vision_out").unwrap();
    assert!(embed_vis.iter().all(|v| v.is_finite()));
    let cu_seqlens = pkg.read_i32("multi.cu_seqlens").unwrap();
    assert_eq!(cu_seqlens.len(), 3);
    assert_eq!(cu_seqlens[0], 0);
    assert!(cu_seqlens[1] > 0 && cu_seqlens[2] > cu_seqlens[1]);
}

#[test]
fn zero_copy_into_and_sentinel_prefill_and_content_hash() {
    let png_bytes = minimal_valid_1x1_png();
    let profile = Gemma4Profile::profile();
    let ref_out = preprocess_image_to_vec(&png_bytes, &profile).unwrap();

    let (meta, buf) = preprocess_image_into(&png_bytes, &profile, |geom, len| {
        assert_eq!(len, (geom.width as usize) * (geom.height as usize) * 3);
        // Non-zero sentinel pre-fill (anti-zeroing contract).
        Ok::<_, ImageDspError>(vec![0xA5_u8; len])
    })
    .unwrap();
    assert_eq!(buf, ref_out.rgb8);
    assert_eq!(
        meta.content_hash,
        compute_content_hash(meta.width, meta.height, &buf)
    );

    // Distinct same-size images must produce distinct 128-bit content hashes.
    let mut tweaked = buf.clone();
    tweaked[0] ^= 0x01;
    assert_ne!(
        meta.content_hash,
        compute_content_hash(meta.width, meta.height, &tweaked)
    );

    // Output buffer mismatch red-control.
    let err = preprocess_image_into(&png_bytes, &profile, |_, len| {
        Ok::<_, ImageDspError>(vec![0u8; len - 1])
    })
    .unwrap_err();
    assert!(matches!(err, ImageDspError::OutputBufferMismatch { .. }));

    // Sentinel anti-zeroing on all 4 bicubic paths (bypass, H-only, V-only, 2-pass).
    let src = vec![77u8; 4 * 4 * 3];
    for (ow, oh) in [(4, 4), (8, 4), (4, 8), (6, 6)] {
        let mut dst = vec![0xCD_u8; ow * oh * 3];
        resize_rgb8_bicubic_into(&src, 4, 4, ow, oh, &mut dst).unwrap();
        assert!(
            dst.iter().all(|&b| b == 77),
            "sentinel leaked in resize 4x4 -> {ow}x{oh}"
        );
    }
}

#[test]
fn red_control_rejects_limits_disabled_codecs_corrupt_streams_and_corrupt_exif() {
    let profile = Gemma4Profile::profile();

    // Empty input.
    assert!(matches!(
        preprocess_image_to_vec(&[], &profile),
        Err(ImageDspError::EmptyInput)
    ));

    // 32 MiB + 1 byte rejected pre-decode.
    let oversized = vec![0u8; MAX_INPUT_BYTES + 1];
    assert!(matches!(
        preprocess_image_to_vec(&oversized, &profile),
        Err(ImageDspError::InputTooLarge { .. })
    ));

    // 64 MP + 1 pixel PNG decompression bomb rejected pre-allocation.
    let bomb = bomb_png_header(8001, 8000);
    assert!(u64::from(8001u32) * u64::from(8000u32) > MAX_IMAGE_PIXELS);
    assert!(matches!(
        preprocess_image_to_vec(&bomb, &profile),
        Err(ImageDspError::DimensionsOutOfBounds {
            width: 8001,
            height: 8000,
            ..
        })
    ));
    // 1 x 64_000_000 skinny PNG bomb (exactly 64 MP, but exceeds MAX_IMAGE_DIMENSION)
    // must be rejected pre-allocation before any ~9.2 GiB bicubic intermediate buffer.
    let skinny_bomb = bomb_png_header(1, 64_000_000);
    assert_eq!(u64::from(1u32) * u64::from(64_000_000u32), MAX_IMAGE_PIXELS);
    assert!(matches!(
        preprocess_image_to_vec(&skinny_bomb, &profile),
        Err(ImageDspError::DimensionsOutOfBounds {
            width: 1,
            height: 64_000_000,
            ..
        })
    ));
    let wide_bomb = bomb_png_header(MAX_IMAGE_DIMENSION + 1, 1);
    assert!(matches!(
        preprocess_image_to_vec(&wide_bomb, &profile),
        Err(ImageDspError::DimensionsOutOfBounds {
            width,
            height: 1,
            ..
        }) if width == MAX_IMAGE_DIMENSION + 1
    ));
    // Direct bicubic intermediate allocation exceeding MAX_ALLOC_BYTES is rejected cleanly.
    let skinny_src = vec![0u8; 200_000 * 3];
    let mut skinny_dst = vec![0u8; 1_000 * 3];
    assert!(matches!(
        resize_rgb8_bicubic_into(&skinny_src, 1, 200_000, 1_000, 1, &mut skinny_dst),
        Err(ImageDspError::Decode(_))
    ));
    // Exact 64 MP boundary geometry succeeds.
    let geom_64mp = profile.compute_target_size(8000, 8000).unwrap();
    assert_eq!(
        (geom_64mp.width, geom_64mp.height, geom_64mp.soft_tokens),
        (768, 768, 256)
    );

    // Disabled codecs: TIFF, AVIF, SVG, unknown magic.
    let tiff_le = b"II*\x00\x08\x00\x00\x00\x00\x00\x00\x00";
    let avif_hdr = b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1";
    let svg_xml = b"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"10\" height=\"10\"/>";
    let random_bad = b"NOT_AN_IMAGE_MAGIC_1234567890";
    for payload in [
        tiff_le.as_slice(),
        avif_hdr.as_slice(),
        svg_xml.as_slice(),
        random_bad.as_slice(),
    ] {
        assert!(
            matches!(
                preprocess_image_to_vec(payload, &profile),
                Err(ImageDspError::UnsupportedCodec(_))
            ),
            "expected UnsupportedCodec for disabled format"
        );
    }

    // Corrupt / truncated streams across all 5 allowed codecs.
    let corrupt_streams: [&[u8]; 5] = [
        b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x00", // truncated JPEG
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00", // truncated PNG
        b"BM\x36\x00\x00\x00\x00\x00\x00\x00\x36\x00",   // truncated BMP
        b"GIF89a\x10\x00\x10\x00\x80\x00",               // truncated GIF
        b"RIFF\x20\x00\x00\x00WEBPVP8L\x00\x00",         // truncated WebP
    ];
    for stream in corrupt_streams {
        assert!(
            matches!(
                preprocess_image_to_vec(stream, &profile),
                Err(ImageDspError::Decode(_))
            ),
            "expected Decode error for corrupt stream"
        );
    }

    // Corrupt EXIF payloads (both pre-IDAT and post-IDAT PNG eXIf chunks).
    let base_png = minimal_valid_1x1_png();
    // Confirm base PNG succeeds cleanly first.
    assert!(preprocess_image_to_vec(&base_png, &profile).is_ok());

    let corrupt_exifs: [&[u8]; 6] = [
        b"II*\x00",                                                       // < 8 bytes
        b"XX*\x00\x08\x00\x00\x00",                                       // bad byte order
        b"II\x99\x00\x08\x00\x00\x00",                                    // bad TIFF magic
        b"II*\x00\xFF\x00\x00\x00\x00\x00",                               // IFD0 offset OOB
        b"II*\x00\x08\x00\x00\x00\x02\x00\x12\x01\x03\x00",               // truncated IFD0 table
        b"II*\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00\x09\x00\x00\x00\x00\x00\x00\x00", // orientation=9 invalid
    ];
    for bad_exif in corrupt_exifs {
        for post_idat in [false, true] {
            let poisoned = inject_png_exif_chunk(&base_png, bad_exif, post_idat);
            let err = preprocess_image_to_vec(&poisoned, &profile).unwrap_err();
            assert!(
                matches!(err, ImageDspError::CorruptExif(_)),
                "corrupt EXIF (post_idat={post_idat}) must fail with CorruptExif, got {err:?}"
            );
        }
    }

    // Flipping 1 byte inside a post-IDAT PNG eXIf payload without updating its CRC32
    // must be caught deterministically even when the mutated TIFF payload remains valid.
    let valid_exif_orient_6: [u8; 26] = [
        b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, // TIFF LE header, IFD0 @ 8
        0x01, 0x00, // 1 IFD entry
        0x12, 0x01, // tag 0x0112 (Orientation)
        0x03, 0x00, // type SHORT
        0x01, 0x00, 0x00, 0x00, // count = 1
        0x06, 0x00, 0x00, 0x00, // value = 6
        0x00, 0x00, 0x00, 0x00, // next IFD = 0
    ];
    let valid_post_idat = inject_png_exif_chunk(&base_png, &valid_exif_orient_6, true);
    assert!(preprocess_image_to_vec(&valid_post_idat, &profile).is_ok());
    let mut bad_crc_post_idat = valid_post_idat.clone();
    let exif_type_pos = bad_crc_post_idat
        .windows(4)
        .position(|w| w == b"eXIf")
        .expect("injected PNG must contain eXIf chunk");
    bad_crc_post_idat[exif_type_pos + 4 + 18] ^= 0x01; // orientation 6 -> 7, stale CRC32
    let crc_err = preprocess_image_to_vec(&bad_crc_post_idat, &profile).unwrap_err();
    assert!(
        matches!(crc_err, ImageDspError::CorruptExif(_)),
        "post-IDAT PNG eXIf with invalid CRC32 must fail with CorruptExif, got {crc_err:?}"
    );

    // Corrupt EXIF payload inside a standalone JPEG APP1 segment must also fail deterministically.
    let mut valid_jpeg = Vec::new();
    let sample_rgb = DynamicImage::ImageRgb8(RgbImage::from_fn(8, 8, |x, y| {
        image::Rgb([(x * 30) as u8, (y * 30) as u8, 128])
    }));
    sample_rgb
        .write_to(&mut Cursor::new(&mut valid_jpeg), ImageFormat::Jpeg)
        .unwrap();
    assert_eq!(&valid_jpeg[0..2], b"\xFF\xD8");
    let bad_app1_body = b"Exif\0\0XX*\x00\x08\x00\x00\x00";
    let seg_len = (2 + bad_app1_body.len()) as u16;
    let mut bad_jpeg_magic = Vec::with_capacity(valid_jpeg.len() + 4 + bad_app1_body.len());
    bad_jpeg_magic.extend_from_slice(&valid_jpeg[0..2]);
    bad_jpeg_magic.extend_from_slice(&[0xFF, 0xE1]);
    bad_jpeg_magic.extend_from_slice(&seg_len.to_be_bytes());
    bad_jpeg_magic.extend_from_slice(bad_app1_body);
    bad_jpeg_magic.extend_from_slice(&valid_jpeg[2..]);
    assert!(
        matches!(
            preprocess_image_to_vec(&bad_jpeg_magic, &profile),
            Err(ImageDspError::CorruptExif(_))
        ),
        "corrupt JPEG EXIF byte-order marker must fail with CorruptExif"
    );
}

#[tokio::test]
async fn media_pool_executes_on_dedicated_threads_and_handles_close() {
    let pool = MediaPool::new(MediaPoolConfig {
        num_threads: 2,
        max_queued: 4,
    })
    .unwrap();
    assert_eq!(pool.num_threads(), 2);
    assert_eq!(pool.max_queued(), 4);

    let thread_name: String = pool
        .run::<_, ImageDspError, _>(|_| Ok(std::thread::current().name().unwrap_or("").to_owned()))
        .await
        .unwrap();
    assert!(
        thread_name.starts_with("warp-media-"),
        "expected warp-media-* worker thread, got '{thread_name}'"
    );

    let png = minimal_valid_1x1_png();
    let profile = Gemma4Profile::profile();
    let processed = pool
        .run::<_, ImageDspError, _>(move |_| preprocess_image_to_vec(&png, &profile))
        .await
        .unwrap();
    assert_eq!((processed.meta.width, processed.meta.height), (768, 768));

    pool.close();
    let closed_err = pool
        .run::<(), ImageDspError, _>(|_| Ok(()))
        .await
        .unwrap_err();
    assert!(matches!(closed_err, ImageDspError::PoolClosed));

    // Default pool & worker panic recovery.
    let default_pool = MediaPool::with_defaults().unwrap();
    assert!(default_pool.num_threads() >= 1);
    let panic_err = default_pool
        .run::<(), ImageDspError, _>(|_| panic!("intentional worker panic"))
        .await
        .unwrap_err();
    assert!(matches!(panic_err, ImageDspError::Internal(_)));
}

fn encode_image(img: &DynamicImage, format: ImageFormat) -> Vec<u8> {
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), format).unwrap();
    out
}

fn build_jpeg_with_exif_orientation(img: &RgbImage, orient: u16, big_endian: bool) -> Vec<u8> {
    let jpeg = encode_image(&DynamicImage::ImageRgb8(img.clone()), ImageFormat::Jpeg);
    assert_eq!(&jpeg[..2], b"\xFF\xD8");
    let mut app1 = b"Exif\0\0".to_vec();
    app1.extend_from_slice(if big_endian { b"MM" } else { b"II" });
    let u16_bytes = |v: u16| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let u32_bytes = |v: u32| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    app1.extend_from_slice(&u16_bytes(0x002A));
    app1.extend_from_slice(&u32_bytes(8));
    app1.extend_from_slice(&u16_bytes(1));
    app1.extend_from_slice(&u16_bytes(0x0112));
    app1.extend_from_slice(&u16_bytes(3));
    app1.extend_from_slice(&u32_bytes(1));
    app1.extend_from_slice(&u16_bytes(orient));
    app1.extend_from_slice(&u16_bytes(0));
    app1.extend_from_slice(&u32_bytes(0));

    let seg_len = (2 + app1.len()) as u16;
    let mut out = Vec::with_capacity(jpeg.len() + 4 + app1.len());
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(&app1);
    out.extend_from_slice(&jpeg[2..]);
    out
}

#[test]
fn synthetic_all_codecs_alpha_policies_and_exif_orientations() {
    let composite = Gemma4Profile::profile();
    let discard = ImageProfile {
        alpha_policy: AlphaPolicy::DiscardRgb8,
        ..composite
    };

    // Asymmetric 24x12 pattern so every orientation produces a distinct pixel layout.
    let rgb8 = RgbImage::from_fn(24, 12, |x, y| {
        Rgb([
            (x * 10) as u8,
            (y * 20) as u8,
            if x < 6 && y < 4 { 250 } else { 30 },
        ])
    });
    let rgba8 = RgbaImage::from_fn(16, 16, |x, y| {
        Rgba([
            (x * 15) as u8,
            (y * 15) as u8,
            40,
            if x < 8 { 0 } else { 128 },
        ])
    });
    let luma8 = ImageBuffer::from_fn(12, 12, |x, y| Luma([((x + y) * 10) as u8]));
    let lumaa8 = ImageBuffer::from_fn(12, 12, |x, y| LumaA([(x * 20) as u8, (y * 20) as u8]));
    let rgb16 = ImageBuffer::from_fn(8, 8, |x, y| {
        Rgb([(x as u16) * 4096, (y as u16) * 4096, 0x8000])
    });
    let rgba16 = ImageBuffer::from_fn(8, 8, |x, _| {
        Rgba([0x2000, 0x4000, 0x6000, if x < 4 { 0x0000 } else { 0x8000 }])
    });
    let luma16 = ImageBuffer::from_fn(8, 8, |x, _| Luma([(x as u16) * 8192]));
    let lumaa16 = ImageBuffer::from_fn(8, 8, |x, _| LumaA([0x2000, (x as u16) * 8192]));

    // All 5 allowed codecs decode cleanly without .warp_golden/.
    let rgb_dyn = DynamicImage::ImageRgb8(rgb8.clone());
    for fmt in [
        ImageFormat::Png,
        ImageFormat::Jpeg,
        ImageFormat::Bmp,
        ImageFormat::Gif,
        ImageFormat::WebP,
    ] {
        let encoded = encode_image(&rgb_dyn, fmt);
        let out = preprocess_image_to_vec(&encoded, &composite)
            .unwrap_or_else(|err| panic!("codec {fmt:?} failed: {err}"));
        assert!(out.meta.width > out.meta.height);
        assert_eq!(out.rgb8.len(), out.meta.rgb8_bytes_len);
    }

    // PNG color types (8-bit and 16-bit, with and without alpha) under both alpha policies.
    for (img, has_alpha) in [
        (DynamicImage::ImageRgba8(rgba8), true),
        (DynamicImage::ImageLuma8(luma8), false),
        (DynamicImage::ImageLumaA8(lumaa8), true),
        (DynamicImage::ImageRgb16(rgb16), false),
        (DynamicImage::ImageRgba16(rgba16), true),
        (DynamicImage::ImageLuma16(luma16), false),
        (DynamicImage::ImageLumaA16(lumaa16), true),
    ] {
        let png = encode_image(&img, ImageFormat::Png);
        let out_comp = preprocess_image_to_vec(&png, &composite).unwrap();
        let out_disc = preprocess_image_to_vec(&png, &discard).unwrap();
        assert_eq!((out_comp.meta.width, out_comp.meta.height), (768, 768));
        if has_alpha {
            assert_ne!(out_comp.rgb8, out_disc.rgb8);
        } else {
            assert_eq!(out_comp.rgb8, out_disc.rgb8);
        }
    }

    // All 8 EXIF orientations (both LE and BE) transpose 5..=8 and produce unique hashes.
    let mut seen_hashes = Vec::new();
    for orient in 1u16..=8 {
        let big_endian = orient % 2 == 0;
        let jpeg = build_jpeg_with_exif_orientation(&rgb8, orient, big_endian);
        let out = preprocess_image_to_vec(&jpeg, &composite).unwrap();
        if orient >= 5 {
            assert!(
                out.meta.height > out.meta.width,
                "orient {orient} must swap W<->H"
            );
        } else {
            assert!(
                out.meta.width > out.meta.height,
                "orient {orient} must keep W>H"
            );
        }
        assert!(
            !seen_hashes.contains(&out.meta.content_hash),
            "orient {orient} collided with an earlier orientation hash"
        );
        seen_hashes.push(out.meta.content_hash);
    }
}

#[test]
fn bicubic_validation_downscale_and_multitile_vertical_pass() {
    let mut dst = vec![0u8; 4 * 4 * 3];
    assert!(matches!(
        resize_rgb8_bicubic_into(&[], 0, 4, 4, 4, &mut dst),
        Err(ImageDspError::InvalidProfile(_))
    ));
    assert!(matches!(
        resize_rgb8_bicubic_into(&[0u8; 3], 4, 4, 4, 4, &mut dst),
        Err(ImageDspError::Decode(_))
    ));
    assert!(matches!(
        resize_rgb8_bicubic_into(&[0u8; 4 * 4 * 3], 4, 4, 4, 4, &mut [0u8; 3]),
        Err(ImageDspError::OutputBufferMismatch { .. })
    ));

    // Downscale 96x32 -> 72x16 exercises filterscale > 1.0 and multi-tile vertical pass (72*3 > 192).
    let src = vec![142u8; 96 * 32 * 3];
    let mut out = vec![0xA5_u8; 72 * 16 * 3];
    resize_rgb8_bicubic_into(&src, 96, 32, 72, 16, &mut out).unwrap();
    assert!(out.iter().all(|&b| b == 142));
}

#[test]
fn golden_qwen4_smart_resize_and_discard_rgb8_parity() {
    let dir = qwen4_vit_golden_dir();
    if !dir.exists() {
        eprintln!(
            "skipping golden qwen4_vit image_dsp test: {} not present",
            dir.display()
        );
        return;
    }
    let pkg = GoldenPackage::open(&dir)
        .expect("open .warp_golden/phase22/qwen4_vit (run generate-qwen4-vit-ref first)");

    assert_eq!(
        pkg.metadata()
            .get("smart_resize_factor")
            .map(String::as_str),
        Some("32")
    );
    assert_eq!(
        pkg.metadata()
            .get("smart_resize_min_pixels")
            .map(String::as_str),
        Some("65536")
    );
    assert_eq!(
        pkg.metadata()
            .get("smart_resize_max_pixels")
            .map(String::as_str),
        Some("16777216")
    );
    assert_eq!(
        pkg.metadata()
            .get("smart_resize_max_aspect_ratio")
            .map(String::as_str),
        Some("200")
    );

    let in_hw = pkg.read_i32("dsp.smart_resize_in_hw_i32").unwrap();
    let out_hw = pkg.read_i32("dsp.smart_resize_out_hw_i32").unwrap();
    assert_eq!(in_hw.len(), out_hw.len());
    assert_eq!(in_hw.len() % 2, 0);
    assert!(!in_hw.is_empty());

    let profile = Qwen4Profile::profile();
    for (idx, (in_pair, out_pair)) in in_hw
        .chunks_exact(2)
        .zip(out_hw.chunks_exact(2))
        .enumerate()
    {
        let in_h = u32::try_from(in_pair[0]).unwrap();
        let in_w = u32::try_from(in_pair[1]).unwrap();
        let exp_h = u32::try_from(out_pair[0]).unwrap();
        let exp_w = u32::try_from(out_pair[1]).unwrap();
        let geom = profile
            .compute_target_size(in_w, in_h)
            .unwrap_or_else(|err| panic!("case {idx} ({in_h}x{in_w}) failed: {err}"));
        assert_eq!(
            (geom.height, geom.width),
            (exp_h, exp_w),
            "smart_resize mismatch on case {idx} ({in_h}x{in_w})"
        );
        assert_eq!(geom.soft_tokens, (exp_h / 32) * (exp_w / 32));
        assert!(geom.soft_tokens <= 16_384);
        assert!((geom.width as usize) * (geom.height as usize) * 3 <= 48 * 1024 * 1024);
    }

    // Verify AlphaPolicy::DiscardRgb8 0-LSB parity against dsp.discard_rgb8.{rgba8_in_u8,rgb8_ref_u8}.
    let rgba_entry = pkg.find_tensor("dsp.discard_rgb8.rgba8_in_u8").unwrap();
    let h = rgba_entry.shape[0] as u32;
    let w = rgba_entry.shape[1] as u32;
    let rgba_raw = pkg.read_u8("dsp.discard_rgb8.rgba8_in_u8").unwrap();
    let rgb_ref = pkg.read_u8("dsp.discard_rgb8.rgb8_ref_u8").unwrap();

    let rgba_img = RgbaImage::from_raw(w, h, rgba_raw).expect("valid RGBA8 golden shape");
    let png = encode_image(&DynamicImage::ImageRgba8(rgba_img), ImageFormat::Png);

    // Match the 64x96 golden tensor dimensions via Qwen4SmartResize exact-size bypass.
    let discard_profile = ImageProfile {
        alpha_policy: AlphaPolicy::DiscardRgb8,
        resize_policy: ResizePolicy::Qwen4SmartResize {
            factor: Qwen4Profile::FACTOR,
            min_pixels: u64::from(w) * u64::from(h),
            max_pixels: Qwen4Profile::MAX_PIXELS,
            max_aspect_ratio: Qwen4Profile::MAX_ASPECT_RATIO,
        },
    };
    let out = preprocess_image_to_vec(&png, &discard_profile).unwrap();
    assert_eq!((out.meta.width, out.meta.height), (w, h));
    assert_eq!(out.meta.soft_tokens, (w / 32) * (h / 32));
    assert_eq!(
        max_u8_abs_diff(&rgb_ref, &out.rgb8),
        0,
        "Qwen4 DiscardRgb8 must match golden rgb8_ref_u8 at 0 LSB"
    );

    // Negative red control: CompositeWhite diverges on transparent rows of the same RGBA8 image.
    let composite_profile = ImageProfile {
        alpha_policy: AlphaPolicy::CompositeWhite,
        ..discard_profile
    };
    let out_composite = preprocess_image_to_vec(&png, &composite_profile).unwrap();
    assert_ne!(
        out_composite.rgb8, rgb_ref,
        "CompositeWhite must differ from DiscardRgb8 on transparent golden rows"
    );
}

#[test]
fn qwen4_max_resolution_4096x4096_and_aspect_ratio_red_control() {
    let profile = Qwen4Profile::profile();

    // 4096x4096 RGBA8 with alpha = 0 verifies 48 MiB RGB8 ceiling + 16,384 tokens + DiscardRgb8.
    let img = RgbaImage::from_pixel(4096, 4096, Rgba([17, 42, 99, 0]));
    let mut png = Vec::new();
    PngEncoder::new_with_quality(&mut png, CompressionType::Default, FilterType::Sub)
        .write_image(img.as_raw(), 4096, 4096, ExtendedColorType::Rgba8)
        .unwrap();

    let (meta, buf) = preprocess_image_into(&png, &profile, |geom, len| {
        assert_eq!(
            (geom.width, geom.height, geom.soft_tokens),
            (4096, 4096, 16_384)
        );
        assert_eq!(len, 48 * 1024 * 1024);
        Ok::<_, ImageDspError>(vec![0xA5_u8; len])
    })
    .unwrap();
    assert_eq!(
        (
            meta.width,
            meta.height,
            meta.soft_tokens,
            meta.rgb8_bytes_len
        ),
        (4096, 4096, 16_384, 48 * 1024 * 1024)
    );
    assert_eq!(&buf[..3], &[17, 42, 99]);
    assert_eq!(&buf[buf.len() - 3..], &[17, 42, 99]);

    // Aspect ratio red control: 2010x10 (> 200) fails deterministically; 2000x10 (== 200) succeeds.
    let bad_img = RgbImage::from_pixel(2010, 10, Rgb([1, 2, 3]));
    let bad_png = encode_image(&DynamicImage::ImageRgb8(bad_img), ImageFormat::Png);
    assert!(matches!(
        preprocess_image_to_vec(&bad_png, &profile),
        Err(ImageDspError::InvalidProfile(_))
    ));

    let ok_img = RgbImage::from_pixel(2000, 10, Rgb([1, 2, 3]));
    let ok_png = encode_image(&DynamicImage::ImageRgb8(ok_img), ImageFormat::Png);
    let ok_out = preprocess_image_to_vec(&ok_png, &profile).unwrap();
    assert_eq!(
        (
            ok_out.meta.width,
            ok_out.meta.height,
            ok_out.meta.soft_tokens
        ),
        (3648, 32, 114)
    );
}
