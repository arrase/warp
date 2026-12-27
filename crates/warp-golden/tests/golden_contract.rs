use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use half::{bf16, f16};
use safetensors::Dtype as StDtype;
use safetensors::tensor::TensorView;
use serde_json::json;
use sha2::{Digest, Sha256};
use warp_golden::{
    GoldenDType, GoldenError, GoldenPackage, Tolerances, compare_tensors, cosine_similarity, kld,
    l2_norm, max_abs_err, rel_l2_err,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "warp-golden-test-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn write_all_six_dtypes_package(dir: &Path) {
    let f32_vals: [f32; 3] = [1.5, -2.25, 0.0];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let f64_vals: [f64; 2] = [3.125, -4.5];
    let f64_bytes: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let bf16_vals: [bf16; 2] = [bf16::from_f32(1.5), bf16::from_f32(-0.75)];
    let bf16_bytes: Vec<u8> = bf16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let f16_vals: [f16; 2] = [f16::from_f32(0.5), f16::from_f32(-3.25)];
    let f16_bytes: Vec<u8> = f16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let i32_vals: [i32; 3] = [-42, 0, 258_880];
    let i32_bytes: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let u8_vals: [u8; 4] = [0, 127, 128, 255];

    let shard0 = safetensors::serialize(
        [
            (
                "t_f32",
                TensorView::new(StDtype::F32, vec![3], &f32_bytes).unwrap(),
            ),
            (
                "t_f64",
                TensorView::new(StDtype::F64, vec![2], &f64_bytes).unwrap(),
            ),
            (
                "t_bf16",
                TensorView::new(StDtype::BF16, vec![2], &bf16_bytes).unwrap(),
            ),
        ],
        None,
    )
    .unwrap();

    let shard1 = safetensors::serialize(
        [
            (
                "t_f16",
                TensorView::new(StDtype::F16, vec![2], &f16_bytes).unwrap(),
            ),
            (
                "t_i32",
                TensorView::new(StDtype::I32, vec![3], &i32_bytes).unwrap(),
            ),
            (
                "t_u8",
                TensorView::new(StDtype::U8, vec![2, 2], &u8_vals).unwrap(),
            ),
        ],
        None,
    )
    .unwrap();

    fs::write(dir.join("shard0.safetensors"), &shard0).unwrap();
    fs::write(dir.join("shard1.safetensors"), &shard1).unwrap();

    let manifest = json!({
        "schema_version": 1,
        "repo_id": "warp/test-six-dtypes",
        "revision": "rev-1",
        "metadata": {
            "generator": "golden_contract",
            "pillow_version": "12.3.0"
        },
        "files_sha256": {
            "shard0.safetensors": sha256_hex(&shard0),
            "shard1.safetensors": sha256_hex(&shard1)
        },
        "tensors": [
            {"name": "t_f32", "file": "shard0.safetensors", "dtype": "F32", "shape": [3]},
            {"name": "t_f64", "file": "shard0.safetensors", "dtype": "F64", "shape": [2]},
            {"name": "t_bf16", "file": "shard0.safetensors", "dtype": "BF16", "shape": [2]},
            {"name": "t_f16", "file": "shard1.safetensors", "dtype": "F16", "shape": [2]},
            {"name": "t_i32", "file": "shard1.safetensors", "dtype": "I32", "shape": [3]},
            {"name": "t_u8", "file": "shard1.safetensors", "dtype": "U8", "shape": [2, 2]}
        ]
    });
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

#[test]
fn opens_multi_shard_package_and_decodes_all_six_dtypes() {
    let dir = TempDir::new("all_dtypes");
    write_all_six_dtypes_package(dir.path());

    let pkg = GoldenPackage::open(dir.path()).expect("open valid golden package");
    assert_eq!(pkg.repo_id(), "warp/test-six-dtypes");
    assert_eq!(pkg.revision(), "rev-1");
    assert_eq!(pkg.tensors().len(), 6);
    assert_eq!(pkg.files_sha256().len(), 2);
    assert_eq!(
        pkg.metadata(),
        &BTreeMap::from([
            ("generator".to_owned(), "golden_contract".to_owned()),
            ("pillow_version".to_owned(), "12.3.0".to_owned()),
        ])
    );

    assert_eq!(pkg.find_tensor("t_u8").unwrap().dtype, GoldenDType::U8);
    assert_eq!(pkg.find_tensor("t_u8").unwrap().shape, vec![2, 2]);
    assert_eq!(pkg.read_f32("t_f32").unwrap(), vec![1.5, -2.25, 0.0]);
    assert_eq!(pkg.read_f32("t_f64").unwrap(), vec![3.125_f32, -4.5_f32]);
    assert_eq!(pkg.read_f64("t_f64").unwrap(), vec![3.125, -4.5]);
    assert_eq!(pkg.read_f64("t_f32").unwrap(), vec![1.5, -2.25, 0.0]);
    assert_eq!(pkg.read_bf16_as_f32("t_bf16").unwrap(), vec![1.5, -0.75]);
    assert_eq!(pkg.read_f32("t_bf16").unwrap(), vec![1.5, -0.75]);
    assert_eq!(pkg.read_f64("t_bf16").unwrap(), vec![1.5, -0.75]);
    assert_eq!(pkg.read_f16_as_f32("t_f16").unwrap(), vec![0.5, -3.25]);
    assert_eq!(pkg.read_f32("t_f16").unwrap(), vec![0.5, -3.25]);
    assert_eq!(pkg.read_f64("t_f16").unwrap(), vec![0.5, -3.25]);
    assert_eq!(pkg.read_i32("t_i32").unwrap(), vec![-42, 0, 258_880]);
    assert_eq!(pkg.read_u8("t_u8").unwrap(), vec![0, 127, 128, 255]);

    assert!(matches!(
        pkg.read_f32("t_i32"),
        Err(GoldenError::DTypeMismatch(_))
    ));
    assert!(matches!(
        pkg.read_f64("t_u8"),
        Err(GoldenError::DTypeMismatch(_))
    ));
    assert!(matches!(
        pkg.read_i32("t_f32"),
        Err(GoldenError::DTypeMismatch(_))
    ));
    assert!(matches!(
        pkg.read_u8("t_bf16"),
        Err(GoldenError::DTypeMismatch(_))
    ));
    assert!(matches!(
        pkg.read_bf16_as_f32("t_f16"),
        Err(GoldenError::DTypeMismatch(_))
    ));
    assert!(matches!(
        pkg.read_f16_as_f32("t_bf16"),
        Err(GoldenError::DTypeMismatch(_))
    ));
    assert!(matches!(
        pkg.read_f32("missing"),
        Err(GoldenError::TensorNotFound(_))
    ));
    assert!(matches!(
        pkg.read_f64("missing"),
        Err(GoldenError::TensorNotFound(_))
    ));
    assert!(matches!(
        pkg.read_bf16_as_f32("missing"),
        Err(GoldenError::TensorNotFound(_))
    ));
    assert!(matches!(
        pkg.read_f16_as_f32("missing"),
        Err(GoldenError::TensorNotFound(_))
    ));
    assert!(matches!(
        pkg.read_i32("missing"),
        Err(GoldenError::TensorNotFound(_))
    ));
    assert!(matches!(
        pkg.read_u8("missing"),
        Err(GoldenError::TensorNotFound(_))
    ));
}

#[test]
fn red_control_rejects_tampered_sha256() {
    let dir = TempDir::new("tampered_sha");
    write_all_six_dtypes_package(dir.path());

    let shard_path = dir.path().join("shard0.safetensors");
    let mut bytes = fs::read(&shard_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    fs::write(&shard_path, &bytes).unwrap();

    let err = GoldenPackage::open(dir.path())
        .err()
        .expect("tampered shard must fail");
    assert!(matches!(err, GoldenError::HashMismatch(_)));
}

#[test]
fn red_control_rejects_uppercase_or_short_sha256() {
    let dir = TempDir::new("bad_hex");
    write_all_six_dtypes_package(dir.path());

    let manifest_path = dir.path().join("manifest.json");
    let mut doc: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    let upper = doc["files_sha256"]["shard0.safetensors"]
        .as_str()
        .unwrap()
        .to_uppercase();
    doc["files_sha256"]["shard0.safetensors"] = json!(upper);
    fs::write(&manifest_path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();

    let err = GoldenPackage::open(dir.path())
        .err()
        .expect("uppercase SHA-256 must fail");
    assert!(matches!(err, GoldenError::InvalidManifest(_)));
}

#[test]
fn red_control_rejects_path_traversal_and_symlink_escape() {
    let parent = TempDir::new("traversal_parent");
    let pkg_dir = parent.path().join("pkg");
    fs::create_dir_all(&pkg_dir).unwrap();

    let outside = parent.path().join("outside.safetensors");
    let payload = safetensors::serialize(
        [("x", TensorView::new(StDtype::U8, vec![2], &[1, 2]).unwrap())],
        None,
    )
    .unwrap();
    fs::write(&outside, &payload).unwrap();
    let hash = sha256_hex(&payload);

    let manifest_dotdot = json!({
        "schema_version": 1,
        "repo_id": "warp/test",
        "revision": "r1",
        "files_sha256": {
            "../outside.safetensors": hash
        },
        "tensors": [
            {"name": "x", "file": "../outside.safetensors", "dtype": "U8", "shape": [2]}
        ]
    });
    fs::write(
        pkg_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest_dotdot).unwrap(),
    )
    .unwrap();
    let err = GoldenPackage::open(&pkg_dir)
        .err()
        .expect("../ path must be rejected");
    assert!(matches!(err, GoldenError::PathTraversal(_)));

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, pkg_dir.join("escape.safetensors")).unwrap();
        let manifest_symlink = json!({
            "schema_version": 1,
            "repo_id": "warp/test",
            "revision": "r1",
            "files_sha256": {
                "escape.safetensors": hash
            },
            "tensors": [
                {"name": "x", "file": "escape.safetensors", "dtype": "U8", "shape": [2]}
            ]
        });
        fs::write(
            pkg_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest_symlink).unwrap(),
        )
        .unwrap();
        let sym_err = GoldenPackage::open(&pkg_dir)
            .err()
            .expect("symlink outside package dir must be rejected");
        assert!(matches!(sym_err, GoldenError::PathTraversal(_)));
    }
}

#[test]
fn red_control_rejects_duplicate_tensor_names_and_bad_schema_version() {
    let dir = TempDir::new("dup_tensor");
    write_all_six_dtypes_package(dir.path());

    let manifest_path = dir.path().join("manifest.json");
    let mut doc: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    let first = doc["tensors"][0].clone();
    doc["tensors"].as_array_mut().unwrap().push(first);
    fs::write(&manifest_path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    assert!(matches!(
        GoldenPackage::open(dir.path()),
        Err(GoldenError::InvalidManifest(_))
    ));

    write_all_six_dtypes_package(dir.path());
    let mut doc2: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    doc2["schema_version"] = json!(true);
    fs::write(&manifest_path, serde_json::to_string_pretty(&doc2).unwrap()).unwrap();
    assert!(matches!(
        GoldenPackage::open(dir.path()),
        Err(GoldenError::InvalidManifest(_))
    ));
}

#[test]
fn metrics_match_exact_fp64_formulas_and_reject_nan_inf() {
    let a = [3.0, 4.0];
    let b = [3.0, 4.0];
    assert!((l2_norm(&a).unwrap() - 5.0).abs() < 1e-15);
    assert_eq!(max_abs_err(&a, &b).unwrap(), 0.0);
    assert_eq!(cosine_similarity(&a, &b).unwrap(), 1.0);
    assert_eq!(rel_l2_err(&a, &b).unwrap(), 0.0);
    assert_eq!(kld(&a, &b, &[1, 2]).unwrap(), 0.0);

    // Extreme scale test: max-abs-scaled l2_norm avoids overflow on 1e200.
    let huge = [3e200, 4e200];
    assert!(((l2_norm(&huge).unwrap() / 5e200) - 1.0).abs() < 1e-15);

    // KLD on 2 rows of vocab 3.
    let ref_logits = [1.0, 2.0, 3.0, -1.0, 0.0, 1.0];
    let got_logits = [1.1, 2.0, 2.9, -0.9, 0.0, 1.1];
    let kl_val = kld(&ref_logits, &got_logits, &[2, 3]).unwrap();
    assert!(kl_val > 0.0 && kl_val < 0.02);

    let report = compare_tensors(
        &ref_logits,
        &got_logits,
        &[2, 3],
        &Tolerances {
            max_abs_err: 0.15,
            max_rel_l2_err: 0.1,
            min_cosine_similarity: 0.99,
            max_kld: Some(0.05),
        },
    );
    assert!(report.passed, "unexpected failure: {}", report.error);
    assert!(report.metrics.kld.is_some());

    // Red controls: NaN, Inf, length mismatch.
    assert!(l2_norm(&[1.0, f64::NAN]).is_err());
    assert!(l2_norm(&[1.0, f64::INFINITY]).is_err());
    assert!(max_abs_err(&[1.0], &[1.0, 2.0]).is_err());
    assert!(max_abs_err(&[f64::NAN], &[0.0]).is_err());
    assert!(cosine_similarity(&[1.0, 2.0], &[f64::NEG_INFINITY, 2.0]).is_err());
    assert!(rel_l2_err(&[0.0, 0.0], &[1.0, 0.0]).is_err());
    assert!(kld(&[f64::NAN, 1.0], &[0.0, 1.0], &[1, 2]).is_err());

    let bad_report = compare_tensors(&[1.0, f64::NAN], &[1.0, 2.0], &[2], &Tolerances::default());
    assert!(!bad_report.passed);
    assert!(!bad_report.error.is_empty());
}

#[test]
fn golden_dtype_metadata_and_numel_helpers() {
    let cases = [
        ("F32", StDtype::F32, GoldenDType::F32, 4, true),
        ("F64", StDtype::F64, GoldenDType::F64, 8, true),
        ("BF16", StDtype::BF16, GoldenDType::BF16, 2, true),
        ("F16", StDtype::F16, GoldenDType::F16, 2, true),
        ("I32", StDtype::I32, GoldenDType::I32, 4, false),
        ("U8", StDtype::U8, GoldenDType::U8, 1, false),
    ];
    for (name, st, expected, size, is_float) in cases {
        assert_eq!(GoldenDType::parse(name), Some(expected));
        assert_eq!(GoldenDType::from_safetensors(st), Some(expected));
        assert_eq!(expected.as_str(), name);
        assert_eq!(expected.byte_size(), size);
        assert_eq!(expected.is_float(), is_float);
    }
    assert_eq!(GoldenDType::parse("I64"), None);
    assert_eq!(GoldenDType::from_safetensors(StDtype::I64), None);

    let overflow_entry = warp_golden::GoldenTensorEntry {
        name: "huge".to_owned(),
        file: "s.safetensors".to_owned(),
        dtype: GoldenDType::U8,
        shape: vec![u64::MAX, 2],
    };
    assert!(matches!(
        overflow_entry.numel(),
        Err(GoldenError::Metric(_))
    ));
}

#[test]
fn manifest_open_rejects_missing_corrupt_and_malformed_fields() {
    let dir = TempDir::new("manifest_errors");

    // Non-existent path and regular file path.
    assert!(matches!(
        GoldenPackage::open(dir.path().join("does_not_exist")),
        Err(GoldenError::Io(_))
    ));
    let file_path = dir.path().join("regular_file");
    fs::write(&file_path, b"hello").unwrap();
    assert!(matches!(
        GoldenPackage::open(&file_path),
        Err(GoldenError::Io(_))
    ));

    // Missing manifest.json.
    let empty_dir = dir.path().join("empty");
    fs::create_dir_all(&empty_dir).unwrap();
    assert!(matches!(
        GoldenPackage::open(&empty_dir),
        Err(GoldenError::Io(_))
    ));

    // Write valid shard once for manifest mutation tests.
    let shard = safetensors::serialize(
        [("t", TensorView::new(StDtype::U8, vec![2], &[1, 2]).unwrap())],
        None,
    )
    .unwrap();
    let shard_hash = sha256_hex(&shard);
    fs::write(dir.path().join("s.safetensors"), &shard).unwrap();
    let manifest_path = dir.path().join("manifest.json");

    // Valid manifest with omitted optional metadata.
    let minimal_ok = json!({
        "schema_version": 1,
        "repo_id": "warp/minimal",
        "revision": "r0",
        "files_sha256": { "s.safetensors": shard_hash },
        "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }]
    });
    fs::write(&manifest_path, serde_json::to_string(&minimal_ok).unwrap()).unwrap();
    let pkg = GoldenPackage::open(dir.path()).unwrap();
    assert!(pkg.metadata().is_empty());

    // Malformed JSON and non-object root.
    fs::write(&manifest_path, "{not-valid-json").unwrap();
    assert!(matches!(
        GoldenPackage::open(dir.path()),
        Err(GoldenError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, "[]").unwrap();
    assert!(matches!(
        GoldenPackage::open(dir.path()),
        Err(GoldenError::InvalidManifest(_))
    ));

    // Invalid manifest field mutations -> InvalidManifest.
    let bad_manifests = [
        json!({ "schema_version": 2, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "metadata": [], "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "metadata": { "k": 123 }, "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": [], "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": {}, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": 42 }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": "abcd" }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": "bad" }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [42] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "", "file": "s.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "other.safetensors", "dtype": "U8", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "s.safetensors", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "I64", "shape": [2] }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8" }] }),
        json!({ "schema_version": 1, "repo_id": "r", "revision": "1", "files_sha256": { "s.safetensors": shard_hash }, "tensors": [{ "name": "t", "file": "s.safetensors", "dtype": "U8", "shape": [-1] }] }),
    ];
    for (idx, doc) in bad_manifests.iter().enumerate() {
        fs::write(&manifest_path, serde_json::to_string(doc).unwrap()).unwrap();
        let err = GoldenPackage::open(dir.path()).err().unwrap_or_else(|| {
            panic!("manifest case {idx} should fail");
        });
        assert!(
            matches!(err, GoldenError::InvalidManifest(_)),
            "manifest case {idx} expected InvalidManifest, got {err:?}"
        );
    }

    // Path traversal edge cases: empty, NUL byte, absolute path.
    for bad_rel in ["", "a\0b.safetensors", "/etc/hosts"] {
        let doc = json!({
            "schema_version": 1,
            "repo_id": "r",
            "revision": "1",
            "files_sha256": { bad_rel: shard_hash },
            "tensors": [{ "name": "t", "file": bad_rel, "dtype": "U8", "shape": [2] }]
        });
        fs::write(&manifest_path, serde_json::to_string(&doc).unwrap()).unwrap();
        assert!(matches!(
            GoldenPackage::open(dir.path()),
            Err(GoldenError::PathTraversal(_))
        ));
    }

    // Missing shard file and directory masquerading as shard -> Io.
    for rel in ["missing.safetensors", "empty"] {
        let doc = json!({
            "schema_version": 1,
            "repo_id": "r",
            "revision": "1",
            "files_sha256": { rel: shard_hash },
            "tensors": [{ "name": "t", "file": rel, "dtype": "U8", "shape": [2] }]
        });
        fs::write(&manifest_path, serde_json::to_string(&doc).unwrap()).unwrap();
        assert!(matches!(
            GoldenPackage::open(dir.path()),
            Err(GoldenError::Io(_))
        ));
    }
}

#[test]
fn shard_verification_rejects_corrupt_missing_dtype_and_shape_mismatches() {
    let dir = TempDir::new("shard_errors");
    let manifest_path = dir.path().join("manifest.json");

    // Truncated / corrupt safetensors file whose SHA-256 matches manifest.
    let bad_shard = b"not-valid-safetensors";
    fs::write(dir.path().join("bad.safetensors"), bad_shard).unwrap();
    let bad_doc = json!({
        "schema_version": 1,
        "repo_id": "r",
        "revision": "1",
        "files_sha256": { "bad.safetensors": sha256_hex(bad_shard) },
        "tensors": [{ "name": "t", "file": "bad.safetensors", "dtype": "U8", "shape": [2] }]
    });
    fs::write(&manifest_path, serde_json::to_string(&bad_doc).unwrap()).unwrap();
    assert!(matches!(
        GoldenPackage::open(dir.path()),
        Err(GoldenError::Safetensors(_))
    ));

    // Valid safetensors shard containing F32 [2] tensor "x" and unsupported I64 [1] tensor "y".
    let f32_bytes: Vec<u8> = [1.0_f32, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let i64_bytes = 7_i64.to_le_bytes();
    let shard = safetensors::serialize(
        [
            (
                "x",
                TensorView::new(StDtype::F32, vec![2], &f32_bytes).unwrap(),
            ),
            (
                "y",
                TensorView::new(StDtype::I64, vec![1], &i64_bytes).unwrap(),
            ),
        ],
        None,
    )
    .unwrap();
    let hash = sha256_hex(&shard);
    fs::write(dir.path().join("mix.safetensors"), &shard).unwrap();

    // Missing tensor in shard.
    let missing_tensor = json!({
        "schema_version": 1,
        "repo_id": "r",
        "revision": "1",
        "files_sha256": { "mix.safetensors": hash },
        "tensors": [{ "name": "absent", "file": "mix.safetensors", "dtype": "F32", "shape": [2] }]
    });
    fs::write(
        &manifest_path,
        serde_json::to_string(&missing_tensor).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        GoldenPackage::open(dir.path()),
        Err(GoldenError::Safetensors(_))
    ));

    // Unsupported safetensors dtype (I64 in shard, I32 in manifest).
    let unsupported_st_dtype = json!({
        "schema_version": 1,
        "repo_id": "r",
        "revision": "1",
        "files_sha256": { "mix.safetensors": hash },
        "tensors": [{ "name": "y", "file": "mix.safetensors", "dtype": "I32", "shape": [1] }]
    });
    fs::write(
        &manifest_path,
        serde_json::to_string(&unsupported_st_dtype).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        GoldenPackage::open(dir.path()),
        Err(GoldenError::DTypeMismatch(_))
    ));

    // Manifest dtype disagrees with shard dtype (F32 in shard, F64 in manifest).
    let wrong_dtype = json!({
        "schema_version": 1,
        "repo_id": "r",
        "revision": "1",
        "files_sha256": { "mix.safetensors": hash },
        "tensors": [{ "name": "x", "file": "mix.safetensors", "dtype": "F64", "shape": [2] }]
    });
    fs::write(&manifest_path, serde_json::to_string(&wrong_dtype).unwrap()).unwrap();
    assert!(matches!(
        GoldenPackage::open(dir.path()),
        Err(GoldenError::DTypeMismatch(_))
    ));

    // Manifest rank/shape disagrees with shard shape ([2] in shard, [1, 2] in manifest).
    let wrong_shape = json!({
        "schema_version": 1,
        "repo_id": "r",
        "revision": "1",
        "files_sha256": { "mix.safetensors": hash },
        "tensors": [{ "name": "x", "file": "mix.safetensors", "dtype": "F32", "shape": [1, 2] }]
    });
    fs::write(&manifest_path, serde_json::to_string(&wrong_shape).unwrap()).unwrap();
    assert!(matches!(
        GoldenPackage::open(dir.path()),
        Err(GoldenError::ShapeMismatch(_))
    ));
}

#[test]
fn metrics_edge_cases_overflows_and_tolerance_failures() {
    // Empty and zero-vector edge cases.
    assert_eq!(l2_norm(&[]).unwrap(), 0.0);
    assert_eq!(l2_norm(&[0.0, 0.0]).unwrap(), 0.0);
    assert_eq!(max_abs_err(&[], &[]).unwrap(), 0.0);
    assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]).unwrap(), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[0.0, 0.0]).unwrap(), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).unwrap(), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]).unwrap(), -1.0);
    assert_eq!(rel_l2_err(&[0.0, 0.0], &[0.0, 0.0]).unwrap(), 0.0);
    assert!((rel_l2_err(&[3.0, 4.0], &[3.0, 5.0]).unwrap() - 0.2).abs() < 1e-15);

    // Overflow & error branches in metric primitives.
    assert!(l2_norm(&[f64::MAX, f64::MAX]).is_err());
    assert!(max_abs_err(&[1.0], &[f64::INFINITY]).is_err());
    assert!(max_abs_err(&[f64::MAX], &[-f64::MAX]).is_err());
    assert!(cosine_similarity(&[1.0], &[1.0, 2.0]).is_err());
    assert!(rel_l2_err(&[1.0], &[1.0, 2.0]).is_err());
    assert!(rel_l2_err(&[f64::MAX], &[-f64::MAX]).is_err());
    assert!(rel_l2_err(&[f64::MIN_POSITIVE], &[f64::MAX]).is_err());

    // KLD error branches: size mismatch, empty shape, vocab=0, shape overflow, total=0,
    // shape mismatch, non-finite got, log probability overflow.
    assert!(kld(&[1.0], &[1.0, 2.0], &[1, 1]).is_err());
    assert!(kld(&[1.0], &[1.0], &[]).is_err());
    assert!(kld(&[], &[], &[1, 0]).is_err());
    assert!(kld(&[1.0], &[1.0], &[u64::MAX, 2]).is_err());
    assert!(kld(&[], &[], &[0, 2]).is_err());
    assert!(kld(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], &[2, 2]).is_err());
    assert!(kld(&[0.0, 1.0], &[0.0, f64::INFINITY], &[1, 2]).is_err());
    assert!(kld(&[0.0, 1.0], &[f64::MAX, -f64::MAX], &[1, 2]).is_err());

    // compare_tensors invalid tolerances.
    for bad_tol in [
        Tolerances {
            max_abs_err: -1.0,
            ..Tolerances::default()
        },
        Tolerances {
            max_abs_err: f64::NAN,
            ..Tolerances::default()
        },
        Tolerances {
            max_rel_l2_err: -0.1,
            ..Tolerances::default()
        },
        Tolerances {
            min_cosine_similarity: f64::NAN,
            ..Tolerances::default()
        },
        Tolerances {
            max_kld: Some(-0.1),
            ..Tolerances::default()
        },
        Tolerances {
            max_kld: Some(f64::INFINITY),
            ..Tolerances::default()
        },
    ] {
        let rep = compare_tensors(&[1.0], &[1.0], &[1], &bad_tol);
        assert!(!rep.passed);
        assert!(rep.error.contains("invalid tolerance"));
    }

    // compare_tensors input validation & numerical error paths.
    assert!(!compare_tensors(&[1.0], &[1.0, 2.0], &[1], &Tolerances::default()).passed);
    assert!(!compare_tensors(&[1.0], &[1.0], &[u64::MAX, 2], &Tolerances::default()).passed);
    assert!(!compare_tensors(&[1.0, 2.0], &[1.0, 2.0], &[3], &Tolerances::default()).passed);
    assert!(!compare_tensors(&[1.0], &[f64::NAN], &[1], &Tolerances::default()).passed);
    assert!(!compare_tensors(&[f64::MAX], &[-f64::MAX], &[1], &Tolerances::default()).passed);
    assert!(!compare_tensors(&[0.0, 0.0], &[1.0, 0.0], &[2], &Tolerances::default()).passed);
    let scalar_kld = compare_tensors(
        &[1.0],
        &[1.0],
        &[],
        &Tolerances {
            max_kld: Some(0.1),
            ..Tolerances::default()
        },
    );
    assert!(!scalar_kld.passed);
    assert!(scalar_kld.error.contains("non-empty shape"));

    // compare_tensors threshold failures across all 4 metrics simultaneously.
    let fail_all = compare_tensors(
        &[1.0, 0.0, 0.0],
        &[0.0, 0.0, 10.0],
        &[1, 3],
        &Tolerances {
            max_abs_err: 0.01,
            max_rel_l2_err: 0.01,
            min_cosine_similarity: 0.99,
            max_kld: Some(0.01),
        },
    );
    assert!(!fail_all.passed);
    assert!(fail_all.error.contains("max_abs_err"));
    assert!(fail_all.error.contains("rel_l2_err"));
    assert!(fail_all.error.contains("cosine_similarity"));
    assert!(fail_all.error.contains("kld"));
}
