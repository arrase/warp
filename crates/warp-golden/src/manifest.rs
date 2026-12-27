use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

const GOLDEN_SCHEMA_VERSION: i64 = 1;
const SHA256_HEX_LEN: usize = 64;

#[derive(Debug, Error)]
pub enum GoldenError {
    #[error("I/O error: {0}")]
    Io(String),

    #[error("manifest error: {0}")]
    InvalidManifest(String),

    #[error("path traversal rejected: {0}")]
    PathTraversal(String),

    #[error("SHA-256 verification failed: {0}")]
    HashMismatch(String),

    #[error("safetensors error: {0}")]
    Safetensors(String),

    #[error("tensor not found in golden package: '{0}'")]
    TensorNotFound(String),

    #[error("dtype mismatch: {0}")]
    DTypeMismatch(String),

    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),

    #[error("metric error: {0}")]
    Metric(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GoldenDType {
    F32,
    F64,
    BF16,
    F16,
    I32,
    U8,
}

impl GoldenDType {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "F32" => Some(Self::F32),
            "F64" => Some(Self::F64),
            "BF16" => Some(Self::BF16),
            "F16" => Some(Self::F16),
            "I32" => Some(Self::I32),
            "U8" => Some(Self::U8),
            _ => None,
        }
    }

    pub fn from_safetensors(dtype: StDtype) -> Option<Self> {
        match dtype {
            StDtype::F32 => Some(Self::F32),
            StDtype::F64 => Some(Self::F64),
            StDtype::BF16 => Some(Self::BF16),
            StDtype::F16 => Some(Self::F16),
            StDtype::I32 => Some(Self::I32),
            StDtype::U8 => Some(Self::U8),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::I32 => "I32",
            Self::U8 => "U8",
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::F64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::BF16 | Self::F16 => 2,
            Self::U8 => 1,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64 | Self::BF16 | Self::F16)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoldenTensorEntry {
    pub name: String,
    pub file: String,
    pub dtype: GoldenDType,
    pub shape: Vec<u64>,
}

impl GoldenTensorEntry {
    pub fn numel(&self) -> Result<u64, GoldenError> {
        checked_shape_numel(&self.shape)
    }
}

pub(crate) fn checked_shape_numel(shape: &[u64]) -> Result<u64, GoldenError> {
    let mut total = 1u64;
    for &dim in shape {
        total = total
            .checked_mul(dim)
            .ok_or_else(|| GoldenError::Metric("shape element count overflow".to_owned()))?;
    }
    Ok(total)
}

fn is_valid_sha256_hex(hex: &str) -> bool {
    hex.len() == SHA256_HEX_LEN
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(SHA256_HEX_LEN);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn resolve_package_file(root_canon: &Path, rel_name: &str) -> Result<PathBuf, GoldenError> {
    if rel_name.is_empty() || rel_name.contains('\0') {
        return Err(GoldenError::PathTraversal(format!(
            "empty or NUL filename in manifest: '{rel_name}'"
        )));
    }
    let rel_path = Path::new(rel_name);
    if rel_path.is_absolute() {
        return Err(GoldenError::PathTraversal(format!(
            "absolute path not allowed in manifest: '{rel_name}'"
        )));
    }
    for component in rel_path.components() {
        if matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(GoldenError::PathTraversal(format!(
                "manifest file path escapes package directory: '{rel_name}'"
            )));
        }
    }

    let joined = root_canon.join(rel_path);
    let candidate = fs::canonicalize(&joined).map_err(|err| {
        GoldenError::Io(format!(
            "failed to resolve manifest file '{rel_name}': {err}"
        ))
    })?;
    if !candidate.starts_with(root_canon) {
        return Err(GoldenError::PathTraversal(format!(
            "manifest file path escapes package directory: '{rel_name}'"
        )));
    }
    if !candidate.is_file() {
        return Err(GoldenError::Io(format!(
            "manifest file is not a regular file: '{rel_name}'"
        )));
    }
    Ok(candidate)
}

fn parse_required_nonempty_str(
    obj: &serde_json::Map<String, Value>,
    field: &str,
) -> Result<String, GoldenError> {
    match obj.get(field).and_then(Value::as_str) {
        Some(val) if !val.is_empty() => Ok(val.to_owned()),
        _ => Err(GoldenError::InvalidManifest(format!(
            "manifest {field} must be a non-empty string"
        ))),
    }
}

fn parse_optional_metadata(
    obj: &serde_json::Map<String, Value>,
) -> Result<BTreeMap<String, String>, GoldenError> {
    let Some(raw_meta) = obj.get("metadata") else {
        return Ok(BTreeMap::new());
    };
    let meta_obj = raw_meta.as_object().ok_or_else(|| {
        GoldenError::InvalidManifest("manifest metadata must be a JSON object".to_owned())
    })?;
    let mut out = BTreeMap::new();
    for (k, v) in meta_obj {
        let s = v.as_str().ok_or_else(|| {
            GoldenError::InvalidManifest(format!(
                "manifest metadata value for '{k}' must be a string"
            ))
        })?;
        out.insert(k.clone(), s.to_owned());
    }
    Ok(out)
}

struct VerifiedManifestFiles {
    hashes: BTreeMap<String, String>,
    bytes: HashMap<String, Vec<u8>>,
}

fn verify_manifest_files(
    root_canon: &Path,
    hashes_obj: &serde_json::Map<String, Value>,
) -> Result<VerifiedManifestFiles, GoldenError> {
    if hashes_obj.is_empty() {
        return Err(GoldenError::InvalidManifest(
            "manifest files_sha256 must be a non-empty object".to_owned(),
        ));
    }

    let mut verified_hashes = BTreeMap::new();
    let mut verified_bytes = HashMap::new();
    for (rel_name, expected_val) in hashes_obj {
        let expected_hex = expected_val.as_str().ok_or_else(|| {
            GoldenError::InvalidManifest(format!("invalid SHA-256 value for '{rel_name}'"))
        })?;
        if !is_valid_sha256_hex(expected_hex) {
            return Err(GoldenError::InvalidManifest(format!(
                "SHA-256 digest for '{rel_name}' must be 64 lowercase hex characters"
            )));
        }

        let resolved = resolve_package_file(root_canon, rel_name)?;
        let file_bytes = fs::read(&resolved).map_err(|err| {
            GoldenError::Io(format!("failed to read manifest file '{rel_name}': {err}"))
        })?;
        let actual_hex = sha256_hex(&file_bytes);
        if actual_hex != expected_hex {
            return Err(GoldenError::HashMismatch(format!(
                "SHA-256 mismatch for '{rel_name}': expected {expected_hex}, got {actual_hex}"
            )));
        }

        verified_hashes.insert(rel_name.clone(), expected_hex.to_owned());
        verified_bytes.insert(rel_name.clone(), file_bytes);
    }

    Ok(VerifiedManifestFiles {
        hashes: verified_hashes,
        bytes: verified_bytes,
    })
}

fn parse_shape_array(raw_shape: &[Value], name: &str) -> Result<Vec<u64>, GoldenError> {
    let mut shape = Vec::with_capacity(raw_shape.len());
    for dim_val in raw_shape {
        let dim = dim_val.as_u64().ok_or_else(|| {
            GoldenError::InvalidManifest(format!("invalid shape dimension for tensor '{name}'"))
        })?;
        shape.push(dim);
    }
    Ok(shape)
}

fn parse_manifest_tensor(
    raw_entry: &Value,
    verified_hashes: &BTreeMap<String, String>,
    seen_names: &mut HashSet<String>,
) -> Result<GoldenTensorEntry, GoldenError> {
    let entry_obj = raw_entry.as_object().ok_or_else(|| {
        GoldenError::InvalidManifest("manifest tensors entry is not an object".to_owned())
    })?;

    let name = match entry_obj.get("name").and_then(Value::as_str) {
        Some(s) if !s.is_empty() => s.to_owned(),
        _ => {
            return Err(GoldenError::InvalidManifest(
                "manifest tensors entry has missing or invalid 'name'".to_owned(),
            ));
        }
    };
    if !seen_names.insert(name.clone()) {
        return Err(GoldenError::InvalidManifest(format!(
            "duplicate tensor in manifest: '{name}'"
        )));
    }

    let rel_file = entry_obj
        .get("file")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            GoldenError::InvalidManifest(format!(
                "manifest tensors entry '{name}' has missing or invalid 'file'"
            ))
        })?
        .to_owned();
    if !verified_hashes.contains_key(&rel_file) {
        return Err(GoldenError::InvalidManifest(format!(
            "tensor '{name}' references file absent from files_sha256: '{rel_file}'"
        )));
    }

    let dtype_str = entry_obj
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            GoldenError::InvalidManifest(format!(
                "manifest tensors entry '{name}' has missing or invalid 'dtype'"
            ))
        })?;
    let dtype = GoldenDType::parse(dtype_str).ok_or_else(|| {
        GoldenError::InvalidManifest(format!(
            "unsupported dtype '{dtype_str}' for tensor '{name}'"
        ))
    })?;

    let shape_arr = entry_obj
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            GoldenError::InvalidManifest(format!(
                "manifest tensors entry '{name}' has missing or invalid 'shape'"
            ))
        })?;
    let shape = parse_shape_array(shape_arr, &name)?;

    Ok(GoldenTensorEntry {
        name,
        file: rel_file,
        dtype,
        shape,
    })
}

fn verify_shard_entries(
    rel_file: &str,
    shard_bytes: &[u8],
    entries: &[&GoldenTensorEntry],
) -> Result<(), GoldenError> {
    let st = SafeTensors::deserialize(shard_bytes).map_err(|err| {
        GoldenError::Safetensors(format!(
            "failed to deserialize safetensors shard '{rel_file}': {err}"
        ))
    })?;

    for entry in entries {
        let view = st.tensor(&entry.name).map_err(|_| {
            GoldenError::Safetensors(format!(
                "tensor '{}' missing from safetensors file '{rel_file}'",
                entry.name
            ))
        })?;

        let actual_dtype = GoldenDType::from_safetensors(view.dtype()).ok_or_else(|| {
            GoldenError::DTypeMismatch(format!(
                "unsupported safetensors dtype {:?} for tensor '{}'",
                view.dtype(),
                entry.name
            ))
        })?;
        if actual_dtype != entry.dtype {
            return Err(GoldenError::DTypeMismatch(format!(
                "dtype mismatch for tensor '{}': manifest={}, file={}",
                entry.name,
                entry.dtype.as_str(),
                actual_dtype.as_str()
            )));
        }

        let actual_shape: Vec<u64> = view.shape().iter().map(|&d| d as u64).collect();
        if actual_shape != entry.shape {
            return Err(GoldenError::ShapeMismatch(format!(
                "shape mismatch for tensor '{}': manifest={:?}, file={:?}",
                entry.name, entry.shape, actual_shape
            )));
        }

        let numel = entry.numel()?;
        let expected_bytes = numel
            .checked_mul(entry.dtype.byte_size() as u64)
            .ok_or_else(|| {
                GoldenError::Safetensors(format!(
                    "byte length overflow for tensor '{}'",
                    entry.name
                ))
            })?;
        if view.data().len() as u64 != expected_bytes {
            return Err(GoldenError::Safetensors(format!(
                "byte length mismatch for tensor '{}': expected {expected_bytes}, got {}",
                entry.name,
                view.data().len()
            )));
        }
    }
    Ok(())
}

pub struct GoldenPackage {
    repo_id: String,
    revision: String,
    files_sha256: BTreeMap<String, String>,
    metadata: BTreeMap<String, String>,
    tensors: Vec<GoldenTensorEntry>,
    tensor_index: HashMap<String, usize>,
    shards: HashMap<String, Vec<u8>>,
}

impl GoldenPackage {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, GoldenError> {
        let dir_ref = dir.as_ref();
        let root_canon = fs::canonicalize(dir_ref).map_err(|err| {
            GoldenError::Io(format!(
                "golden package directory does not exist '{}': {err}",
                dir_ref.display()
            ))
        })?;
        if !root_canon.is_dir() {
            return Err(GoldenError::Io(format!(
                "golden package path is not a directory: '{}'",
                dir_ref.display()
            )));
        }

        let manifest_path = root_canon.join("manifest.json");
        let manifest_raw = fs::read_to_string(&manifest_path).map_err(|err| {
            GoldenError::Io(format!(
                "missing or unreadable manifest.json in '{}': {err}",
                root_canon.display()
            ))
        })?;
        let manifest_val: Value = serde_json::from_str(&manifest_raw).map_err(|err| {
            GoldenError::InvalidManifest(format!(
                "malformed manifest.json in '{}': {err}",
                root_canon.display()
            ))
        })?;
        let manifest_obj = manifest_val.as_object().ok_or_else(|| {
            GoldenError::InvalidManifest("manifest.json root must be a JSON object".to_owned())
        })?;

        match manifest_obj.get("schema_version") {
            Some(Value::Number(num)) if num.as_i64() == Some(GOLDEN_SCHEMA_VERSION) => {}
            _ => {
                return Err(GoldenError::InvalidManifest(
                    "manifest schema_version must be 1".to_owned(),
                ));
            }
        }

        let repo_id = parse_required_nonempty_str(manifest_obj, "repo_id")?;
        let revision = parse_required_nonempty_str(manifest_obj, "revision")?;
        let metadata = parse_optional_metadata(manifest_obj)?;

        let hashes_obj = manifest_obj
            .get("files_sha256")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                GoldenError::InvalidManifest(
                    "manifest files_sha256 must be a non-empty object".to_owned(),
                )
            })?;
        let VerifiedManifestFiles {
            hashes: files_sha256,
            bytes: mut verified_files,
        } = verify_manifest_files(&root_canon, hashes_obj)?;

        let tensors_arr = manifest_obj
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                GoldenError::InvalidManifest(
                    "manifest tensors must be a non-empty array".to_owned(),
                )
            })?;
        if tensors_arr.is_empty() {
            return Err(GoldenError::InvalidManifest(
                "manifest tensors must be a non-empty array".to_owned(),
            ));
        }

        let mut seen_names = HashSet::with_capacity(tensors_arr.len());
        let mut tensors = Vec::with_capacity(tensors_arr.len());
        let mut tensor_index = HashMap::with_capacity(tensors_arr.len());
        for raw_entry in tensors_arr {
            let entry = parse_manifest_tensor(raw_entry, &files_sha256, &mut seen_names)?;
            tensor_index.insert(entry.name.clone(), tensors.len());
            tensors.push(entry);
        }

        let mut entries_by_file: HashMap<&str, Vec<&GoldenTensorEntry>> = HashMap::new();
        for entry in &tensors {
            entries_by_file
                .entry(entry.file.as_str())
                .or_default()
                .push(entry);
        }

        let mut shards = HashMap::with_capacity(entries_by_file.len());
        for (rel_file, file_entries) in entries_by_file {
            let bytes = verified_files.remove(rel_file).ok_or_else(|| {
                GoldenError::InvalidManifest(format!(
                    "shard '{rel_file}' missing from verified files"
                ))
            })?;
            verify_shard_entries(rel_file, &bytes, &file_entries)?;
            shards.insert(rel_file.to_owned(), bytes);
        }

        Ok(Self {
            repo_id,
            revision,
            files_sha256,
            metadata,
            tensors,
            tensor_index,
            shards,
        })
    }

    pub fn repo_id(&self) -> &str {
        &self.repo_id
    }

    pub fn revision(&self) -> &str {
        &self.revision
    }

    pub fn files_sha256(&self) -> &BTreeMap<String, String> {
        &self.files_sha256
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn tensors(&self) -> &[GoldenTensorEntry] {
        &self.tensors
    }

    pub fn find_tensor(&self, name: &str) -> Option<&GoldenTensorEntry> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    fn tensor_raw_bytes(&self, name: &str) -> Result<(&GoldenTensorEntry, Vec<u8>), GoldenError> {
        let entry = self
            .find_tensor(name)
            .ok_or_else(|| GoldenError::TensorNotFound(name.to_owned()))?;
        let shard_bytes = &self.shards[&entry.file];
        let st = SafeTensors::deserialize(shard_bytes).map_err(|err| {
            GoldenError::Safetensors(format!(
                "failed to deserialize safetensors shard '{}': {err}",
                entry.file
            ))
        })?;
        let view = st
            .tensor(name)
            .map_err(|_| GoldenError::TensorNotFound(name.to_owned()))?;
        Ok((entry, view.data().to_vec()))
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, GoldenError> {
        let (entry, raw) = self.tensor_raw_bytes(name)?;
        if !entry.dtype.is_float() {
            return Err(GoldenError::DTypeMismatch(format!(
                "cannot decode non-float tensor '{name}' (dtype {}) as F32",
                entry.dtype.as_str()
            )));
        }
        match entry.dtype {
            GoldenDType::F32 => decode_chunks(&raw, 4, name, |b| {
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            }),
            GoldenDType::BF16 => decode_chunks(&raw, 2, name, |b| {
                bf16::from_le_bytes([b[0], b[1]]).to_f32()
            }),
            GoldenDType::F16 => {
                decode_chunks(&raw, 2, name, |b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            }
            GoldenDType::F64 => decode_chunks(&raw, 8, name, |b| {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
            }),
            GoldenDType::I32 | GoldenDType::U8 => unreachable!(),
        }
    }

    pub fn read_f64(&self, name: &str) -> Result<Vec<f64>, GoldenError> {
        let (entry, raw) = self.tensor_raw_bytes(name)?;
        if !entry.dtype.is_float() {
            return Err(GoldenError::DTypeMismatch(format!(
                "cannot decode non-float tensor '{name}' (dtype {}) as F64",
                entry.dtype.as_str()
            )));
        }
        match entry.dtype {
            GoldenDType::F64 => decode_chunks(&raw, 8, name, |b| {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            }),
            GoldenDType::F32 => decode_chunks(&raw, 4, name, |b| {
                f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }),
            GoldenDType::BF16 => decode_chunks(&raw, 2, name, |b| {
                bf16::from_le_bytes([b[0], b[1]]).to_f64()
            }),
            GoldenDType::F16 => {
                decode_chunks(&raw, 2, name, |b| f16::from_le_bytes([b[0], b[1]]).to_f64())
            }
            GoldenDType::I32 | GoldenDType::U8 => unreachable!(),
        }
    }

    pub fn read_bf16_as_f32(&self, name: &str) -> Result<Vec<f32>, GoldenError> {
        let (entry, raw) = self.tensor_raw_bytes(name)?;
        if entry.dtype != GoldenDType::BF16 {
            return Err(GoldenError::DTypeMismatch(format!(
                "cannot decode non-BF16 tensor '{name}' (dtype {}) as BF16",
                entry.dtype.as_str()
            )));
        }
        decode_chunks(&raw, 2, name, |b| {
            bf16::from_le_bytes([b[0], b[1]]).to_f32()
        })
    }

    pub fn read_f16_as_f32(&self, name: &str) -> Result<Vec<f32>, GoldenError> {
        let (entry, raw) = self.tensor_raw_bytes(name)?;
        if entry.dtype != GoldenDType::F16 {
            return Err(GoldenError::DTypeMismatch(format!(
                "cannot decode non-F16 tensor '{name}' (dtype {}) as F16",
                entry.dtype.as_str()
            )));
        }
        decode_chunks(&raw, 2, name, |b| f16::from_le_bytes([b[0], b[1]]).to_f32())
    }

    pub fn read_i32(&self, name: &str) -> Result<Vec<i32>, GoldenError> {
        let (entry, raw) = self.tensor_raw_bytes(name)?;
        if entry.dtype != GoldenDType::I32 {
            return Err(GoldenError::DTypeMismatch(format!(
                "cannot decode non-I32 tensor '{name}' (dtype {}) as I32",
                entry.dtype.as_str()
            )));
        }
        decode_chunks(&raw, 4, name, |b| {
            i32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    }

    pub fn read_u8(&self, name: &str) -> Result<Vec<u8>, GoldenError> {
        let (entry, raw) = self.tensor_raw_bytes(name)?;
        if entry.dtype != GoldenDType::U8 {
            return Err(GoldenError::DTypeMismatch(format!(
                "cannot decode non-U8 tensor '{name}' (dtype {}) as U8",
                entry.dtype.as_str()
            )));
        }
        Ok(raw)
    }
}

fn decode_chunks<T>(
    raw: &[u8],
    stride: usize,
    name: &str,
    decode: impl Fn(&[u8]) -> T,
) -> Result<Vec<T>, GoldenError> {
    let chunks = raw.chunks_exact(stride);
    if !chunks.remainder().is_empty() {
        return Err(GoldenError::Safetensors(format!(
            "tensor '{name}' byte length {} is not a multiple of {stride}",
            raw.len()
        )));
    }
    Ok(chunks.map(decode).collect())
}
