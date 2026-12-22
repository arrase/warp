use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn resolve_build_dir() -> PathBuf {
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.join("../..");
    if let Some(dir) = env::var_os("WARP_BUILD_DIR")
        && !dir.is_empty()
    {
        let path = PathBuf::from(&dir);
        if path.is_relative() && !path.exists() {
            return workspace_root.join(path);
        }
        return path;
    }
    workspace_root.join("build")
}

fn emit_archive(path: &Path, search_dirs: &mut HashSet<PathBuf>) {
    assert!(
        path.is_file(),
        "warp-ffi: missing static archive referenced in manifest: {}",
        path.display()
    );
    println!("cargo::rerun-if-changed={}", path.display());

    let dir = path
        .parent()
        .expect("static archive path must have a parent directory")
        .to_path_buf();
    if search_dirs.insert(dir.clone()) {
        println!("cargo::rustc-link-search=native={}", dir.display());
    }

    let file_name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .expect("static archive filename must be valid UTF-8");
    println!("cargo::rustc-link-lib=static:-bundle,+verbatim={file_name}");
}

fn main() {
    println!("cargo::rerun-if-env-changed=WARP_BUILD_DIR");

    let build_dir = resolve_build_dir();
    let manifest_path = build_dir.join("warp_core_link_manifest.txt");
    println!("cargo::rerun-if-changed={}", manifest_path.display());

    let manifest = fs::read_to_string(&manifest_path).unwrap_or_else(|err| {
        panic!(
            "warp-ffi: failed to read link manifest {} (build CMake first or set WARP_BUILD_DIR): {err}",
            manifest_path.display()
        )
    });

    let mut search_dirs = HashSet::new();
    for (idx, raw_line) in manifest.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            panic!(
                "warp-ffi: malformed manifest entry at {}:{}",
                manifest_path.display(),
                idx + 1
            );
        };
        let key = key.trim();
        let value = value.trim();
        match key {
            "archive" | "cpu_only_archive" | "cuda_static" => {
                emit_archive(Path::new(value), &mut search_dirs);
            }
            "system_lib" => {
                println!("cargo::rustc-link-lib=dylib={value}");
            }
            other => {
                panic!(
                    "warp-ffi: unknown manifest key `{other}` at {}:{}",
                    manifest_path.display(),
                    idx + 1
                );
            }
        }
    }
}
