"""Golden reference package generator and verifier for WarpInfer."""

from warp_golden.package import (
    ALLOWED_DTYPES,
    MANIFEST_FILENAME,
    SCHEMA_VERSION,
    TENSORS_FILENAME,
    GoldenError,
    build_synthetic_tensors,
    extract_qat_package,
    generate_synthetic_package,
    sha256_file,
    verify_package,
    write_package,
)

__all__ = [
    "ALLOWED_DTYPES",
    "MANIFEST_FILENAME",
    "SCHEMA_VERSION",
    "TENSORS_FILENAME",
    "GoldenError",
    "build_synthetic_tensors",
    "extract_qat_package",
    "generate_synthetic_package",
    "sha256_file",
    "verify_package",
    "write_package",
]
