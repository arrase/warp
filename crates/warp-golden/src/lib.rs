#![forbid(unsafe_code)]

mod manifest;
mod metrics;

pub use manifest::{GoldenDType, GoldenError, GoldenPackage, GoldenTensorEntry};
pub use metrics::{
    CompareMetrics, CompareReport, Tolerances, compare_tensors, cosine_similarity, kld, l2_norm,
    max_abs_err, rel_l2_err,
};
