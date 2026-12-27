use crate::manifest::{GoldenError, checked_shape_numel};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerances {
    pub max_abs_err: f64,
    pub max_rel_l2_err: f64,
    pub min_cosine_similarity: f64,
    pub max_kld: Option<f64>,
}

impl Default for Tolerances {
    fn default() -> Self {
        Self {
            max_abs_err: 0.0,
            max_rel_l2_err: 0.0,
            min_cosine_similarity: 1.0,
            max_kld: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CompareMetrics {
    pub ref_l2_norm: f64,
    pub got_l2_norm: f64,
    pub max_abs_err: f64,
    pub rel_l2_err: f64,
    pub cosine_similarity: f64,
    pub kld: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompareReport {
    pub metrics: CompareMetrics,
    pub passed: bool,
    pub error: String,
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

pub fn l2_norm(x: &[f64]) -> Result<f64, GoldenError> {
    let mut max_abs = 0.0_f64;
    for &v in x {
        if !v.is_finite() {
            return Err(GoldenError::Metric(
                "l2_norm input contains non-finite value (NaN or Inf)".to_owned(),
            ));
        }
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0.0 {
        return Ok(0.0);
    }

    let mut sum_sq = 0.0_f64;
    for &v in x {
        let scaled = v / max_abs;
        sum_sq += scaled * scaled;
    }
    let norm = max_abs * sum_sq.sqrt();
    if !norm.is_finite() {
        return Err(GoldenError::Metric(
            "l2_norm overflowed to non-finite value".to_owned(),
        ));
    }
    Ok(norm)
}

pub fn max_abs_err(reference: &[f64], got: &[f64]) -> Result<f64, GoldenError> {
    if reference.len() != got.len() {
        return Err(GoldenError::Metric(
            "max_abs_err size mismatch between ref and got".to_owned(),
        ));
    }
    let mut max_err = 0.0_f64;
    for (&r, &g) in reference.iter().zip(got.iter()) {
        if !r.is_finite() || !g.is_finite() {
            return Err(GoldenError::Metric(
                "max_abs_err input contains non-finite value (NaN or Inf)".to_owned(),
            ));
        }
        let diff = (g - r).abs();
        if !diff.is_finite() {
            return Err(GoldenError::Metric(
                "max_abs_err difference overflowed to non-finite value".to_owned(),
            ));
        }
        max_err = max_err.max(diff);
    }
    Ok(max_err)
}

fn compute_pair_norms(op: &str, reference: &[f64], got: &[f64]) -> Result<(f64, f64), GoldenError> {
    if reference.len() != got.len() {
        return Err(GoldenError::Metric(format!(
            "{op} size mismatch between ref and got"
        )));
    }
    let norm_ref = l2_norm(reference).map_err(|err| GoldenError::Metric(format!("{op}: {err}")))?;
    let norm_got = l2_norm(got).map_err(|err| GoldenError::Metric(format!("{op}: {err}")))?;
    Ok((norm_ref, norm_got))
}

fn cosine_from_norms(reference: &[f64], got: &[f64], nr: f64, ng: f64) -> Result<f64, GoldenError> {
    // Fast-path exact elementwise equality to avoid 1-ULP rounding below 1.0.
    if reference == got {
        return Ok(1.0);
    }
    if nr == 0.0 || ng == 0.0 {
        return Ok(0.0);
    }

    let mut dot = 0.0_f64;
    for (&r, &g) in reference.iter().zip(got.iter()) {
        dot += (r / nr) * (g / ng);
    }
    if !dot.is_finite() {
        return Err(GoldenError::Metric(
            "cosine_similarity produced non-finite value".to_owned(),
        ));
    }
    Ok(dot.clamp(-1.0, 1.0))
}

fn rel_l2_from_norms(reference: &[f64], got: &[f64], nr: f64, ng: f64) -> Result<f64, GoldenError> {
    if nr == 0.0 {
        if ng == 0.0 {
            return Ok(0.0);
        }
        return Err(GoldenError::Metric(
            "rel_l2_err undefined: ||ref||_2 == 0 while ||got||_2 > 0".to_owned(),
        ));
    }

    let mut max_diff = 0.0_f64;
    for (&r, &g) in reference.iter().zip(got.iter()) {
        let diff = (g - r).abs();
        if !diff.is_finite() {
            return Err(GoldenError::Metric(
                "rel_l2_err difference overflowed to non-finite value".to_owned(),
            ));
        }
        max_diff = max_diff.max(diff);
    }
    if max_diff == 0.0 {
        return Ok(0.0);
    }

    let mut sum_sq = 0.0_f64;
    for (&r, &g) in reference.iter().zip(got.iter()) {
        let scaled = (g - r) / max_diff;
        sum_sq += scaled * scaled;
    }
    let diff_norm = max_diff * sum_sq.sqrt();
    let rel = diff_norm / nr;
    if !rel.is_finite() {
        return Err(GoldenError::Metric(
            "rel_l2_err produced non-finite value".to_owned(),
        ));
    }
    Ok(rel)
}

pub fn cosine_similarity(reference: &[f64], got: &[f64]) -> Result<f64, GoldenError> {
    let (nr, ng) = compute_pair_norms("cosine_similarity", reference, got)?;
    cosine_from_norms(reference, got, nr, ng)
}

pub fn rel_l2_err(reference: &[f64], got: &[f64]) -> Result<f64, GoldenError> {
    let (nr, ng) = compute_pair_norms("rel_l2_err", reference, got)?;
    rel_l2_from_norms(reference, got, nr, ng)
}

fn compute_row_log_softmax(logits: &[f64]) -> (f64, f64) {
    let mut max_val = logits[0];
    for &v in &logits[1..] {
        if v > max_val {
            max_val = v;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        sum_exp += (v - max_val).exp();
    }
    (max_val, sum_exp.ln())
}

fn kld_row(ref_row: &[f64], got_row: &[f64]) -> Result<f64, GoldenError> {
    let (r_max, r_log_z) = compute_row_log_softmax(ref_row);
    let (g_max, g_log_z) = compute_row_log_softmax(got_row);
    if !r_log_z.is_finite() || !g_log_z.is_finite() {
        return Err(GoldenError::Metric(
            "kld log_softmax produced non-finite value".to_owned(),
        ));
    }

    let mut row_kl = 0.0_f64;
    for (&r, &g) in ref_row.iter().zip(got_row.iter()) {
        let log_p = (r - r_max) - r_log_z;
        let log_q = (g - g_max) - g_log_z;
        if !log_p.is_finite() || !log_q.is_finite() {
            return Err(GoldenError::Metric(
                "kld log probability overflowed to non-finite value".to_owned(),
            ));
        }
        let p = log_p.exp();
        if p > 0.0 {
            row_kl += p * (log_p - log_q);
        }
    }
    if !row_kl.is_finite() {
        return Err(GoldenError::Metric(
            "kld row accumulation produced non-finite value".to_owned(),
        ));
    }
    Ok(row_kl)
}

pub fn kld(reference: &[f64], got: &[f64], shape: &[u64]) -> Result<f64, GoldenError> {
    if reference.len() != got.len() {
        return Err(GoldenError::Metric(
            "kld size mismatch between ref and got".to_owned(),
        ));
    }
    let Some(&vocab) = shape.last() else {
        return Err(GoldenError::Metric(
            "kld requires non-empty shape [..., V]".to_owned(),
        ));
    };
    if vocab == 0 {
        return Err(GoldenError::Metric(
            "kld last dimension V must be > 0".to_owned(),
        ));
    }
    let total = checked_shape_numel(shape)?;
    if total == 0 || total as usize != reference.len() {
        return Err(GoldenError::Metric(
            "kld shape product does not match input length".to_owned(),
        ));
    }
    if !all_finite(reference) || !all_finite(got) {
        return Err(GoldenError::Metric(
            "kld input contains non-finite value (NaN or Inf)".to_owned(),
        ));
    }

    let rows = total / vocab;
    let vocab_sz = vocab as usize;
    let mut total_kl = 0.0_f64;
    for r in 0..rows {
        let base = (r * vocab) as usize;
        let row_kl = kld_row(
            &reference[base..base + vocab_sz],
            &got[base..base + vocab_sz],
        )?;
        total_kl += row_kl;
    }

    let mean_kl = total_kl / (rows as f64);
    if !mean_kl.is_finite() {
        return Err(GoldenError::Metric(
            "kld mean produced non-finite value".to_owned(),
        ));
    }
    Ok(mean_kl.max(0.0))
}

fn fail_report(error: impl Into<String>) -> CompareReport {
    CompareReport {
        metrics: CompareMetrics::default(),
        passed: false,
        error: error.into(),
    }
}

pub fn compare_tensors(
    reference: &[f64],
    got: &[f64],
    shape: &[u64],
    tolerances: &Tolerances,
) -> CompareReport {
    if !tolerances.max_abs_err.is_finite()
        || tolerances.max_abs_err < 0.0
        || !tolerances.max_rel_l2_err.is_finite()
        || tolerances.max_rel_l2_err < 0.0
        || !tolerances.min_cosine_similarity.is_finite()
        || tolerances
            .max_kld
            .is_some_and(|v| !v.is_finite() || v < 0.0)
    {
        return fail_report("invalid tolerance specification");
    }

    if reference.len() != got.len() {
        return fail_report("tensor size mismatch between ref and got");
    }

    let expected_numel = match checked_shape_numel(shape) {
        Ok(n) => n,
        Err(err) => return fail_report(err.to_string()),
    };
    if expected_numel as usize != reference.len() {
        return fail_report("shape element count does not match tensor size");
    }

    let ref_norm = match l2_norm(reference) {
        Ok(v) => v,
        Err(err) => return fail_report(err.to_string()),
    };
    let got_norm = match l2_norm(got) {
        Ok(v) => v,
        Err(err) => return fail_report(err.to_string()),
    };
    let abs_err = match max_abs_err(reference, got) {
        Ok(v) => v,
        Err(err) => return fail_report(err.to_string()),
    };
    let cos_sim = match cosine_from_norms(reference, got, ref_norm, got_norm) {
        Ok(v) => v,
        Err(err) => return fail_report(err.to_string()),
    };
    let rel_err = match rel_l2_from_norms(reference, got, ref_norm, got_norm) {
        Ok(v) => v,
        Err(err) => return fail_report(err.to_string()),
    };

    let kld_val = if tolerances.max_kld.is_some() {
        match kld(reference, got, shape) {
            Ok(v) => Some(v),
            Err(err) => return fail_report(err.to_string()),
        }
    } else {
        None
    };

    let metrics = CompareMetrics {
        ref_l2_norm: ref_norm,
        got_l2_norm: got_norm,
        max_abs_err: abs_err,
        rel_l2_err: rel_err,
        cosine_similarity: cos_sim,
        kld: kld_val,
    };

    let mut failures = Vec::new();
    if metrics.max_abs_err > tolerances.max_abs_err {
        failures.push(format!(
            "max_abs_err {} > {}",
            metrics.max_abs_err, tolerances.max_abs_err
        ));
    }
    if metrics.rel_l2_err > tolerances.max_rel_l2_err {
        failures.push(format!(
            "rel_l2_err {} > {}",
            metrics.rel_l2_err, tolerances.max_rel_l2_err
        ));
    }
    if metrics.cosine_similarity < tolerances.min_cosine_similarity {
        failures.push(format!(
            "cosine_similarity {} < {}",
            metrics.cosine_similarity, tolerances.min_cosine_similarity
        ));
    }
    if let (Some(max_kld), Some(actual_kld)) = (tolerances.max_kld, metrics.kld)
        && actual_kld > max_kld
    {
        failures.push(format!("kld {actual_kld} > {max_kld}"));
    }

    let error = failures.join("; ");
    CompareReport {
        metrics,
        passed: error.is_empty(),
        error,
    }
}
