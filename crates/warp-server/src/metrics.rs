use std::borrow::Cow;
use std::fmt::Write;
use std::sync::atomic::{AtomicI64, Ordering};

use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle, PrometheusRecorder};
use warp_ffi::sys;

use crate::state::ModelQueryEntry;

pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

pub struct ServerMetrics {
    recorder: PrometheusRecorder,
    handle: PrometheusHandle,
    active_requests: AtomicI64,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl ServerMetrics {
    #[must_use]
    pub fn new() -> Self {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        Self {
            recorder,
            handle,
            active_requests: AtomicI64::new(0),
        }
    }

    pub fn record_request(&self, route: &'static str, status: u16) {
        let status_label = status_code_label(status);
        metrics::with_local_recorder(&self.recorder, || {
            metrics::counter!(
                "warp_http_requests_total",
                "route" => route,
                "status" => status_label,
            )
            .increment(1);
        });
    }

    pub fn inc_active_requests(&self) {
        self.active_requests.fetch_add(1, Ordering::AcqRel);
    }

    pub fn dec_active_requests(&self) {
        self.active_requests.fetch_sub(1, Ordering::AcqRel);
    }

    pub fn record_ttft(&self, seconds: f64) {
        if seconds.is_finite() && seconds >= 0.0 {
            metrics::with_local_recorder(&self.recorder, || {
                metrics::histogram!("warp_ttft_seconds").record(seconds);
            });
        }
    }

    pub fn record_e2e(&self, seconds: f64) {
        if seconds.is_finite() && seconds >= 0.0 {
            metrics::with_local_recorder(&self.recorder, || {
                metrics::histogram!("warp_e2e_seconds").record(seconds);
            });
        }
    }

    pub fn record_tpot(&self, seconds: f64) {
        if seconds.is_finite() && seconds >= 0.0 {
            metrics::with_local_recorder(&self.recorder, || {
                metrics::histogram!("warp_tpot_seconds").record(seconds);
            });
        }
    }

    #[must_use]
    pub fn render(
        &self,
        engine: &sys::warp_engine_metrics_t,
        models: &[ModelQueryEntry],
    ) -> String {
        let mut out = self.handle.render();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }

        let active = self.active_requests.load(Ordering::Acquire).max(0);
        let _ = writeln!(
            out,
            "# HELP warp_http_active_requests Number of active in-flight HTTP inference requests"
        );
        let _ = writeln!(out, "# TYPE warp_http_active_requests gauge");
        let _ = writeln!(out, "warp_http_active_requests {active}");

        append_engine_metrics(&mut out, engine);
        append_model_metrics(&mut out, models);
        out
    }
}

fn status_code_label(status: u16) -> Cow<'static, str> {
    match status {
        200 => Cow::Borrowed("200"),
        400 => Cow::Borrowed("400"),
        401 => Cow::Borrowed("401"),
        403 => Cow::Borrowed("403"),
        404 => Cow::Borrowed("404"),
        405 => Cow::Borrowed("405"),
        408 => Cow::Borrowed("408"),
        413 => Cow::Borrowed("413"),
        415 => Cow::Borrowed("415"),
        422 => Cow::Borrowed("422"),
        429 => Cow::Borrowed("429"),
        499 => Cow::Borrowed("499"),
        500 => Cow::Borrowed("500"),
        503 => Cow::Borrowed("503"),
        other => Cow::Owned(other.to_string()),
    }
}

fn write_metric_u64(out: &mut String, name: &str, metric_type: &str, value: u64) {
    let _ = writeln!(out, "# TYPE {name} {metric_type}");
    let _ = writeln!(out, "{name} {value}");
}

fn append_engine_metrics(out: &mut String, m: &sys::warp_engine_metrics_t) {
    write_metric_u64(out, "warp_engine_decode_steps", "counter", m.decode_steps);
    write_metric_u64(
        out,
        "warp_engine_graph_launches",
        "counter",
        m.graph_launches,
    );
    write_metric_u64(
        out,
        "warp_engine_eager_decode_launches",
        "counter",
        m.eager_decode_launches,
    );
    write_metric_u64(
        out,
        "warp_engine_captured_graph_count",
        "gauge",
        m.captured_graph_count,
    );
    write_metric_u64(
        out,
        "warp_engine_prefix_cache_hits",
        "counter",
        m.prefix_cache_hits,
    );
    write_metric_u64(
        out,
        "warp_engine_prefix_cache_hit_tokens",
        "counter",
        m.prefix_cache_hit_tokens,
    );
    write_metric_u64(
        out,
        "warp_engine_prefix_cache_misses",
        "counter",
        m.prefix_cache_misses,
    );
    write_metric_u64(
        out,
        "warp_engine_kv_swa_live_blocks",
        "gauge",
        m.kv_swa_live_blocks,
    );
    write_metric_u64(
        out,
        "warp_engine_kv_global_live_blocks",
        "gauge",
        m.kv_global_live_blocks,
    );
    write_metric_u64(
        out,
        "warp_engine_vram_weights_bytes",
        "gauge",
        m.vram_weights_bytes,
    );
    write_metric_u64(out, "warp_engine_vram_kv_bytes", "gauge", m.vram_kv_bytes);
    write_metric_u64(
        out,
        "warp_engine_pinned_ram_current_bytes",
        "gauge",
        m.pinned_ram_current_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_pinned_ram_peak_bytes",
        "gauge",
        m.pinned_ram_peak_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_staging_leases_live",
        "gauge",
        m.staging_leases_live,
    );
    write_metric_u64(
        out,
        "warp_engine_output_slabs_live",
        "gauge",
        m.output_slabs_live,
    );
    write_metric_u64(out, "warp_engine_spsc_occupancy", "gauge", m.spsc_occupancy);
    write_metric_u64(
        out,
        "warp_engine_spsc_backpressure_stalls",
        "counter",
        m.spsc_backpressure_stalls,
    );
    write_metric_u64(
        out,
        "warp_engine_eventfd_writes_total",
        "counter",
        m.eventfd_writes_total,
    );
    write_metric_u64(
        out,
        "warp_engine_llg_validate_count",
        "counter",
        m.llg_validate_count,
    );
    write_metric_u64(
        out,
        "warp_engine_llg_validate_p50_ns",
        "gauge",
        m.llg_validate_p50_ns,
    );
    write_metric_u64(
        out,
        "warp_engine_llg_mask_count",
        "counter",
        m.llg_mask_count,
    );
    write_metric_u64(
        out,
        "warp_engine_llg_reject_count",
        "counter",
        m.llg_reject_count,
    );
    write_metric_u64(
        out,
        "warp_engine_llg_ff_tokens_total",
        "counter",
        m.llg_ff_tokens_total,
    );
    write_metric_u64(
        out,
        "warp_engine_host_mlocked_current_bytes",
        "gauge",
        m.host_mlocked_current_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_host_mlocked_peak_bytes",
        "gauge",
        m.host_mlocked_peak_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_vram_scratch_bytes",
        "gauge",
        m.vram_scratch_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_vram_cuda_graphs_reserved_bytes",
        "gauge",
        m.vram_cuda_graphs_reserved_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_vram_cublaslt_workspace_bytes",
        "gauge",
        m.vram_cublaslt_workspace_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_vram_cublaslt_reserved_bytes",
        "gauge",
        m.vram_cublaslt_reserved_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_vram_mmu_overhead_bytes",
        "gauge",
        m.vram_mmu_overhead_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_pinned_driver_ram_overhead_bytes",
        "gauge",
        m.pinned_driver_ram_overhead_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_vram_reservoir_used_bytes",
        "gauge",
        m.vram_reservoir_used_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_vram_reservoir_free_bytes",
        "gauge",
        m.vram_reservoir_free_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_host_parked_current_bytes",
        "gauge",
        m.host_parked_current_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_host_parked_peak_bytes",
        "gauge",
        m.host_parked_peak_bytes,
    );
    write_metric_u64(
        out,
        "warp_engine_refused_capacity_total",
        "counter",
        m.refused_capacity_total,
    );
    write_metric_u64(out, "warp_engine_vram_moe_bytes", "gauge", m.vram_moe_bytes);
    write_metric_u64(
        out,
        "warp_engine_spec_draft_tokens_total",
        "counter",
        m.spec_draft_tokens_total,
    );
    write_metric_u64(
        out,
        "warp_engine_spec_accepted_tokens_total",
        "counter",
        m.spec_accepted_tokens_total,
    );
    write_metric_u64(
        out,
        "warp_engine_spec_verify_steps_total",
        "counter",
        m.spec_verify_steps_total,
    );
    write_metric_u64(
        out,
        "warp_engine_spec_suffix_hits_total",
        "counter",
        m.spec_suffix_hits_total,
    );
    write_metric_u64(
        out,
        "warp_engine_spec_drafter_time_us_total",
        "counter",
        m.spec_drafter_time_us,
    );
    write_metric_u64(
        out,
        "warp_engine_moe_gpu_time_us_total",
        "counter",
        m.moe_gpu_time_us,
    );
    write_metric_u64(
        out,
        "warp_engine_moe_cpu_time_us_total",
        "counter",
        m.moe_cpu_time_us,
    );
    write_metric_u64(
        out,
        "warp_engine_moe_cold_experts_total",
        "counter",
        m.moe_cold_experts_total,
    );
    write_metric_u64(
        out,
        "warp_engine_vision_images_total",
        "counter",
        m.vision_images_total,
    );
    write_metric_u64(
        out,
        "warp_engine_vision_encode_time_us_total",
        "counter",
        m.vision_encode_time_us,
    );
    write_metric_u64(
        out,
        "warp_engine_encoder_borrow_count",
        "counter",
        m.encoder_borrow_count,
    );
    write_metric_u64(
        out,
        "warp_engine_encoder_borrow_time_us_total",
        "counter",
        m.encoder_borrow_time_us,
    );
    write_metric_u64(
        out,
        "warp_engine_audio_clips_total",
        "counter",
        m.audio_clips_total,
    );
    write_metric_u64(
        out,
        "warp_engine_audio_encode_time_us_total",
        "counter",
        m.audio_encode_time_us,
    );
    write_metric_u64(
        out,
        "warp_embed_requests_total",
        "counter",
        m.embed_requests_total,
    );
    write_metric_u64(
        out,
        "warp_embed_items_total",
        "counter",
        m.embed_items_total,
    );
    write_metric_u64(
        out,
        "warp_embed_graph_launches_total",
        "counter",
        m.embed_graph_launches,
    );
    write_metric_u64(
        out,
        "warp_embed_eager_launches_total",
        "counter",
        m.embed_eager_launches,
    );
    write_metric_u64(
        out,
        "warp_pipe_a_preempt_yields_total",
        "counter",
        m.pipe_a_preempt_yields_total,
    );
    write_metric_u64(out, "warp_green_ctx_active", "gauge", m.green_ctx_active);
    write_metric_u64(out, "warp_green_ctx_p0_sms", "gauge", m.green_ctx_p0_sms);
    write_metric_u64(
        out,
        "warp_green_ctx_backfill_sms",
        "gauge",
        m.green_ctx_backfill_sms,
    );
    write_metric_u64(
        out,
        "warp_engine_gdn_snapshots_evacuated_total",
        "counter",
        m.gdn_snapshots_evacuated_total,
    );
    write_metric_u64(
        out,
        "warp_engine_gdn_snapshots_restored_total",
        "counter",
        m.gdn_snapshots_restored_total,
    );
    write_metric_u64(
        out,
        "warp_engine_gdn_snapshots_live",
        "gauge",
        m.gdn_snapshots_live,
    );
    write_metric_u64(
        out,
        "warp_engine_gdn_snapshots_evicted_total",
        "counter",
        m.gdn_snapshots_evicted_total,
    );
    write_metric_u64(
        out,
        "warp_engine_gdn_snapshots_pinned_bytes",
        "gauge",
        m.gdn_snapshots_pinned_bytes,
    );
}

fn append_model_metrics(out: &mut String, models: &[ModelQueryEntry]) {
    if models.is_empty() {
        return;
    }

    let _ = writeln!(out, "# TYPE warp_model_residency gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_residency{{model=\"{label}\"}} {}",
            model.residency
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_in_flight_requests gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_in_flight_requests{{model=\"{label}\"}} {}",
            model.in_flight_requests
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_vram_weights_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_vram_weights_bytes{{model=\"{label}\"}} {}",
            model.vram_weights_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_vram_kv_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_vram_kv_bytes{{model=\"{label}\"}} {}",
            model.vram_kv_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_vram_kv_budget_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_vram_kv_budget_bytes{{model=\"{label}\"}} {}",
            model.vram_kv_budget_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_vram_gdn_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_vram_gdn_bytes{{model=\"{label}\"}} {}",
            model.vram_gdn_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_vram_graphs_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_vram_graphs_bytes{{model=\"{label}\"}} {}",
            model.vram_graphs_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_pinned_ram_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_pinned_ram_bytes{{model=\"{label}\"}} {}",
            model.pinned_ram_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_host_mlocked_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_host_mlocked_bytes{{model=\"{label}\"}} {}",
            model.host_mlocked_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_host_parked_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_host_parked_bytes{{model=\"{label}\"}} {}",
            model.host_parked_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_is_mlocked gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_is_mlocked{{model=\"{label}\"}} {}",
            u8::from(model.is_mlocked)
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_max_batch gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_max_batch{{model=\"{label}\"}} {}",
            model.max_batch
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_max_context_tokens gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_max_context_tokens{{model=\"{label}\"}} {}",
            model.max_context_tokens
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_vram_moe_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_vram_moe_bytes{{model=\"{label}\"}} {}",
            model.vram_moe_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_moe_hot_experts gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_moe_hot_experts{{model=\"{label}\"}} {}",
            model.moe_hot_experts
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_moe_total_experts gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_moe_total_experts{{model=\"{label}\"}} {}",
            model.moe_total_experts
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_vision_mode gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_vision_mode{{model=\"{label}\"}} {}",
            model.vision_mode
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_has_vision gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_has_vision{{model=\"{label}\"}} {}",
            u8::from(model.has_vision)
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_has_audio gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_has_audio{{model=\"{label}\"}} {}",
            u8::from(model.has_audio)
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_vram_vision_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_vram_vision_bytes{{model=\"{label}\"}} {}",
            model.vram_vision_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_pinned_vision_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_pinned_vision_bytes{{model=\"{label}\"}} {}",
            model.pinned_vision_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_audio_mode gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_audio_mode{{model=\"{label}\"}} {}",
            model.audio_mode
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_vram_audio_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_vram_audio_bytes{{model=\"{label}\"}} {}",
            model.vram_audio_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_pinned_audio_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_pinned_audio_bytes{{model=\"{label}\"}} {}",
            model.pinned_audio_bytes
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_pipeline gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_pipeline{{model=\"{label}\"}} {}",
            model.pipeline
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_embedding_dim gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_embedding_dim{{model=\"{label}\"}} {}",
            model.embedding_dim
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_ple_placement gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_ple_placement{{model=\"{label}\"}} {}",
            model.ple_placement
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_has_ple gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_has_ple{{model=\"{label}\"}} {}",
            u8::from(model.has_ple)
        );
    }

    let _ = writeln!(out, "# TYPE warp_model_host_ple_bytes gauge");
    for model in models {
        let label = escape_label(&model.model_id);
        let _ = writeln!(
            out,
            "warp_model_host_ple_bytes{{model=\"{label}\"}} {}",
            model.host_ple_bytes
        );
    }
}

fn escape_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}
