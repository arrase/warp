#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};
use std::marker::{PhantomData, PhantomPinned};
use std::mem::{align_of, size_of};

pub const WARP_PROBER_FLAG_NONE: u32 = 0;
pub const WARP_PROBER_FLAG_SKIP_BENCHMARKS: u32 = 1 << 0;

pub const WARP_PROBER_MAX_WORKERS: usize = 256;
pub const WARP_PROBER_NAME_BUF_SIZE: usize = 128;
pub const WARP_PROBER_PCI_BUS_ID_SIZE: usize = 32;
pub const WARP_PROBER_VERSION_BUF_SIZE: usize = 64;

pub const WARP_MODEL_ID_MAX_LEN: usize = 128;
pub const WARP_MAX_TOP_LOGPROBS: usize = 20;
pub const WARP_EVENT_SIZE_BYTES: usize = 64;
pub const WARP_CLASSIFY_PAYLOAD_MAGIC: u32 = 0x5743_4C53;
pub const WARP_MEDIA_PAYLOAD_MAGIC: u32 = 0x574D_4544;
pub const WARP_EMBED_PAYLOAD_MAGIC: u32 = 0x5745_4D42;

pub const WARP_ENGINE_FLAG_NONE: u32 = 0;
pub const WARP_ENGINE_FLAG_ENABLE_GREEN_CTX: u32 = 1 << 0;

pub const WARP_MODEL_FLAG_NONE: u32 = 0;
pub const WARP_MODEL_FLAG_DRY_RUN: u32 = 1 << 0;
pub const WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE: u32 = 1 << 1;
pub const WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS: u32 = 1 << 2;
pub const WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD: u32 = 1 << 3;

pub const WARP_REQ_FLAG_NONE: u32 = 0;
pub const WARP_REQ_FLAG_ENABLE_THINKING: u32 = 1 << 0;
pub const WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT: u32 = 1 << 1;
pub const WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT: u32 = 1 << 2;
pub const WARP_REQ_FLAG_USE_PREFIX_CACHE: u32 = 1 << 3;
pub const WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER: u32 = 1 << 4;
pub const WARP_REQ_FLAG_MULTIMODAL_PAYLOAD: u32 = 1 << 5;

pub const WARP_EVENT_FLAG_NONE: u16 = 0;
pub const WARP_EVENT_FLAG_FINISHED: u16 = 1 << 0;
pub const WARP_EVENT_FLAG_FORCED: u16 = 1 << 1;
pub const WARP_EVENT_FLAG_GRAMMAR_MUTATED: u16 = 1 << 2;

pub const WARP_KV_CODEC_MASK_BF16: u32 = 1 << 0;
pub const WARP_KV_CODEC_MASK_INT8: u32 = 1 << 1;
pub const WARP_KV_CODEC_MASK_NVFP4_FWHT256: u32 = 1 << 2;

pub const WARP_SPEC_MASK_NONE: u32 = 0;
pub const WARP_SPEC_MASK_ENABLED: u32 = 1 << 0;
pub const WARP_SPEC_MASK_SUFFIX_ONLY: u32 = 1 << 1;

pub const WARP_MEDIA_SPEC_NONE: u32 = 0;
pub const WARP_MEDIA_SPEC_ALWAYS_RESIDENT: u32 = 1 << 0;
pub const WARP_MEDIA_SPEC_HAS_AUDIO: u32 = 1 << 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_status_t {
    WARP_OK = 0,
    WARP_ERR_INVALID_ARG = 1,
    WARP_ERR_STRUCT_SIZE = 2,
    WARP_ERR_CUDA = 3,
    WARP_ERR_UNSUPPORTED_GPU = 4,
    WARP_ERR_OUT_OF_MEMORY = 5,
    WARP_REFUSED_CAPACITY = 6,
    WARP_ERR_INTERNAL = 7,
    WARP_ERR_NOT_FOUND = 8,
    WARP_ERR_UNSUPPORTED = 9,
    WARP_ERR_CANCELLED = 10,
    WARP_ERR_GRAMMAR = 11,
    WARP_ERR_BUSY = 12,
    WARP_ERR_IO = 13,
    WARP_ERR_FORMAT = 14,
    WARP_ERR_INVALID_HANDLE = 15,
}
pub use warp_status_t::*;

impl warp_status_t {
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(WARP_OK),
            1 => Some(WARP_ERR_INVALID_ARG),
            2 => Some(WARP_ERR_STRUCT_SIZE),
            3 => Some(WARP_ERR_CUDA),
            4 => Some(WARP_ERR_UNSUPPORTED_GPU),
            5 => Some(WARP_ERR_OUT_OF_MEMORY),
            6 => Some(WARP_REFUSED_CAPACITY),
            7 => Some(WARP_ERR_INTERNAL),
            8 => Some(WARP_ERR_NOT_FOUND),
            9 => Some(WARP_ERR_UNSUPPORTED),
            10 => Some(WARP_ERR_CANCELLED),
            11 => Some(WARP_ERR_GRAMMAR),
            12 => Some(WARP_ERR_BUSY),
            13 => Some(WARP_ERR_IO),
            14 => Some(WARP_ERR_FORMAT),
            15 => Some(WARP_ERR_INVALID_HANDLE),
            _ => None,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_gpu_tier_t {
    WARP_TIER_UNKNOWN = 0,
    WARP_TIER_16G = 1,
    WARP_TIER_24G = 2,
    WARP_TIER_32G = 3,
    WARP_TIER_48G = 4,
    WARP_TIER_96G = 5,
}
pub use warp_gpu_tier_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_profile_t {
    WARP_PROFILE_HYBRID_ELASTIC = 0,
    WARP_PROFILE_FULL_RESIDENT = 1,
}
pub use warp_profile_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_cpu_isa_t {
    WARP_CPU_ISA_SSE2 = 0,
    WARP_CPU_ISA_AVX2 = 1,
    WARP_CPU_ISA_AVX2_VNNI = 2,
}
pub use warp_cpu_isa_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_pipeline_t {
    WARP_PIPELINE_A = 0,
    WARP_PIPELINE_B = 1,
}
pub use warp_pipeline_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_residency_t {
    WARP_RESIDENCY_UNLOADED = 0,
    WARP_RESIDENCY_VRAM_ACTIVE = 1,
    WARP_RESIDENCY_RAM_PARKED = 2,
}
pub use warp_residency_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_kv_codec_t {
    WARP_KV_CODEC_AUTO = 0,
    WARP_KV_CODEC_BF16 = 1,
    WARP_KV_CODEC_INT8 = 2,
    WARP_KV_CODEC_NVFP4_FWHT256 = 3,
}
pub use warp_kv_codec_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_speculative_mode_t {
    WARP_SPECULATIVE_AUTO = 0,
    WARP_SPECULATIVE_ENABLED = 1,
    WARP_SPECULATIVE_SUFFIX_ONLY = 2,
    WARP_SPECULATIVE_DISABLED = 3,
}
pub use warp_speculative_mode_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_vision_mode_t {
    WARP_VISION_MODE_AUTO = 0,
    WARP_VISION_MODE_VRAM = 1,
    WARP_VISION_MODE_ENCODER_REGION = 2,
    WARP_VISION_MODE_DISABLED = 3,
}
pub use warp_vision_mode_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_audio_mode_t {
    WARP_AUDIO_MODE_AUTO = 0,
    WARP_AUDIO_MODE_VRAM = 1,
    WARP_AUDIO_MODE_ENCODER_REGION = 2,
    WARP_AUDIO_MODE_DISABLED = 3,
}
pub use warp_audio_mode_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_ple_placement_t {
    WARP_PLE_PLACEMENT_AUTO = 0,
    WARP_PLE_PLACEMENT_NVME_IOURING = 1,
    WARP_PLE_PLACEMENT_HOST_RAM = 2,
}
pub use warp_ple_placement_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_media_kind_t {
    WARP_MEDIA_IMAGE_RGB8 = 1,
    WARP_MEDIA_AUDIO_PCM16K = 2,
    WARP_MEDIA_AUDIO_MEL128 = 3,
}
pub use warp_media_kind_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_model_priority_t {
    WARP_MODEL_PRIORITY_AUTO = 0,
    WARP_MODEL_PRIORITY_P0_ULTRA = 1,
    WARP_MODEL_PRIORITY_P0_SYSTEM1 = 2,
    WARP_MODEL_PRIORITY_P1 = 3,
    WARP_MODEL_PRIORITY_P2 = 4,
}
pub use warp_model_priority_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_target_residency_t {
    WARP_TARGET_RESIDENCY_AUTO = 0,
    WARP_TARGET_RESIDENCY_VRAM_ACTIVE = 1,
    WARP_TARGET_RESIDENCY_RAM_PARKED = 2,
    WARP_TARGET_RESIDENCY_UNLOADED = 3,
}
pub use warp_target_residency_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_infeasible_reason_t {
    WARP_INFEASIBLE_NONE = 0,
    WARP_INFEASIBLE_VRAM_BUDGET = 1,
    WARP_INFEASIBLE_HOST_PINNED_BUDGET = 2,
    WARP_INFEASIBLE_HOST_RAM_BUDGET = 3,
    WARP_INFEASIBLE_PERSISTENT_SCRATCH = 4,
    WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC = 5,
    WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE = 6,
    WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE = 7,
    WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE = 8,
    WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE = 9,
    WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT = 10,
}
pub use warp_infeasible_reason_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_task_kind_t {
    WARP_TASK_GENERATE = 0,
    WARP_TASK_SCORE_FORCED = 1,
    WARP_TASK_CLASSIFY = 2,
    WARP_TASK_EMBED = 3,
}
pub use warp_task_kind_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_classify_mode_t {
    WARP_CLASSIFY_MODE_SEPARATE = 0,
    WARP_CLASSIFY_MODE_ISOLATED = 1,
}
pub use warp_classify_mode_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_priority_t {
    WARP_PRIORITY_P0_ULTRA = 0,
    WARP_PRIORITY_P0_SYSTEM1 = 1,
    WARP_PRIORITY_P1 = 2,
    WARP_PRIORITY_P2 = 3,
}
pub use warp_priority_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_reasoning_effort_t {
    WARP_REASONING_EFFORT_NONE = 0,
    WARP_REASONING_EFFORT_LOW = 1,
    WARP_REASONING_EFFORT_MEDIUM = 2,
    WARP_REASONING_EFFORT_HIGH = 3,
    WARP_REASONING_EFFORT_XHIGH = 4,
}
pub use warp_reasoning_effort_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_reasoning_phase_t {
    WARP_PHASE_IDLE = 0,
    WARP_PHASE_THOUGHT = 1,
    WARP_PHASE_WAITING_UTF8 = 2,
    WARP_PHASE_SOFT_STOP = 3,
    WARP_PHASE_FORCING = 4,
    WARP_PHASE_ANSWER = 5,
}
pub use warp_reasoning_phase_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_event_kind_t {
    WARP_EVENT_TOKEN = 0,
    WARP_EVENT_SCORE_CHUNK = 1,
    WARP_EVENT_COMPLETE = 2,
    WARP_EVENT_ERROR = 3,
    WARP_EVENT_CLASSIFY = 4,
    WARP_EVENT_EMBED = 5,
}
pub use warp_event_kind_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_finish_reason_t {
    WARP_FINISH_NONE = 0,
    WARP_FINISH_STOP = 1,
    WARP_FINISH_LENGTH = 2,
    WARP_FINISH_CANCELLED = 3,
    WARP_FINISH_GRAMMAR_STOP = 4,
    WARP_FINISH_ERROR = 5,
}
pub use warp_finish_reason_t::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum warp_slab_kind_t {
    WARP_SLAB_NONE = 0,
    WARP_SLAB_TOP_LOGPROBS = 1,
    WARP_SLAB_SCORE_CHUNK = 2,
    WARP_SLAB_CLASSIFY = 3,
    WARP_SLAB_EMBED = 4,
}
pub use warp_slab_kind_t::*;

#[repr(C)]
pub struct warp_engine_t {
    _data: (),
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_prober_options_t {
    pub struct_size: u32,
    pub device_index: i32,
    pub desktop_reserve_bytes: u64,
    pub flags: u32,
    pub reserved: u32,
}

impl Default for warp_prober_options_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            device_index: 0,
            desktop_reserve_bytes: 0,
            flags: WARP_PROBER_FLAG_NONE,
            reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_prober_result_t {
    pub struct_size: u32,
    pub device_index: i32,
    pub gpu_name: [c_char; WARP_PROBER_NAME_BUF_SIZE],
    pub gpu_slug: [c_char; WARP_PROBER_NAME_BUF_SIZE],
    pub pci_bus_id: [c_char; WARP_PROBER_PCI_BUS_ID_SIZE],
    pub cuda_version: [c_char; WARP_PROBER_VERSION_BUF_SIZE],
    pub driver_version: [c_char; WARP_PROBER_VERSION_BUF_SIZE],
    pub cpu_model: [c_char; WARP_PROBER_NAME_BUF_SIZE],
    pub compute_major: u32,
    pub compute_minor: u32,
    pub sm_count: u32,
    pub is_geforce: u32,
    pub is_desktop: u32,
    pub nvml_available: u32,
    pub gpu_numa_node: i32,
    pub numa_node_count: u32,
    pub sm_clock_rated_mhz: u32,
    pub sm_clock_mhz: u32,
    pub nvml_max_sm_clock_mhz: u32,
    pub nvml_active_sm_clock_mhz: u32,
    pub pcie_curr_gen: u32,
    pub pcie_curr_width: u32,
    pub pcie_max_gen: u32,
    pub pcie_max_width: u32,
    pub tier: u32,
    pub tier_default_profile: u32,
    pub cpu_moe_capable: u32,
    pub green_ctx_enabled: u32,
    pub green_ctx_p0_sms: u32,
    pub green_ctx_backfill_sms: u32,
    pub p2_quantum_us: u32,
    pub benchmarks_skipped: u32,
    pub cpu_isa: u32,
    pub cpu_physical_cores: u32,
    pub cpu_p_cores: u32,
    pub cpu_e_cores: u32,
    pub cpu_worker_count: u32,
    pub cpu_is_hybrid: u32,
    pub cma_nohugepage_required: u32,
    pub cgroup_limited: u32,
    pub l2_cache_bytes: u64,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub vram_usable_bytes: u64,
    pub desktop_reserve_bytes: u64,
    pub va_scratch_bytes: u64,
    pub cuda_graphs_pool_bytes: u64,
    pub cublaslt_workspaces_bytes: u64,
    pub base_runtime_overhead_bytes: u64,
    pub vram_budget_for_arenas_bytes: u64,
    pub cpu_llc_bytes: u64,
    pub host_mem_total_bytes: u64,
    pub host_mem_available_bytes: u64,
    pub cma_total_bytes: u64,
    pub cma_free_bytes: u64,
    pub cgroup_limit_bytes: u64,
    pub cgroup_current_bytes: u64,
    pub cgroup_inactive_file_bytes: u64,
    pub cgroup_available_bytes: u64,
    pub effective_host_total_bytes: u64,
    pub effective_host_avail_bytes: u64,
    pub os_ram_reserve_bytes: u64,
    pub max_pinned_ram_budget_bytes: u64,
    pub rlimit_memlock_bytes: u64,
    pub vm_lck_bytes: u64,
    pub rlimit_memlock_remaining_bytes: u64,
    pub max_mlock_budget_bytes: u64,
    pub gddr7_bw_gbs: f64,
    pub ddr_bw_gbs: f64,
    pub pcie_h2d_gbs: f64,
    pub pcie_d2h_gbs: f64,
    pub bf16_tflops: f64,
    pub fp8_tflops: f64,
    pub int8_tops: f64,
    pub nvfp4_tflops: f64,
    pub probe_duration_ms: f64,
    pub worker_cpu_ids: [u32; WARP_PROBER_MAX_WORKERS],
}

impl Default for warp_prober_result_t {
    fn default() -> Self {
        // SAFETY: All fields are plain numeric/C-char scalars; zero is a valid bit pattern.
        let mut out: Self = unsafe { std::mem::zeroed() };
        out.struct_size = size_of::<Self>() as u32;
        out
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_engine_options_t {
    pub struct_size: u32,
    pub device_index: i32,
    pub flags: u32,
    pub spsc_ring_capacity: u32,
    pub staging_pool_bytes: u64,
    pub desktop_reserve_bytes: u64,
    pub preprobed_result: *const warp_prober_result_t,
    pub reserved0: u32,
    pub reserved1: u32,
}

impl Default for warp_engine_options_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            device_index: 0,
            flags: WARP_ENGINE_FLAG_NONE,
            spsc_ring_capacity: 0,
            staging_pool_bytes: 0,
            desktop_reserve_bytes: 0,
            preprobed_result: std::ptr::null(),
            reserved0: 0,
            reserved1: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct warp_feasibility_t {
    pub feasible: u32,
    pub infeasible_reason: u32,
    pub max_achievable_context_tokens: u32,
    pub recommended_context_tokens: u32,
    pub recommended_max_batch: u32,
    pub recommended_kv_codec: u32,
    pub recommended_profile: u32,
    pub recommended_residency: u32,
    pub models_to_park_count: u32,
    pub reserved: u32,
    pub vram_weights_bytes: u64,
    pub vram_kv_budget_bytes: u64,
    pub vram_gdn_bytes: u64,
    pub vram_runtime_overhead_bytes: u64,
    pub vram_mmu_overhead_bytes: u64,
    pub vram_total_required_bytes: u64,
    pub vram_available_bytes: u64,
    pub vram_deficit_bytes: u64,
    pub pinned_ram_bytes: u64,
    pub pinned_driver_ram_overhead_bytes: u64,
    pub host_mlocked_bytes: u64,
    pub host_ram_bytes: u64,
    pub ram_deficit_bytes: u64,
    pub vram_moe_budget_bytes: u64,
    pub vram_vision_bytes: u64,
    pub pinned_vision_bytes: u64,
    pub recommended_vision_mode: u32,
    pub recommended_audio_mode: u32,
    pub vram_audio_bytes: u64,
    pub pinned_audio_bytes: u64,
    pub recommended_ple_placement: u32,
    pub reserved_ple: u32,
    pub host_ple_bytes: u64,
    pub vram_gdn_slot_bytes: u64,
    pub pinned_drafter_bytes: u64,
    pub vram_drafter_slot_bytes: u64,
}

const _: () =
    assert!(size_of::<warp_feasibility_t>() == 232 && align_of::<warp_feasibility_t>() == 8);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_model_config_t {
    pub struct_size: u32,
    pub flags: u32,
    pub model_id: *const c_char,
    pub model_path: *const c_char,
    pub max_batch: u32,
    pub max_context_tokens: u32,
    pub max_chunk_tokens: u32,
    pub eval_lm_head_micro_batch: u32,
    pub target_residency: u32,
    pub kv_codec: u32,
    pub speculative: u32,
    pub priority: u32,
    pub moe_vram_budget_bytes: u64,
    pub vision_mode: u32,
    pub audio_mode: u32,
    pub ple_placement: u32,
    pub reserved_ple: u32,
}

impl Default for warp_model_config_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            flags: WARP_MODEL_FLAG_NONE,
            model_id: std::ptr::null(),
            model_path: std::ptr::null(),
            max_batch: 0,
            max_context_tokens: 0,
            max_chunk_tokens: 0,
            eval_lm_head_micro_batch: 0,
            target_residency: WARP_TARGET_RESIDENCY_AUTO as u32,
            kv_codec: WARP_KV_CODEC_AUTO as u32,
            speculative: WARP_SPECULATIVE_AUTO as u32,
            priority: WARP_MODEL_PRIORITY_AUTO as u32,
            moe_vram_budget_bytes: 0,
            vision_mode: WARP_VISION_MODE_AUTO as u32,
            audio_mode: WARP_AUDIO_MODE_AUTO as u32,
            ple_placement: WARP_PLE_PLACEMENT_AUTO as u32,
            reserved_ple: 0,
        }
    }
}

const _: () =
    assert!(size_of::<warp_model_config_t>() == 80 && align_of::<warp_model_config_t>() == 8);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_model_load_result_t {
    pub struct_size: u32,
    pub residency: u32,
    pub profile: u32,
    pub kv_codec: u32,
    pub speculative: u32,
    pub priority: u32,
    pub max_context_tokens: u32,
    pub max_batch: u32,
    pub feasible: u32,
    pub reserved: u32,
    pub vram_weights_bytes: u64,
    pub vram_kv_budget_bytes: u64,
    pub pinned_ram_bytes: u64,
    pub feasibility: warp_feasibility_t,
    pub vision_mode: u32,
    pub audio_mode: u32,
    pub vram_vision_bytes: u64,
    pub pinned_vision_bytes: u64,
    pub vram_audio_bytes: u64,
    pub pinned_audio_bytes: u64,
    pub ple_placement: u32,
    pub reserved_ple: u32,
    pub host_ple_bytes: u64,
}

impl Default for warp_model_load_result_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            residency: WARP_RESIDENCY_UNLOADED as u32,
            profile: WARP_PROFILE_HYBRID_ELASTIC as u32,
            kv_codec: WARP_KV_CODEC_AUTO as u32,
            speculative: WARP_SPECULATIVE_AUTO as u32,
            priority: WARP_MODEL_PRIORITY_AUTO as u32,
            max_context_tokens: 0,
            max_batch: 0,
            feasible: 0,
            reserved: 0,
            vram_weights_bytes: 0,
            vram_kv_budget_bytes: 0,
            pinned_ram_bytes: 0,
            feasibility: warp_feasibility_t::default(),
            vision_mode: WARP_VISION_MODE_AUTO as u32,
            audio_mode: WARP_AUDIO_MODE_AUTO as u32,
            vram_vision_bytes: 0,
            pinned_vision_bytes: 0,
            vram_audio_bytes: 0,
            pinned_audio_bytes: 0,
            ple_placement: WARP_PLE_PLACEMENT_AUTO as u32,
            reserved_ple: 0,
            host_ple_bytes: 0,
        }
    }
}

const _: () = assert!(
    size_of::<warp_model_load_result_t>() == 352 && align_of::<warp_model_load_result_t>() == 8
);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_model_info_t {
    pub struct_size: u32,
    pub residency: u32,
    pub model_id: [c_char; WARP_MODEL_ID_MAX_LEN],
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_layers: u32,
    pub max_context_tokens: u32,
    pub max_batch: u32,
    pub max_chunk_tokens: u32,
    pub uses_mxfp8_lm_head: u32,
    pub in_flight_requests: u32,
    pub active_flags: u32,
    pub kv_codec: u32,
    pub speculative: u32,
    pub priority: u32,
    pub profile: u32,
    pub prefix_cache_enabled: u32,
    pub cuda_graphs_enabled: u32,
    pub is_mlocked: u32,
    pub vram_weights_bytes: u64,
    pub vram_kv_bytes: u64,
    pub vram_kv_budget_bytes: u64,
    pub vram_gdn_bytes: u64,
    pub vram_graphs_bytes: u64,
    pub vram_mmu_overhead_bytes: u64,
    pub pinned_ram_bytes: u64,
    pub pinned_driver_ram_overhead_bytes: u64,
    pub active_weight_bytes_per_token: u64,
    pub kv_bytes_per_token_per_seq: u64,
    pub swa_active_kv_bytes_per_seq: u64,
    pub host_mlocked_bytes: u64,
    pub host_parked_bytes: u64,
    pub vram_moe_bytes: u64,
    pub moe_hot_experts: u32,
    pub moe_total_experts: u32,
    pub vision_mode: u32,
    pub has_vision: u32,
    pub vram_vision_bytes: u64,
    pub pinned_vision_bytes: u64,
    pub has_audio: u32,
    pub audio_mode: u32,
    pub vram_audio_bytes: u64,
    pub pinned_audio_bytes: u64,
    pub pipeline: u32,
    pub embedding_dim: u32,
    pub ple_placement: u32,
    pub has_ple: u32,
    pub host_ple_bytes: u64,
}

impl Default for warp_model_info_t {
    fn default() -> Self {
        // SAFETY: All fields are plain integer/C-char scalars; zero is a valid bit pattern.
        let mut out: Self = unsafe { std::mem::zeroed() };
        out.struct_size = size_of::<Self>() as u32;
        out
    }
}

const _: () =
    assert!(size_of::<warp_model_info_t>() == 392 && align_of::<warp_model_info_t>() == 8);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_staging_lease_t {
    pub struct_size: u32,
    pub reserved: u32,
    pub handle: u64,
    pub data: *mut c_void,
    pub capacity_bytes: u64,
}

impl Default for warp_staging_lease_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            reserved: 0,
            handle: 0,
            data: std::ptr::null_mut(),
            capacity_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct warp_logit_bias_t {
    pub token_id: i32,
    pub bias: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct warp_top_logprob_t {
    pub token_id: i32,
    pub logprob: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct warp_score_entry_t {
    pub target_logprob: f32,
    pub argmax_id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct warp_classify_payload_header_t {
    pub struct_size: u32,
    pub magic: u32,
    pub mode: u32,
    pub total_tokens: u32,
    pub num_questions: u32,
    pub num_seqs_or_units: u32,
    pub num_segments: u32,
    pub tokens_byte_offset: u32,
    pub seq_offsets_byte_offset: u32,
    pub seg_lengths_byte_offset: u32,
    pub markers_byte_offset: u32,
    pub reserved: u32,
}

impl Default for warp_classify_payload_header_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            magic: WARP_CLASSIFY_PAYLOAD_MAGIC,
            mode: WARP_CLASSIFY_MODE_SEPARATE as u32,
            total_tokens: 0,
            num_questions: 0,
            num_seqs_or_units: 0,
            num_segments: 0,
            tokens_byte_offset: 0,
            seq_offsets_byte_offset: 0,
            seg_lengths_byte_offset: 0,
            markers_byte_offset: 0,
            reserved: 0,
        }
    }
}

const _: () = assert!(size_of::<warp_classify_payload_header_t>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct warp_media_payload_header_t {
    pub struct_size: u32,
    pub magic: u32,
    pub token_count: u32,
    pub item_count: u32,
    pub tokens_byte_offset: u32,
    pub items_byte_offset: u32,
    pub total_payload_bytes: u64,
}

impl Default for warp_media_payload_header_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            magic: WARP_MEDIA_PAYLOAD_MAGIC,
            token_count: 0,
            item_count: 0,
            tokens_byte_offset: 0,
            items_byte_offset: 0,
            total_payload_bytes: 0,
        }
    }
}

const _: () = assert!(
    size_of::<warp_media_payload_header_t>() == 32
        && align_of::<warp_media_payload_header_t>() == 8
);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct warp_media_item_desc_t {
    pub kind: u32,
    pub token_offset: u32,
    pub token_count: u32,
    pub dim0: u32,
    pub dim1: u32,
    pub dim2: u32,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub content_hash_lo: u64,
    pub content_hash_hi: u64,
}

const _: () =
    assert!(size_of::<warp_media_item_desc_t>() == 56 && align_of::<warp_media_item_desc_t>() == 8);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct warp_embed_payload_header_t {
    pub struct_size: u32,
    pub magic: u32,
    pub batch_size: u32,
    pub total_tokens: u32,
    pub item_count: u32,
    pub tokens_byte_offset: u32,
    pub seq_offsets_byte_offset: u32,
    pub items_byte_offset: u32,
    pub item_seq_indices_byte_offset: u32,
    pub reserved: u32,
    pub total_payload_bytes: u64,
}

impl Default for warp_embed_payload_header_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            magic: WARP_EMBED_PAYLOAD_MAGIC,
            batch_size: 0,
            total_tokens: 0,
            item_count: 0,
            tokens_byte_offset: 0,
            seq_offsets_byte_offset: 0,
            items_byte_offset: 0,
            item_seq_indices_byte_offset: 0,
            reserved: 0,
            total_payload_bytes: 0,
        }
    }
}

const _: () = assert!(
    size_of::<warp_embed_payload_header_t>() == 48
        && align_of::<warp_embed_payload_header_t>() == 8
);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_request_t {
    pub struct_size: u32,
    pub task_kind: u32,
    pub request_id: u64,
    pub model_id: *const c_char,
    pub prompt_tokens: *const i32,
    pub logit_biases: *const warp_logit_bias_t,
    pub grammar_matcher: *mut c_void,
    pub staging_lease_handle: u64,
    pub seed: u64,
    pub prompt_token_count: u32,
    pub logit_bias_count: u32,
    pub max_new_tokens: u32,
    pub priority: u32,
    pub flags: u32,
    pub top_logprobs: u32,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub reasoning_effort: u32,
    pub reasoning_budget_tokens: i32,
    pub answer_room: i32,
    pub soft_stop_tokens: i32,
    pub thinking_loop_tokens: i32,
    pub score_chunk_size: u32,
    pub score_lm_head_micro_batch: u32,
    pub embed_dimensions: u32,
}

impl Default for warp_request_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            task_kind: WARP_TASK_GENERATE as u32,
            request_id: 0,
            model_id: std::ptr::null(),
            prompt_tokens: std::ptr::null(),
            logit_biases: std::ptr::null(),
            grammar_matcher: std::ptr::null_mut(),
            staging_lease_handle: 0,
            seed: 0,
            prompt_token_count: 0,
            logit_bias_count: 0,
            max_new_tokens: 0,
            priority: WARP_PRIORITY_P2 as u32,
            flags: WARP_REQ_FLAG_NONE,
            top_logprobs: 0,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            reasoning_effort: WARP_REASONING_EFFORT_NONE as u32,
            reasoning_budget_tokens: 0,
            answer_room: 0,
            soft_stop_tokens: 0,
            thinking_loop_tokens: 0,
            score_chunk_size: 0,
            score_lm_head_micro_batch: 0,
            embed_dimensions: 0,
        }
    }
}

const _: () = assert!(size_of::<warp_request_t>() == 136 && align_of::<warp_request_t>() == 8);

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct warp_event_t {
    pub request_id: u64,
    pub output_slab_handle: u64,
    pub output_slab_data: *const c_void,
    pub timestamp_ns: u64,
    pub token_id: i32,
    pub logprob: f32,
    pub step_index: u32,
    pub output_slab_bytes: u32,
    pub status: u32,
    pub aux_u32: u32,
    pub flags: u16,
    pub top_logprobs_count: u16,
    pub event_kind: u8,
    pub output_slab_kind: u8,
    pub reasoning_phase: u8,
    pub finish_reason: u8,
}

impl Default for warp_event_t {
    fn default() -> Self {
        Self {
            request_id: 0,
            output_slab_handle: 0,
            output_slab_data: std::ptr::null(),
            timestamp_ns: 0,
            token_id: 0,
            logprob: 0.0,
            step_index: 0,
            output_slab_bytes: 0,
            status: 0,
            aux_u32: 0,
            flags: 0,
            top_logprobs_count: 0,
            event_kind: 0,
            output_slab_kind: 0,
            reasoning_phase: 0,
            finish_reason: 0,
        }
    }
}

const _: () = assert!(size_of::<warp_event_t>() == 64 && align_of::<warp_event_t>() == 64);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_engine_metrics_t {
    pub struct_size: u32,
    pub reserved: u32,
    pub decode_steps: u64,
    pub graph_launches: u64,
    pub eager_decode_launches: u64,
    pub captured_graph_count: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_hit_tokens: u64,
    pub prefix_cache_misses: u64,
    pub kv_swa_live_blocks: u64,
    pub kv_global_live_blocks: u64,
    pub vram_weights_bytes: u64,
    pub vram_kv_bytes: u64,
    pub pinned_ram_current_bytes: u64,
    pub pinned_ram_peak_bytes: u64,
    pub staging_leases_live: u64,
    pub output_slabs_live: u64,
    pub spsc_occupancy: u64,
    pub spsc_backpressure_stalls: u64,
    pub eventfd_writes_total: u64,
    pub llg_validate_count: u64,
    pub llg_validate_p50_ns: u64,
    pub llg_mask_count: u64,
    pub llg_reject_count: u64,
    pub llg_ff_tokens_total: u64,
    pub host_mlocked_current_bytes: u64,
    pub host_mlocked_peak_bytes: u64,
    pub vram_scratch_bytes: u64,
    pub vram_cuda_graphs_reserved_bytes: u64,
    pub vram_cublaslt_workspace_bytes: u64,
    pub vram_cublaslt_reserved_bytes: u64,
    pub vram_mmu_overhead_bytes: u64,
    pub pinned_driver_ram_overhead_bytes: u64,
    pub vram_reservoir_used_bytes: u64,
    pub vram_reservoir_free_bytes: u64,
    pub host_parked_current_bytes: u64,
    pub host_parked_peak_bytes: u64,
    pub refused_capacity_total: u64,
    pub vram_moe_bytes: u64,
    pub spec_draft_tokens_total: u64,
    pub spec_accepted_tokens_total: u64,
    pub spec_verify_steps_total: u64,
    pub spec_suffix_hits_total: u64,
    pub spec_drafter_time_us: u64,
    pub moe_gpu_time_us: u64,
    pub moe_cpu_time_us: u64,
    pub moe_cold_experts_total: u64,
    pub vision_images_total: u64,
    pub vision_encode_time_us: u64,
    pub encoder_borrow_count: u64,
    pub encoder_borrow_time_us: u64,
    pub audio_clips_total: u64,
    pub audio_encode_time_us: u64,
    pub embed_requests_total: u64,
    pub embed_items_total: u64,
    pub embed_graph_launches: u64,
    pub embed_eager_launches: u64,
    pub pipe_a_preempt_yields_total: u64,
    pub green_ctx_active: u64,
    pub green_ctx_p0_sms: u64,
    pub green_ctx_backfill_sms: u64,
    pub gdn_snapshots_evacuated_total: u64,
    pub gdn_snapshots_restored_total: u64,
    pub gdn_snapshots_live: u64,
    pub gdn_snapshots_evicted_total: u64,
    pub gdn_snapshots_pinned_bytes: u64,
}

impl Default for warp_engine_metrics_t {
    fn default() -> Self {
        // SAFETY: All fields are plain integer scalars; zero is a valid bit pattern.
        let mut out: Self = unsafe { std::mem::zeroed() };
        out.struct_size = size_of::<Self>() as u32;
        out
    }
}

const _: () =
    assert!(size_of::<warp_engine_metrics_t>() == 520 && align_of::<warp_engine_metrics_t>() == 8);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_feasibility_model_spec_t {
    pub struct_size: u32,
    pub arch_id: u32,
    pub pipeline_kind: u32,
    pub kv_codec_mask: u32,
    pub supported_speculative_mask: u32,
    pub default_priority: u32,
    pub native_context_tokens: u32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub swa_layers: u32,
    pub global_layers: u32,
    pub swa_kv_heads: u32,
    pub swa_head_dim: u32,
    pub swa_window_size: u32,
    pub swa_rotary_pairs: u32,
    pub global_kv_heads: u32,
    pub global_head_dim: u32,
    pub global_k_eq_v: u32,
    pub global_rotary_pairs: u32,
    pub gdn_layers: u32,
    pub gdn_v_heads: u32,
    pub gdn_k_heads: u32,
    pub gdn_head_dim: u32,
    pub gdn_conv_kernel: u32,
    pub stateless_readout: u32,
    pub default_max_batch: u32,
    pub vram_weights_bytes: u64,
    pub vram_weights_tied_bf16_bytes: u64,
    pub pinned_embed_bytes: u64,
    pub host_ram_bytes: u64,
    pub vram_experts_bytes: u64,
    pub moe_layers: u32,
    pub moe_num_experts: u32,
    pub moe_blob_stride_bytes: u64,
    pub vram_drafter_bytes: u64,
    pub vision_bytes: u64,
    pub vision_encoder_borrow_pages: u32,
    pub media_flags: u32,
    pub audio_bytes: u64,
    pub audio_encoder_borrow_pages: u32,
    pub embedding_dim: u32,
    pub ple_bytes: u64,
    pub ple_iouring_ram_bytes: u64,
    pub qsa_indexer_head_dim: u32,
    pub qsa_indexer_compress_ratio: u32,
    pub pinned_drafter_bytes: u64,
    pub vram_drafter_slot_bytes: u64,
}

impl Default for warp_feasibility_model_spec_t {
    fn default() -> Self {
        // SAFETY: All fields are plain integer scalars; zero is a valid bit pattern.
        let mut out: Self = unsafe { std::mem::zeroed() };
        out.struct_size = size_of::<Self>() as u32;
        out
    }
}

const _: () = assert!(
    size_of::<warp_feasibility_model_spec_t>() == 240
        && align_of::<warp_feasibility_model_spec_t>() == 8
);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_feasibility_budget_t {
    pub struct_size: u32,
    pub gpu_tier: u32,
    pub sm_count: u32,
    pub cpu_moe_capable: u32,
    pub vram_total_bytes: u64,
    pub vram_usable_bytes: u64,
    pub desktop_reserve_bytes: u64,
    pub va_scratch_bytes: u64,
    pub cuda_graphs_pool_bytes: u64,
    pub cublaslt_reserved_bytes: u64,
    pub cublaslt_allocated_bytes: u64,
    pub base_runtime_overhead_bytes: u64,
    pub vram_budget_for_arenas_bytes: u64,
    pub vram_occupied_by_other_models_bytes: u64,
    pub vram_reclaimable_by_parking_bytes: u64,
    pub host_pinned_budget_bytes: u64,
    pub host_pinned_used_bytes: u64,
    pub host_ram_available_bytes: u64,
    pub host_ram_used_by_models_bytes: u64,
    pub rlimit_memlock_remaining_bytes: u64,
    pub persistent_scratch_capacity_bytes: u64,
    pub persistent_scratch_used_bytes: u64,
    pub effective_host_total_bytes: u64,
}

impl Default for warp_feasibility_budget_t {
    fn default() -> Self {
        // SAFETY: All fields are plain integer scalars; zero is a valid bit pattern.
        let mut out: Self = unsafe { std::mem::zeroed() };
        out.struct_size = size_of::<Self>() as u32;
        out
    }
}

const _: () = assert!(
    size_of::<warp_feasibility_budget_t>() == 168 && align_of::<warp_feasibility_budget_t>() == 8
);

#[repr(C)]
pub struct warp_format_file_t {
    _data: (),
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct warp_format_header_info_t {
    pub struct_size: u32,
    pub version: u32,
    pub arch_id: u32,
    pub section_count: u32,
    pub file_size: u64,
    pub header_crc32c: u32,
    pub reserved: u32,
    pub header_sha256: [u8; 32],
}

impl Default for warp_format_header_info_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: 0,
            arch_id: 0,
            section_count: 0,
            file_size: 0,
            header_crc32c: 0,
            reserved: 0,
            header_sha256: [0; 32],
        }
    }
}

const _: () = assert!(size_of::<warp_format_header_info_t>() == 64);

unsafe extern "C" {
    pub fn warp_prober_run(
        opts: *const warp_prober_options_t,
        out: *mut warp_prober_result_t,
    ) -> warp_status_t;

    pub fn warp_engine_create(
        opts: *const warp_engine_options_t,
        out_engine: *mut *mut warp_engine_t,
    ) -> warp_status_t;

    pub fn warp_engine_destroy(engine: *mut warp_engine_t) -> warp_status_t;

    pub fn warp_engine_event_fd(
        engine: *mut warp_engine_t,
        pipeline: warp_pipeline_t,
        out_fd: *mut c_int,
    ) -> warp_status_t;

    pub fn warp_model_load(
        engine: *mut warp_engine_t,
        cfg: *const warp_model_config_t,
        out_result: *mut warp_model_load_result_t,
    ) -> warp_status_t;

    pub fn warp_model_set_residency(
        engine: *mut warp_engine_t,
        model_id: *const c_char,
        target_residency: warp_residency_t,
    ) -> warp_status_t;

    pub fn warp_models_query(
        engine: *mut warp_engine_t,
        out_models: *mut warp_model_info_t,
        capacity: u32,
        out_count: *mut u32,
    ) -> warp_status_t;

    pub fn warp_staging_acquire(
        engine: *mut warp_engine_t,
        size_bytes: u64,
        out_lease: *mut warp_staging_lease_t,
    ) -> warp_status_t;

    pub fn warp_staging_release(engine: *mut warp_engine_t, lease_handle: u64) -> warp_status_t;

    pub fn warp_submit(engine: *mut warp_engine_t, req: *const warp_request_t) -> warp_status_t;

    pub fn warp_drain_events(
        engine: *mut warp_engine_t,
        pipeline: warp_pipeline_t,
        out_events: *mut warp_event_t,
        capacity: u32,
        out_count: *mut u32,
    ) -> warp_status_t;

    pub fn warp_output_release(engine: *mut warp_engine_t, slab_handle: u64) -> warp_status_t;

    pub fn warp_cancel(engine: *mut warp_engine_t, request_id: u64) -> warp_status_t;

    pub fn warp_answer_now(engine: *mut warp_engine_t, request_id: u64) -> warp_status_t;

    pub fn warp_status_message(status: warp_status_t) -> *const c_char;

    pub fn warp_engine_metrics(
        engine: *mut warp_engine_t,
        out_metrics: *mut warp_engine_metrics_t,
    ) -> warp_status_t;

    pub fn warp_cache_clear(engine: *mut warp_engine_t, model_id: *const c_char) -> warp_status_t;

    pub fn warp_format_open(
        path: *const c_char,
        out_file: *mut *mut warp_format_file_t,
    ) -> warp_status_t;

    pub fn warp_format_close(file: *mut warp_format_file_t);

    pub fn warp_format_header(
        file: *const warp_format_file_t,
        out_info: *mut warp_format_header_info_t,
    ) -> warp_status_t;

    pub fn warp_format_section_size(
        file: *const warp_format_file_t,
        name: *const c_char,
        out_bytes: *mut u64,
    ) -> warp_status_t;

    pub fn warp_format_read_section(
        file: *const warp_format_file_t,
        name: *const c_char,
        out_buf: *mut c_void,
        buf_capacity: u64,
        out_bytes: *mut u64,
    ) -> warp_status_t;

    pub fn warp_feasibility_inspect_path(
        model_path: *const c_char,
        out_spec: *mut warp_feasibility_model_spec_t,
    ) -> warp_status_t;

    pub fn warp_feasibility_budget_from_prober(
        prober: *const warp_prober_result_t,
        out_budget: *mut warp_feasibility_budget_t,
    ) -> warp_status_t;

    pub fn warp_feasibility_evaluate(
        spec: *const warp_feasibility_model_spec_t,
        budget: *const warp_feasibility_budget_t,
        req_cfg: *const warp_model_config_t,
        out_result: *mut warp_feasibility_t,
    ) -> warp_status_t;
}
