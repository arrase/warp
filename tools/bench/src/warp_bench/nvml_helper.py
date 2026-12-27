"""Lightweight ctypes NVML wrapper and background VRAM/throttle poller."""

from __future__ import annotations

import ctypes
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# HwSlowdown (0x08) | SwThermalSlowdown (0x20) | HwThermalSlowdown (0x40) | HwPowerBrakeSlowdown (0x80).
# Matches warp::kNvmlThrottleMask in src/internal/warp/nvml.hpp (excludes SwPowerCap 0x04, GpuIdle 0x01, etc.).
THROTTLE_MASK = 0xE8

_NVML_SUCCESS = 0
_NVML_ERROR_INSUFFICIENT_SIZE = 7
_NVML_CLOCK_SM = 1
_NVML_CLOCK_MEM = 2
_NVML_TEMPERATURE_GPU = 0
_BYTES_PER_MIB = 1024.0 * 1024.0
_NVML_VALUE_NOT_AVAILABLE_U64 = (1 << 64) - 1
_INITIAL_PROCESS_CAP = 16
_PROCESS_CAP_SLACK = 8
_DEFAULT_NVML_LIB = "libnvidia-ml.so.1"


_PROC_ROOT = Path("/proc")
_MIN_STAT_FIELDS = 3
_KIB_PER_MIB = 1024.0
_VM_RSS_RE = re.compile(r"^VmRSS:\s+(\d+)\s+kB$")
_VM_LCK_RE = re.compile(r"^VmLck:\s+(\d+)\s+kB$")


def _parse_proc_stat_ppid_pgid(raw_stat: str) -> tuple[int, int] | None:
    close_idx = raw_stat.rfind(")")
    if close_idx < 0:
        return None
    parts = raw_stat[close_idx + 1 :].split()
    # Fields after '(comm)': state(0), ppid(1), pgrp(2), ...
    if len(parts) < _MIN_STAT_FIELDS:
        return None
    try:
        return int(parts[1]), int(parts[2])
    except ValueError:
        return None


def _read_task_children(proc_root: Path, pid: int) -> list[int]:
    task_dir = proc_root / str(pid) / "task"
    try:
        tids = list(task_dir.iterdir())
    except OSError:
        return []
    children: list[int] = []
    for tid_dir in tids:
        try:
            raw = (tid_dir / "children").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        children.extend(int(token) for token in raw.split() if token.isdigit())
    return children


def _scan_proc_hierarchy(proc_root: Path) -> tuple[dict[int, list[int]], dict[int, int]] | None:
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return None
    children_by_ppid: dict[int, list[int]] = {}
    pgid_by_pid: dict[int, int] = {}
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            raw_stat = (entry / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        parsed = _parse_proc_stat_ppid_pgid(raw_stat)
        if parsed is not None:
            ppid, pgid = parsed
            children_by_ppid.setdefault(ppid, []).append(pid)
            pgid_by_pid[pid] = pgid
    return children_by_ppid, pgid_by_pid


def collect_process_tree_pids(root_pid: int, proc_root: Path = _PROC_ROOT) -> set[int]:
    """Return ``root_pid``, all its descendants, and (if process-group leader) its pgrp."""
    if root_pid <= 0:
        return set()
    scanned = _scan_proc_hierarchy(proc_root)
    if scanned is None:
        return {root_pid}
    children_by_ppid, pgid_by_pid = scanned

    tree: set[int] = {root_pid}
    stack = [root_pid]
    while stack:
        current = stack.pop()
        for child in (*children_by_ppid.get(current, ()), *_read_task_children(proc_root, current)):
            if child not in tree:
                tree.add(child)
                stack.append(child)

    if pgid_by_pid.get(root_pid) == root_pid:
        tree.update(pid for pid, pgid in pgid_by_pid.items() if pgid == root_pid)
    return tree


def _read_single_pid_host_ram_kib(pid: int, proc_root: Path) -> tuple[int, int]:
    try:
        text = (proc_root / str(pid) / "status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, 0
    rss_kib = 0
    lck_kib = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        rss_match = _VM_RSS_RE.match(line)
        if rss_match:
            rss_kib = int(rss_match.group(1))
            continue
        lck_match = _VM_LCK_RE.match(line)
        if lck_match:
            lck_kib = int(lck_match.group(1))
    return rss_kib, lck_kib


@dataclass(frozen=True)
class HostRamSnapshot:
    rss_mib: float
    vm_lck_mib: float = 0.0


@dataclass(frozen=True)
class HostRamPollSummary:
    before: HostRamSnapshot
    after: HostRamSnapshot
    rss_peak_mib: float
    vm_lck_peak_mib: float


def read_process_tree_host_ram_mib(
    root_pid: int | None,
    *,
    proc_root: Path = _PROC_ROOT,
) -> HostRamSnapshot:
    """Sum Linux /proc/<pid>/status VmRSS and VmLck (MiB) across ``root_pid``'s process tree."""
    if root_pid is None or root_pid <= 0:
        return HostRamSnapshot(rss_mib=0.0, vm_lck_mib=0.0)
    members = collect_process_tree_pids(root_pid, proc_root=proc_root)
    total_rss_kib = 0
    total_lck_kib = 0
    for member in members:
        rss_kib, lck_kib = _read_single_pid_host_ram_kib(member, proc_root)
        total_rss_kib += rss_kib
        total_lck_kib += lck_kib
    return HostRamSnapshot(
        rss_mib=float(total_rss_kib) / _KIB_PER_MIB,
        vm_lck_mib=float(total_lck_kib) / _KIB_PER_MIB,
    )


def sum_process_tree_vram_mib(
    root_pid: int,
    compute_procs: list[tuple[int, int]],
    *,
    proc_root: Path = _PROC_ROOT,
) -> float | None:
    """Sum NVML compute VRAM (MiB) across all PIDs belonging to ``root_pid``'s process tree."""
    target_pids = collect_process_tree_pids(root_pid, proc_root=proc_root)
    if not target_pids:
        return None
    total_bytes = 0
    matched = False
    for proc_pid, used_bytes in compute_procs:
        if proc_pid in target_pids and used_bytes != _NVML_VALUE_NOT_AVAILABLE_U64:
            total_bytes += used_bytes
            matched = True
    if not matched:
        return None
    return float(total_bytes) / _BYTES_PER_MIB


class NvmlUnavailableError(RuntimeError):
    """Raised when NVML cannot be loaded or initialized."""


class _NvmlMemory(ctypes.Structure):
    _fields_ = (
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    )


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = (
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    )


class _NvmlProcessInfoV2(ctypes.Structure):
    _fields_ = (
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    )


_NVML_MEMORY_V2_VERSION = ctypes.sizeof(_NvmlMemoryV2) | (2 << 24)


def is_throttled(reasons: int) -> bool:
    """Return True if any hardware/thermal throttle bit in THROTTLE_MASK (0xE8) is set."""
    return (reasons & THROTTLE_MASK) != 0


@dataclass(frozen=True)
class NvmlSnapshot:
    sm_clock_mhz: int
    mem_clock_mhz: int
    power_w: float
    temp_c: int
    clocks_event_reasons: int
    vram_used_mib: float
    vram_free_mib: float = 0.0
    vram_total_mib: float = 0.0


@dataclass(frozen=True)
class NvmlCaseTelemetry:
    sm_clock_mhz_before: int
    sm_clock_mhz_after: int
    mem_clock_mhz_before: int
    mem_clock_mhz_after: int
    power_w_before: float
    power_w_after: float
    temp_c_before: int
    temp_c_after: int
    clocks_event_reasons: int

    def to_dict(self) -> dict[str, int | float]:
        return {
            "clocks_event_reasons": self.clocks_event_reasons,
            "mem_clock_mhz_after": self.mem_clock_mhz_after,
            "mem_clock_mhz_before": self.mem_clock_mhz_before,
            "power_w_after": self.power_w_after,
            "power_w_before": self.power_w_before,
            "sm_clock_mhz_after": self.sm_clock_mhz_after,
            "sm_clock_mhz_before": self.sm_clock_mhz_before,
            "temp_c_after": self.temp_c_after,
            "temp_c_before": self.temp_c_before,
        }


@dataclass(frozen=True)
class PollSummary:
    before: NvmlSnapshot
    after: NvmlSnapshot
    vram_peak_mib: float
    clocks_event_reasons: int
    telemetry: NvmlCaseTelemetry


class NvmlBackend(Protocol):
    def read_snapshot(self, pid: int | None = None) -> NvmlSnapshot: ...

    def close(self) -> None: ...


class NullNvmlBackend:
    """Deterministic zero-telemetry backend when NVML is intentionally disabled or unavailable."""

    def read_snapshot(self, pid: int | None = None) -> NvmlSnapshot:
        _ = pid
        return NvmlSnapshot(
            sm_clock_mhz=0,
            mem_clock_mhz=0,
            power_w=0.0,
            temp_c=0,
            clocks_event_reasons=0,
            vram_used_mib=0.0,
            vram_free_mib=0.0,
            vram_total_mib=0.0,
        )

    def close(self) -> None:
        return


class CtypesNvmlBackend:
    """ctypes wrapper over libnvidia-ml.so.1 matching warp's C++ NVML contract."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        pci_bus_id: str | None = None,
        library_path: str = _DEFAULT_NVML_LIB,
    ) -> None:
        try:
            lib = ctypes.CDLL(library_path)
        except OSError as exc:
            raise NvmlUnavailableError(f"failed to load {library_path}: {exc}") from exc

        self._lib = lib
        self._initialized = False
        self._device = ctypes.c_void_p()
        self._bind_symbols()

        rc = int(self._fn_init())
        if rc != _NVML_SUCCESS:
            raise NvmlUnavailableError(f"nvmlInit_v2 failed with status {rc}")
        self._initialized = True

        if pci_bus_id and self._fn_device_by_pci is not None:
            dev_rc = int(self._fn_device_by_pci(pci_bus_id.encode("ascii"), ctypes.byref(self._device)))
        else:
            dev_rc = int(self._fn_device_by_index(device_index, ctypes.byref(self._device)))
        if dev_rc != _NVML_SUCCESS or not self._device.value:
            self.close()
            raise NvmlUnavailableError(f"failed to acquire NVML device handle (rc={dev_rc})")

    def _bind_symbols(self) -> None:
        lib = self._lib
        self._fn_init = lib.nvmlInit_v2
        self._fn_init.restype = ctypes.c_int

        self._fn_shutdown = lib.nvmlShutdown
        self._fn_shutdown.restype = ctypes.c_int

        self._fn_device_by_index = lib.nvmlDeviceGetHandleByIndex_v2
        self._fn_device_by_index.argtypes = (ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        self._fn_device_by_index.restype = ctypes.c_int

        self._fn_device_by_pci = getattr(lib, "nvmlDeviceGetHandleByPciBusId_v2", None)
        if self._fn_device_by_pci is not None:
            self._fn_device_by_pci.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p))
            self._fn_device_by_pci.restype = ctypes.c_int

        self._fn_clock_info = lib.nvmlDeviceGetClockInfo
        self._fn_clock_info.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._fn_clock_info.restype = ctypes.c_int

        self._fn_power_usage = lib.nvmlDeviceGetPowerUsage
        self._fn_power_usage.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint))
        self._fn_power_usage.restype = ctypes.c_int

        self._fn_temperature = lib.nvmlDeviceGetTemperature
        self._fn_temperature.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._fn_temperature.restype = ctypes.c_int

        self._fn_clocks_reasons = lib.nvmlDeviceGetCurrentClocksEventReasons
        self._fn_clocks_reasons.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong))
        self._fn_clocks_reasons.restype = ctypes.c_int

        self._fn_mem_v2 = getattr(lib, "nvmlDeviceGetMemoryInfo_v2", None)
        if self._fn_mem_v2 is not None:
            self._fn_mem_v2.argtypes = (ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2))
            self._fn_mem_v2.restype = ctypes.c_int

        self._fn_mem_v1 = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
        if self._fn_mem_v1 is not None:
            self._fn_mem_v1.argtypes = (ctypes.c_void_p, ctypes.POINTER(_NvmlMemory))
            self._fn_mem_v1.restype = ctypes.c_int

        self._fn_compute_procs = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        if self._fn_compute_procs is not None:
            self._fn_compute_procs.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(_NvmlProcessInfoV2),
            )
            self._fn_compute_procs.restype = ctypes.c_int

    def _query_clock(self, clock_type: int) -> int:
        val = ctypes.c_uint(0)
        if int(self._fn_clock_info(self._device, clock_type, ctypes.byref(val))) != _NVML_SUCCESS:
            return 0
        return int(val.value)

    def _query_power_w(self) -> float:
        val = ctypes.c_uint(0)
        if int(self._fn_power_usage(self._device, ctypes.byref(val))) != _NVML_SUCCESS:
            return 0.0
        return float(val.value) / 1000.0

    def _query_temp_c(self) -> int:
        val = ctypes.c_uint(0)
        if int(self._fn_temperature(self._device, _NVML_TEMPERATURE_GPU, ctypes.byref(val))) != _NVML_SUCCESS:
            return 0
        return int(val.value)

    def _query_clocks_reasons(self) -> int:
        val = ctypes.c_ulonglong(0)
        if int(self._fn_clocks_reasons(self._device, ctypes.byref(val))) != _NVML_SUCCESS:
            return 0
        return int(val.value)

    def _query_device_memory_mib(self) -> tuple[float, float, float]:
        if self._fn_mem_v2 is not None:
            mem_v2 = _NvmlMemoryV2(version=_NVML_MEMORY_V2_VERSION)
            if int(self._fn_mem_v2(self._device, ctypes.byref(mem_v2))) == _NVML_SUCCESS:
                return (
                    float(mem_v2.used) / _BYTES_PER_MIB,
                    float(mem_v2.free) / _BYTES_PER_MIB,
                    float(mem_v2.total) / _BYTES_PER_MIB,
                )
        if self._fn_mem_v1 is not None:
            mem_v1 = _NvmlMemory()
            if int(self._fn_mem_v1(self._device, ctypes.byref(mem_v1))) == _NVML_SUCCESS:
                return (
                    float(mem_v1.used) / _BYTES_PER_MIB,
                    float(mem_v1.free) / _BYTES_PER_MIB,
                    float(mem_v1.total) / _BYTES_PER_MIB,
                )
        return 0.0, 0.0, 0.0

    def _query_process_tree_vram_mib(self, pid: int) -> float | None:
        if self._fn_compute_procs is None:
            return None
        cap = _INITIAL_PROCESS_CAP
        for _ in range(4):
            buf = (_NvmlProcessInfoV2 * cap)()
            count = ctypes.c_uint(cap)
            rc = int(self._fn_compute_procs(self._device, ctypes.byref(count), buf))
            if rc == _NVML_SUCCESS:
                limit = min(int(count.value), cap)
                compute_procs = [(int(buf[idx].pid), int(buf[idx].usedGpuMemory)) for idx in range(limit)]
                return sum_process_tree_vram_mib(pid, compute_procs)
            if rc != _NVML_ERROR_INSUFFICIENT_SIZE:
                return None
            cap = int(count.value) + _PROCESS_CAP_SLACK
        return None

    def read_snapshot(self, pid: int | None = None) -> NvmlSnapshot:
        used_mib, free_mib, total_mib = self._query_device_memory_mib()
        if pid is not None:
            pid_mib = self._query_process_tree_vram_mib(pid)
            if pid_mib is not None:
                used_mib = pid_mib
        return NvmlSnapshot(
            sm_clock_mhz=self._query_clock(_NVML_CLOCK_SM),
            mem_clock_mhz=self._query_clock(_NVML_CLOCK_MEM),
            power_w=self._query_power_w(),
            temp_c=self._query_temp_c(),
            clocks_event_reasons=self._query_clocks_reasons(),
            vram_used_mib=used_mib,
            vram_free_mib=free_mib,
            vram_total_mib=total_mib,
        )

    def close(self) -> None:
        if self._initialized:
            self._initialized = False
            self._fn_shutdown()


class NvmlMonitor:
    """High-level NVML telemetry reader supporting deterministic backend injection."""

    def __init__(self, backend: NvmlBackend, *, available: bool = True) -> None:
        self._backend = backend
        self._available = available

    @classmethod
    def open(
        cls,
        *,
        device_index: int = 0,
        pci_bus_id: str | None = None,
        library_path: str = _DEFAULT_NVML_LIB,
    ) -> NvmlMonitor:
        backend = CtypesNvmlBackend(device_index=device_index, pci_bus_id=pci_bus_id, library_path=library_path)
        return cls(backend, available=True)

    @classmethod
    def try_open(
        cls,
        *,
        device_index: int = 0,
        pci_bus_id: str | None = None,
        library_path: str = _DEFAULT_NVML_LIB,
    ) -> NvmlMonitor:
        try:
            return cls.open(device_index=device_index, pci_bus_id=pci_bus_id, library_path=library_path)
        except NvmlUnavailableError:
            return cls(NullNvmlBackend(), available=False)

    @property
    def available(self) -> bool:
        return self._available

    def read_snapshot(self, pid: int | None = None) -> NvmlSnapshot:
        return self._backend.read_snapshot(pid=pid)

    @staticmethod
    def is_throttled(reasons: int) -> bool:
        return is_throttled(reasons)

    def close(self) -> None:
        self._backend.close()

    def __enter__(self) -> NvmlMonitor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class VramPeakPoller:
    """Background 50 ms poller tracking peak VRAM and OR-accumulated throttle reasons."""

    def __init__(
        self,
        monitor: NvmlMonitor,
        *,
        interval_s: float = 0.05,
        pid: int | None = None,
    ) -> None:
        if interval_s <= 0.0:
            raise ValueError("interval_s must be > 0")
        self._monitor = monitor
        self._interval_s = interval_s
        self._pid = pid
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._before: NvmlSnapshot | None = None
        self._peak_vram_mib = 0.0
        self._clocks_event_reasons = 0
        self._summary: PollSummary | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("VramPeakPoller is already running")
        self._stop_event.clear()
        self._summary = None
        before = self._monitor.read_snapshot(pid=self._pid)
        self._before = before
        self._peak_vram_mib = before.vram_used_mib
        self._clocks_event_reasons = before.clocks_event_reasons
        self._thread = threading.Thread(target=self._poll_loop, name="warp-nvml-poller", daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            snap = self._monitor.read_snapshot(pid=self._pid)
            with self._lock:
                self._peak_vram_mib = max(self._peak_vram_mib, snap.vram_used_mib)
                self._clocks_event_reasons |= snap.clocks_event_reasons

    def stop(self) -> PollSummary:
        if self._thread is None or self._before is None:
            raise RuntimeError("VramPeakPoller was not started")
        self._stop_event.set()
        self._thread.join(timeout=max(2.0, self._interval_s * 10.0))
        self._thread = None

        after = self._monitor.read_snapshot(pid=self._pid)
        with self._lock:
            peak_vram = max(self._peak_vram_mib, after.vram_used_mib)
            reasons = self._clocks_event_reasons | after.clocks_event_reasons

        before = self._before
        telemetry = NvmlCaseTelemetry(
            sm_clock_mhz_before=before.sm_clock_mhz,
            sm_clock_mhz_after=after.sm_clock_mhz,
            mem_clock_mhz_before=before.mem_clock_mhz,
            mem_clock_mhz_after=after.mem_clock_mhz,
            power_w_before=before.power_w,
            power_w_after=after.power_w,
            temp_c_before=before.temp_c,
            temp_c_after=after.temp_c,
            clocks_event_reasons=reasons,
        )
        summary = PollSummary(
            before=before,
            after=after,
            vram_peak_mib=peak_vram,
            clocks_event_reasons=reasons,
            telemetry=telemetry,
        )
        self._summary = summary
        return summary

    @property
    def summary(self) -> PollSummary | None:
        return self._summary

    def __enter__(self) -> VramPeakPoller:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._thread is not None:
            self.stop()


class HostRamPeakPoller:
    """Background 50 ms poller tracking per-process-tree Host RAM peak (VmRSS and VmLck)."""

    def __init__(
        self,
        *,
        pid: int | None = None,
        interval_s: float = 0.05,
        proc_root: Path = _PROC_ROOT,
    ) -> None:
        if interval_s <= 0.0:
            raise ValueError("interval_s must be > 0")
        self._pid = pid
        self._interval_s = interval_s
        self._proc_root = proc_root
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._before: HostRamSnapshot | None = None
        self._peak_rss_mib = 0.0
        self._peak_vm_lck_mib = 0.0
        self._summary: HostRamPollSummary | None = None

    def start(self) -> None:
        if self._running:
            raise RuntimeError("HostRamPeakPoller is already running")
        self._stop_event.clear()
        self._summary = None
        before = read_process_tree_host_ram_mib(self._pid, proc_root=self._proc_root)
        self._before = before
        self._peak_rss_mib = before.rss_mib
        self._peak_vm_lck_mib = before.vm_lck_mib
        self._running = True
        if self._pid is not None and self._pid > 0:
            self._thread = threading.Thread(target=self._poll_loop, name="warp-ram-poller", daemon=True)
            self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            snap = read_process_tree_host_ram_mib(self._pid, proc_root=self._proc_root)
            with self._lock:
                self._peak_rss_mib = max(self._peak_rss_mib, snap.rss_mib)
                self._peak_vm_lck_mib = max(self._peak_vm_lck_mib, snap.vm_lck_mib)

    def stop(self) -> HostRamPollSummary:
        if not self._running or self._before is None:
            raise RuntimeError("HostRamPeakPoller was not started")
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self._interval_s * 10.0))
            self._thread = None
        self._running = False

        after = read_process_tree_host_ram_mib(self._pid, proc_root=self._proc_root)
        with self._lock:
            peak_rss = max(self._peak_rss_mib, after.rss_mib)
            peak_vm_lck = max(self._peak_vm_lck_mib, after.vm_lck_mib)

        summary = HostRamPollSummary(
            before=self._before,
            after=after,
            rss_peak_mib=peak_rss,
            vm_lck_peak_mib=peak_vm_lck,
        )
        self._summary = summary
        return summary

    @property
    def summary(self) -> HostRamPollSummary | None:
        return self._summary

    def __enter__(self) -> HostRamPeakPoller:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._running:
            self.stop()


def wait_for_clean_vram(
    monitor: NvmlMonitor,
    *,
    max_used_mib: float,
    timeout_s: float = 15.0,
    poll_interval_s: float = 0.25,
) -> NvmlSnapshot:
    """Wait until device-wide VRAM settles at or below max_used_mib and GPU is not throttled."""
    deadline = time.monotonic() + timeout_s
    snap = monitor.read_snapshot()
    while (snap.vram_used_mib > max_used_mib or is_throttled(snap.clocks_event_reasons)) and (
        time.monotonic() < deadline
    ):
        time.sleep(poll_interval_s)
        snap = monitor.read_snapshot()
    if snap.vram_used_mib > max_used_mib:
        raise RuntimeError(
            f"GPU VRAM did not settle below {max_used_mib:.1f} MiB within {timeout_s:.1f}s "
            f"(still {snap.vram_used_mib:.1f} MiB used)"
        )
    if is_throttled(snap.clocks_event_reasons):
        raise RuntimeError(
            f"GPU remained thermally/hardware throttled after {timeout_s:.1f}s "
            f"(clocks_event_reasons=0x{snap.clocks_event_reasons:x})"
        )
    return snap
