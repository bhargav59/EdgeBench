"""Host hardware detection and lightweight telemetry sampling."""

from __future__ import annotations

import platform
import re
import subprocess
import time

import psutil

from edgebench.models import HostInfo, TelemetrySample

_BYTES_PER_MB = 1024 * 1024
_UNIT_TO_MB: dict[str, float] = {
    "B": 1.0 / _BYTES_PER_MB,
    "K": 1.0 / 1024.0,
    "M": 1.0,
    "G": 1024.0,
    "T": 1024.0 * 1024.0,
}
_SWAP_PAIR_RE = re.compile(r"\b(total|used)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([BKMGT])", re.IGNORECASE)


def _run_cmd(args: list[str], timeout_s: float = 2.0) -> str | None:
    """Run a short diagnostic command and return stripped stdout, or None on failure."""
    try:
        completed = subprocess.run(
            args,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = completed.stdout.strip()
    return output or None


def parse_swapusage_mb(raw: str | None) -> tuple[float | None, float | None]:
    """Parse macOS ``sysctl -n vm.swapusage`` output into ``(total_mb, used_mb)``.

    Example input: ``"total = 2048.00M  used = 1207.44M  free = 840.56M  (encrypted)"``
    """
    if not raw:
        return (None, None)

    values: dict[str, float] = {}
    for key, number_str, unit in _SWAP_PAIR_RE.findall(raw):
        factor = _UNIT_TO_MB[unit.upper()]
        values[key.lower()] = round(float(number_str) * factor, 2)

    return (values.get("total"), values.get("used"))


def read_swap_mb() -> tuple[float | None, float | None]:
    """Return ``(total_mb, used_mb)`` swap usage for the current OS."""
    if platform.system() == "Darwin":
        raw = _run_cmd(["sysctl", "-n", "vm.swapusage"])
        total_mb, used_mb = parse_swapusage_mb(raw)
        if total_mb is not None or used_mb is not None:
            return (total_mb, used_mb)

    try:
        swap = psutil.swap_memory()
    except (OSError, RuntimeError):
        return (None, None)
    return (
        round(swap.total / _BYTES_PER_MB, 2),
        round(swap.used / _BYTES_PER_MB, 2),
    )


def get_git_sha() -> str | None:
    """Return the current short git commit SHA when running inside a git repository."""
    return _run_cmd(["git", "rev-parse", "--short", "HEAD"])


def collect_host_info() -> HostInfo:
    """Collect static host hardware details and current swap baseline."""
    system = platform.system()
    os_version = platform.release()
    cpu_brand = platform.processor() or platform.machine() or "unknown"

    if system == "Darwin":
        mac_ver = _run_cmd(["sw_vers", "-productVersion"])
        if mac_ver:
            os_version = mac_ver
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            cpu_brand = brand

    vm = psutil.virtual_memory()
    swap_total_mb, swap_used_mb = read_swap_mb()

    return HostInfo(
        os=system,
        os_version=os_version,
        arch=platform.machine(),
        cpu_brand=cpu_brand,
        cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
        ram_total_mb=round(vm.total / _BYTES_PER_MB, 2),
        swap_total_mb=swap_total_mb,
        swap_used_mb=swap_used_mb,
        python_version=platform.python_version(),
        git_sha=get_git_sha(),
    )


def sample_telemetry(run_id: str, stage: str) -> TelemetrySample:
    """Capture a single low-overhead CPU, RAM, and swap sample."""
    vm = psutil.virtual_memory()
    _, swap_used_mb = read_swap_mb()
    return TelemetrySample(
        run_id=run_id,
        stage=stage,
        ts_mono_ns=time.perf_counter_ns(),
        cpu_percent=round(float(psutil.cpu_percent(interval=None)), 2),
        ram_used_mb=round(vm.used / _BYTES_PER_MB, 2),
        ram_available_mb=round(vm.available / _BYTES_PER_MB, 2),
        swap_used_mb=swap_used_mb,
    )
