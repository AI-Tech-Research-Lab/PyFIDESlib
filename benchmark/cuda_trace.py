"""Measure non-overlapped host/device copies across all streams in the captured operation."""
import sqlite3
import subprocess
import tempfile
from pathlib import Path


def summarize(db):
    copies = list(db.execute("SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                             "WHERE copyKind IN (1, 2)"))
    kernels = list(db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL"))
    if not kernels or not any(kind == 1 for _, _, kind, _ in copies):
        raise ValueError("trace is missing H2D transfers or compute kernels")
    # Sweep interval endpoints. Concurrent copy engines and streams contribute wall time once.
    events = [(t, dc, 0) for start, end, _, _ in copies for t, dc in ((start, 1), (end, -1))]
    events += [(t, 0, dk) for start, end in kernels for t, dk in ((start, 1), (end, -1))]
    copying = computing = exposed = copy_ns = idle_ns = 0
    prev = min(t for t, _, _ in events)
    for t, dc, dk in sorted(events):
        if copying:
            copy_ns += t - prev
            if not computing:
                exposed += t - prev
        elif not computing:
            idle_ns += t - prev
        copying += dc
        computing += dk
        prev = t
    # Host synchronization may overlap device work. Keep it separate from GPU gaps.
    syncs = list(db.execute("""
        SELECT s.value, r.end - r.start
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id
        WHERE s.value LIKE 'cuda%Synchronize%' OR s.value LIKE 'cudaStreamWaitEvent%'
    """))
    return {"host_sync_ms": sum(ns for name, ns in syncs if "Synchronize" in name) / 1e6,
            "device_sync_calls": sum(name.startswith("cudaDeviceSynchronize") for name, _ in syncs),
            "stream_wait_calls": sum(name.startswith("cudaStreamWaitEvent") for name, _ in syncs),
            "no_kernel_or_host_copy_ms": idle_ns / 1e6,
            "copy_without_kernel_ms": exposed / 1e6, "copy_active_ms": copy_ns / 1e6,
            "h2d_bytes": sum(n for _, _, k, n in copies if k == 1),
            "d2h_bytes": sum(n for _, _, k, n in copies if k == 2)}


def capture(command, env):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "cold"
        subprocess.run(["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                        "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                        "-o", base, *command], env=env, check=True, stdout=subprocess.DEVNULL)
        path = base.with_suffix(".sqlite")
        subprocess.run(["nsys", "export", "--type=sqlite", "-o", path, base.with_suffix(".nsys-rep")],
                       check=True, stdout=subprocess.DEVNULL)
        with sqlite3.connect(path) as db:
            return summarize(db)
