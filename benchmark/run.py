#!/usr/bin/env python3
"""Build and compare the Python and native FIDESlib CKKS paths on one GPU."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import fmean, stdev
import subprocess
import sqlite3
import sys

from cuda_trace import capture

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "build"
GROUPS = {"leveled": ("add", "add_cold_operand", "mult", "mult_cold_operand", "rotate",
                      "rotate_cold_operand", "rotate_cold_key", "reload_wait", "offload"),
          "bootstrap": ("bootstrap", "bootstrap_cold_operand", "bootstrap_cold_key"),
          "fe_fbt": ("fe_fbt", "fe_fbt_cold_operand", "fe_fbt_cold_key")}
# Worker name, owning timing group, measured row, JSON trace field.
TRACES = {
    "trace": ("leveled", "add_cold_operand", "traces"),
    "key_trace": ("leveled", "rotate_cold_key", "key_traces"),
    "bootstrap_trace": ("bootstrap", "bootstrap_cold_key", "bootstrap_traces"),
    "fe_fbt_trace": ("fe_fbt", "fe_fbt_cold_key", "fe_fbt_traces"),
}
TRACE_FIELDS = {row: field for _, row, field in TRACES.values()}


def info(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_profiles(path):
    p = json.loads(path.read_text())
    fields = ("log_n", "leveled_depth", "bootstrap_depth", "fe_depth",
              "first_mod_bits", "scaling_mod_bits", "large_digits")
    if any(type(p[k]) is not int or p[k] < 1 for k in fields):
        raise ValueError(f"{path}: expected positive integer parameters")
    if not 2 <= p["log_n"] <= 30:
        raise ValueError(f"{path}: log_n must be between 2 and 30")
    if len(p["level_budget"]) != 2 or any(type(v) is not int or v < 1 for v in p["level_budget"]):
        raise ValueError(f"{path}: expected two positive level budgets")
    full = 1 << (p["log_n"] - 1)
    sizes = {"full": full, "half": full // 2}
    if "slots" in p and "packings" not in p:
        slots = p["slots"]
        if type(slots) is not int or not 1 <= slots <= full or slots & (slots - 1):
            raise ValueError(f"{path}: slots must be a power of two within N/2")
        packing = next((name for name, size in sizes.items() if size == slots), "custom")
        return {path.stem: dict(p, packing=packing)}
    modes = p.pop("packings", None)
    if ("slots" in p or not isinstance(modes, list) or not modes
            or any(m not in ("half", "full") for m in modes) or len(set(modes)) != len(modes)):
        raise ValueError(f"{path}: specify slots or a list of distinct half/full packings")
    return {f"{path.stem}-{m}": dict(p, packing=m, slots=sizes[m]) for m in modes}


def samples(output, group, count):
    rows = {op: [] for op in GROUPS[group]}
    for line in output.splitlines():
        if line.startswith("SAMPLE "):
            _, op, host, total, error = line.split()
            host, total, error = map(float, (host, total, error))
            if not (0 <= host <= total and math.isfinite(total) and 0 <= error <= .001):
                raise ValueError(f"invalid sample: {line}")
            rows[op].append(dict(submit_ms=host, wall_ms=total, max_abs_error=error))
    if any(len(values) != count for values in rows.values()):
        raise ValueError(f"incomplete samples for {group}")
    return rows


def write_report(folder, report):
    meta = report["machine"]
    gpu = meta.get("gpu") or {}
    lines = ["# PyFIDESlib benchmark", "", f"{report['started_utc']} · {meta['cpu']} · {gpu.get('name', 'GPU unknown')}",
             "", f"{report['warmup']} warm-ups and {report['repeats']} timed repetitions per operation.",
             "", "Times in ms, mean ± sample standard deviation. Δ is the difference of the Python and C++ means. "
             "Submit ends at API return. Wall ends after GPU sync. Each trace is a single capture."]
    lines.extend(["", "Cold wall means include the slowdown relative to the preceding resident operation. "
                  "cold_operand starts with the input ciphertext(s) in RAM. cold_key starts with the input in VRAM "
                  "and the rotation key(s) in RAM. For bootstrap and FE-FBT it also evicts the transform matrices."])
    for name, result in report["profiles"].items():
        workers = result["workers"]
        p = result["parameters"]
        lines.extend(["", f"## {name} ({p['packing']} packing, {p['slots']:,} slots)", "",
                      "| Operation | Python wall | C++ wall | Δ wall | Python submit | C++ submit | Δ submit | Copy without kernel, Python / C++ |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        summary = result["distribution_ms"] = {}
        for op in (op for ops in GROUPS.values() for op in ops):
            if not any(op in w for w in workers.values()):
                continue
            row = summary[op] = {}
            cells = []
            for key in ("wall_ms", "submit_ms"):
                for backend, worker in workers.items():
                    if op not in worker:
                        cells.append("—")
                        continue
                    values = [s[key] for s in worker[op]]
                    mean = fmean(values)
                    std = stdev(values, xbar=mean) if len(values) > 1 else None
                    row.setdefault(backend, {})[key] = dict(mean=mean, std=std)
                    spread = f"{std:.2f}" if std is not None else "—"
                    cells.append(f"{mean:.2f} ± {spread}")
                if "python" in row and "cpp" in row:
                    delta = row["python"][key]["mean"] - row["cpp"][key]["mean"]
                    cells.append(f"{delta:.2f}")
                else:
                    cells.append("—")
            base, suffix, _ = op.partition("_cold_")
            if suffix:
                stats = result.setdefault("memory_pressure", {}).setdefault(op, {})
                for col, backend in enumerate(workers):
                    if backend in row:
                        hot = summary[base][backend]["wall_ms"]["mean"]
                        cold = row[backend]["wall_ms"]["mean"]
                        if hot > 0:
                            stats[backend] = dict(resident_ms=hot, evicted_ms=cold,
                                                  extra_ms=cold-hot, slowdown=cold/hot)
                            cells[col] += f" (**{cold/hot:.2f}×**)"
            traces = result.get(TRACE_FIELDS.get(op), {})
            cells.append(" / ".join(f"{traces[b]['copy_without_kernel_ms']:.2f}" if b in traces else "—"
                                    for b in ("python", "cpp")) if traces else "—")
            lines.append(f"| {op} | " + " | ".join(cells) + " |")
        # Keep the existing JSON field for consumers of the original report.
        add = result.get("memory_pressure", {}).get("add_cold_operand", {})
        result["cold_add_penalty_ms"] = {backend: stats["extra_ms"] for backend, stats in add.items()}
    if report["errors"]:
        lines += ["", "## Failed cases", ""] + [f"- {e}" for e in report["errors"]]
    (folder / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (folder / "results.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="append", type=Path, help="HE JSON (repeatable, defaults to both profiles)")
    parser.add_argument("--device", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                        help="one CUDA_VISIBLE_DEVICES selector (default: first visible device)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--memory-only", action="store_true", help="run the leveled and memory pressure cases only")
    parser.add_argument("--trace", action="store_true", help="measure exposed memcpy time with Nsight Systems")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1 or not args.device or "," in args.device:
        parser.error("select one GPU, nonnegative warm-up and at least one repetition")
    profiles = {}
    for path in args.profile or sorted((HERE / "he_parameters").glob("*.json")):
        for name, profile in load_profiles(path).items():
            if name in profiles:
                parser.error(f"duplicate profile name {name}")
            profiles[name] = profile
    subprocess.run(["cmake", "-S", ROOT, "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DPython_EXECUTABLE={sys.executable}"], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--target", "_core", "fides_benchmark", "-j4"], check=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device)
    env.setdefault("OMP_NUM_THREADS", "4")
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    machine = dict(host=platform.node(), os=platform.platform(), cpu=cpu, python=sys.version,
                   ram_kib=int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                                    if line.startswith("MemTotal:"))),
                   device_selector=args.device, omp_threads=env["OMP_NUM_THREADS"],
                   revision=info("git", "-C", ROOT, "rev-parse", "HEAD"),
                   fideslib_revision=info("git", "-C", BUILD/"_deps/fideslib-src", "rev-parse", "HEAD"),
                   nvcc=info("nvcc", "--version"),
                   fideslib_env={k: v for k, v in env.items() if k.startswith("FIDESLIB_")})
    # The benchmark often runs from a working tree before its first commit.
    source = hashlib.sha256()
    for path in [HERE / "native.cpp", HERE / "python_worker.py", HERE / "run.py", HERE / "cuda_trace.py",
                 ROOT / "src/bindings.cpp", ROOT / "CMakeLists.txt"]:
        source.update(path.read_bytes())
    machine["source_sha256"] = source.hexdigest()
    report = dict(schema_version=3, started_utc=datetime.now(timezone.utc).isoformat(), machine=machine,
                  warmup=args.warmup, repeats=args.repeats, profiles={}, errors=[])
    args.output.mkdir(parents=True, exist_ok=True)
    for name, p in profiles.items():
        result = dict(parameters=p, workers={"python": {}, "cpp": {}}, ciphertext_bytes={}, rotation_key_bytes={}, traces={}, key_traces={})
        report["profiles"][name] = result
        for backend, program in (("python", [sys.executable, HERE / "python_worker.py"]),
                                 ("cpp", [BUILD / "fides_benchmark"])):
            groups = ["leveled"] if args.memory_only else list(GROUPS)
            captures = [name for name, (owner, _, _) in TRACES.items() if args.trace and owner in groups]
            for group in [*groups, *captures]:
                owner = TRACES[group][0] if group in TRACES else group
                depth = p[{"bootstrap": "bootstrap_depth", "fe_fbt": "fe_depth"}.get(owner, "leveled_depth")]
                common = [p["log_n"], p["slots"], depth, *p["level_budget"], p["first_mod_bits"],
                          p["scaling_mod_bits"], p["large_digits"]]
                counts = [0, 1] if group in TRACES else [args.warmup, args.repeats]
                command = [*program, group, *map(str, common + counts)]
                print(f"{name} {backend} {group}", flush=True)
                try:
                    if group in TRACES:
                        trace_key = TRACES[group][2]
                        result.setdefault(trace_key, {})[backend] = capture(command, env)
                    else:
                        run = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT)
                        if run.returncode:
                            raise RuntimeError(f"exit {run.returncode}\n{run.stdout[-1600:]}")
                        result["workers"][backend].update(samples(run.stdout, group, args.repeats))
                        for line in run.stdout.splitlines():
                            if line.startswith("BYTES "):
                                result["ciphertext_bytes"][backend] = int(line.split()[1])
                            if line.startswith("BOOT_BYTES "):
                                _, keys, matrices = line.split()
                                material = result.setdefault("bootstrap_material_bytes", {}).setdefault(group, {})
                                material[backend] = dict(rotation_keys=int(keys), transform_matrices=int(matrices))
                            if line.startswith("KEY_BYTES "):
                                result["rotation_key_bytes"][backend] = int(line.split()[1])
                            if line.startswith("PCI "):
                                fields = "name,uuid,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max"
                                gpu = info("nvidia-smi", "-i", line.split()[1], f"--query-gpu={fields}",
                                           "--format=csv,noheader")
                                if gpu:
                                    machine["gpu"] = dict(zip(fields.split(","), next(csv.reader(
                                        [gpu], skipinitialspace=True))))
                except (OSError, RuntimeError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
                    message = f"{name} {backend} {group}: {exc}"
                    report["errors"].append(message)
                    print(message, file=sys.stderr)
                write_report(args.output, report)
    print(args.output.resolve())
    return bool(report["errors"])


if __name__ == "__main__":
    sys.exit(main())
