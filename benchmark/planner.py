"""Measure repeated CKKS graphs with demand caching and the memory planner."""

import argparse
import csv
import ctypes
import hashlib
import importlib.machinery
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODES = ("Demand", "Flush", "Trace", "NextUse", "Prefetch")
CASES = ("cycle1", "cycle3", "cycle5", "reuse3", "hoist3", "epoch-cache", "epoch", "bootstrap")
CYCLE = (1, 2, 3, 4, 5) * 2
REUSE = (1, 2, 3, 4, 2, 3, 5)
GROUPS = ((1, 2), (3, 4), (2, 3), (4, 5))
SEED = 1742


class Workload:
    def __init__(self, case):
        import fideslib_py as fhe

        self.case = case
        boot = case == "bootstrap"
        epoch = case.startswith("epoch")
        ring, depth = (8192, 30) if boot else (16384, 6)
        slots = ring // 2
        p = fhe.CCParams()
        p.SetSecurityLevel(fhe.HEStd_NotSet)  # small test rings, no security claim
        p.SetRingDim(ring)
        p.SetBatchSize(slots)
        p.SetMultiplicativeDepth(depth)
        p.SetScalingModSize(59 if boot else 50)
        p.SetFirstModSize(60)
        p.SetNumLargeDigits(3)
        p.SetScalingTechnique(fhe.FLEXIBLEAUTO)
        p.SetKeySwitchTechnique(fhe.HYBRID)
        p.SetDevices([0])
        p.SetCiphertextAutoload(True)
        p.SetPlaintextAutoload(True)
        if boot:
            p.SetSecretKeyDist(fhe.SPARSE_ENCAPSULATED)
        self.cc = cc = fhe.GenCryptoContext(p)
        for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE, fhe.ADVANCEDSHE):
            cc.Enable(feature)
        if boot:
            cc.Enable(fhe.FHE)
        keys = cc.KeyGen()
        self.secret = keys.secretKey
        if boot:
            cc.EvalMultKeyGen(keys.secretKey)
            cc.EvalBootstrapSetup([4, 4], [0, 0], slots)
            cc.EvalBootstrapKeyGen(keys.secretKey, slots)
            cc.SetBootstrapCache(1 << 40)
        else:
            cc.EvalRotateKeyGen(keys.secretKey, list(range(1, 6)))
            if case == "epoch":
                cc.SetVRAMBudget(1 << 40)
            else:
                cc.SetRotationKeyCache(0)
        cc.LoadContext(keys.publicKey)
        rng = random.Random(SEED)
        vectors = [[rng.uniform(0.01, 0.02) for _ in range(slots)] for _ in range(5 if epoch else 1)]
        self.inputs = [cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(
            v, 1, depth - 1 if boot else 0, slots)) for v in vectors]
        for ct in self.inputs:
            cc.LoadCiphertext(ct)
        if boot:
            self.expected = vectors[0]
            cc.EvalBootstrap(self.inputs[0], 2, 8)
            total = cc.GetBootstrapCacheResidentBytes()
            if total <= 0:
                raise RuntimeError("empty bootstrap cache")
            cc.SetBootstrapCache(total // 2)
        else:
            cc.EvalRotate(self.inputs[0], 1)
            key = cc.GetRotationKeyCacheResidentBytes()
            if key <= 0:
                raise RuntimeError("empty rotation key cache")
            self.groups = GROUPS if case == "hoist3" else [
                (i,) for i in (REUSE if case == "reuse3" else CYCLE)]
            if epoch:
                self.weights = [cc.MakeCKKSPackedPlaintext([float(k)] * slots) for k in range(1, 6)]
                self.cold()
                cc.ClearAuxiliaryPolyPool()
                if case == "epoch":
                    cc.SetVRAMBudget(cc.GetMemoryStats().trackedBytes + 8 * key)
                else:
                    cc.SetRotationKeyCache(3 * key)
                    cc.SetPlaintextCache(3 * ring * 8)
                    cc.SetCiphertextCache(6 * 4 * (depth + 1) * ring * 8)
            else:
                cc.SetRotationKeyCache(int(case[-1]) * key)
            self.expected = [sum((k if epoch else 1) * vectors[k - 1 if epoch else 0][(j + k) % slots]
                                 for group in self.groups for k in group) for j in range(slots)]
        self.cold()

    def cold(self):
        cc = self.cc
        if self.case == "bootstrap":
            cc.OffloadBootstrapPrecomputation()
        else:
            cc.OffloadRotationKeys()
            if self.case.startswith("epoch"):
                cc.OffloadPlaintexts()
                cc.OffloadCiphertexts()

    def run(self, flush):
        cc = self.cc
        if self.case == "bootstrap":
            return cc.EvalBootstrap(self.inputs[0], 2, 8)
        result = None
        for group in self.groups:
            if flush:
                self.cold()
            if self.case == "hoist3":
                terms = cc.EvalFastRotation(self.inputs[0], list(group))
            else:
                k = group[0]
                x = self.inputs[0]
                if self.case.startswith("epoch"):
                    x = cc.EvalMult(self.inputs[k - 1], self.weights[k - 1])
                terms = [cc.EvalRotate(x, k)]
                del x
            for term in terms:
                result = term if result is None else cc.EvalAdd(result, term)
            del term, terms
        return result

    def check(self, out):
        pt = self.cc.Decrypt(self.secret, out)
        pt.SetLength(len(self.expected))
        errors = [abs(x - y) for x, y in zip(pt.GetRealPackedValue(), self.expected, strict=True)]
        if not all(e <= 1e-5 for e in errors):
            raise ValueError(f"{self.case} failed CKKS validation, max error {max(errors)}")
        return max(errors)


def sample(work, mode, phase, capture=False):
    cc = work.cc
    planned = mode in ("Trace", "NextUse", "Prefetch")
    if phase != "warm":
        work.cold()
    cc.Synchronize()
    cc.ResetMemoryStats()
    initial = cc.GetMemoryStats()
    if capture:
        from fideslib_py import _core
        runtime = ctypes.CDLL(_core.__file__)
        if runtime.cudaProfilerStart():
            raise RuntimeError("cudaProfilerStart failed")
    start = perf_counter_ns()
    if planned:
        cc.BeginExecution(work.case)
    entered = perf_counter_ns()
    out = work.run(mode == "Flush")
    if planned:
        cc.EndExecution()
    submitted = perf_counter_ns()
    cc.Synchronize()
    end = perf_counter_ns()
    if capture and runtime.cudaProfilerStop():
        raise RuntimeError("cudaProfilerStop failed")
    m = cc.GetMemoryStats()
    row = dict(case=work.case, mode=mode, phase=phase, wall_ms=(end-start)/1e6,
               submit_ms=(submitted-start)/1e6, entry_ms=(entered-start)/1e6 if planned else 0,
               drain_ms=(end-submitted)/1e6, vram=cc.GetVRAMBudget(),
               rotation_limit=cc.GetRotationKeyCache(), bootstrap_limit=cc.GetBootstrapCache(),
               pt_limit=cc.GetPlaintextCache(), ct_limit=cc.GetCiphertextCache(),
               start_tracked=initial.trackedBytes, start_resident=initial.residentBytes)
    for name in ("peakTrackedBytes", "peakBudgetExcess", "peakWorkingSetBytes", "slabReservedBytes",
                 "pinnedHostBytes", "hostSnapshotBytes", "h2dBytes", "d2hBytes", "h2dTransfers",
                 "d2hTransfers", "overBudgetOperations", "residentBytes"):
        row[name] = getattr(m, name)
    for name in ("rotationKeys", "bootstrap", "plaintexts", "ciphertexts"):
        cache = getattr(m, name)
        row[name + "_h2d"] = cache.h2dBytes
        row[name + "_excess"] = cache.budgetExcess
        row[name + "_resident"] = cache.residentBytes
    if planned:
        stats = cc.GetMemoryPlannerStats(work.case)
        for name in ("fallback", "replayed", "reusedTransferPlan", "divergences", "peakInFlightBytes",
                     "peakWorkspaceBytes", "peakPlannedBytes"):
            row[name] = getattr(stats, name)
        row["effective"] = stats.effectiveMode.name
        for name in ("requests", "hits", "pendingRequests", "loads", "evictions", "prefetches",
                     "readyPrefetches", "latePrefetches", "unusedPrefetches", "unusedBytes",
                     "budgetSkips", "synchronizedEvictions", "readerStreamWaits", "transferHostWaits",
                     "asyncOffloads", "rotationPrefetches", "plaintextPrefetches", "ciphertextPrefetches",
                     "bootstrapPrefetches"):
            row[name] = getattr(stats.last, name)
    row["max_error"] = work.check(out)
    return row


def worker(args):
    import fideslib_py as fhe

    work = Workload(args.worker)
    cc = work.cc
    mode = args.mode
    rows = []
    # Prime CUDA kernels, allocator and context before any first-pass comparison.
    sample(work, "Demand", "cold")
    if mode not in ("Demand", "Flush"):
        options = fhe.PlannerOptions(autoBindOperands=not args.no_auto_bind)
        cc.EnableMemoryPlanner(getattr(fhe.PlannerMode, mode), options)
    for phase in ("first", "replay", "warm", "cold"):
        series = phase in ("warm", "cold")
        if series:
            for _ in range(args.warmup):
                sample(work, mode, phase)
            if args.capture:
                sample(work, mode, phase, capture=True)
                return
        for i in range(args.repeats if series else 1):
            rows.append(dict(block=args.block, index=i, **sample(work, mode, phase)))
    args.worker_file.write_text(json.dumps(rows))


def write_csv(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metadata(args, destination):
    from datetime import datetime, timezone

    def command(*cmd):
        return subprocess.check_output(cmd, text=True).strip()

    info = dict(utc=datetime.now(timezone.utc).isoformat(), seed=SEED, python=sys.version,
                command=sys.argv, blocks=args.blocks, repeats=args.repeats, warmup=args.warmup,
                omp_num_threads=os.environ.get("OMP_NUM_THREADS", "4"),
                gpu=command("nvidia-smi", "-i", args.device, "--query-gpu=name,uuid,driver_version",
                            "--format=csv,noheader"))
    for root in (ROOT, ROOT.parent / "FIDESlib"):
        if (root / ".git").exists():
            info[root.name] = dict(head=command("git", "-C", root, "rev-parse", "HEAD"),
                                   changes=command("git", "-C", root, "status", "--short"))
    spec = importlib.machinery.PathFinder.find_spec("fideslib_py._core", [str(ROOT / "fideslib_py")])
    if spec is None:
        raise RuntimeError("build PyFIDESlib with a planner-enabled FIDESlib checkout")
    info["cuda"] = command("nvcc", "--version")
    if args.trace or args.trace_only:
        info["nsys"] = command("nsys", "--version")
    for path in (Path(__file__), Path(__file__).with_name("cuda_trace.py"), Path(spec.origin)):
        info[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    destination.write_text(json.dumps(info, indent=2) + "\n")


def report(output, rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["case"], row["phase"], row["mode"]), []).append(row)
    summary = {}
    for (case, phase, mode), samples in groups.items():
        times = sorted(r["wall_ms"] for r in samples)
        stats = dict(case=case, phase=phase, mode=mode, n=len(times), median_ms=statistics.median(times),
                     p95_ms=times[math.ceil(0.95 * len(times)) - 1], stdev_ms=statistics.pstdev(times),
                     fallbacks=sum(bool(r.get("fallback")) for r in samples),
                     max_error=max(r["max_error"] for r in samples))
        for field in ("entry_ms", "submit_ms", "drain_ms", "h2dBytes", "d2hBytes", "h2dTransfers",
                      "hits", "loads", "prefetches", "readyPrefetches", "latePrefetches",
                      "unusedPrefetches", "synchronizedEvictions", "transferHostWaits"):
            if field in samples[0]:
                stats[field] = statistics.median(r[field] for r in samples)
        for field in ("peakTrackedBytes", "peakBudgetExcess", "slabReservedBytes", "pinnedHostBytes",
                      "divergences", "rotationKeys_excess", "bootstrap_excess", "plaintexts_excess",
                      "ciphertexts_excess"):
            if field in samples[0]:
                stats[field] = max(r[field] for r in samples)
        summary[case, phase, mode] = stats
    write_csv(output / "summary.csv", summary.values())
    comparisons = []
    for case, phase, mode in summary:
        if mode != "Prefetch" or phase not in ("warm", "cold"):
            continue

        def latency(m, state=phase):
            return summary[case, state, m]["median_ms"]

        best = min((m for m in MODES[:-1] if (case, phase, m) in summary), key=latency)
        saving = latency(best) - latency(mode)
        extra = sum(latency(mode, s) - latency(best, s) for s in ("first", "replay"))
        comparisons.append(dict(case=case, phase=phase, best_sync=best,
                                reduction_pct=100 * saving / latency(best),
                                extra_first_two_ms=extra,
                                further_steps=math.ceil(max(extra, 0) / saving) if saving > 0 else None))
    write_csv(output / "comparisons.csv", comparisons)


def run(args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device)
    env.setdefault("OMP_NUM_THREADS", "4")

    def command(case, mode):
        cmd = [sys.executable, __file__, "--worker", case, "--mode", mode,
               "--warmup", str(args.warmup), "--repeats", str(args.repeats)]
        if args.no_auto_bind:
            cmd.append("--no-auto-bind")
        return cmd

    if not args.trace_only:
        metadata(args, args.output / "environment.json")
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.json"
            for case in args.cases:
                modes = [m for m in MODES if not (case == "bootstrap" and m == "Flush")]
                for block in range(args.blocks):
                    for mode in (modes if block % 2 == 0 else reversed(modes)):
                        print(case, block, mode, flush=True)
                        cmd = command(case, mode) + ["--block", str(block), "--worker-file", str(path)]
                        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
                        rows.extend(json.loads(path.read_text()))
                        path.unlink()
                write_csv(args.output / "samples.csv", rows)
        report(args.output, rows)

    if args.trace or args.trace_only:
        from cuda_trace import capture

        metadata(args, args.output / "trace-environment.json")
        traces = []
        for case in args.cases:
            if case in ("cycle5", "hoist3"):
                continue  # no warm key transfers
            for mode in ("Demand", "NextUse", "Prefetch"):
                print("Nsight", case, mode, flush=True)
                traces.append(dict(case=case, mode=mode, **capture(command(case, mode) + ["--capture"], env)))
            write_csv(args.output / "traces.csv", traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark/results/planner")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15, help="samples per block and cache state")
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--trace", action="store_true", help="capture separate warm Nsight Systems runs")
    parser.add_argument("--trace-only", action="store_true", help="collect only the separate Nsight runs")
    parser.add_argument("--no-auto-bind", action="store_true", help="disable automatic operand discovery")
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--worker-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--block", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--capture", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        if not args.device or "," in args.device:
            parser.error("select exactly one GPU")
        if len(set(args.cases)) != len(args.cases):
            parser.error("each case must appear only once")
        if min(args.repeats, args.blocks, args.warmup) < 1:
            parser.error("repeats, blocks and warmup must be positive")
        args.output.mkdir(exist_ok=True, parents=True)
        run(args)
