"""Single-GPU planner integration. Run with the planner-enabled extension and --all."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fideslib_py as fhe
from test_rotation_key_cache import decrypt, load, make_context, maxdiff, vec


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cc = make_context(mult_depth=4)
        cls.keys = load(cls.cc, 0, range(1, 6))
        cls.values = vec()
        cls.input = cls.cc.Encrypt(cls.keys.publicKey, cls.cc.MakeCKKSPackedPlaintext(cls.values))
        cls.cc.EvalRotate(cls.input, 1)
        cls.size = cls.cc.GetRotationKeyCacheResidentBytes()
        assert cls.size > 0

    def setUp(self):
        self.cc.DisableMemoryPlanner()
        self.cc.SetVRAMBudget(None)
        self.cc.OffloadRotationKeys()
        self.cc.SetRotationKeyCache(3 * self.size)
        self.cc.SetCiphertextCache(None)
        self.cc.SetPlaintextCache(None)
        self.cc.EnableMemoryPlanner()

    def tearDown(self):
        self.cc.DisableMemoryPlanner()

    def check_slots(self, ct, values):
        actual = decrypt(self.cc, self.keys.secretKey, ct)
        self.assertLess(maxdiff(actual, values[:len(actual)]), 1e-5)

    def trace(self, name):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trace.json"
            self.cc.ExportExecutionTrace(name, path)
            return json.loads(path.read_text())

    def test_stats_without_planner(self):
        cc = self.cc
        cc.DisableMemoryPlanner()
        cc.LoadCiphertext(self.input)
        cc.OffloadPlaintexts()
        weight = cc.MakeCKKSPackedPlaintext(self.values)
        cc.OffloadPlaintexts()
        cc.ResetMemoryStats()
        before = cc.GetMemoryStats()
        self.assertIsNone(before.budgetBytes)
        self.assertIsNone(before.plaintexts.limitBytes)
        self.assertEqual(before.rotationKeys.limitBytes, 3 * self.size)
        self.assertEqual(before.h2dBytes + before.d2hBytes, 0)
        self.assertGreater(before.rotationKeys.hostSnapshotBytes, 0)
        cc.LoadPlaintext(weight)
        cc.LoadPlaintext(weight)
        self.input.Offload()
        parked = cc.GetMemoryStats()
        self.assertTrue(self.input.IsOffloaded())
        self.assertEqual(parked.plaintexts.h2dTransfers, 1)
        self.assertGreater(parked.plaintexts.h2dBytes, 0)
        self.assertEqual(parked.plaintexts.residentBytes, cc.GetPlaintextCacheResidentBytes())
        self.assertEqual(parked.ciphertexts.hostSnapshotBytes, parked.d2hBytes)
        self.assertEqual(parked.d2hTransfers, 1)
        result = cc.EvalRotate(self.input, 1)
        stats = cc.GetMemoryStats()
        self.assertEqual(stats.ciphertexts.h2dBytes, parked.d2hBytes)
        self.assertEqual(stats.rotationKeys.h2dBytes, self.size)
        self.assertEqual(stats.h2dTransfers, 3)
        self.assertEqual(stats.residentBytes, sum(cache.residentBytes for cache in
                         (stats.rotationKeys, stats.bootstrap, stats.plaintexts, stats.ciphertexts)))
        self.assertEqual(stats.trackedBytes, stats.allocatorLiveBytes + stats.fixedBytes)
        self.assertGreaterEqual(stats.peakTrackedBytes, stats.trackedBytes)
        self.assertGreater(stats.peakWorkingSetBytes, 0)
        self.assertEqual(stats.workingSetOperation, "EvalRotate")
        cc.ResetMemoryStats()
        self.assertEqual(cc.GetMemoryStats().h2dTransfers, 0)
        self.assertEqual(stats.h2dTransfers, 3)
        self.check_slots(result, self.values[1:])

    def test_stats_with_prefetch(self):
        cc = self.cc
        cc.SetVRAMBudget(1 << 30, safetyMargin=4096)
        for i in range(2):
            cc.OffloadCiphertexts()
            cc.OffloadRotationKeys()
            cc.ResetMemoryStats()
            with cc.Execution("stats"):
                with self.assertRaises(RuntimeError):
                    cc.ResetMemoryStats()
                during = cc.GetMemoryStats()
                result = cc.EvalRotate(self.input, 1)
            stats = cc.GetMemoryStats()
            self.assertEqual(stats.budgetBytes, 1 << 30)
            self.assertEqual(stats.safetyMarginBytes, 4096)
            self.assertEqual(stats.h2dTransfers, 2)
            self.assertEqual(stats.rotationKeys.prefetches, i)
            self.assertEqual(stats.ciphertexts.prefetches, i)
            self.assertEqual(stats.peakBudgetExcess, 0)
            if i:
                self.assertGreater(during.stagingHostBytes, 0)
                self.assertGreaterEqual(during.pinnedHostBytes, during.stagingHostBytes)
            self.check_slots(result, self.values[1:])

    def test_global_budget_without_planner(self):
        cc = make_context(mult_depth=6)
        cc.SetVRAMBudget(0)
        keys = load(cc, None, range(1, 6))
        self.assertEqual(cc.GetRotationKeyCacheResidentBytes(), 0)
        data = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(self.values))
        with self.assertRaises(RuntimeError):
            cc.BeginExecution("disabled")
        for i in (1, 2, 3, 4, 5, 1):
            result = cc.EvalRotate(data, i)
            self.assertTrue(cc.IsRotationKeyResident(i))
            self.assertEqual(sum(cc.IsRotationKeyResident(k) for k in range(1, 6)), 1)
        self.assertLess(maxdiff(decrypt(cc, keys.secretKey, result), self.values[1:65]), 1e-5)
        size = cc.GetRotationKeyCacheResidentBytes()
        self.assertGreater(size, 0)
        cc.SetVRAMBudget(1 << 30)
        cc.SetRotationKeyCache(2 * size)
        for i in (1, 2, 1, 3):
            cc.EvalRotate(data, i)
        self.assertEqual(cc.GetRotationKeyCacheResidentBytes(), 2 * size)
        self.assertFalse(cc.IsRotationKeyResident(2))
        cc.SetVRAMBudget(None)
        cc.EvalRotate(data, 4)
        self.assertEqual(cc.GetRotationKeyCacheResidentBytes(), 2 * size)

    def test_first_pass_with_global_budget_only(self):
        cc = make_context(mult_depth=5)
        cc.SetVRAMBudget(0)
        keys = load(cc, None, range(1, 6))
        self.assertIsNone(cc.GetRotationKeyCache())
        self.assertEqual(cc.GetRotationKeyCacheResidentBytes(), 0)
        data = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(self.values))
        cc.EnableMemoryPlanner(fhe.PlannerMode.Prefetch)
        with cc.Execution("cold"):
            for i in (1, 2, 3, 4, 5, 1):
                result = cc.EvalRotate(data, i)
                self.assertTrue(cc.IsRotationKeyResident(i))
                self.assertEqual(sum(cc.IsRotationKeyResident(k) for k in range(1, 6)), 1)
        stats = cc.GetMemoryPlannerStats("cold")
        self.assertFalse(stats.replayed)
        self.assertEqual(stats.last.prefetches, 0)
        self.assertEqual(stats.last.loads, 6)
        self.assertGreaterEqual(stats.last.globalEvictions, 5)
        self.assertLess(maxdiff(decrypt(cc, keys.secretKey, result), self.values[1:65]), 1e-5)

    def test_workspace_budget(self):
        cc = self.cc
        opts = fhe.PlannerOptions(profileWorkspace=True, reuseWorkspace=True)
        cc.EnableMemoryPlanner(fhe.PlannerMode.Prefetch, opts)
        self.assertIsNone(cc.GetVRAMBudget())
        with self.assertRaises(ValueError):
            cc.SetVRAMBudget(1, safetyMargin=2)
        cc.SetVRAMBudget(1 << 30, safetyMargin=4096)
        self.assertEqual(cc.GetVRAMBudget(), 1 << 30)
        self.assertEqual(cc.GetVRAMSafetyMargin(), 4096)
        # Warm rotations can run entirely out of the auxiliary polynomial
        # cache. An unbound weight needs fresh GPU storage on each pass.
        weight = cc.MakeCKKSPackedPlaintext(self.values)
        for _ in range(3):
            cc.OffloadRotationKeys()
            cc.OffloadPlaintexts()
            with cc.Execution("workspace"):
                with self.assertRaises(RuntimeError):
                    cc.SetVRAMBudget(0)
                cc.LoadPlaintext(weight)
                for index in (1, 2, 1):
                    cc.EvalRotate(self.input, index)
        stats = cc.GetMemoryPlannerStats("workspace")
        trace = self.trace("workspace")
        self.assertTrue(stats.replayed, stats.fallback)
        self.assertGreater(stats.last.workspaceAllocations, 0)
        self.assertGreater(stats.peakWorkspaceBytes, 0)
        self.assertEqual(stats.peakBudgetExcess, 0)
        self.assertEqual(trace["safety_margin_bytes"], 4096)
        self.assertEqual(trace["unmanaged_bytes"], stats.unmanagedBytes)
        self.assertEqual(max(trace["workspace_peak_bytes"]), stats.peakWorkspaceBytes)
        self.assertEqual(len(trace["workspace_allocations"]), stats.last.workspaceAllocations)
        self.assertTrue(any("EvalRotate" in e.get("operation", "") for e in trace["events"]))
        cc.SetVRAMBudget(None)
        self.assertIsNone(cc.GetVRAMBudget())

    def test_default_mode_prefetches_on_replay(self):
        self.assertFalse(hasattr(fhe.PlannerOptions(), "maxEvents"))
        cc = self.cc
        for mode in (fhe.PlannerMode.Trace, fhe.PlannerMode.Prefetch):
            cc.OffloadRotationKeys()
            with cc.Execution("default"):
                for index in (1, 2):
                    cc.EvalRotate(self.input, index)
            stats = cc.GetMemoryPlannerStats("default")
            self.assertEqual(stats.effectiveMode, mode, stats.fallback)
        self.assertEqual(stats.last.rotationPrefetches, 2)
        self.assertEqual(stats.last.loads, 0)

    def test_native_cycle(self):
        # Same five-key sequence and three-key cache as the C++ planner example.
        cc = self.cc
        for mode, demand, ahead in [(fhe.PlannerMode.Trace, 15, 0),
                                    (fhe.PlannerMode.NextUse, 9, 0),
                                    (fhe.PlannerMode.Prefetch, 0, 9)]:
            cc.OffloadRotationKeys()
            options = fhe.PlannerOptions(lookahead=3, maxInFlightBytes=3 * self.size)
            cc.EnableMemoryPlanner(mode, options)
            options.lookahead = 0  # Enable copies the options.
            with cc.Execution("cycle"):
                for index in [1, 2, 3, 4, 5] * 3:
                    result = cc.EvalRotate(self.input, index)
            stats = cc.GetMemoryPlannerStats("cycle")
            self.assertEqual(stats.effectiveMode, mode, stats.fallback)
            self.assertEqual(stats.last.loads, demand)
            self.assertEqual(stats.last.rotationPrefetches, ahead)
            self.assertEqual(stats.last.loadedBytes, (demand + ahead) * self.size)
            self.assertLessEqual(stats.peakInFlightBytes, 3 * self.size)
            self.assertEqual(cc.GetRotationKeyCacheInFlightBytes(), 0)
            self.check_slots(result, self.values[5:])
        self.assertEqual(stats.executions, 3)
        self.assertEqual(stats.total.requests, 45)
        self.assertEqual(len(self.trace("cycle")["compiled_transfers"]), 9)
        cc.ClearExecutionPlans()
        with self.assertRaises(IndexError):
            cc.GetMemoryPlannerStats("cycle")
        self.assertEqual(stats.total.requests, 45)  # independent snapshot

    def test_intervals(self):
        cc = self.cc
        for _ in range(3):
            cc.OffloadRotationKeys()
            with cc.execution("intervals"):
                for index in (1, 2, 3, 4, 2, 3, 5):
                    cc.EvalRotate(self.input, index)
        self.assertTrue(cc.GetMemoryPlannerStats("intervals").reusedTransferPlan)
        commands = self.trace("intervals")["compiled_transfers"]
        self.assertEqual([(t["after_steps"], t["use_step"]) for t in commands],
                         [(0, 1), (0, 2), (0, 3), (1, 4), (4, 7)])

    def test_exception_and_ownership(self):
        cc = self.cc
        manager = cc.Execution("run")  # creation alone must not begin execution
        cc.BeginExecution("run")
        cc.EvalRotate(self.input, 1)
        cc.EndExecution()
        cc.OffloadRotationKeys()
        with self.assertRaisesRegex(ValueError, "original"):
            with manager as entered:
                self.assertIs(entered, manager)
                self.assertTrue(cc.IsRotationKeyResident(1))
                with self.assertRaises(RuntimeError):
                    with cc.Execution("nested"):
                        pass
                with ThreadPoolExecutor(max_workers=1) as pool:
                    with self.assertRaises(RuntimeError):
                        pool.submit(cc.EndExecution).result()
                cc.EvalRotate(self.input, 2)
                raise ValueError("original")
        self.assertEqual(cc.GetRotationKeyCacheInFlightBytes(), 0)
        self.assertEqual(cc.GetMemoryPlannerStats("run").executions, 1)
        with manager:
            cc.EvalRotate(self.input, 1)
        self.assertTrue(cc.GetMemoryPlannerStats("run").replayed)
        with self.assertRaisesRegex(ValueError, "keep"):
            with cc.Execution("stale"):
                cc.AbortExecution()
                cc.BeginExecution("fresh")
                raise ValueError("keep")
        cc.EndExecution()
        self.assertTrue(cc.GetMemoryPlannerStats("fresh").complete)
        with self.assertRaises(IndexError):
            cc.GetMemoryPlannerStats("stale")

    def test_automatic_operands(self):
        cc = self.cc
        self.assertTrue(fhe.PlannerOptions().autoBindOperands)
        cc.SetVRAMBudget(1 << 30)
        weight = cc.MakeCKKSPackedPlaintext([2.0] * len(self.values))
        batch = cc.EvalAdd(self.input, 1.0)
        for i in range(3):
            cc.OffloadCiphertexts()
            cc.OffloadPlaintexts()
            cc.OffloadRotationKeys()
            with cc.Execution("implicit"):
                mid = cc.EvalMult(batch, weight)
                output = cc.EvalRotate(mid, 1)
            stats = cc.GetMemoryPlannerStats("implicit")
            self.assertEqual(stats.replayed, i > 0, stats.fallback)
            if i:
                self.assertEqual(stats.last.plaintextPrefetches, 1)
                self.assertEqual(stats.last.ciphertextPrefetches, 1)
                self.assertEqual(stats.last.rotationPrefetches, 1)
                self.assertEqual(stats.last.loads, 0)
            self.check_slots(output, [(v + 1) * 2 for v in self.values[1:]])
        trace = self.trace("implicit")
        roles = [r for r in trace["resources"] if r.get("automatic")]
        self.assertEqual(sorted(r["kind"] for r in roles), ["ciphertext", "ciphertext", "plaintext"])
        self.assertEqual(sum(e["type"] == "produce" for e in trace["events"]), 1)

        # The opt-out keeps ordinary caching and explicit roles available.
        cc.EnableMemoryPlanner(fhe.PlannerMode.Prefetch, fhe.PlannerOptions(autoBindOperands=False))
        cc.BindPlannerPlaintext("weight", weight)
        for i in range(2):
            cc.OffloadCiphertexts()
            cc.OffloadPlaintexts()
            with cc.Execution("implicit"):
                cc.EvalMult(batch, weight)
        stats = cc.GetMemoryPlannerStats("implicit")
        self.assertEqual(stats.last.ciphertextPrefetches, 0)
        self.assertEqual(stats.last.plaintextPrefetches, 1)
        self.assertFalse(any(r.get("automatic") for r in self.trace("implicit")["resources"]))

    def test_short_lived_epoch(self):
        cc = self.cc
        cc.OffloadCiphertexts()
        cc.LoadCiphertext(self.input)
        size = cc.GetCiphertextCacheResidentBytes()

        def epoch():
            value = self.input
            for _ in range(16):
                value = cc.EvalAdd(value, 1.0)
            return value

        # Prime the auxiliary pool, then give replay only the space needed
        # by the ordinary operation sequence, including the live input.
        epoch()
        cc.ResetMemoryStats()
        epoch()
        limit = cc.GetMemoryStats().peakTrackedBytes
        cc.SetCiphertextCache(3 * size)
        cc.SetVRAMBudget(limit)
        for i in range(4):
            cc.ResetMemoryStats()
            with cc.Execution("epoch"):
                result = epoch()
            stats = cc.GetMemoryPlannerStats("epoch")
            self.assertEqual(stats.replayed, i > 0, stats.fallback)
            self.assertEqual(stats.fallback, "")
            self.assertEqual(stats.last.asyncOffloads, 0)
            self.assertEqual(cc.GetMemoryStats().ciphertexts.d2hTransfers, 0)
            self.check_slots(result, [v + 16 for v in self.values])
            del result
        events = self.trace("epoch")["events"]
        produced = [e["id"] for e in events if e["type"] == "produce"]
        retired = [e["id"] for e in events if e["type"] == "retire"]
        self.assertEqual(len(produced), 15)
        # The final reader is followed by segment exit, which frees the last binding.
        self.assertEqual(retired, produced[:-1])

    def test_automatic_replacement_with_live_batches(self):
        cc = self.cc
        cc.SetVRAMBudget(1 << 30)
        batches = [cc.EvalAdd(self.input, float(i)) for i in range(5)]
        weight = cc.MakeCKKSPackedPlaintext([2.0] * len(self.values))
        for i, batch in enumerate(batches):
            cc.OffloadCiphertexts()
            cc.OffloadPlaintexts()
            with cc.Execution("batches"):
                result = cc.EvalMult(batch, weight)
            self.check_slots(result, [(v + i) * 2 for v in self.values])
            if i >= 2:
                stats = cc.GetMemoryPlannerStats("batches")
                self.assertTrue(stats.replayed, stats.fallback)
                self.assertEqual(stats.last.plaintextPrefetches, 1)
                self.assertEqual(stats.last.ciphertextPrefetches, 0)
                self.assertEqual(stats.last.loads, 1)
                trace = self.trace("batches")
                self.assertEqual(sum(r.get("automatic", False) for r in trace["resources"]), 2)

    def test_roles(self):
        cc = self.cc
        for i in range(3):
            weight = cc.MakeCKKSPackedPlaintext([float(i + 1)] * len(self.values))
            batch = cc.EvalAdd(self.input, float(i))
            batch.Offload()
            cc.OffloadPlaintexts()
            cc.OffloadRotationKeys()
            cc.BindPlannerPlaintext("weight", weight)
            cc.BindPlannerCiphertext("batch", batch)
            with cc.Execution("layer"):
                mid = cc.EvalMult(batch, weight)
                cc.BindPlannerIntermediate("hidden", mid)
                out = cc.EvalRotate(mid, 1)
            stats = cc.GetMemoryPlannerStats("layer")
            if i:
                self.assertEqual(stats.last.plaintextPrefetches, 1, stats.fallback)
                self.assertEqual(stats.last.ciphertextPrefetches, 1)
                self.assertEqual(stats.last.rotationPrefetches, 1)
                self.assertEqual(stats.last.readerStreamWaits, 2)
                self.assertEqual(stats.last.transferHostWaits, 0)
            self.check_slots(out, [(v + i) * (i + 1) for v in self.values[1:]])
        self.assertTrue(stats.reusedTransferPlan)
        self.assertIn("produce", [e["type"] for e in self.trace("layer")["events"]])
        cc.UnbindPlannerOperand("batch")
        cc.UnbindPlannerOperand("weight")

    def test_premature_exit_with_download(self):
        cc = self.cc
        other = self.input.Clone()
        cc.OffloadCiphertexts()
        cc.LoadCiphertext(other)
        size = cc.GetCiphertextCacheResidentBytes()
        self.assertGreater(size, 0)
        cc.SetCiphertextCache(size)
        cc.BindPlannerCiphertext("other", other)
        for i in range(3):
            cc.OffloadCiphertexts()
            try:
                with cc.Execution("mutable"):
                    mid = cc.EvalAdd(self.input, float(i))
                    cc.BindPlannerIntermediate("mid", mid)
                    cc.EvalAddInPlace(mid, 1.0)
                    cc.EvalAddInPlace(other, 2.0)
                    if i == 1:
                        raise ArithmeticError
                    cc.EvalAddInPlace(mid, 1.0)
            except ArithmeticError:
                self.assertEqual(i, 1)
                self.assertEqual(cc.GetMemoryPlannerStats("mutable").executions, 1)
            self.check_slots(mid, [v + i + (1 if i == 1 else 2) for v in self.values])
        stats = cc.GetMemoryPlannerStats("mutable")
        self.assertEqual(stats.last.asyncOffloads, 2, stats.fallback)
        self.assertGreater(stats.last.downloadedBytes, 0)
        self.check_slots(other, [v + 6 for v in self.values])

    def test_direct_wrapper_boundaries(self):
        cc = self.cc
        dest, a, b = [self.input.Clone() for _ in range(3)]
        for role, ct in zip(["out", "a", "b"], [dest, a, b]):
            cc.BindPlannerCiphertext(role, ct)
        with cc.Execution("weighted"):
            dest.evalLinearWSumMutable(2, [a, b], [2.0, -1.0])
        events = self.trace("weighted")["events"]
        accesses = [event["type"] for event in events if event["type"] in ("require", "release")]
        self.assertEqual(accesses, ["require"] * 3 + ["release"] * 3)
        self.check_slots(dest, self.values)

    def test_bootstrap(self):
        from test_bootstrap_cache import Ctx

        fixture = Ctx(0)
        cc = fixture.cc
        cc.SetBootstrapCache(1 << 30)
        cc.EnableMemoryPlanner(fhe.PlannerMode.Prefetch, fhe.PlannerOptions(rotationKeys=False))
        for _ in range(2):
            cc.OffloadBootstrapPrecomputation()
            # Prefetch can transfer all blocks during __enter__.
            before = cc.GetBootstrapCacheLoadedBytes()
            with cc.Execution("refresh"):
                fixture.bootstrap()
            self.assertGreater(cc.GetBootstrapCacheLoadedBytes(), before)
        stats = cc.GetMemoryPlannerStats("refresh")
        self.assertGreater(stats.last.bootstrapPrefetches, 0, stats.fallback)
        self.assertEqual(stats.last.rotationPrefetches, 0)
        self.assertEqual(stats.last.readerStreamWaits, stats.last.bootstrapPrefetches)
        self.assertEqual(stats.last.transferHostWaits, 0)

    def test_limits_and_expired_role(self):
        cc = self.cc
        cc.EnableMemoryPlanner()
        with cc.Execution("limited"):
            cc.EvalRotate(self.input, 1)
        cc.EnableMemoryPlanner(fhe.PlannerMode.Prefetch, fhe.PlannerOptions(lookahead=0))
        with cc.Execution("limited"):
            cc.EvalRotate(self.input, 1)
        stats = cc.GetMemoryPlannerStats("limited")
        self.assertEqual(stats.effectiveMode, fhe.PlannerMode.NextUse)
        self.assertTrue(stats.fallback)
        ct = self.input.Clone()
        cc.BindPlannerCiphertext("temporary", ct)
        del ct
        with self.assertRaisesRegex(RuntimeError, "Expired"):
            with cc.Execution("expired"):
                pass
        cc.UnbindPlannerOperand("temporary")
        with cc.Execution("valid"):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true")
    group.add_argument("--scenario", choices=[m[5:] for m in dir(PlannerTests) if m.startswith("test_")])
    args = parser.parse_args()
    unittest.main(argv=[sys.argv[0]] + (["PlannerTests.test_" + args.scenario] if args.scenario else []),
                  verbosity=2)
