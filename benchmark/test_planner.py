"""CPU checks for the benchmark summaries. Run with python3 benchmark/test_planner.py."""

import csv
from pathlib import Path
import sqlite3
import tempfile
import unittest

from cuda_trace import summarize
from planner import report


class ReportTests(unittest.TestCase):
    def test_comparison(self):
        rows = []
        # First and replay cost four extra milliseconds in total. Prefetch
        # then saves three per warm pass versus NextUse and loses when cold.
        for mode, times in (("Demand", (6, 6, 9, 6)), ("NextUse", (5, 5, 8, 8)),
                            ("Prefetch", (7, 7, 5, 7))):
            for phase, ms in zip(("first", "replay", "warm", "cold"), times):
                for i in range(20):
                    rows.append(dict(case="cycle3", phase=phase, mode=mode, max_error=0,
                                     wall_ms=ms if i < 19 else 100))
        with tempfile.TemporaryDirectory() as tmp:
            report(Path(tmp), rows)
            with open(Path(tmp) / "comparisons.csv") as f:
                warm, cold = csv.DictReader(f)
            self.assertEqual(warm["best_sync"], "NextUse")
            self.assertEqual(warm["further_steps"], "2")
            self.assertEqual(float(warm["reduction_pct"]), 37.5)
            self.assertEqual(cold["best_sync"], "Demand")
            self.assertEqual(cold["further_steps"], "")
            with open(Path(tmp) / "summary.csv") as f:
                first = next(csv.DictReader(f))
            self.assertEqual(float(first["p95_ms"]), 6.0)

    def test_profile(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript("""
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (5, 12), (15, 20);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start, end, copyKind, bytes);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0, 7, 1, 100), (3, 10, 2, 200);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, nameId);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1, 10, 1), (12, 16, 2);
                CREATE TABLE StringIds (id, value);
                INSERT INTO StringIds VALUES (1, 'cudaDeviceSynchronize_v3020'), (2, 'cudaStreamWaitEvent_v3020');
            """)
            stats = summarize(db)
        self.assertEqual(stats["copy_active_ms"], 10 / 1e6)
        self.assertEqual(stats["copy_without_kernel_ms"], 5 / 1e6)
        self.assertEqual(stats["no_kernel_or_host_copy_ms"], 3 / 1e6)
        self.assertEqual(stats["host_sync_ms"], 9 / 1e6)
        self.assertEqual(stats["device_sync_calls"], 1)
        self.assertEqual(stats["stream_wait_calls"], 1)


if __name__ == "__main__":
    unittest.main()
