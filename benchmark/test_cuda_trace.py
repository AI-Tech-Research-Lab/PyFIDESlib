"""CPU checks for CUDA trace summaries."""

import sqlite3
import unittest

from cuda_trace import summarize


class TraceTests(unittest.TestCase):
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
