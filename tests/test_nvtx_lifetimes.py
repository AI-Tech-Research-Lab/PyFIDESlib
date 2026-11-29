"""NVTX memory timelines are opt-in (FIDESLIB_NVTX_LIFETIMES, read once at startup).

    CUDA_VISIBLE_DEVICES=3 python3 tests/test_nvtx_lifetimes.py

Each case starts a fresh interpreter, since FIDESlib reads the variable only once per process.
With tracking on, it also builds a context and loads, evicts and reloads plaintexts and
ciphertexts, so the tracked object paths run.
"""

import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))

PROBE = """
import sys
from test_upstream_220 import context, decode, fhe
enabled = fhe.NvtxLifetimesEnabled()
cc, keys = context(slots=64)
cc.LoadContext(keys.publicKey)
cc.SetPlaintextCache(0)
pts = [cc.MakeCKKSPackedPlaintext([0.5] * 64) for _ in range(8)]
ct = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext([0.25] * 64))
for pt in pts:
    ct = cc.EvalAdd(ct, pt)
cc.OffloadPlaintexts()
ct.Offload()
ct.Reload()
error = abs(decode(cc, keys, ct, 1)[0].real - 4.25)
assert error < 1e-5, error
print(int(enabled))
"""


def probe(value):
    env = dict(os.environ)
    env.pop("FIDESLIB_NVTX_LIFETIMES", None)
    if value is not None:
        env["FIDESLIB_NVTX_LIFETIMES"] = value
    result = subprocess.run([sys.executable, "-c", PROBE], cwd=HERE, env=env,
                            capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout.strip().splitlines()[-1] == "1"


class NvtxLifetimesTest(unittest.TestCase):
    def test_off_by_default(self):
        self.assertFalse(probe(None))
        self.assertFalse(probe("0"))

    def test_opt_in(self):
        for value in ("1", "true", "ON", "yes"):
            with self.subTest(value=value):
                self.assertTrue(probe(value))


if __name__ == "__main__":
    unittest.main()
