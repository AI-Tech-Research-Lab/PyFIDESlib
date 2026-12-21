"""Run CPU checks with CUDA_VISIBLE_DEVICES="" or select one GPU for the full test."""

import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fideslib_py as fhe


def context(devices):
    params = fhe.CCParams()
    params.SetMultiplicativeDepth(4)
    params.SetScalingModSize(50)
    params.SetBatchSize(16)
    params.SetDevices(devices)
    cc = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        cc.Enable(feature)
    return cc


class MemoryStepTests(unittest.TestCase):
    def test_budget_and_initial_counters(self):
        cc = context([])
        self.assertIsNone(cc.GetVRAMBudget())
        for size in (0, 1 << 34, None):
            cc.SetVRAMBudget(bytes=size)
            self.assertEqual(cc.GetVRAMBudget(), size)
        cc.ResetVRAMPeak()
        self.assertEqual(cc.GetVRAMStats()[1:], [0, 0, 0])
        self.assertEqual(cc.GetMemoryScheduleStats(), [0] * 6)
        self.assertEqual(cc.GetRotationKeyLoadStats(), [0] * 5)
        self.assertEqual(cc.GetCiphertextTransferStats(), [0] * 5)
        self.assertEqual(cc.GetPlaintextLoadedBytes(), 0)
        self.assertEqual(cc.GetPlaintextReloadedBytes(), 0)
        with self.assertRaises(ValueError):
            cc.MakeRoomForRotations(None, [1])

    @unittest.skipUnless(os.environ["CUDA_VISIBLE_DEVICES"], "requires one GPU")
    def test_repeated_rotations(self):
        cc = context([0])
        keys = cc.KeyGen()
        cc.EvalRotateKeyGen(keys.secretKey, [1, 2])
        cc.SetVRAMBudget(2 << 30)
        cc.LoadContext(keys.publicKey)
        data = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext([1.0, 2.0, 3.0]))
        for _ in range(2):
            cc.ResetVRAMPeak()
            cc.BeginMemoryStep("rotate")
            for index in (1, 2):
                out = cc.EvalRotate(data, index)
                pt = cc.Decrypt(keys.secretKey, out)
                self.assertAlmostEqual(pt.GetRealPackedValue()[0], 1 + index, places=5)
            budget, reserved, peak, idle = cc.GetVRAMStats()
            self.assertLessEqual(budget, cc.GetVRAMBudget())
            self.assertGreaterEqual(peak, reserved)
            self.assertGreaterEqual(reserved, idle)
        accesses, matched, *_ = cc.GetMemoryScheduleStats()
        self.assertGreaterEqual(accesses, 4)
        self.assertGreaterEqual(matched, 2)


if __name__ == "__main__":
    unittest.main()
