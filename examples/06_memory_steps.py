"""Measure repeated rotation steps under a shared VRAM budget on one GPU."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fideslib_py as fhe


def main():
    params = fhe.CCParams()
    params.SetMultiplicativeDepth(4)
    params.SetScalingModSize(50)
    params.SetBatchSize(16)
    params.SetDevices([0])
    cc = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        cc.Enable(feature)
    keys = cc.KeyGen()
    cc.EvalRotateKeyGen(keys.secretKey, [1, 2, 3])
    cc.SetVRAMBudget(1 << 30)
    cc.LoadContext(keys.publicKey)
    weight = cc.MakeCKKSPackedPlaintext([1.0, 2.0, 3.0, 4.0])
    data = cc.Encrypt(keys.publicKey, weight)
    cc.LoadCiphertext(data)
    for epoch in range(3):
        cc.ResetVRAMPeak()
        before = cc.GetMemoryScheduleStats()
        cc.BeginMemoryStep("train")
        product = cc.EvalMult(data, weight)
        for index in (1, 2, 1, 3):
            result = cc.EvalRotate(product, index)
        budget, reserved, peak, idle = cc.GetVRAMStats()
        after = cc.GetMemoryScheduleStats()
        accesses, matched, keys_fetched, *_ = [end - start for start, end in zip(before, after)]
        print(f"Epoch {epoch + 1}   allocator budget {budget:,} B   peak {peak:,} B")
        print(f"Reserved {reserved:,} B   idle {idle:,} B")
        print(f"Accesses {accesses:g}   in order {matched:g}   keys prefetched {keys_fetched:g}")
        actual = cc.Decrypt(keys.secretKey, result).GetRealPackedValue()[0]
        if abs(actual - 16.0) > 1e-5:
            raise RuntimeError(f"Unexpected result {actual}")


if __name__ == "__main__":
    main()
