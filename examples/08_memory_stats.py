"""Measure two epochs on one GPU with demand caching and no planner."""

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
    # Derive a two-key cache limit from one real key, then start cold.
    cc.EvalRotate(data, 1)
    cc.SetRotationKeyCache(2 * cc.GetRotationKeyCacheResidentBytes())
    cc.OffloadRotationKeys()
    cc.OffloadPlaintexts()

    for epoch in range(2):
        cc.ResetMemoryStats()
        product = cc.EvalMult(data, weight)
        for index in (1, 2, 1, 3):
            result = cc.EvalRotate(product, index)
        m = cc.GetMemoryStats()
        print(f"Epoch {epoch + 1}   tracked peak {m.peakTrackedBytes:,} B in {m.peakOperation}")
        print(f"Working set {m.peakWorkingSetBytes:,} B   peak excess {m.peakBudgetExcess:,} B")
        print(f"{'cache':16} {'resident B':>14} {'uploads':>8} {'H2D B':>14} {'D2H B':>14}")
        for name in ("rotationKeys", "bootstrap", "plaintexts", "ciphertexts"):
            cache = getattr(m, name)
            print(f"{name:16} {cache.residentBytes:14,} {cache.h2dTransfers:8} "
                  f"{cache.h2dBytes:14,} {cache.d2hBytes:14,}")
        actual = cc.Decrypt(keys.secretKey, result).GetRealPackedValue()[0]
        if abs(actual - 16.0) > 1e-5:
            raise RuntimeError(f"Unexpected result {actual}")


if __name__ == "__main__":
    main()
