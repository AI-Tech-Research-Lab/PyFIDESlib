"""Profile a rotation that can run while the planner uploads a later operand.

Run on one GPU with Nsight Systems. Each case records once and replays four
times. Only the second input of EvalAdd is cold, so the nonblocking stream's
copies belong to that operand. Kernel overlap depends on the device.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fideslib_py as fhe


def main():
    params = fhe.CCParams()
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    params.SetRingDim(1 << 16)
    params.SetBatchSize(1 << 15)
    params.SetMultiplicativeDepth(12)
    params.SetNumLargeDigits(3)
    params.SetFirstModSize(60)
    params.SetScalingModSize(50)
    params.SetDevices([0])
    cc = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        cc.Enable(feature)
    keys = cc.KeyGen()
    cc.EvalRotateKeyGen(keys.secretKey, [1])
    cc.LoadContext(keys.publicKey)
    weight = cc.MakeCKKSPackedPlaintext([1.0, 2.0, 3.0, 4.0])
    source = cc.Encrypt(keys.publicKey, weight)
    cc.LoadCiphertext(source)
    other = source.Clone()
    cc.EnableMemoryPlanner(fhe.PlannerMode.Prefetch)

    for name, operand in (("ciphertext", other), ("plaintext", weight)):
        if name == "ciphertext":
            cc.BindPlannerCiphertext(name, operand)
        else:
            cc.BindPlannerPlaintext(name, operand)
        for step in range(5):
            if name == "ciphertext":
                other.Offload()
            else:
                cc.OffloadPlaintexts()
            with cc.Execution(name):
                rotated = cc.EvalRotate(source, 1)
                result = cc.EvalAdd(rotated, operand)
            actual = cc.Decrypt(keys.secretKey, result).GetRealPackedValue()[0]
            if abs(actual - 3.0) > 1e-5:
                raise RuntimeError(f"Unexpected result {actual}")
            stats = cc.GetMemoryPlannerStats(name)
            counts = stats.last
            print(f"{name} pass {step + 1}  {stats.effectiveMode.name}  "
                  f"{counts.prefetches} prefetches  {counts.readerStreamWaits} GPU dependencies  "
                  f"{counts.transferHostWaits} blocking transfer waits  {stats.fallback}".rstrip())
        cc.UnbindPlannerOperand(name)


if __name__ == "__main__":
    main()
