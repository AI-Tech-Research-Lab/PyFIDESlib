"""Plan a repeated layer on one GPU. Optionally export the last trace to a JSON path."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fideslib_py as fhe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="?")
    args = parser.parse_args()
    params = fhe.CCParams()
    params.SetMultiplicativeDepth(4)
    params.SetScalingModSize(50)
    params.SetBatchSize(16)
    params.SetDevices([0])
    params.SetCiphertextAutoload(True)
    cc = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        cc.Enable(feature)
    keys = cc.KeyGen()
    cc.EvalRotateKeyGen(keys.secretKey, [1, 2, 3, 4, 5])

    # The planner learns the shared weight and the producer of each new intermediate.
    cc.SetRotationKeyCache(0)
    cc.LoadContext(keys.publicKey)
    weight = cc.MakeCKKSPackedPlaintext([1.0, 2.0, 3.0, 4.0])
    source = cc.Encrypt(keys.publicKey, weight)
    cc.EvalRotate(source, 1)
    cc.SetRotationKeyCache(3 * cc.GetRotationKeyCacheResidentBytes())
    cc.EnableMemoryPlanner(fhe.PlannerMode.Prefetch)

    for step in range(1, 4):
        batch = cc.EvalAdd(source, float(step))
        # Start cold to make transfers visible. Real workloads can keep the cache warm.
        batch.Offload()
        cc.OffloadPlaintexts()
        cc.OffloadRotationKeys()
        with cc.Execution("layer"):
            mid = cc.EvalMult(batch, weight)
            output = cc.EvalRotate(mid, 1)

        stats = cc.GetMemoryPlannerStats("layer")
        result = cc.Decrypt(keys.secretKey, output)
        actual = result.GetRealPackedValue()[0]
        if abs(actual - 2 * (2 + step)) > 1e-5:
            raise RuntimeError(f"Unexpected result {actual}")
        print(f"Pass {step}  {stats.effectiveMode.name}  "
              f"{stats.last.loads} demand loads  {stats.last.prefetches} prefetches  "
              f"plan reused {stats.reusedTransferPlan}  {stats.fallback}".rstrip())

    if args.trace:
        cc.ExportExecutionTrace("layer", args.trace)


if __name__ == "__main__":
    main()
