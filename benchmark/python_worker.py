"""Private worker. run.py selects the visible GPU before this process starts."""
import math
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fideslib_py as fhe


def main():
    group = sys.argv[1]
    log_n, slots, depth, b0, b1, first, scaling, digits, warmup, repeats = map(int, sys.argv[2:12])
    level, dist = int(sys.argv[12]), sys.argv[13]
    memory = group in ("memory", "add", "trace")
    leveled = memory or group in ("leveled", "key_trace")
    fe = group in ("fe_fbt", "fe_fbt_trace")
    p = fhe.CCParams()
    p.SetRingDim(1 << log_n)
    p.SetBatchSize(slots)
    p.SetMultiplicativeDepth(depth)
    if first:
        p.SetFirstModSize(first)
    if scaling:
        p.SetScalingModSize(scaling)
    if digits:
        p.SetNumLargeDigits(digits)
    if dist != "default":
        p.SetSecretKeyDist(fhe.SecretKeyDist.__members__[dist])
    p.SetDevices([0])
    cc = fhe.GenCryptoContext(p)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE, fhe.ADVANCEDSHE, fhe.FHE):
        cc.Enable(feature)
    if fe:
        cc.EvalFEFuncBootstrapSetup([b0, b1], [0, 0], slots)
    if group in ("bootstrap", "bootstrap_trace"):
        cc.EvalBootstrapSetup([b0, b1], [0, 0], slots)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.SetRotationKeyCache(1 << 40)
    if leveled and not memory:
        cc.EvalRotateKeyGen(keys.secretKey, [1, 2])
    elif not leveled:
        cc.SetBootstrapCache(1 << 40)
        cc.EvalBootstrapKeyGen(keys.secretKey, slots)
    cc.LoadContext(keys.publicKey)
    x = [(i % 31 - 15) / 64 for i in range(slots)]
    y = [(i % 19 + 1) / 64 for i in range(slots)]

    def encrypt(values, input_level=level):
        # OpenFHE's default FLEXIBLEAUTOEXT has an extra top modulus.
        pt = cc.MakeCKKSPackedPlaintext(values, 1, input_level + 1, slots)
        ct = cc.Encrypt(keys.publicKey, pt)
        if (ct.GetLevel(), ct.GetNoiseScaleDeg()) != (input_level, 1):
            raise RuntimeError(f"unexpected ciphertext state at requested level {input_level}")
        return ct

    a = encrypt(x)
    size = cc.GetCiphertextCacheResidentBytes()
    if leveled:
        b = encrypt(y)

    def measure(name, prepare, operation, expected):
        for i in range(-warmup, repeats):
            prepare()
            cc.Synchronize()
            if not leveled:
                loaded = cc.GetBootstrapCacheLoadedBytes()
            start = perf_counter_ns()
            out = operation()
            submitted = perf_counter_ns()
            cc.Synchronize()
            end = perf_counter_ns()
            if not leveled:
                reloaded = cc.GetBootstrapCacheLoadedBytes() - loaded
                if material() != resident or reloaded != (resident[1] if name.endswith("_cold_key") else 0):
                    raise RuntimeError(f"{name}: bootstrap material residency/reload mismatch")
            if i >= 0:
                if name == "offload" and not a.IsOffloaded():
                    raise RuntimeError("offload left the ciphertext resident")
                if name == "reload_wait" and (a.IsOffloaded() or b.IsOffloaded()):
                    raise RuntimeError("reload left an operand offloaded")
                if not leveled and (out.GetLevel(), out.GetNoiseScaleDeg()) != refreshed_state:
                    raise RuntimeError(f"{name}: unexpected bootstrap output state")
                pt = cc.Decrypt(keys.secretKey, out)
                pt.SetLength(slots)
                values = pt.GetRealPackedValue()
                diffs = [abs(values[j] - expected[j]) for j in range(slots)]
                if not all(math.isfinite(e) and e <= 1e-3 for e in diffs):
                    raise ValueError(f"{name} failed accuracy check (max error {max(diffs)})")
                print("SAMPLE", name, (submitted-start)/1e6, (end-start)/1e6, max(diffs),
                      out.GetLevel(), out.GetNoiseScaleDeg())
            del out

    def ready():
        pass

    def trace(operation):
        import ctypes
        from fideslib_py import _core
        runtime = ctypes.CDLL(_core.__file__)
        cc.Synchronize()
        if runtime.cudaProfilerStart():
            raise RuntimeError("profiler start failed")
        result = operation()
        cc.Synchronize()
        if runtime.cudaProfilerStop():
            raise RuntimeError("profiler stop failed")

    if leveled:
        sums = [v + w for v, w in zip(x, y)]
        def add():
            return cc.EvalAdd(a, b)

        if group == "add":
            measure("add", ready, add, sums)
        elif not memory:
            measure("mult", ready, lambda: cc.EvalMult(a, b), [v*w for v, w in zip(x, y)])
            def rotate():
                return cc.EvalRotate(a, 1)

            rotate()  # Bring +1 into the initially empty key cache.
            key_bytes = cc.GetRotationKeyCacheResidentBytes()
            if key_bytes <= 0:
                raise RuntimeError("missing rotation-key cache accounting")
            cc.SetRotationKeyCache(key_bytes)
            print("KEY_BYTES", key_bytes)

            def resident_key():
                if a.IsOffloaded() or not cc.IsRotationKeyResident(1):
                    raise RuntimeError("expected resident input and +1 key")

            def missing_key():
                cc.EvalRotate(a, 2)
                if a.IsOffloaded() or cc.IsRotationKeyResident(1) or not cc.IsRotationKeyResident(2):
                    raise RuntimeError("expected resident input and an evicted +1 key")

            expected = x[1:] + x[:1]
            measure("rotate", resident_key, rotate, expected)
            if group == "key_trace":
                missing_key()
                trace(rotate)
                resident_key()
                return
            measure("rotate_cold_key", missing_key, rotate, expected)
            resident_key()
        if size <= 0:
            raise RuntimeError("missing cache accounting")
        cc.SetCiphertextCache(3 * size)
        fillers = [encrypt(y) for _ in range(3)]

        def cold():
            for f in fillers:
                cc.EvalAdd(f, f)
            if not (a.IsOffloaded() and b.IsOffloaded()):
                raise RuntimeError("expected cache eviction")

        def reload_pair():
            a.Reload()
            b.Reload()
            return a

        def offload():
            a.Offload()
            return a

        print("BYTES", size)
        if group == "trace":
            cold()
            trace(add)
            return

        if group == "add":
            measure("add_cold_operand", cold, add, sums)
        elif group == "memory":
            measure("reload_wait", cold, reload_pair, x)
            measure("offload", a.Reload, offload, x)
        else:
            measure("mult_cold_operand", cold, lambda: cc.EvalMult(a, b), [v*w for v, w in zip(x, y)])
            measure("rotate_cold_operand", cold, rotate, expected)
    else:
        degree = int(sys.argv[14])
        if fe:
            coeff = [0.] * (degree + 1)
            coeff[1] = .5
            coeff[degree] += .125

        def bootstrap():
            return cc.EvalFEFuncBootstrap(a, coeff) if fe else cc.EvalBootstrap(a)

        expected = [math.cos(math.pi*v) + .25*math.cos(degree*math.pi*v) for v in x] if fe else x

        def material():
            return cc.GetRotationKeyCacheResidentBytes(), cc.GetBootstrapCacheResidentBytes()

        # A standard BTS always targets the same output state, even for an
        # input earlier in the chain than that output. Prime with a depleted input.
        primed = bootstrap() if fe or level == depth - 1 else cc.EvalBootstrap(encrypt(x, depth - 1))
        cc.Synchronize()
        refreshed_state = (primed.GetLevel(), primed.GetNoiseScaleDeg())
        if not fe and refreshed_state[0] >= depth - 1:
            raise RuntimeError("bootstrap did not restore the depleted reference input")
        del primed
        resident = material()
        if min(resident) <= 0:
            raise RuntimeError(f"{group}: missing resident bootstrap keys or matrices: {resident}")
        print("BOOT_BYTES", *resident)

        def operand_cold():
            a.Offload()
            if not a.IsOffloaded() or material() != resident:
                raise RuntimeError("expected offloaded operand and resident bootstrap material")

        def key_cold():
            cc.OffloadRotationKeys()
            cc.OffloadBootstrapPrecomputation()
            if a.IsOffloaded() or material() != (0, 0):
                raise RuntimeError(f"expected resident input and evicted bootstrap material: {material()}")

        if group.endswith("_trace"):
            key_cold()
            trace(bootstrap)
            if material() != resident:
                raise RuntimeError("trace did not restore bootstrap material")
            return
        measure(group, ready, bootstrap, expected)
        measure(group + "_cold_operand", operand_cold, bootstrap, expected)
        measure(group + "_cold_key", key_cold, bootstrap, expected)


if __name__ == "__main__":
    main()
