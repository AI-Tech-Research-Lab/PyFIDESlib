"""
Python bindings for FIDESlib (CKKS on GPU, interoperable with OpenFHE)
"""
from __future__ import annotations
import numpy
import os
import typing
__all__: list[str] = ['ADVANCEDSHE', 'BINARY', 'CCParams', 'CKKSDataType', 'COMPLEX', 'CacheMemoryStats', 'Ciphertext', 'CryptoContext', 'ExecutionScope', 'FHE', 'FIXEDAUTO', 'FIXEDMANUAL', 'FLEXIBLEAUTO', 'FLEXIBLEAUTOEXT', 'GAUSSIAN', 'GenCryptoContext', 'GetChebyshevCoefficients', 'GetGPUMemoryPoolStats', 'HEStd_128_classic', 'HEStd_128_quantum', 'HEStd_192_classic', 'HEStd_192_quantum', 'HEStd_256_classic', 'HEStd_256_quantum', 'HEStd_NotSet', 'HYBRID', 'JSON', 'KEYSWITCH', 'KeyPair', 'KeySwitchTechnique', 'LEVELEDSHE', 'MULTIPARTY', 'MemoryPlannerStats', 'MemoryStats', 'NvtxLifetimesEnabled', 'PKE', 'PKESchemeFeature', 'PRE', 'Plaintext', 'PlannerCounters', 'PlannerMode', 'PlannerOptions', 'PrivateKey', 'PublicKey', 'REAL', 'SCHEMESWITCH', 'SPARSE_ENCAPSULATED', 'SPARSE_TERNARY', 'ScalingTechnique', 'SecretKeyDist', 'SecurityLevel', 'SerType', 'SerializeToFile', 'SeriesPowers', 'UNIFORM_TERNARY', 'accumulate_rotation_indices', 'convolution_rotation_indices']
class PKESchemeFeature:
    """
    Members:

      PKE

      KEYSWITCH

      PRE

      LEVELEDSHE

      ADVANCEDSHE

      MULTIPARTY

      FHE

      SCHEMESWITCH
    """
    ADVANCEDSHE: typing.ClassVar[PKESchemeFeature]
    FHE: typing.ClassVar[PKESchemeFeature]
    KEYSWITCH: typing.ClassVar[PKESchemeFeature]
    LEVELEDSHE: typing.ClassVar[PKESchemeFeature]
    MULTIPARTY: typing.ClassVar[PKESchemeFeature]
    PKE: typing.ClassVar[PKESchemeFeature]
    PRE: typing.ClassVar[PKESchemeFeature]
    SCHEMESWITCH: typing.ClassVar[PKESchemeFeature]
    __members__: typing.ClassVar[dict[str, PKESchemeFeature]]
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ScalingTechnique:
    """
    Members:

      FIXEDMANUAL

      FIXEDAUTO

      FLEXIBLEAUTO

      FLEXIBLEAUTOEXT
    """
    FIXEDAUTO: typing.ClassVar[ScalingTechnique]
    FIXEDMANUAL: typing.ClassVar[ScalingTechnique]
    FLEXIBLEAUTO: typing.ClassVar[ScalingTechnique]
    FLEXIBLEAUTOEXT: typing.ClassVar[ScalingTechnique]
    __members__: typing.ClassVar[dict[str, ScalingTechnique]]
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class CKKSDataType:
    """
    Members:

      REAL

      COMPLEX
    """
    COMPLEX: typing.ClassVar[CKKSDataType]
    REAL: typing.ClassVar[CKKSDataType]
    __members__: typing.ClassVar[dict[str, CKKSDataType]]
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class SerType:
    """
    Members:

      BINARY

      JSON
    """
    BINARY: typing.ClassVar[SerType]
    JSON: typing.ClassVar[SerType]
    __members__: typing.ClassVar[dict[str, SerType]]
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class KeySwitchTechnique:
    """
    Members:

      HYBRID
    """
    HYBRID: typing.ClassVar[KeySwitchTechnique]
    __members__: typing.ClassVar[dict[str, KeySwitchTechnique]]
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class SecretKeyDist:
    """
    Members:

      GAUSSIAN

      UNIFORM_TERNARY

      SPARSE_TERNARY

      SPARSE_ENCAPSULATED
    """
    GAUSSIAN: typing.ClassVar[SecretKeyDist]
    SPARSE_ENCAPSULATED: typing.ClassVar[SecretKeyDist]
    SPARSE_TERNARY: typing.ClassVar[SecretKeyDist]
    UNIFORM_TERNARY: typing.ClassVar[SecretKeyDist]
    __members__: typing.ClassVar[dict[str, SecretKeyDist]]
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class SecurityLevel:
    """
    Members:

      HEStd_128_classic

      HEStd_192_classic

      HEStd_256_classic

      HEStd_128_quantum

      HEStd_192_quantum

      HEStd_256_quantum

      HEStd_NotSet
    """
    HEStd_128_classic: typing.ClassVar[SecurityLevel]
    HEStd_128_quantum: typing.ClassVar[SecurityLevel]
    HEStd_192_classic: typing.ClassVar[SecurityLevel]
    HEStd_192_quantum: typing.ClassVar[SecurityLevel]
    HEStd_256_classic: typing.ClassVar[SecurityLevel]
    HEStd_256_quantum: typing.ClassVar[SecurityLevel]
    HEStd_NotSet: typing.ClassVar[SecurityLevel]
    __members__: typing.ClassVar[dict[str, SecurityLevel]]
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class PublicKey:
    pass
class PrivateKey:
    pass
class KeyPair:
    @property
    def publicKey(self) -> PublicKey:
        ...
    @property
    def secretKey(self) -> PrivateKey:
        ...
class SeriesPowers:
    """
    Shared powers from EvalFEFuncBootstrapPrecompute, for EvalFEFuncBootstrapWithPrecomp. GPU powers remain in VRAM until this handle is released and are outside the ciphertext cache budget.
    """
class Plaintext:
    def GetCKKSPackedValue(self) -> list[complex]:
        ...
    def GetLevel(self) -> int:
        ...
    def GetLogPrecision(self) -> float:
        ...
    def GetRealPackedValue(self) -> list[float]:
        ...
    def IsGPUEncoded(self) -> bool:
        ...
    def IsLoadedOnDevice(self) -> bool:
        ...
    def SetLength(self, length: int) -> None:
        ...
    def SetSlots(self, slots: int) -> None:
        ...
    def UnloadFromDevice(self) -> None:
        ...
    def __str__(self) -> str:
        ...
class Ciphertext:
    def Clone(self) -> Ciphertext:
        ...
    def GetLevel(self) -> int:
        ...
    def GetNoiseScaleDeg(self) -> int:
        ...
    def GetScalingFactor(self) -> float:
        ...
    def GetSlots(self) -> int:
        ...
    def IsOffloaded(self) -> bool:
        ...
    def Offload(self) -> None:
        ...
    def Reload(self) -> None:
        ...
    def SetSlots(self, slots: int) -> None:
        ...
    def dotProductPt(self, ctxs: list[Ciphertext], pts: list[Plaintext]) -> None:
        """
        Overwrite this ciphertext with sum(ctxs[i]*pts[i]) on GPU, without rescaling. All operands require the same level/context and degree 1. The receiver may be an input.
        """
    def evalLinearWSumMutable(self, n: int, ctxs: list[Ciphertext], weights: list[float]) -> None:
        """
        Overwrite this ciphertext with the weighted sum of the first n inputs (GPU only). Inputs need noise scale degree 1 and the same context/key. No rescale is performed; the result has noise scale degree 2. The destination may also be an input.
        """
class CCParams:
    def GetBatchSize(self) -> int:
        ...
    def GetCKKSDataType(self) -> CKKSDataType:
        ...
    def GetMultiplicativeDepth(self) -> int:
        ...
    def SetBatchSize(self, arg0: int) -> None:
        ...
    def SetCKKSDataType(self, arg0: CKKSDataType) -> None:
        ...
    def SetCiphertextAutoload(self, arg0: bool) -> None:
        ...
    def SetDevices(self, devices: list[int]) -> None:
        ...
    def SetDigitSize(self, arg0: int) -> None:
        ...
    def SetFirstModSize(self, arg0: int) -> None:
        ...
    def SetKeySwitchTechnique(self, arg0: KeySwitchTechnique) -> None:
        ...
    def SetMultiplicativeDepth(self, arg0: int) -> None:
        ...
    def SetNumLargeDigits(self, arg0: int) -> None:
        ...
    def SetPlaintextAutoload(self, arg0: bool) -> None:
        ...
    def SetRingDim(self, arg0: int) -> None:
        ...
    def SetScalingModSize(self, arg0: int) -> None:
        ...
    def SetScalingTechnique(self, arg0: ScalingTechnique) -> None:
        ...
    def SetSecretKeyDist(self, arg0: SecretKeyDist) -> None:
        ...
    def SetSecurityLevel(self, arg0: SecurityLevel) -> None:
        ...
    def __init__(self) -> None:
        ...
class CryptoContext:
    @staticmethod
    def GetFEFBTDepth(levelBudget: list[int], coefficients: list[complex], skd: SecretKeyDist = SecretKeyDist.SPARSE_TERNARY, firstModSize: int = 60) -> int:
        """
        Multiplicative depth consumed by FE functional bootstrapping; add levels for subsequent computation.
        """
    def AbortExecution(self) -> None:
        ...
    def AccumulateSum(self, ciphertext: Ciphertext, slots: int, stride: int = 1) -> Ciphertext:
        ...
    def AccumulateSumInPlace(self, ciphertext: Ciphertext, slots: int, stride: int = 1) -> None:
        ...
    def BeginExecution(self, name: str) -> None:
        ...
    def BindPlannerCiphertext(self, role: str, ciphertext: Ciphertext) -> None:
        ...
    def BindPlannerIntermediate(self, role: str, ciphertext: Ciphertext) -> None:
        ...
    def BindPlannerPlaintext(self, role: str, plaintext: Plaintext) -> None:
        ...
    def ClearAuxiliaryPolyPool(self) -> None:
        ...
    def ClearExecutionPlans(self) -> None:
        ...
    def ConvolutionTransformInPlace(self, ciphertext: Ciphertext, gStep: int, bStep: int, pts: list[Plaintext], indexes: list[int], stride: int = 1, rowSize: int = 0) -> None:
        """
        Apply a GPU convolution transform in place. gStep must be a power of two; pts has gStep*bStep entries and indexes has bStep entries. Returns a degree-2 result without a final rescale; degree-2 input is rescaled first.
        """
    def Decrypt(self, privateKey: PrivateKey, ciphertext: Ciphertext) -> Plaintext:
        ...
    def DeserializeCiphertextFromFile(self, filename: str, sertype: SerType = SerType.BINARY) -> Ciphertext:
        """
        Read a host ciphertext bound to this context. The file must use compatible context parameters.
        """
    def DisableMemoryPlanner(self) -> None:
        ...
    def Enable(self, feature: PKESchemeFeature) -> None:
        ...
    def EnableMemoryPlanner(self, mode: PlannerMode = PlannerMode.NextUse, options: PlannerOptions | None = None) -> None:
        ...
    def Encrypt(self, publicKey: PublicKey, plaintext: Plaintext) -> Ciphertext:
        ...
    def EndExecution(self) -> None:
        ...
    @typing.overload
    def EvalAdd(self, arg0: Ciphertext, arg1: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalAdd(self, arg0: Ciphertext, arg1: Plaintext) -> Ciphertext:
        ...
    @typing.overload
    def EvalAdd(self, arg0: Ciphertext, arg1: float) -> Ciphertext:
        ...
    @typing.overload
    def EvalAdd(self, arg0: float, arg1: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalAddInPlace(self, arg0: Ciphertext, arg1: Ciphertext) -> None:
        ...
    @typing.overload
    def EvalAddInPlace(self, arg0: Ciphertext, arg1: Plaintext) -> None:
        ...
    @typing.overload
    def EvalAddInPlace(self, arg0: Ciphertext, arg1: float) -> None:
        ...
    def EvalAddMany(self, ciphertexts: list[Ciphertext]) -> Ciphertext:
        """
        Sum a nonempty list, preserving inputs. A singleton returns an independent clone.
        """
    def EvalAddManyInPlace(self, ciphertexts: list[Ciphertext]) -> None:
        """
        Reduce a nonempty list into ciphertexts[0]. Other inputs may also be modified. Repeated ciphertext objects are rejected.
        """
    @typing.overload
    def EvalAddMutable(self, a: Ciphertext, b: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalAddMutable(self, a: Ciphertext, b: Plaintext) -> Ciphertext:
        ...
    @typing.overload
    def EvalAddMutable(self, a: Plaintext, b: Ciphertext) -> Ciphertext:
        ...
    def EvalAddMutableInPlace(self, a: Ciphertext, b: Ciphertext) -> None:
        ...
    def EvalBootstrap(self, ciphertext: Ciphertext, numIterations: int = 1, precision: int = 0, prescaled: bool = False) -> Ciphertext:
        ...
    def EvalBootstrapInPlace(self, ciphertext: Ciphertext, numIterations: int = 1, precision: int = 0, prescaled: bool = False) -> None:
        ...
    def EvalBootstrapKeyGen(self, privateKey: PrivateKey, slots: int) -> None:
        ...
    def EvalBootstrapSetup(self, levelBudget: list[int] = [5, 4], dim1: list[int] = [0, 0], slots: int = 0, correctionFactor: int = 0, precompute: bool = True, btsfirstboot: bool = False) -> None:
        ...
    def EvalBootstrapStCFirst(self, ciphertext: Ciphertext, numIterations: int = 1, precision: int = 0) -> Ciphertext:
        ...
    def EvalChebyshevSeries(self, ciphertext: Ciphertext, coefficients: list[float], a: float, b: float) -> Ciphertext:
        ...
    def EvalChebyshevSeriesInPlace(self, ciphertext: Ciphertext, coefficients: list[float], a: float, b: float) -> None:
        ...
    def EvalConjugate(self, ciphertext: Ciphertext) -> Ciphertext:
        """
        Return the complex conjugate of every slot (a + ib -> a - ib) as an independent ciphertext; the input is preserved. Level, noise scale degree and scaling factor are unchanged. GPU only: needs a loaded context and the conjugation key, which EvalBootstrapSetup and EvalBootstrapKeyGen before LoadContext provide.
        """
    def EvalFEFuncBootstrap(self, ciphertext: Ciphertext, coefficients: list[complex]) -> Ciphertext:
        """
        Refresh and evaluate Fourier-extension coefficients (c_0 first) on slots in [-1/2, 1/2). Preserves the input and returns real function values on CPU or GPU.
        """
    def EvalFEFuncBootstrapPrecompute(self, ciphertext: Ciphertext, coefficients: list[complex]) -> SeriesPowers:
        """
        Run the shared refresh and exponential once. Pass the longest series, of degree at least 5. Returns SeriesPowers for this context and backend; preserves the input.
        """
    def EvalFEFuncBootstrapSetup(self, levelBudget: list[int] = [5, 4], dim1: list[int] = [0, 0], slots: int = 0) -> None:
        """
        Precompute FE functional bootstrapping before LoadContext. Requires HYBRID and FirstModSize == ScalingModSize + 1; reserves the bootstrap mode for this slot count.
        """
    def EvalFEFuncBootstrapWithPrecomp(self, powers: SeriesPowers, coefficients: list[complex]) -> Ciphertext:
        """
        Evaluate a Fourier series using shared SeriesPowers from this context and backend. The powers can be reused for several functions and are preserved.
        """
    def EvalFastRotation(self, ciphertext: Ciphertext, indices: list[int]) -> list[Ciphertext]:
        """
        Return GPU hoisted rotations in the order of indices. No precomputation handle is needed. Zero indices return independent copies; the input is preserved.
        """
    @typing.overload
    def EvalMult(self, arg0: Ciphertext, arg1: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalMult(self, arg0: Ciphertext, arg1: Plaintext) -> Ciphertext:
        ...
    @typing.overload
    def EvalMult(self, arg0: Ciphertext, arg1: float) -> Ciphertext:
        ...
    @typing.overload
    def EvalMult(self, arg0: float, arg1: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalMultInPlace(self, arg0: Ciphertext, arg1: Plaintext) -> None:
        ...
    @typing.overload
    def EvalMultInPlace(self, arg0: Ciphertext, arg1: float) -> None:
        ...
    def EvalMultKeyGen(self, privateKey: PrivateKey) -> None:
        ...
    @typing.overload
    def EvalMultMutable(self, a: Ciphertext, b: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalMultMutable(self, a: Ciphertext, b: Plaintext) -> Ciphertext:
        ...
    @typing.overload
    def EvalMultMutable(self, a: Plaintext, b: Ciphertext) -> Ciphertext:
        ...
    def EvalMultMutableInPlace(self, a: Ciphertext, b: Ciphertext) -> None:
        ...
    def EvalNegate(self, arg0: Ciphertext) -> Ciphertext:
        ...
    def EvalNegateInPlace(self, ciphertext: Ciphertext) -> None:
        """
        Negate a ciphertext in place, with the same scaling behavior as EvalNegate.
        """
    def EvalRotate(self, ciphertext: Ciphertext, index: int) -> Ciphertext:
        ...
    def EvalRotateInPlace(self, ciphertext: Ciphertext, index: int) -> None:
        ...
    def EvalRotateKeyGen(self, privateKey: PrivateKey, indexList: list[int]) -> None:
        ...
    def EvalSquare(self, arg0: Ciphertext) -> Ciphertext:
        ...
    def EvalSquareInPlace(self, ciphertext: Ciphertext) -> None:
        """
        Square a ciphertext in place, with the same scaling behavior as EvalSquare.
        """
    def EvalSquareMutable(self, ciphertext: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalSub(self, arg0: Ciphertext, arg1: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalSub(self, arg0: Ciphertext, arg1: Plaintext) -> Ciphertext:
        ...
    @typing.overload
    def EvalSub(self, arg0: Ciphertext, arg1: float) -> Ciphertext:
        ...
    @typing.overload
    def EvalSub(self, arg0: float, arg1: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalSubInPlace(self, arg0: Ciphertext, arg1: Ciphertext) -> None:
        ...
    @typing.overload
    def EvalSubInPlace(self, arg0: Ciphertext, arg1: float) -> None:
        ...
    @typing.overload
    def EvalSubMutable(self, a: Ciphertext, b: Ciphertext) -> Ciphertext:
        ...
    @typing.overload
    def EvalSubMutable(self, a: Ciphertext, b: Plaintext) -> Ciphertext:
        ...
    @typing.overload
    def EvalSubMutable(self, a: Plaintext, b: Ciphertext) -> Ciphertext:
        ...
    def EvalSubMutableInPlace(self, a: Ciphertext, b: Ciphertext) -> None:
        ...
    def EvalSum(self, ciphertext: Ciphertext, batchSize: int) -> Ciphertext:
        """
        OpenFHE's EvalSum: slot i receives sum_{k < batchSize} x[i + k] (cyclic). batchSize must be a power of two: as in OpenFHE, the radix-4 fold otherwise sums the next power of two terms. Needs EvalSumKeyGen or EvalSumColsKeyGen; consumes no level.
        """
    def EvalSumCols(self, ciphertext: Ciphertext, numCols: int) -> Ciphertext:
        """
        OpenFHE's EvalSumCols: every slot of each block of numCols slots receives that block's sum (numCols a power of two, as in OpenFHE). Needs EvalSumColsKeyGen; no key map argument; consumes one level (mask multiplication).
        """
    def EvalSumColsKeyGen(self, privateKey: PrivateKey) -> None:
        """
        Generate the rotation keys of EvalSumCols: the EvalSum keys plus the right-rotation keys over the context's batch size (OpenFHE's EvalSumColsKeyGen).
        """
    def EvalSumKeyGen(self, privateKey: PrivateKey) -> None:
        """
        Generate the rotation keys of EvalSum over the context's batch size (OpenFHE's EvalSumKeyGen).
        """
    def EvalSumRows(self, ciphertext: Ciphertext, rowSize: int, subringDim: int = 0) -> Ciphertext:
        """
        OpenFHE's EvalSumRows on a row-major matrix with rowSize columns: slot i receives sum_{k < (N/2)/rowSize} x[i + k*rowSize], the column sums over the whole ring (N/2 slots, so sparse packing repeats each row). OpenFHE calls this argument numRows. Needs EvalSumRowsKeyGen with the same rowSize; no key map argument; consumes no level.
        """
    def EvalSumRowsKeyGen(self, privateKey: PrivateKey, rowSize: int, subringDim: int = 0) -> None:
        """
        Generate the rotation keys of EvalSumRows(ct, rowSize) (OpenFHE's EvalSumRowsKeyGen). Returns nothing: the keys stay in the context. subringDim must be 0 or the cyclotomic order.
        """
    def Execution(self, name: str) -> ExecutionScope:
        """
        Record or replay a segment. An exception discards the partial trace.
        """
    @typing.overload
    def ExportExecutionTrace(self, name: str, path: str) -> None:
        ...
    @typing.overload
    def ExportExecutionTrace(self, name: str, path: os.PathLike) -> None:
        ...
    def GetAuxiliaryPolyPoolSize(self) -> int:
        ...
    def GetBootstrapCache(self) -> int | None:
        ...
    def GetBootstrapCacheLoadedBytes(self) -> int:
        ...
    def GetBootstrapCacheResidentBytes(self) -> int:
        ...
    def GetCiphertextCache(self) -> int | None:
        ...
    def GetCiphertextCacheResidentBytes(self) -> int:
        ...
    def GetCyclotomicOrder(self) -> int:
        ...
    def GetDeviceObjectCounts(self) -> dict:
        ...
    def GetGPUPlaintextEncoding(self) -> bool:
        ...
    def GetMemoryPlannerStats(self, name: str) -> MemoryPlannerStats:
        ...
    def GetMemoryStats(self) -> MemoryStats:
        """
        Snapshot of cache, transfer and allocator statistics on one GPU.
        """
    def GetPlaintextCache(self) -> int | None:
        ...
    def GetPlaintextCacheResidentBytes(self) -> int:
        ...
    def GetRingDimension(self) -> int:
        ...
    def GetRotationKeyCache(self) -> int | None:
        ...
    def GetRotationKeyCacheInFlightBytes(self) -> int:
        ...
    def GetRotationKeyCacheResidentBytes(self) -> int:
        ...
    def GetVRAMBudget(self) -> int | None:
        ...
    def GetVRAMSafetyMargin(self) -> int:
        ...
    def IsRotationKeyResident(self, index: int) -> bool:
        ...
    def KeyGen(self) -> KeyPair:
        ...
    def LoadCiphertext(self, ciphertext: Ciphertext) -> None:
        ...
    def LoadContext(self, publicKey: PublicKey) -> None:
        ...
    def LoadPlaintext(self, plaintext: Plaintext) -> None:
        ...
    @typing.overload
    def MakeCKKSPackedPlaintext(self, value: list[float], noiseScaleDeg: int = 1, level: int = 0, slots: int = 0) -> Plaintext:
        ...
    @typing.overload
    def MakeCKKSPackedPlaintext(self, value: list[complex], noiseScaleDeg: int = 1, level: int = 0, slots: int = 0) -> Plaintext:
        ...
    def MakeCKKSPackedPlaintextF64(self, value: numpy.ndarray[typing.Any, numpy.dtype[numpy.float64]], noiseScaleDeg: int = 1, level: int = 0, slots: int = 0) -> Plaintext:
        ...
    def MultByMonomial(self, ciphertext: Ciphertext, power: int) -> Ciphertext:
        """
        Multiply a ciphertext by X^power in Z[X]/(X^N + 1), power taken mod 2N. Exact: level, scaling factor and noise are unchanged and no key is needed. With N = GetRingDimension(), power N/2 multiplies every CKKS slot by i and 3N/2 by -i.
        """
    def MultByMonomialInPlace(self, ciphertext: Ciphertext, power: int) -> None:
        """
        In-place MultByMonomial; Python aliases of the ciphertext see the result.
        """
    def OffloadBootstrapPrecomputation(self) -> None:
        ...
    def OffloadCiphertexts(self) -> None:
        ...
    def OffloadPlaintexts(self) -> None:
        ...
    def OffloadRotationKeys(self, indexes: list[int] = []) -> None:
        ...
    def PinCiphertext(self, ciphertext: Ciphertext, pin: bool = True) -> None:
        ...
    def PinPlaintext(self, plaintext: Plaintext, pin: bool = True) -> None:
        ...
    def PinRotationKey(self, index: int, pin: bool = True) -> None:
        ...
    def Rescale(self, arg0: Ciphertext) -> Ciphertext:
        ...
    def RescaleInPlace(self, arg0: Ciphertext) -> None:
        ...
    def ResetMemoryStats(self) -> None:
        """
        Reset peaks and traffic without flushing the caches.
        """
    def SetAutoLoadCiphertexts(self, arg0: bool) -> None:
        ...
    def SetAutoLoadPlaintexts(self, arg0: bool) -> None:
        ...
    def SetBootstrapCache(self, nbytes: int | None) -> None:
        ...
    def SetCiphertextCache(self, nbytes: int | None) -> None:
        ...
    def SetDevices(self, devices: list[int]) -> None:
        ...
    def SetGPUPlaintextEncoding(self, enable: bool) -> None:
        ...
    def SetLevel(self, ciphertext: Ciphertext, level: int) -> None:
        """
        Drop a ciphertext to a larger Python level index in place; cannot restore consumed levels.
        """
    def SetPlaintextCache(self, nbytes: int | None) -> None:
        ...
    def SetRotationKeyCache(self, nbytes: int | None) -> None:
        ...
    def SetVRAMBudget(self, bytes: int | None, safetyMargin: int = 0) -> None:
        ...
    def Synchronize(self) -> None:
        ...
    def TrimGPUMemoryPool(self) -> None:
        ...
    def UnbindPlannerOperand(self, role: str) -> None:
        ...
    def UnloadCiphertext(self, ciphertext: Ciphertext) -> None:
        """
        Download the current value to the CPU and release its GPU handle.
        """
    def execution(self, name: str) -> ExecutionScope:
        """
        Alias for Execution.
        """
class PlannerMode:
    """
    Members:

      Trace

      NextUse

      Prefetch
    """
    NextUse: typing.ClassVar[PlannerMode]
    Prefetch: typing.ClassVar[PlannerMode]
    Trace: typing.ClassVar[PlannerMode]
    __members__: typing.ClassVar[dict[str, PlannerMode]]
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class PlannerOptions:
    """
    Prefetch limits in graph steps and bytes. Options are copied on enable.
    """
    autoBindOperands: bool
    bootstrapBlocks: bool
    ciphertexts: bool
    lookahead: int
    maxEvents: int
    maxInFlightBytes: int
    maxPinnedBytes: int
    plaintexts: bool
    profileWorkspace: bool
    reuseWorkspace: bool
    rotationKeys: bool
    def __init__(self, *, maxEvents: int = 262144, lookahead: int = 18446744073709551615, maxInFlightBytes: int = 18446744073709551615, rotationKeys: bool = True, bootstrapBlocks: bool = True, plaintexts: bool = True, ciphertexts: bool = True, maxPinnedBytes: int = 268435456, profileWorkspace: bool = False, reuseWorkspace: bool = True, autoBindOperands: bool = True) -> None:
        ...
class CacheMemoryStats:
    @property
    def budgetExcess(self) -> int:
        ...
    @property
    def d2hBytes(self) -> int:
        ...
    @property
    def d2hTransfers(self) -> int:
        ...
    @property
    def h2dBytes(self) -> int:
        ...
    @property
    def h2dTransfers(self) -> int:
        ...
    @property
    def hostSnapshotBytes(self) -> int:
        ...
    @property
    def limitBytes(self) -> int | None:
        ...
    @property
    def pinnedBytes(self) -> int:
        ...
    @property
    def pinnedHostBytes(self) -> int:
        ...
    @property
    def prefetches(self) -> int:
        ...
    @property
    def residentBytes(self) -> int:
        ...
    @property
    def unevictableBytes(self) -> int:
        ...
class MemoryStats:
    @property
    def allocatorLiveBytes(self) -> int:
        ...
    @property
    def auxiliaryPoolBytes(self) -> int:
        ...
    @property
    def bootstrap(self) -> CacheMemoryStats:
        ...
    @property
    def budgetBytes(self) -> int | None:
        ...
    @property
    def budgetExcess(self) -> int:
        ...
    @property
    def ciphertexts(self) -> CacheMemoryStats:
        ...
    @property
    def d2hBytes(self) -> int:
        ...
    @property
    def d2hTransfers(self) -> int:
        ...
    @property
    def fixedBytes(self) -> int:
        ...
    @property
    def h2dBytes(self) -> int:
        ...
    @property
    def h2dTransfers(self) -> int:
        ...
    @property
    def hostSnapshotBytes(self) -> int:
        ...
    @property
    def maxAdmissionShortfallBytes(self) -> int:
        ...
    @property
    def overBudgetOperations(self) -> int:
        ...
    @property
    def peakBudgetExcess(self) -> int:
        ...
    @property
    def peakExcessEntryBytes(self) -> int:
        ...
    @property
    def peakExcessFixedBytes(self) -> int:
        ...
    @property
    def peakExcessGrowthBytes(self) -> int:
        ...
    @property
    def peakExcessOperation(self) -> str:
        ...
    @property
    def peakExcessTemporaryBytes(self) -> int:
        ...
    @property
    def peakOperation(self) -> str:
        ...
    @property
    def peakTemporaryBytes(self) -> int:
        ...
    @property
    def peakTrackedBytes(self) -> int:
        ...
    @property
    def peakWorkingSetBytes(self) -> int:
        ...
    @property
    def pinnedHostBytes(self) -> int:
        ...
    @property
    def plaintexts(self) -> CacheMemoryStats:
        ...
    @property
    def residentBytes(self) -> int:
        ...
    @property
    def rotationKeys(self) -> CacheMemoryStats:
        ...
    @property
    def safetyMarginBytes(self) -> int:
        ...
    @property
    def slabIdleBytes(self) -> int:
        ...
    @property
    def slabReservedBytes(self) -> int:
        ...
    @property
    def stagingHostBytes(self) -> int:
        ...
    @property
    def trackedBytes(self) -> int:
        ...
    @property
    def workingSetOperation(self) -> str:
        ...
class PlannerCounters:
    @property
    def asyncOffloads(self) -> int:
        ...
    @property
    def bootstrapPrefetches(self) -> int:
        ...
    @property
    def budgetSkips(self) -> int:
        ...
    @property
    def ciphertextPrefetches(self) -> int:
        ...
    @property
    def downloadedBytes(self) -> int:
        ...
    @property
    def evictions(self) -> int:
        ...
    @property
    def globalEvictions(self) -> int:
        ...
    @property
    def hits(self) -> int:
        ...
    @property
    def latePrefetches(self) -> int:
        ...
    @property
    def loadedBytes(self) -> int:
        ...
    @property
    def loads(self) -> int:
        ...
    @property
    def pendingRequests(self) -> int:
        ...
    @property
    def plaintextPrefetches(self) -> int:
        ...
    @property
    def prefetchedBytes(self) -> int:
        ...
    @property
    def prefetches(self) -> int:
        ...
    @property
    def readerStreamWaits(self) -> int:
        ...
    @property
    def readyPrefetches(self) -> int:
        ...
    @property
    def requests(self) -> int:
        ...
    @property
    def rotationPrefetches(self) -> int:
        ...
    @property
    def synchronizedEvictions(self) -> int:
        ...
    @property
    def transferHostWaits(self) -> int:
        ...
    @property
    def unusedBytes(self) -> int:
        ...
    @property
    def unusedPrefetches(self) -> int:
        ...
    @property
    def workspaceAllocations(self) -> int:
        ...
    @property
    def workspaceReuses(self) -> int:
        ...
class MemoryPlannerStats:
    @property
    def complete(self) -> bool:
        ...
    @property
    def divergences(self) -> int:
        ...
    @property
    def effectiveMode(self) -> PlannerMode:
        ...
    @property
    def executions(self) -> int:
        ...
    @property
    def fallback(self) -> str:
        ...
    @property
    def generation(self) -> int:
        ...
    @property
    def last(self) -> PlannerCounters:
        ...
    @property
    def peakBudgetExcess(self) -> int:
        ...
    @property
    def peakInFlightBytes(self) -> int:
        ...
    @property
    def peakPlannedBytes(self) -> int:
        ...
    @property
    def peakWorkspaceBytes(self) -> int:
        ...
    @property
    def replayed(self) -> bool:
        ...
    @property
    def reusedTransferPlan(self) -> bool:
        ...
    @property
    def total(self) -> PlannerCounters:
        ...
    @property
    def unmanagedBytes(self) -> int:
        ...
class ExecutionScope:
    def __enter__(self) -> ExecutionScope:
        ...
    def __exit__(self, exc_type: typing.Any, exc_value: typing.Any, traceback: typing.Any) -> None:
        ...
def GenCryptoContext(params: CCParams) -> CryptoContext:
    ...
def GetChebyshevCoefficients(func: typing.Callable, a: float, b: float, degree: int) -> list[float]:
    """
    Chebyshev interpolation coefficients of a Python callable on [a, b].
    """
def GetGPUMemoryPoolStats(device: int = 0) -> dict:
    ...
def NvtxLifetimesEnabled() -> bool:
    """
    Whether FIDESlib draws NVTX memory timelines (FIDESLIB_NVTX_LIFETIMES at startup).
    """
def SerializeToFile(filename: str, ciphertext: Ciphertext, sertype: SerType = SerType.BINARY) -> bool:
    """
    Serialize the current CPU/GPU ciphertext value, including its context, without a secret key.
    """
def accumulate_rotation_indices(slots: int, stride: int = 1, bstep: int = 4) -> list[int]:
    """
    Rotation indices required by AccumulateSum(ct, slots, stride). Pass them to EvalRotateKeyGen.
    """
def convolution_rotation_indices(gStep: int, bStep: int, indexes: list[int], stride: int = 1, rowSize: int = 0) -> list[int]:
    """
    Rotation indices required by ConvolutionTransformInPlace. Generate these keys before LoadContext.
    """
ADVANCEDSHE: PKESchemeFeature
BINARY: SerType
COMPLEX: CKKSDataType
FHE: PKESchemeFeature
FIXEDAUTO: ScalingTechnique
FIXEDMANUAL: ScalingTechnique
FLEXIBLEAUTO: ScalingTechnique
FLEXIBLEAUTOEXT: ScalingTechnique
GAUSSIAN: SecretKeyDist
HEStd_128_classic: SecurityLevel
HEStd_128_quantum: SecurityLevel
HEStd_192_classic: SecurityLevel
HEStd_192_quantum: SecurityLevel
HEStd_256_classic: SecurityLevel
HEStd_256_quantum: SecurityLevel
HEStd_NotSet: SecurityLevel
HYBRID: KeySwitchTechnique
JSON: SerType
KEYSWITCH: PKESchemeFeature
LEVELEDSHE: PKESchemeFeature
MULTIPARTY: PKESchemeFeature
PKE: PKESchemeFeature
PRE: PKESchemeFeature
REAL: CKKSDataType
SCHEMESWITCH: PKESchemeFeature
SPARSE_ENCAPSULATED: SecretKeyDist
SPARSE_TERNARY: SecretKeyDist
UNIFORM_TERNARY: SecretKeyDist
