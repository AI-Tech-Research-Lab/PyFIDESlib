// pybind11 bindings for FIDESlib (CKKS GPU library, CAPS-UMU).
//
// Wraps the subset of the FIDESlib public API needed by the
// HerMiniRocket/PolyMiniRocket encrypted-inference pipeline:
// context setup, key generation, encoding, encrypt/decrypt, leveled ops,
// rotations, EvalChebyshevSeries, AccumulateSum and bootstrapping.
//
// Notes:
//  - All GPU-heavy calls release the GIL.
//  - Do NOT import this module together with `openfhe` (openfhe-python) in the
//    same process: this module embeds a patched OpenFHE 1.6.1 statically.

#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <fideslib.hpp>
#include <Serialize.hpp>
#include "CudaUtils.cuh"
#include "CKKS/Context.cuh"
#include "CKKS/Ciphertext.cuh"
#include "CKKS/KeySwitchingKey.cuh"
#include "CKKS/Plaintext.cuh"
#include <cuda_runtime_api.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using namespace fideslib;

using CC	= CryptoContextImpl<DCRTPoly>;
using CtI	= CiphertextImpl<DCRTPoly>;
using Ct	= Ciphertext<DCRTPoly>; // std::shared_ptr<CtI>
using Pt	= Plaintext;			// std::shared_ptr<PlaintextImpl>
using PubK	= PublicKey<DCRTPoly>;
using PrivK = PrivateKey<DCRTPoly>;
using KP	= KeyPair<DCRTPoly>;
using Params = CCParams<CryptoContextCKKSRNS>;

namespace {
constexpr auto nogil = py::call_guard<py::gil_scoped_release>();

// Mirrors FIDESlib::CKKS::GetAccumulateRotationIndices (src/CKKS/AccumulateBroadcast.cu).
// The public AccumulateSum API uses bStep = 4 internally.
std::vector<int> AccumulateRotationIndices(int slots, int stride, int bStep) {
	std::vector<int> indices;
	int logbStep = std::bit_width(static_cast<uint32_t>(bStep)) - 1;
	for (int s = stride; s < stride * slots; s <<= logbStep) {
		for (int idx = s; idx < s * bStep && idx < stride * slots; idx += s) {
			indices.push_back(idx);
		}
	}
	return indices;
}

// Replace a ciphertext's payload without replacing its shared_ptr.  Pybind converts a
// Python-held shared_ptr argument to a temporary C++ shared_ptr, so assigning that pointer
// would not be visible through existing Python aliases.  Swapping the implementation state
// preserves object identity; destruction of `replacement` then releases the old payload.
void ReplaceCiphertextPayload(CtI& target, CtI& replacement) {
	using std::swap;
	swap(target.need_lazy_copy, replacement.need_lazy_copy);
	swap(target.cpu, replacement.cpu);
	swap(target.gpu, replacement.gpu);
	swap(target.loaded, replacement.loaded);
	swap(target.parent_context, replacement.parent_context);
	swap(target.original_level, replacement.original_level);
}

void EvalLinearWSumMutable(Ct& dest, uint32_t n, std::vector<Ct> ctxs, std::vector<double> weights) {
	if (n == 0 || ctxs.size() < n || weights.size() < n)
		throw py::value_error("evalLinearWSumMutable: n must be positive and both sequences must contain at least n entries");
	auto cc = dest->parent_context;
	for (uint32_t i = 0; i < n; ++i) {
		if (!ctxs[i] || ctxs[i]->parent_context != cc)
			throw py::value_error("evalLinearWSumMutable: inputs must be non-null ciphertexts from the destination's context");
		if (!std::isfinite(weights[i]))
			throw py::value_error("evalLinearWSumMutable: weights must be finite");
	}
	if (cc->devices.empty())
		throw std::runtime_error("evalLinearWSumMutable: requires a GPU context");

	// Load all handles before fetching any GPU pointers: LoadCiphertext may evict earlier
	// operands under a finite cache budget. GetDeviceCiphertext reloads without eviction.
	cc->LoadCiphertext(dest);
	for (uint32_t i = 0; i < n; ++i)
		cc->LoadCiphertext(ctxs[i]);
	using GPUCt = FIDESlib::CKKS::Ciphertext;
	auto output = std::static_pointer_cast<GPUCt>(cc->GetDeviceCiphertext(dest->gpu));
	std::vector<GPUCt*> inputs;
	inputs.reserve(n);
	for (uint32_t i = 0; i < n; ++i) {
		auto input = std::static_pointer_cast<GPUCt>(cc->GetDeviceCiphertext(ctxs[i]->gpu));
		if (input->NoiseLevel != 1)
			throw py::value_error("evalLinearWSumMutable: inputs must have noise scale degree 1; rescale them first");
		if (input->getLevel() < output->getLevel())
			throw py::value_error("evalLinearWSumMutable: destination must have no more remaining levels than any input");
		if (!inputs.empty() && input->keyID != inputs.front()->keyID)
			throw py::value_error("evalLinearWSumMutable: inputs must use the same key");
		inputs.push_back(input.get());
	}
	output->evalLinearWSumMutable(n, inputs, std::move(weights));
}

using GPUCt = FIDESlib::CKKS::Ciphertext;
using GPUPt = FIDESlib::CKKS::Plaintext;

void CheckCiphertextContext(CC& cc, const Ct& ct) {
	if (!ct || ct->parent_context.get() != &cc)
		throw py::value_error("ciphertext must be non-null and belong to this context");
}

void CheckPlaintextContext(CC& cc, const Pt& pt) {
	if (!pt || pt->parent_context.get() != &cc)
		throw py::value_error("plaintext must be non-null and belong to this context");
}

void CheckCiphertext(CC& cc, const Ct& ct) {
	CheckCiphertextContext(cc, ct);
	if (cc.devices.empty())
		throw std::runtime_error("operation requires a GPU context");
}

void CheckCiphertextList(CC& cc, std::vector<Ct>& cts, bool inPlace) {
	if (cts.empty())
		throw py::value_error("EvalAddMany: ciphertext list must not be empty");
	std::set<const CtI*> seen;
	for (const auto& ct : cts) {
		CheckCiphertextContext(cc, ct);
		if (inPlace && !seen.insert(ct.get()).second)
			throw py::value_error("EvalAddManyInPlace: repeated ciphertext objects are not supported; use EvalAddMany instead");
	}
	if (!cc.devices.empty()) {
		for (auto& ct : cts)
			cc.LoadCiphertext(ct);
		auto first = std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(cts.front()->gpu));
		for (const auto& ct : cts)
			if (std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(ct->gpu))->keyID != first->keyID)
				throw py::value_error("EvalAddMany: ciphertexts must use the same key");
	}
}

void CheckRotationKeys(const CC& cc, const GPUCt& ct, const std::vector<int>& indices) {
	for (int index : indices) {
		int normalized = ct.normalyzeIndex(index);
		if (normalized == 0)
			continue;
		bool found = false;
		for (int keyIndex : cc.rotation_indexes)
			found |= ct.normalyzeIndex(keyIndex) == normalized;
		if (!found)
			throw py::value_error("missing rotation key for index " + std::to_string(index) + "; call EvalRotateKeyGen before LoadContext");
	}
}

// OpenFHE's EvalSum family runs as a radix-4 rotation fold whose level s rotates by i*s*stride,
// i in [1, 4), i*s < size (FIDESlib's EvalSumFoldSteps). On the GPU the keys are looked up inside
// the fold, so check them first; the CPU fallback raises OpenFHE's own error. The fold applies the
// raw automorphism 5^step (no slot normalisation), so each step needs its own key mod N/2.
std::vector<int> EvalSumFoldSteps(int stride, uint32_t size) {
	std::vector<int> steps;
	for (uint32_t s = 1; s < size; s *= 4)
		for (uint32_t i = 1; i < 4 && i * s < size; ++i)
			steps.push_back(static_cast<int>(i * s) * stride);
	return steps;
}

void CheckEvalSumKeys(CC& cc, const Ct& ct, const std::vector<int>& steps, const char* keyGen) {
	CheckCiphertextContext(cc, ct);
	if (cc.devices.empty() || !cc.loaded)
		return;
	const int half = static_cast<int>(cc.GetRingDimension() / 2);
	auto reduce = [half](int index) { index %= half; return index < 0 ? index + half : index; };
	for (int step : steps) {
		bool found = false;
		for (int keyIndex : cc.rotation_indexes)
			found |= reduce(keyIndex) == reduce(step);
		if (!found)
			throw py::value_error("missing rotation key for index " + std::to_string(step) + "; call " + keyGen +
								  " before LoadContext");
	}
}

Ct EvalSum(CC& cc, const Ct& ct, uint32_t batchSize) {
	CheckEvalSumKeys(cc, ct, EvalSumFoldSteps(1, batchSize), "EvalSumKeyGen or EvalSumColsKeyGen");
	return cc.EvalSum(ct, batchSize);
}

Ct EvalSumRows(CC& cc, const Ct& ct, uint32_t rowSize, uint32_t subringDim) {
	CheckCiphertextContext(cc, ct);
	// Out-of-range arguments are left to FIDESlib, which rejects them.
	if (rowSize != 0 && rowSize <= cc.GetCyclotomicOrder() / 4)
		CheckEvalSumKeys(cc, ct, EvalSumFoldSteps(static_cast<int>(rowSize), cc.GetCyclotomicOrder() / (4 * rowSize)),
						 "EvalSumRowsKeyGen with the same rowSize");
	return cc.EvalSumRows(ct, rowSize, subringDim);
}

Ct EvalSumCols(CC& cc, const Ct& ct, uint32_t numCols) {
	CheckCiphertextContext(cc, ct);
	// Out-of-range arguments are left to FIDESlib, which rejects them.
	if (numCols != 0 && numCols <= ct->GetSlots()) {
		std::vector<int> steps = EvalSumFoldSteps(1, numCols);
		for (int step : EvalSumFoldSteps(-1, numCols))
			steps.push_back(step);
		CheckEvalSumKeys(cc, ct, steps, "EvalSumColsKeyGen");
	}
	return cc.EvalSumCols(ct, numCols);
}

std::vector<Ct> EvalFastRotations(CC& cc, Ct ct, const std::vector<int32_t>& indices) {
	CheckCiphertext(cc, ct);
	if (indices.empty())
		return {};
	cc.LoadCiphertext(ct);
	auto input = std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(ct->gpu));
	CheckRotationKeys(cc, *input, indices);
	// The GPU overload does its hoisting internally and ignores m/precomp.
	return cc.EvalFastRotation(ct, indices, 0, nullptr);
}

void DotProductPt(Ct& dest, std::vector<Ct> ctxs, std::vector<Pt> pts) {
	auto& cc = *dest->parent_context;
	CheckCiphertext(cc, dest);
	if (ctxs.empty() || ctxs.size() != pts.size() || ctxs.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
		throw py::value_error("dotProductPt: sequences must have the same positive length");
	for (size_t i = 0; i < ctxs.size(); ++i) {
		CheckCiphertext(cc, ctxs[i]);
		if (!pts[i] || pts[i]->parent_context.get() != &cc)
			throw py::value_error("dotProductPt: plaintexts must be non-null and belong to the destination's context");
	}
	PlaintextCacheHold hold(cc);
	cc.LoadCiphertext(dest);
	for (auto& ct : ctxs)
		cc.LoadCiphertext(ct);
	for (auto& pt : pts)
		cc.LoadPlaintext(pt);
	auto output = std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(dest->gpu));
	std::vector<GPUCt*> inputs;
	std::vector<GPUPt*> weights;
	for (size_t i = 0; i < ctxs.size(); ++i) {
		auto ct = std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(ctxs[i]->gpu));
		auto pt = std::static_pointer_cast<GPUPt>(cc.GetDevicePlaintext(pts[i]->gpu));
		if (ct->NoiseLevel != 1 || pt->NoiseLevel != 1)
			throw py::value_error("dotProductPt: ciphertexts and plaintexts must have noise scale degree 1");
		if (ct->getLevel() != output->getLevel() || pt->c0.getLevel() != output->getLevel())
			throw py::value_error("dotProductPt: destination, ciphertexts and plaintexts must have the same level");
		if (!inputs.empty() && ct->keyID != inputs.front()->keyID)
			throw py::value_error("dotProductPt: ciphertexts must use the same key");
		inputs.push_back(ct.get());
		weights.push_back(pt.get());
	}
	// Keep the public result in the ordinary Q basis; extended-basis buffers are internal.
	output->dotProductPt(inputs.data(), weights.data(), static_cast<int>(inputs.size()), false);
}

int ConvolutionRowSize(int gStep, int bStep, const std::vector<int>& indexes, int stride, int rowSize) {
	// Upstream's even-sized tree reduction loses terms for non-power-of-two counts.
	// Complete power-of-two giant-step blocks also give an unambiguous packing formula.
	if (gStep <= 0 || !std::has_single_bit(static_cast<unsigned>(gStep)) || bStep <= 0)
		throw py::value_error("ConvolutionTransformInPlace: gStep must be a positive power of two and bStep must be positive");
	int64_t count = static_cast<int64_t>(gStep) * bStep;
	if (count > std::numeric_limits<int>::max() || indexes.size() != static_cast<size_t>(bStep))
		throw py::value_error("ConvolutionTransformInPlace: indexes must contain bStep entries and gStep*bStep must fit an int");
	if (static_cast<int64_t>(std::abs(static_cast<int64_t>(stride))) * gStep > std::numeric_limits<int>::max())
		throw py::value_error("ConvolutionTransformInPlace: rotation stride overflows an int");
	if (rowSize != 0 && rowSize != count)
		throw py::value_error("ConvolutionTransformInPlace: rowSize must equal gStep*bStep (or be 0)");
	return static_cast<int>(count);
}

std::vector<int> ConvolutionRotationIndices(int gStep, int bStep, const std::vector<int>& indexes, int stride, int rowSize) {
	ConvolutionRowSize(gStep, bStep, indexes, stride, rowSize);
	std::set<int> required(indexes.begin(), indexes.end());
	// Include the largest intra-block shift too (the upstream helper omits it).
	for (int k = 1; k <= std::min(gStep, 8); ++k)
		required.insert(k * stride);
	for (int k = 1; k < (static_cast<int64_t>(gStep) + 7) / 8; ++k)
		required.insert(static_cast<int>(static_cast<int64_t>(k) * 8 * stride));
	required.erase(0);
	return {required.begin(), required.end()};
}

void ConvolutionTransformInPlace(CC& cc, Ct ct, int gStep, int bStep, std::vector<Pt> pts,
								const std::vector<int>& indexes, int stride, int rowSize) {
	CheckCiphertext(cc, ct);
	rowSize = ConvolutionRowSize(gStep, bStep, indexes, stride, rowSize);
	if (pts.size() != static_cast<size_t>(rowSize))
		throw py::value_error("ConvolutionTransformInPlace: plaintext count must equal gStep*bStep");
	for (const auto& pt : pts)
		if (!pt || pt->parent_context.get() != &cc)
			throw py::value_error("ConvolutionTransformInPlace: plaintexts must be non-null and belong to this context");
	PlaintextCacheHold hold(cc);
	cc.LoadCiphertext(ct);
	auto input = std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(ct->gpu));
	CheckRotationKeys(cc, *input, ConvolutionRotationIndices(gStep, bStep, indexes, stride, rowSize));
	if (input->NoiseLevel != 1 && input->NoiseLevel != 2)
		throw py::value_error("ConvolutionTransformInPlace: ciphertext must have noise scale degree 1 or 2");
	int level = input->getLevel() - (input->NoiseLevel == 2 ? 1 : 0);
	if (level < 1)
		throw py::value_error("ConvolutionTransformInPlace: insufficient remaining levels for multiplication and rescale");
	for (auto& pt : pts) {
		cc.LoadPlaintext(pt);
		auto weight = std::static_pointer_cast<GPUPt>(cc.GetDevicePlaintext(pt->gpu));
		if (weight->NoiseLevel != 1 || weight->c0.getLevel() != level)
			throw py::value_error("ConvolutionTransformInPlace: plaintexts need degree 1 and the ciphertext's level after any input rescale");
	}
	cc.ConvolutionTransformInPlace(ct, gStep, bStep, pts, indexes, stride, rowSize);
}

// OpenFHE's SchemeBase::MultByMonomialInPlace: multiply both ciphertext elements by X^power in
// Z[X]/(X^N + 1), with power taken mod 2N (X^N = -1). FIDESlib's API layer does not wrap it, so
// dispatch to OpenFHE on CPU and to CKKS::Ciphertext::multMonomial on GPU, as its in-place ops do.
void MultByMonomialInPlace(CC& cc, Ct ct, uint32_t power) {
	CheckCiphertextContext(cc, ct);
	// The GPU kernel handles powers in [0, 2N) only; OpenFHE reduces mod 2N itself.
	power %= 2 * cc.GetRingDimension();
	if (cc.devices.empty()) {
		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(cc.cpu);
		ct->EnsureLazyCPUCopy(); // detach a CPU payload shared with a clone before mutating it
		auto& impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		context->GetScheme()->MultByMonomialInPlace(impl, power);
		return;
	}
	cc.LoadCiphertext(ct);
	std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(ct->gpu))->multMonomial(static_cast<int>(power));
}

Ct MultByMonomial(CC& cc, Ct ct, uint32_t power) {
	CheckCiphertextContext(cc, ct);
	// Make the input resident first, as EvalMult(ct, scalar) does, so the clone copies device data.
	if (!cc.devices.empty())
		cc.LoadCiphertext(ct);
	Ct result = ct->Clone();
	MultByMonomialInPlace(cc, result, power);
	return result;
}

// Complex conjugation on the GPU: automorphism X -> X^(2N-1) followed by key switching with the
// conjugation key, which LoadContext uploads for every bootstrapping setup. FIDESlib's API layer
// does not wrap CKKS::Ciphertext::conjugate, whose key lookup skips the presence check for this
// index, so the key is checked here first.
Ct EvalConjugate(CC& cc, Ct ct) {
	CheckCiphertext(cc, ct);
	if (!cc.loaded)
		throw std::runtime_error("EvalConjugate: the GPU context is not loaded; call LoadContext first");
	cc.LoadCiphertext(ct);
	auto& gpu = std::any_cast<FIDESlib::CKKS::Context&>(cc.gpu);
	const int index = 2 * gpu->N - 1;
	const auto keyID = std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(ct->gpu))->keyID;
	auto keys = gpu->precom.keys.find(keyID);
	if (keys == gpu->precom.keys.end() || !keys->second.rot_keys.contains(index))
		throw py::value_error("EvalConjugate: missing conjugation key; call EvalBootstrapSetup and "
							  "EvalBootstrapKeyGen before LoadContext");
	// The clone is an independent destination with the input's metadata; conjugate overwrites its
	// payload. GetDeviceCiphertext reloads without evicting, so both handles stay valid.
	Ct result = ct->Clone();
	auto output = std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(result->gpu));
	auto input = std::static_pointer_cast<GPUCt>(cc.GetDeviceCiphertext(ct->gpu));
	output->conjugate(*input);
	return result;
}
} // namespace

PYBIND11_MODULE(_core, m) {
	m.doc() = "Python bindings for FIDESlib (CKKS on GPU, interoperable with OpenFHE)";

	m.def("GetGPUMemoryPoolStats", [](int device) {
		py::list buckets;
		for (const auto& stat : FIDESlib::GPUmemoryPoolStats(device)) {
			py::dict row;
			row["chunk_bytes"] = stat.chunkBytes;
			row["slab_count"] = stat.slabCount;
			row["reserved_bytes"] = stat.reservedBytes;
			row["total_chunks"] = stat.totalChunks;
			row["free_chunks"] = stat.freeChunks;
			row["live_chunks"] = stat.liveChunks;
			buckets.append(std::move(row));
		}
		size_t freeBytes = 0, totalBytes = 0;
		cudaSetDevice(device);
		cudaMemGetInfo(&freeBytes, &totalBytes);
		py::dict result;
		result["device"] = device;
		result["cuda_free_bytes"] = freeBytes;
		result["cuda_total_bytes"] = totalBytes;
		result["buckets"] = std::move(buckets);
		return result;
	}, py::arg("device") = 0);

	// NVTX memory timelines (Nsight Systems) cost host time per live object, so FIDESlib draws them
	// only when FIDESLIB_NVTX_LIFETIMES=1 is set before the process starts. Read once.
	m.def("NvtxLifetimesEnabled", &FIDESlib::CudaNvtxLifetimesEnabled,
	      "Whether FIDESlib draws NVTX memory timelines (FIDESLIB_NVTX_LIFETIMES at startup).");

	// ---- Enums ----

	py::enum_<PKESchemeFeature>(m, "PKESchemeFeature")
		.value("PKE", PKE)
		.value("KEYSWITCH", KEYSWITCH)
		.value("PRE", PRE)
		.value("LEVELEDSHE", LEVELEDSHE)
		.value("ADVANCEDSHE", ADVANCEDSHE)
		.value("MULTIPARTY", MULTIPARTY)
		.value("FHE", FHE)
		.value("SCHEMESWITCH", SCHEMESWITCH)
		.export_values();

	py::enum_<ScalingTechnique>(m, "ScalingTechnique")
		.value("FIXEDMANUAL", FIXEDMANUAL)
		.value("FIXEDAUTO", FIXEDAUTO)
		.value("FLEXIBLEAUTO", FLEXIBLEAUTO)
		.value("FLEXIBLEAUTOEXT", FLEXIBLEAUTOEXT)
		.export_values();

	py::enum_<CKKSDataType>(m, "CKKSDataType")
		.value("REAL", REAL)
		.value("COMPLEX", COMPLEX)
		.export_values();

	py::enum_<SerType>(m, "SerType")
		.value("BINARY", BINARY)
		.value("JSON", JSON)
		.export_values();

	py::enum_<KeySwitchTechnique>(m, "KeySwitchTechnique")
		.value("HYBRID", HYBRID)
		.export_values();

	py::enum_<SecretKeyDist>(m, "SecretKeyDist")
		.value("GAUSSIAN", GAUSSIAN)
		.value("UNIFORM_TERNARY", UNIFORM_TERNARY)
		.value("SPARSE_TERNARY", SPARSE_TERNARY)
		.value("SPARSE_ENCAPSULATED", SPARSE_ENCAPSULATED)
		.value("HYBRID_TERNARY", HYBRID_TERNARY)
		.export_values();

	py::enum_<SecurityLevel>(m, "SecurityLevel")
		.value("HEStd_128_classic", HEStd_128_classic)
		.value("HEStd_192_classic", HEStd_192_classic)
		.value("HEStd_256_classic", HEStd_256_classic)
		.value("HEStd_128_quantum", HEStd_128_quantum)
		.value("HEStd_192_quantum", HEStd_192_quantum)
		.value("HEStd_256_quantum", HEStd_256_quantum)
		.value("HEStd_NotSet", HEStd_NotSet)
		.value("HEORG24_128", HEORG24_128)
		.value("HEORG24_192", HEORG24_192)
		.value("HEORG24_256", HEORG24_256)
		.value("HE_SPARSE_H192_128", HE_SPARSE_H192_128)
		.export_values();

	// ---- Keys ----

	py::class_<PublicKeyImpl<DCRTPoly>, PubK>(m, "PublicKey");
	py::class_<PrivateKeyImpl<DCRTPoly>, PrivK>(m, "PrivateKey");

	py::class_<KP>(m, "KeyPair")
		.def_readonly("publicKey", &KP::publicKey)
		.def_readonly("secretKey", &KP::secretKey);

	// Opaque, shared holder: the native handle keeps its context and GPU powers alive.
	py::class_<SeriesPowersImpl, SeriesPowers>(m, "SeriesPowers",
		"Shared powers from EvalFEFuncBootstrapPrecompute, for EvalFEFuncBootstrapWithPrecomp. "
		"GPU powers remain in VRAM until this handle is released and are outside the ciphertext cache budget.");

	// ---- Plaintext ----

	py::class_<PlaintextImpl, Pt>(m, "Plaintext")
		.def("SetLength", &PlaintextImpl::SetLength, py::arg("length"))
		.def("SetSlots", &PlaintextImpl::SetSlots, py::arg("slots"))
		.def("GetLogPrecision", &PlaintextImpl::GetLogPrecision)
		.def("GetLevel", &PlaintextImpl::GetLevel)
		.def("GetCKKSPackedValue", &PlaintextImpl::GetCKKSPackedValue)
		.def("GetRealPackedValue", &PlaintextImpl::GetRealPackedValue)
		.def(
			"UnloadFromDevice",
			[](PlaintextImpl& pt) {
				// Free the GPU copy but keep the CPU-side encoding. Ops load
				// plaintexts to the device on first use and the buffer then
				// lives until the Plaintext is destroyed — for host-side
				// plaintext caches (he_benchmark_gpu pt_cache) that would pin
				// hundreds of GB of VRAM. Unloading after each use caps device
				// residency at one ct's worth; the next use re-uploads (~ms).
				if (pt.loaded && pt.gpu != 0 && pt.parent_context) {
					pt.parent_context->EvictDevicePlaintext(pt.gpu);
					pt.gpu	  = 0;
					pt.loaded = false;
				}
			},
			nogil)
		// Whether this plaintext currently holds a GPU copy. False before its first use
		// (plaintexts upload lazily), after UnloadFromDevice(), and after the plaintext
		// cache evicted it -- in every case the next operation re-uploads it.
		.def("IsLoadedOnDevice", [](const PlaintextImpl& pt) { return pt.loaded; })
		// Whether this plaintext finishes its encoding on the GPU: made while the context's
		// SetGPUPlaintextEncoding was on (the default) and accepted by that path.
		.def("IsGPUEncoded", &PlaintextImpl::HasGPUEncoding)
		.def("__str__", [](const PlaintextImpl& pt) {
			std::ostringstream os;
			os << pt;
			return os.str();
		});

	// ---- Ciphertext ----

	py::class_<CtI, Ct>(m, "Ciphertext")
		.def("Clone", &CtI::Clone, nogil)
		.def("dotProductPt", &DotProductPt, py::arg("ctxs"), py::arg("pts"),
			 "Overwrite this ciphertext with sum(ctxs[i]*pts[i]) on GPU, without rescaling. "
			 "All operands require the same level/context and degree 1. The receiver may be an input.", nogil)
		.def("evalLinearWSumMutable", &EvalLinearWSumMutable,
			 py::arg("n"), py::arg("ctxs"), py::arg("weights"),
			 "Overwrite this ciphertext with the weighted sum of the first n inputs (GPU only). "
			 "Inputs need noise scale degree 1 and the same context/key. No rescale is performed; "
			 "the result has noise scale degree 2. The destination may also be an input.", nogil)
		.def("GetLevel", [](const CtI& ct) { return static_cast<int64_t>(static_cast<int32_t>(ct.GetLevel())); })
		.def("GetNoiseScaleDeg", &CtI::GetNoiseScaleDeg)
		.def("GetScalingFactor", &CtI::GetScalingFactor)
		.def("GetSlots", &CtI::GetSlots)
		.def("SetSlots", &CtI::SetSlots, py::arg("slots"))
		// Offload / Reload: evict this ciphertext's GPU limbs to host RAM and restore them
		// verbatim (bit-exact; no decrypt/rescale/NTT). A no-op if not currently loaded on a
		// device (Offload) or not currently offloaded (Reload). Every operation on the
		// ciphertext transparently reloads it on first use, so calling Reload() explicitly is
		// optional -- useful mainly to control when the (one-off) reload cost is paid.
		.def("Offload", &CtI::Offload, nogil)
		.def("Reload", &CtI::Reload, nogil)
		.def("IsOffloaded", &CtI::IsOffloaded);

	// ---- Parameters ----

	py::class_<Params>(m, "CCParams")
		.def(py::init<>())
		.def("SetMultiplicativeDepth", &Params::SetMultiplicativeDepth)
		.def("SetScalingModSize", &Params::SetScalingModSize)
		.def("SetBatchSize", &Params::SetBatchSize)
		.def("SetRingDim", &Params::SetRingDim)
		.def("SetScalingTechnique", &Params::SetScalingTechnique)
		.def("SetCKKSDataType", &Params::SetCKKSDataType)
		.def("GetCKKSDataType", &Params::GetCKKSDataType)
		.def("SetNumLargeDigits", &Params::SetNumLargeDigits)
		.def("SetFirstModSize", &Params::SetFirstModSize)
		.def("SetDigitSize", &Params::SetDigitSize)
		.def("SetKeySwitchTechnique", &Params::SetKeySwitchTechnique)
		.def("SetSecretKeyDist", &Params::SetSecretKeyDist)
		.def("SetSecurityLevel", &Params::SetSecurityLevel)
		.def("SetDevices", [](Params& p, std::vector<int> devices) { p.SetDevices(std::move(devices)); }, py::arg("devices"))
		.def("SetPlaintextAutoload", &Params::SetPlaintextAutoload)
		.def("SetCiphertextAutoload", &Params::SetCiphertextAutoload)
		.def("GetMultiplicativeDepth", &Params::GetMultiplicativeDepth)
		.def("GetBatchSize", &Params::GetBatchSize);

	// ---- CryptoContext ----

	py::class_<CC, std::shared_ptr<CC>>(m, "CryptoContext")
		// Setup
		.def("Enable", py::overload_cast<PKESchemeFeature>(&CC::Enable), py::arg("feature"))
		.def("GetCyclotomicOrder", &CC::GetCyclotomicOrder)
		.def("GetRingDimension", &CC::GetRingDimension)
		.def("SetDevices", &CC::SetDevices, py::arg("devices"))
		.def("SetAutoLoadPlaintexts", &CC::SetAutoLoadPlaintexts)
		.def("SetAutoLoadCiphertexts", &CC::SetAutoLoadCiphertexts)
		// GPU plaintext encoding, on by default (FIDESlib's default).
		// MakeCKKSPackedPlaintext* then only runs the IFFT and rounding on the CPU (the GIL is
		// released for it), and the first use of the plaintext -- or its reload after a plaintext
		// cache eviction -- uploads one vector of 2*slots integers and reduces it modulo each
		// prime and takes the NTT on the GPU. The device plaintext is bit-identical to the CPU
		// encoding's; the per-limb work, nearly all of the encoding time, leaves the CPU, and the
		// host keeps 8 bytes per coefficient instead of a full-ring element per limb. Encrypt()
		// of such a plaintext encodes it on the CPU at that point. Turning it off affects only
		// plaintexts made afterwards.
		.def("SetGPUPlaintextEncoding", &CC::SetGPUPlaintextEncoding, py::arg("enable"))
		.def("GetGPUPlaintextEncoding", &CC::GetGPUPlaintextEncoding)
		// Keys
		.def("KeyGen", &CC::KeyGen, nogil)
		.def("EvalMultKeyGen", &CC::EvalMultKeyGen, py::arg("privateKey"), nogil)
		.def("EvalRotateKeyGen", &CC::EvalRotateKeyGen, py::arg("privateKey"), py::arg("indexList"), nogil)
		.def("EvalSumKeyGen", &CC::EvalSumKeyGen, py::arg("privateKey"),
			"Generate the rotation keys of EvalSum over the context's batch size (OpenFHE's EvalSumKeyGen).", nogil)
		.def("EvalSumRowsKeyGen", &CC::EvalSumRowsKeyGen, py::arg("privateKey"), py::arg("rowSize"),
			py::arg("subringDim") = 0,
			"Generate the rotation keys of EvalSumRows(ct, rowSize) (OpenFHE's EvalSumRowsKeyGen). Returns "
			"nothing: the keys stay in the context. subringDim must be 0 or the cyclotomic order.", nogil)
		.def("EvalSumColsKeyGen", &CC::EvalSumColsKeyGen, py::arg("privateKey"),
			"Generate the rotation keys of EvalSumCols: the EvalSum keys plus the right-rotation keys over the "
			"context's batch size (OpenFHE's EvalSumColsKeyGen).", nogil)
		// GPU loading
		.def("LoadContext", &CC::LoadContext, py::arg("publicKey"), nogil)
		.def("LoadPlaintext", &CC::LoadPlaintext, py::arg("plaintext"), nogil)
		.def("LoadCiphertext", &CC::LoadCiphertext, py::arg("ciphertext"), nogil)
		.def("UnloadCiphertext", [](CC& cc, Ct ct) {
			CheckCiphertextContext(cc, ct);
			cc.UnloadCiphertext(ct);
		}, py::arg("ciphertext"), "Download the current value to the CPU and release its GPU handle.", nogil)
		.def("DeserializeCiphertextFromFile", [](const std::shared_ptr<CC>& cc, const std::string& filename, SerType sertype) {
			auto ct = std::make_shared<CtI>(std::shared_ptr<CC>(cc));
			if (!Serial::DeserializeFromFile(filename, ct, sertype))
				throw std::runtime_error("Cannot deserialize ciphertext from " + filename);
			return ct;
		}, py::arg("filename"), py::arg("sertype") = BINARY,
			"Read a host ciphertext bound to this context. The file must use compatible context parameters.", nogil)
		.def("Synchronize", &CC::Synchronize, nogil)
		// GPU memory. Ciphertext.Offload() frees a ciphertext's limbs into FIDESlib's internal
		// GPU memory pool -- cheap to reuse for more FIDESlib work, but NOT returned to the OS,
		// so nvidia-smi will not show a drop. Call TrimGPUMemoryPool() once, after offloading a
		// batch, to hand the freed VRAM back to the system for other (e.g. non-FIDESlib) use.
		.def("TrimGPUMemoryPool", &CC::TrimGPUMemoryPool, nogil)
		.def("GetDeviceObjectCounts", [](const CC& cc) {
			py::dict result;
			result["ciphertexts"] = cc.device_ciphertexts.size();
			result["plaintexts"] = cc.device_plaintexts.size();
			return result;
		})
		.def("GetAuxiliaryPolyPoolSize", [](CC& cc) {
			auto& gpu = std::any_cast<FIDESlib::CKKS::Context&>(cc.gpu);
			return gpu->precom.auxPoly.size();
		})
		.def("ClearAuxiliaryPolyPool", [](CC& cc) {
			auto& gpu = std::any_cast<FIDESlib::CKKS::Context&>(cc.gpu);
			gpu->clearAuxilarPoly();
		})
		// Per-device allocator budget and single-GPU transfer scheduling.
		.def("SetVRAMBudget", [](CC& cc, std::optional<size_t> bytes) {
			cc.SetVRAMBudget(bytes.value_or(SIZE_MAX));
		}, py::arg("bytes"), "Set the soft limit per GPU before LoadContext. None disables the limit.", nogil)
		.def("GetVRAMBudget", [](const CC& cc) -> std::optional<size_t> {
			const auto bytes = cc.GetVRAMBudget();
			return bytes == SIZE_MAX ? std::nullopt : std::optional<size_t>(bytes);
		})
		.def("GetVRAMStats", &CC::GetVRAMStats,
			"First GPU in bytes: allocator budget, reserved, peak reserved, idle pool memory.", nogil)
		.def("ResetVRAMPeak", &CC::ResetVRAMPeak, "Reset the reserved memory peak on each device.", nogil)
		.def("BeginMemoryStep", &CC::BeginMemoryStep, py::arg("kind"),
			"Begin a repeated step. On one GPU, reuse the previous key and bootstrap access sequence for this kind.", nogil)
		.def("GetMemoryScheduleStats", &CC::GetMemoryScheduleStats,
			"Cumulative accesses, in-order accesses, key and group prefetches, prefetch evictions, allocator evictions.", nogil)
		.def("GetRotationKeyLoadStats", &CC::GetRotationKeyLoadStats,
			"Synchronous loads, load seconds, prefetches, wait seconds, synchronously loaded bytes.", nogil)
		.def("GetCiphertextTransferStats", &CC::GetCiphertextTransferStats,
			"Offloads, offload seconds, reloads, reload seconds, offloaded bytes.", nogil)
		.def("GetPlaintextLoadedBytes", &CC::GetPlaintextLoadedBytes)
		.def("GetPlaintextReloadedBytes", &CC::GetPlaintextReloadedBytes)
		// Rotation-key VRAM cache. Rotation keys are by far the largest permanent VRAM
		// tenant (3.8 MiB/key at logN=13 L=6 dnum=3, 24 MiB at logN=15 L=11, 132 MiB at
		// logN=17 L=15; a bootstrappable context needs hundreds). A byte budget keeps only the
		// most recently used ones on the GPU and parks the rest in host RAM, reloading them on
		// demand: the reload is lossless, a miss costs one host->device copy. (Rotations are
		// not bit-reproducible run to run even untouched -- ~1e-10 at logN=13 -- so compare a
		// cold result against that floor, not with ==.)
		//
		// SetRotationKeyCache() MUST be called before LoadContext(): only keys created while a
		// finite budget is in force keep the host-RAM snapshot that offload/reload needs (and
		// they allocate no VRAM at all until first used); keys built with an unlimited budget
		// have no snapshot and are treated as pinned forever. Nothing can be added after the
		// load either -- EvalRotateKeyGen/EvalMultKeyGen/EvalBootstrapSetup/EvalBootstrapKeyGen
		// all throw once loaded -- so a later call only re-tunes the live budget (evicting
		// immediately) for keys that already have snapshots. `None` = unlimited (the default).
		//
		// The budget is soft: ops that fetch several keys before launching anything (hoisted
		// rotation, the bootstrap linear transforms) hold them all and overshoot it -- plain
		// EvalRotate does not, it evicts before loading. The cache re-shrinks on the next load.
		//
		// Note the budget lives in the FIDESlib GPU ContextData, which is shared by every
		// CryptoContextImpl with identical Parameters: GetRotationKeyCache() reports this
		// object's own value, while eviction and the resident-byte counter follow whatever the
		// last LoadContext() pushed onto the shared context.
		.def(
			"SetRotationKeyCache",
			[](CC& cc, std::optional<size_t> nbytes) { cc.SetRotationKeyCache(nbytes.value_or(SIZE_MAX)); },
			py::arg("nbytes"), nogil)
		.def(
			"GetRotationKeyCache",
			[](const CC& cc) -> std::optional<size_t> {
				size_t b = cc.GetRotationKeyCache();
				return b == SIZE_MAX ? std::nullopt : std::optional<size_t>(b);
			})
		// VRAM currently held by resident rotation keys -- compare against the budget to see
		// whether the cache is actually binding.
		.def("GetRotationKeyCacheResidentBytes", &CC::GetRotationKeyCacheResidentBytes)
		.def("IsRotationKeyResident", &CC::IsRotationKeyResident, py::arg("index"))
		// Evict now rather than waiting for the budget to force it; empty list = every key.
		// Keys created without a budget in force (see above) and pinned keys are skipped.
		.def("OffloadRotationKeys", &CC::OffloadRotationKeys, py::arg("indexes") = std::vector<int>{}, nogil)
		// Keep a hot key (e.g. the stride used by every AccumulateSum) permanently resident.
		.def("PinRotationKey", &CC::PinRotationKey, py::arg("index"), py::arg("pin") = true, nogil)
		// Plaintext VRAM cache. A plaintext uploads to the GPU on its first use in an op and
		// then stays there until it is destroyed, so a host-side plaintext pool (masks,
		// weights, convolution kernels) pins one device copy per entry -- tens of GB for a
		// few thousand plaintexts at logN=16. A byte budget keeps only the most recently used
		// ones resident and drops the rest; the next op that needs one re-uploads it from the
		// host-side encoding the Plaintext carries anyway (a few ms; with GPU plaintext
		// encoding, one copy of 2*slots integers plus the GPU's reduction and NTT, well under
		// a millisecond), so a miss costs one host->device copy of unchanged data and nothing
		// else -- plaintexts are read-only in
		// every op that takes one, which is why (unlike a ciphertext) eviction needs no
		// snapshot, no device sync and no host RAM.
		//
		// Unlike SetRotationKeyCache(), this can be called at any point, before or after
		// LoadContext(), and tightening it evicts immediately. `None` = unlimited (default).
		//
		// The budget is soft in three ways: a plaintext's size is only known once it is
		// built, so a load overshoots by that one plaintext before the cache re-shrinks; an
		// op holding several plaintexts at once (the convolution transforms) keeps its whole
		// batch resident until it returns; and a budget below one plaintext still keeps the
		// one in use. Only plaintexts you create are cached -- the plaintexts inside the
		// bootstrapping precomputation belong to the GPU context and have their own budget,
		// SetBootstrapCache().
		.def(
			"SetPlaintextCache",
			[](CC& cc, std::optional<size_t> nbytes) { cc.SetPlaintextCache(nbytes.value_or(SIZE_MAX)); },
			py::arg("nbytes"), nogil)
		.def(
			"GetPlaintextCache",
			[](const CC& cc) -> std::optional<size_t> {
				size_t b = cc.GetPlaintextCache();
				return b == SIZE_MAX ? std::nullopt : std::optional<size_t>(b);
			})
		// VRAM currently held by device plaintexts -- tracked with or without a budget, so it
		// also answers "how much VRAM are my plaintexts holding?". Use this rather than
		// nvidia-smi: an eviction returns the limbs to FIDESlib's pool, not to the driver,
		// and TrimGPUMemoryPool() only hands back whole idle slabs (measured: it did not move
		// the reserved total at all after 32 plaintext loads). GetGPUMemoryPoolStats()'s
		// per-bucket live_chunks x chunk_bytes is the allocator's own view of the same thing.
		.def("GetPlaintextCacheResidentBytes", &CC::GetPlaintextCacheResidentBytes)
		// Drop every unpinned device plaintext now rather than waiting for the budget to
		// force it. The Plaintexts stay usable; the next op re-uploads what it needs.
		.def("OffloadPlaintexts", &CC::OffloadPlaintexts, nogil)
		// Keep a hot plaintext (e.g. a mask every layer multiplies by) permanently resident,
		// loading it now if needed. Unpinning lets the budget bind again.
		.def("PinPlaintext", &CC::PinPlaintext, py::arg("plaintext"), py::arg("pin") = true, nogil)
		// Ciphertext VRAM cache. Same shape as the plaintext one, but this is the expensive
		// one: evicting a ciphertext synchronizes the device and copies its limbs to host RAM
		// (Ciphertext.Offload()), reloading copies them back, and the host snapshot costs as
		// much RAM as the ciphertext did VRAM. It is how you survive a working set that does
		// not fit in VRAM, not how you go faster -- where the dataflow is known, offload
		// explicitly with ct.Offload() instead (see examples/03_offload.py). The round trip is
		// bit-exact and every op reloads what it needs, so it stays transparent.
		//
		// The budget is enforced at op boundaries only -- at the LoadCiphertext() every op
		// performs on its operands before touching any GPU pointer -- so ciphertexts created
		// *during* an op (its result, or the whole batch a hoisted rotation builds) are
		// counted but only evicted once the next op starts: expect an overshoot of one op's
		// working set. Pinned ciphertexts are never evicted, nor is one caught mid-key-switch
		// in the extended basis. `None` = unlimited (the default).
		.def(
			"SetCiphertextCache",
			[](CC& cc, std::optional<size_t> nbytes) { cc.SetCiphertextCache(nbytes.value_or(SIZE_MAX)); },
			py::arg("nbytes"), nogil)
		.def(
			"GetCiphertextCache",
			[](const CC& cc) -> std::optional<size_t> {
				size_t b = cc.GetCiphertextCache();
				return b == SIZE_MAX ? std::nullopt : std::optional<size_t>(b);
			})
		// VRAM held by the ciphertexts that are currently resident (offloaded ones excluded),
		// tracked with or without a budget. Same caveat as the plaintext counter: nvidia-smi
		// cannot see an eviction, since the limbs go back to FIDESlib's pool.
		.def("GetCiphertextCacheResidentBytes", &CC::GetCiphertextCacheResidentBytes)
		// Park every unpinned ciphertext in host RAM now rather than waiting for the budget.
		.def("OffloadCiphertexts", &CC::OffloadCiphertexts, nogil)
		// Keep a hot ciphertext (e.g. the accumulator of a long reduction) always resident.
		.def("PinCiphertext", &CC::PinCiphertext, py::arg("ciphertext"), py::arg("pin") = true, nogil)
		// Bootstrap-precomputation VRAM cache: the CoeffsToSlots/SlotsToCoeffs matrices, which
		// stay resident for the whole run otherwise and are, once the rotation keys are bounded,
		// most of what a bootstrap holds (~12 GB at logN=17, depth 43, level budget [4, 4]). A
		// transform stage's matrices are loaded from a host-RAM snapshot right before the stage
		// runs and evicted again for others. The bootstrapping rotation keys are not part of it:
		// they are ordinary rotation keys, bounded by SetRotationKeyCache().
		//
		// Same rule as SetRotationKeyCache(): call it BEFORE LoadContext(). Only matrices built
		// under a finite budget keep the snapshot (as much host RAM as the VRAM they would hold)
		// and cost no VRAM until the first bootstrap; a later call only re-tunes the budget for
		// those. `None` = unlimited (the default).
		//
		// A bootstrap walks its stages in a fixed order, so the cache evicts the MOST recently
		// used stage: a fixed subset stays resident and only the stages beyond the budget are
		// reloaded each bootstrap (LRU would reload every one of them). The budget is soft by one
		// stage -- the stage being loaded is never evicted -- and it belongs to the GPU context,
		// shared by contexts with identical parameters, like the rotation-key budget.
		.def(
			"SetBootstrapCache",
			[](CC& cc, std::optional<size_t> nbytes) { cc.SetBootstrapCache(nbytes.value_or(SIZE_MAX)); },
			py::arg("nbytes"), nogil)
		.def(
			"GetBootstrapCache",
			[](const CC& cc) -> std::optional<size_t> {
				size_t b = cc.GetBootstrapCache();
				return b == SIZE_MAX ? std::nullopt : std::optional<size_t>(b);
			})
		// VRAM held by the resident bootstrap matrices, with or without a budget.
		.def("GetBootstrapCacheResidentBytes", &CC::GetBootstrapCacheResidentBytes)
		// Bytes reloaded from host RAM so far: sample it around a bootstrap to see what the
		// budget costs per bootstrap (0 once everything fits).
		.def("GetBootstrapCacheLoadedBytes", &CC::GetBootstrapCacheLoadedBytes)
		// Evict every matrix that has a snapshot now; the next bootstrap reloads what it needs.
		.def("OffloadBootstrapPrecomputation", &CC::OffloadBootstrapPrecomputation, nogil)
		// Encoding
		.def(
			"MakeCKKSPackedPlaintext",
			[](CC& cc, const std::vector<double>& value, size_t noiseScaleDeg, uint32_t level, uint32_t slots) {
				return cc.MakeCKKSPackedPlaintext(value, noiseScaleDeg, level, nullptr, slots);
			},
			py::arg("value"), py::arg("noiseScaleDeg") = 1, py::arg("level") = 0, py::arg("slots") = 0, nogil)
		.def("MakeCKKSPackedPlaintext",
			[](CC& cc, const std::vector<std::complex<double>>& value, size_t noiseScaleDeg, uint32_t level, uint32_t slots) {
				return cc.MakeCKKSPackedPlaintext(value, noiseScaleDeg, level, nullptr, slots);
			}, py::arg("value"), py::arg("noiseScaleDeg") = 1, py::arg("level") = 0, py::arg("slots") = 0, nogil)
		.def(
			"MakeCKKSPackedPlaintextF64",
			[](CC& cc, py::array_t<double, py::array::c_style | py::array::forcecast> value, size_t noiseScaleDeg,
			   uint32_t level, uint32_t slots) {
				// Fast-path encode for float64 numpy vectors. The generic
				// overload above converts a Python list element-by-element
				// under the GIL (~15-20 ms for 2^16 slots), which serializes
				// multi-threaded encode pools to ~45 pts/s no matter the
				// thread count. Here the buffer copy is a memcpy; the GIL is
				// then released for the (expensive) encode itself.
				auto buf = value.request();
				if (buf.ndim != 1)
					throw std::runtime_error("MakeCKKSPackedPlaintextF64: expected a 1-D float64 array");
				const double* p = static_cast<const double*>(buf.ptr);
				std::vector<double> v(p, p + buf.shape[0]);
				py::gil_scoped_release release;
				return cc.MakeCKKSPackedPlaintext(v, noiseScaleDeg, level, nullptr, slots);
			},
			py::arg("value"), py::arg("noiseScaleDeg") = 1, py::arg("level") = 0, py::arg("slots") = 0)
		// Encrypt / Decrypt
		.def(
			"Encrypt", [](CC& cc, const PubK& pk, Pt pt) { return cc.Encrypt(pk, pt); }, py::arg("publicKey"),
			py::arg("plaintext"), nogil)
		.def(
			"Decrypt",
			[](CC& cc, const PrivK& sk, Ct& ct) {
				Pt pt;
				DecryptResult r = cc.Decrypt(sk, ct, &pt);
				if (!r.isValid)
					throw std::runtime_error("Decrypt: invalid result");
				return pt;
			},
			py::arg("privateKey"), py::arg("ciphertext"), nogil)
		// Add
		.def("EvalAdd", [](CC& cc, const Ct& a, const Ct& b) { return cc.EvalAdd(a, b); }, nogil)
		.def("EvalAdd", [](CC& cc, const Ct& a, Pt b) { return cc.EvalAdd(a, b); }, nogil)
		.def("EvalAdd", [](CC& cc, const Ct& a, double b) { return cc.EvalAdd(a, b); }, nogil)
		.def("EvalAdd", [](CC& cc, double a, const Ct& b) { return cc.EvalAdd(a, b); }, nogil)
		.def("EvalAddInPlace", [](CC& cc, Ct& a, const Ct& b) { cc.EvalAddInPlace(a, b); }, nogil)
		.def("EvalAddInPlace", [](CC& cc, Ct& a, Pt b) { cc.EvalAddInPlace(a, b); }, nogil)
		.def("EvalAddInPlace", [](CC& cc, Ct& a, double b) { cc.EvalAddInPlace(a, b); }, nogil)
		.def("EvalAddMany", [](CC& cc, std::vector<Ct> cts) {
			CheckCiphertextList(cc, cts, false);
			// A singleton returns an independent clone.
			return cts.size() == 1 ? cts.front()->Clone() : cc.EvalAddMany(cts);
		}, py::arg("ciphertexts"), "Sum a nonempty list, preserving inputs. A singleton returns an independent clone.", nogil)
		.def("EvalAddManyInPlace", [](CC& cc, std::vector<Ct> cts) {
			CheckCiphertextList(cc, cts, true);
			cc.EvalAddManyInPlace(cts);
		}, py::arg("ciphertexts"), "Reduce a nonempty list into ciphertexts[0]. Other inputs may also be modified. "
			"Repeated ciphertext objects are rejected.", nogil)
		// Sub
		.def("EvalSub", [](CC& cc, const Ct& a, const Ct& b) { return cc.EvalSub(a, b); }, nogil)
		.def("EvalSub", [](CC& cc, const Ct& a, Pt b) { return cc.EvalSub(a, b); }, nogil)
		.def("EvalSub", [](CC& cc, const Ct& a, double b) { return cc.EvalSub(a, b); }, nogil)
		.def("EvalSub", [](CC& cc, double a, const Ct& b) { return cc.EvalSub(a, b); }, nogil)
		.def("EvalSubInPlace", [](CC& cc, Ct& a, const Ct& b) { cc.EvalSubInPlace(a, b); }, nogil)
		.def("EvalSubInPlace", [](CC& cc, Ct& a, double b) { cc.EvalSubInPlace(a, b); }, nogil)
		// Mult
		.def("EvalMult", [](CC& cc, const Ct& a, const Ct& b) { return cc.EvalMult(a, b); }, nogil)
		.def("EvalMult", [](CC& cc, const Ct& a, Pt b) { return cc.EvalMult(a, b); }, nogil)
		.def("EvalMult", [](CC& cc, const Ct& a, double b) { return cc.EvalMult(a, b); }, nogil)
		.def("EvalMult", [](CC& cc, double a, const Ct& b) { return cc.EvalMult(a, b); }, nogil)
		.def("EvalMultInPlace", [](CC& cc, Ct& a, Pt b) { cc.EvalMultInPlace(a, b); }, nogil)
		.def("EvalMultInPlace", [](CC& cc, Ct& a, double b) { cc.EvalMultInPlace(a, b); }, nogil)
		// Mutable operations may adjust operand scales/levels; Python aliases see those changes.
		.def("EvalAddMutable", [](CC& cc, Ct a, Ct b) {
			CheckCiphertextContext(cc, a);
			CheckCiphertextContext(cc, b);
			return cc.EvalAddMutable(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalAddMutable", [](CC& cc, Ct a, Pt b) {
			CheckCiphertextContext(cc, a);
			CheckPlaintextContext(cc, b);
			return cc.EvalAddMutable(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalAddMutable", [](CC& cc, Pt a, Ct b) {
			CheckPlaintextContext(cc, a);
			CheckCiphertextContext(cc, b);
			return cc.EvalAddMutable(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalAddMutableInPlace", [](CC& cc, Ct a, Ct b) {
			CheckCiphertextContext(cc, a);
			CheckCiphertextContext(cc, b);
			cc.EvalAddMutableInPlace(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalSubMutable", [](CC& cc, Ct a, Ct b) {
			CheckCiphertextContext(cc, a);
			CheckCiphertextContext(cc, b);
			return cc.EvalSubMutable(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalSubMutable", [](CC& cc, Ct a, Pt b) {
			CheckCiphertextContext(cc, a);
			CheckPlaintextContext(cc, b);
			return cc.EvalSubMutable(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalSubMutable", [](CC& cc, Pt a, Ct b) {
			CheckPlaintextContext(cc, a);
			CheckCiphertextContext(cc, b);
			return cc.EvalSubMutable(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalSubMutableInPlace", [](CC& cc, Ct a, Ct b) {
			CheckCiphertextContext(cc, a);
			CheckCiphertextContext(cc, b);
			cc.EvalSubMutableInPlace(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalMultMutable", [](CC& cc, Ct a, Ct b) {
			CheckCiphertextContext(cc, a);
			CheckCiphertextContext(cc, b);
			return cc.EvalMultMutable(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalMultMutable", [](CC& cc, Ct a, Pt b) {
			CheckCiphertextContext(cc, a);
			CheckPlaintextContext(cc, b);
			return cc.EvalMultMutable(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalMultMutable", [](CC& cc, Pt a, Ct b) {
			CheckPlaintextContext(cc, a);
			CheckCiphertextContext(cc, b);
			return cc.EvalMultMutable(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalMultMutableInPlace", [](CC& cc, Ct a, Ct b) {
			CheckCiphertextContext(cc, a);
			CheckCiphertextContext(cc, b);
			cc.EvalMultMutableInPlace(a, b);
		}, py::arg("a"), py::arg("b"), nogil)
		.def("EvalSquareMutable", [](CC& cc, Ct ct) {
			CheckCiphertextContext(cc, ct);
			return cc.EvalSquareMutable(ct);
		}, py::arg("ciphertext"), nogil)
		// Square / Negate
		.def("EvalSquare", &CC::EvalSquare, nogil)
		.def("EvalNegate", &CC::EvalNegate, nogil)
		.def("EvalSquareInPlace", [](CC& cc, Ct ct) {
			CheckCiphertextContext(cc, ct);
			cc.EvalSquareInPlace(ct);
		}, py::arg("ciphertext"), "Square a ciphertext in place, with the same scaling behavior as EvalSquare.", nogil)
		.def("EvalNegateInPlace", [](CC& cc, Ct ct) {
			CheckCiphertextContext(cc, ct);
			cc.EvalNegateInPlace(ct);
		}, py::arg("ciphertext"), "Negate a ciphertext in place, with the same scaling behavior as EvalNegate.", nogil)
		// Monomial multiplication (OpenFHE SchemeBase::MultByMonomial)
		.def("MultByMonomial", &MultByMonomial, py::arg("ciphertext"), py::arg("power"),
			"Multiply a ciphertext by X^power in Z[X]/(X^N + 1), power taken mod 2N. Exact: level, scaling "
			"factor and noise are unchanged and no key is needed. With N = GetRingDimension(), power N/2 "
			"multiplies every CKKS slot by i and 3N/2 by -i.", nogil)
		.def("MultByMonomialInPlace", &MultByMonomialInPlace, py::arg("ciphertext"), py::arg("power"),
			"In-place MultByMonomial; Python aliases of the ciphertext see the result.", nogil)
		// Complex conjugation (GPU CKKS::Ciphertext::conjugate)
		.def("EvalConjugate", &EvalConjugate, py::arg("ciphertext"),
			"Return the complex conjugate of every slot (a + ib -> a - ib) as an independent ciphertext; "
			"the input is preserved. Level, noise scale degree and scaling factor are unchanged. GPU only: "
			"needs a loaded context and the conjugation key, which EvalBootstrapSetup and "
			"EvalBootstrapKeyGen before LoadContext provide.", nogil)
		// Rotations
		.def("EvalRotate", &CC::EvalRotate, py::arg("ciphertext"), py::arg("index"), nogil)
		.def("EvalRotateInPlace", &CC::EvalRotateInPlace, py::arg("ciphertext"), py::arg("index"), nogil)
		.def("MakeRoomForRotations", [](CC& cc, const Ct& ct, const std::vector<int32_t>& indices, bool normalize) {
			CheckCiphertextContext(cc, ct);
			cc.MakeRoomForRotations(ct, indices, normalize);
		}, py::arg("ciphertext"), py::arg("indices"), py::arg("normalize") = true,
			"Load the input and make room for a hoisted rotation batch. EvalFastRotation does this automatically.", nogil)
		.def("EvalFastRotation", &EvalFastRotations, py::arg("ciphertext"), py::arg("indices"),
			 "Return GPU hoisted rotations in the order of indices. No precomputation handle is needed. "
			 "Zero indices return independent copies; the input is preserved.", nogil)
		.def("ConvolutionTransformInPlace", &ConvolutionTransformInPlace,
			 py::arg("ciphertext"), py::arg("gStep"), py::arg("bStep"), py::arg("pts"),
			 py::arg("indexes"), py::arg("stride") = 1, py::arg("rowSize") = 0,
			 "Apply a GPU convolution transform in place. gStep must be a power of two; "
			 "pts has gStep*bStep entries and indexes has bStep entries. "
			 "Returns a degree-2 result without a final rescale; degree-2 input is rescaled first.", nogil)
		// Chebyshev
		.def(
			"EvalChebyshevSeries",
			[](CC& cc, const Ct& ct, std::vector<double> coeffs, double a, double b) {
				return cc.EvalChebyshevSeries(ct, coeffs, a, b);
			},
			py::arg("ciphertext"), py::arg("coefficients"), py::arg("a"), py::arg("b"), nogil)
		.def(
			"EvalChebyshevSeriesInPlace",
			[](CC& cc, Ct& ct, std::vector<double> coeffs, double a, double b) {
				cc.EvalChebyshevSeriesInPlace(ct, coeffs, a, b);
			},
			py::arg("ciphertext"), py::arg("coefficients"), py::arg("a"), py::arg("b"), nogil)
		// Rescale
		.def("Rescale", &CC::Rescale, nogil)
		.def("RescaleInPlace", &CC::RescaleInPlace, nogil)
		.def("SetLevel", [](CC& cc, Ct ct, int64_t level) {
			CheckCiphertextContext(cc, ct);
			const int64_t current = static_cast<int64_t>(static_cast<int32_t>(ct->GetLevel()));
			if (level < current || level > static_cast<int64_t>(cc.multiplicative_depth))
				throw py::value_error("SetLevel: level must be between the ciphertext's current level and the context's multiplicative depth");
			cc.SetLevel(ct, level);
		}, py::arg("ciphertext"), py::arg("level"),
			 "Drop a ciphertext to a larger Python level index in place; cannot restore consumed levels.", nogil)
		// Accumulation (replaces OpenFHE's EvalSum; needs rotation keys from
		// accumulate_rotation_indices(slots, stride)).
		.def("AccumulateSum", &CC::AccumulateSum, py::arg("ciphertext"), py::arg("slots"), py::arg("stride") = 1, nogil)
		.def(
			"AccumulateSumInPlace",
			[](CC& cc, Ct& ct, int slots, int stride) { cc.AccumulateSumInPlace(ct, slots, stride); },
			py::arg("ciphertext"), py::arg("slots"), py::arg("stride") = 1, nogil)
		// OpenFHE's EvalSum family (bit-identical to OpenFHE 1.6.1); keys from EvalSum*KeyGen.
		.def("EvalSum", &EvalSum, py::arg("ciphertext"), py::arg("batchSize"),
			"OpenFHE's EvalSum: slot i receives sum_{k < batchSize} x[i + k] (cyclic). batchSize must be a power "
			"of two: as in OpenFHE, the radix-4 fold otherwise sums the next power of two terms. Needs "
			"EvalSumKeyGen or EvalSumColsKeyGen; consumes no level.", nogil)
		.def("EvalSumRows", &EvalSumRows, py::arg("ciphertext"), py::arg("rowSize"), py::arg("subringDim") = 0,
			"OpenFHE's EvalSumRows on a row-major matrix with rowSize columns: slot i receives "
			"sum_{k < (N/2)/rowSize} x[i + k*rowSize], the column sums over the whole ring (N/2 slots, so "
			"sparse packing repeats each row). OpenFHE calls this argument numRows. Needs EvalSumRowsKeyGen "
			"with the same rowSize; no key map argument; consumes no level.", nogil)
		.def("EvalSumCols", &EvalSumCols, py::arg("ciphertext"), py::arg("numCols"),
			"OpenFHE's EvalSumCols: every slot of each block of numCols slots receives that block's sum "
			"(numCols a power of two, as in OpenFHE). "
			"Needs EvalSumColsKeyGen; no key map argument; consumes one level (mask multiplication).", nogil)
		// Bootstrapping
		.def_static("GetFEFBTDepth", &FHECKKSRNS::GetFEFBTDepth,
			py::arg("levelBudget"), py::arg("coefficients"), py::arg("skd") = SPARSE_TERNARY,
			py::arg("firstModSize") = 60,
			"Multiplicative depth consumed by FE functional bootstrapping; add levels for subsequent computation.", nogil)
		.def("EvalFEFuncBootstrapSetup", &CC::EvalFEFuncBootstrapSetup,
			py::arg("levelBudget") = std::vector<uint32_t>{ 5, 4 },
			py::arg("dim1") = std::vector<uint32_t>{ 0, 0 }, py::arg("slots") = 0,
			"Precompute FE functional bootstrapping before LoadContext. Requires HYBRID and "
			"FirstModSize == ScalingModSize + 1; can share a slot count with standard bootstrapping.", nogil)
		.def("EvalFEFuncBootstrap", [](CC& cc, const Ct& ct, const std::vector<std::complex<double>>& coefficients) {
			CheckCiphertextContext(cc, ct);
			return cc.EvalFEFuncBootstrap(ct, coefficients);
		}, py::arg("ciphertext"), py::arg("coefficients"),
			"Refresh and evaluate Fourier-extension coefficients (c_0 first) on slots in [-1/2, 1/2). "
			"Preserves the input. COMPLEX evaluates the real and imaginary parts independently.", nogil)
		.def("EvalFEFuncBootstrapPrecompute", [](CC& cc, const Ct& ct, const std::vector<std::complex<double>>& coefficients) {
			CheckCiphertextContext(cc, ct);
			return cc.EvalFEFuncBootstrapPrecompute(ct, coefficients);
		}, py::arg("ciphertext"), py::arg("coefficients"),
			"Run the shared refresh and exponential once. Pass the longest series, of degree at least 5. "
			"Returns SeriesPowers for this context and backend; preserves the input.", nogil)
		.def("EvalFEFuncBootstrapWithPrecomp", &CC::EvalFEFuncBootstrapWithPrecomp,
			py::arg("powers"), py::arg("coefficients"),
			"Evaluate a Fourier series using shared SeriesPowers from this context and backend. "
			"The powers can be reused for several functions and are preserved.", nogil)
		.def("EvalBootstrapSetup", &CC::EvalBootstrapSetup, py::arg("levelBudget") = std::vector<uint32_t>{ 5, 4 },
			 py::arg("dim1") = std::vector<uint32_t>{ 0, 0 }, py::arg("slots") = 0, py::arg("correctionFactor") = 0,
			 py::arg("precompute") = true, py::arg("btsfirstboot") = false, nogil)
		.def("EvalBootstrapKeyGen", &CC::EvalBootstrapKeyGen, py::arg("privateKey"), py::arg("slots"), nogil)
		.def("EvalBootstrapStCFirst", &CC::EvalBootstrapStCFirst,
			py::arg("ciphertext"), py::arg("numIterations") = 1, py::arg("precision") = 0, nogil)
		.def("EvalBootstrap", &CC::EvalBootstrap, py::arg("ciphertext"), py::arg("numIterations") = 1,
			 py::arg("precision") = 0, py::arg("prescaled") = false, nogil)
		.def(
			"EvalBootstrapInPlace",
			[](CC& cc, const Ct& ct, uint32_t numIterations, uint32_t precision, bool prescaled) {
				CheckCiphertextContext(cc, ct);
				// GPU updates the payload directly; CPU may replace the shared_ptr.
				auto refreshed = ct;
				cc.EvalBootstrapInPlace(refreshed, numIterations, precision, prescaled);
				if (refreshed.get() != ct.get())
					ReplaceCiphertextPayload(*ct, *refreshed);
			},
			py::arg("ciphertext"), py::arg("numIterations") = 1, py::arg("precision") = 0,
			py::arg("prescaled") = false, nogil);

	// ---- Free functions ----

	m.def("SerializeToFile", [](const std::string& filename, const Ct& ct, SerType sertype) {
		if (!ct)
			throw py::value_error("ciphertext must be non-null");
		return Serial::SerializeToFile(filename, ct, sertype);
	}, py::arg("filename"), py::arg("ciphertext"), py::arg("sertype") = BINARY,
		"Serialize the current CPU/GPU ciphertext value, including its context, without a secret key.", nogil);

	m.def(
		"GenCryptoContext", [](Params& params) { return GenCryptoContext(params); }, py::arg("params"), nogil);

	m.def(
		"GetChebyshevCoefficients",
		[](py::function func, double a, double b, size_t degree) {
			std::function<double(double)> f = [&func](double x) { return func(x).cast<double>(); };
			return CC::GetChebyshevCoefficients(f, a, b, degree);
		},
		py::arg("func"), py::arg("a"), py::arg("b"), py::arg("degree"),
		"Chebyshev interpolation coefficients of a Python callable on [a, b].");

	m.def("accumulate_rotation_indices", &AccumulateRotationIndices, py::arg("slots"), py::arg("stride") = 1,
		  py::arg("bstep") = 4,
		  "Rotation indices required by AccumulateSum(ct, slots, stride). Pass them to EvalRotateKeyGen.");
	m.def("convolution_rotation_indices", &ConvolutionRotationIndices,
		  py::arg("gStep"), py::arg("bStep"), py::arg("indexes"), py::arg("stride") = 1, py::arg("rowSize") = 0,
		  "Rotation indices required by ConvolutionTransformInPlace. Generate these keys before LoadContext.");
}
