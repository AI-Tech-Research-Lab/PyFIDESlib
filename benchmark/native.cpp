// Positional worker protocol is constructed by run.py for both backends.
#include <fideslib.hpp>
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>

using namespace fideslib;
using Ct = Ciphertext<DCRTPoly>;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) try {
    if (argc != 15) throw std::invalid_argument("Run via benchmark/run.py");
    const std::string group = argv[1];
    const int log_n = std::stoi(argv[2]), slots = std::stoi(argv[3]), depth = std::stoi(argv[4]);
    const std::vector<uint32_t> budget{uint32_t(std::stoul(argv[5])), uint32_t(std::stoul(argv[6]))};
    const int warmup = std::stoi(argv[10]), repeats = std::stoi(argv[11]);
    const int level = std::stoi(argv[12]);
    const std::string dist = argv[13];
    const bool memory = group == "memory" || group == "add" || group == "trace";
    const bool leveled = memory || group == "leveled" || group == "key_trace";
    const bool fe = group == "fe_fbt" || group == "fe_fbt_trace";
    CCParams<CryptoContextCKKSRNS> p;
    p.SetRingDim(1u << log_n);
    p.SetBatchSize(slots);
    p.SetMultiplicativeDepth(depth);
    if (int first = std::stoi(argv[7])) p.SetFirstModSize(first);
    if (int scaling = std::stoi(argv[8])) p.SetScalingModSize(scaling);
    if (int digits = std::stoi(argv[9])) p.SetNumLargeDigits(digits);
    if (dist == "SPARSE_ENCAPSULATED") p.SetSecretKeyDist(SPARSE_ENCAPSULATED);
    else if (dist == "SPARSE_TERNARY") p.SetSecretKeyDist(SPARSE_TERNARY);
    else if (dist == "UNIFORM_TERNARY") p.SetSecretKeyDist(UNIFORM_TERNARY);
    else if (dist == "HYBRID_TERNARY") p.SetSecretKeyDist(HYBRID_TERNARY);
    else if (dist != "default") throw std::invalid_argument("unsupported secret_key_dist");
    p.SetDevices({0});
    auto cc = GenCryptoContext(p);
    for (auto feature : {PKE, KEYSWITCH, LEVELEDSHE, ADVANCEDSHE, FHE}) cc->Enable(feature);
    if (fe) cc->EvalFEFuncBootstrapSetup(budget, {0, 0}, slots);
    if (group == "bootstrap" || group == "bootstrap_trace") cc->EvalBootstrapSetup(budget, {0, 0}, slots);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->SetRotationKeyCache(size_t{1} << 40);
    if (leveled && !memory) {
        cc->EvalRotateKeyGen(keys.secretKey, {1, 2});
    }
    else if (!leveled) {
        cc->SetBootstrapCache(size_t{1} << 40);
        cc->EvalBootstrapKeyGen(keys.secretKey, slots);
    }
    cc->LoadContext(keys.publicKey);
    char bus[32];
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), 0) != cudaSuccess) throw std::runtime_error("GPU identification failed");
    std::cout << "PCI " << bus << '\n';
    std::vector<double> x(slots), y(slots);
    for (int i = 0; i < slots; ++i) {
        x[i] = ((i % 31) - 15) / 64.;
        y[i] = ((i % 19) + 1) / 64.;
    }
    auto encrypt = [&](const auto& values, int input_level) {
        // FLEXIBLEAUTOEXT has an extra top modulus in the OpenFHE encoding chain.
        auto pt = cc->MakeCKKSPackedPlaintext(values, 1, input_level + 1, nullptr, slots);
        auto ct = cc->Encrypt(keys.publicKey, pt);
        if (ct->GetLevel() != size_t(input_level) || ct->GetNoiseScaleDeg() != 1)
            throw std::runtime_error("unexpected ciphertext state at requested level " + std::to_string(input_level));
        return ct;
    };
    auto a = encrypt(x, level);
    auto bytes = cc->GetCiphertextCacheResidentBytes();
    auto b = leveled ? encrypt(y, level) : Ct{};
    std::cout << std::setprecision(15);
    auto material = [&] {
        return std::pair{cc->GetRotationKeyCacheResidentBytes(), cc->GetBootstrapCacheResidentBytes()};
    };
    decltype(material()) resident{};
    std::pair<size_t, size_t> refreshed_state;
    auto measure = [&](const std::string& name, auto prepare, auto operation, auto expected) {
        for (int i = -warmup; i < repeats; ++i) {
            prepare();
            cc->Synchronize();
            auto loaded = leveled ? 0 : cc->GetBootstrapCacheLoadedBytes();
            auto start = Clock::now();
            auto out = operation();
            auto submitted = Clock::now();
            cc->Synchronize();
            auto end = Clock::now();
            if (!leveled) {
                auto reloaded = cc->GetBootstrapCacheLoadedBytes() - loaded;
                if (material() != resident || reloaded != (name.ends_with("_cold_key") ? resident.second : 0))
                    throw std::runtime_error(name + ": bootstrap material residency/reload mismatch");
            }
            if (i < 0) continue;
            if (name == "offload" && !a->IsOffloaded())
                throw std::runtime_error("offload left the ciphertext resident");
            if (name == "reload_wait" && (a->IsOffloaded() || b->IsOffloaded()))
                throw std::runtime_error("reload left an operand offloaded");
            if (!leveled && std::pair{out->GetLevel(), out->GetNoiseScaleDeg()} != refreshed_state)
                throw std::runtime_error(name + ": unexpected bootstrap output state");
            Plaintext pt;
            if (!cc->Decrypt(keys.secretKey, out, &pt).isValid) throw std::runtime_error("decrypt failed");
            pt->SetLength(slots);
            const auto& got = pt->GetRealPackedValue();
            double error = 0;
            for (int j = 0; j < slots; ++j) {
                double diff = std::abs(got.at(j) - expected(j));
                if (!std::isfinite(diff)) throw std::runtime_error("nonfinite slot");
                error = std::max(error, diff);
            }
            if (error > 1e-3) throw std::runtime_error(name + " failed accuracy check: " + std::to_string(error));
            using Ms = std::chrono::duration<double, std::milli>;
            std::cout << "SAMPLE " << name << ' ' << Ms(submitted-start).count() << ' '
                      << Ms(end-start).count() << ' ' << error << ' ' << out->GetLevel() << ' ' << out->GetNoiseScaleDeg() << '\n';
        }
    };
    auto trace = [&](auto operation) {
        cc->Synchronize();
        if (cudaProfilerStart() != cudaSuccess) throw std::runtime_error("profiler start failed");
        auto result = operation();
        cc->Synchronize();
        if (cudaProfilerStop() != cudaSuccess) throw std::runtime_error("profiler stop failed");
    };
    auto ready = [] {};
    auto sum = [&](int j) { return x[j] + y[j]; };
    auto add = [&] { return cc->EvalAdd(a, b); };
    if (leveled) {
        auto rotate = [&] { return cc->EvalRotate(a, 1); };
        auto shifted = [&](int j) { return x[(j+1)%slots]; };
        if (group == "add") {
            measure("add", ready, add, sum);
        } else if (!memory) {
            measure("mult", ready, [&] { return cc->EvalMult(a, b); }, [&](int j) { return x[j]*y[j]; });
            rotate();  // Bring +1 into the initially empty key cache.
            auto key_bytes = cc->GetRotationKeyCacheResidentBytes();
            if (!key_bytes) throw std::runtime_error("missing rotation-key cache accounting");
            cc->SetRotationKeyCache(key_bytes);
            std::cout << "KEY_BYTES " << key_bytes << '\n';
            auto resident_key = [&] {
                if (a->IsOffloaded() || !cc->IsRotationKeyResident(1))
                    throw std::runtime_error("expected resident input and +1 key");
            };
            auto missing_key = [&] {
                cc->EvalRotate(a, 2);
                if (a->IsOffloaded() || cc->IsRotationKeyResident(1) || !cc->IsRotationKeyResident(2))
                    throw std::runtime_error("expected resident input and an evicted +1 key");
            };
            measure("rotate", resident_key, rotate, shifted);
            if (group == "key_trace") {
                missing_key();
                trace(rotate);
                resident_key();
                return 0;
            }
            measure("rotate_cold_key", missing_key, rotate, shifted);
            resident_key();
        }
        if (!bytes) throw std::runtime_error("missing cache accounting");
        cc->SetCiphertextCache(3 * bytes);
        std::vector<Ct> fillers;
        for (int i = 0; i < 3; ++i) fillers.push_back(encrypt(y, level));
        auto cold = [&] {
            for (auto& f : fillers) cc->EvalAdd(f, f);
            if (!a->IsOffloaded() || !b->IsOffloaded()) throw std::runtime_error("expected cache eviction");
        };
        std::cout << "BYTES " << bytes << '\n';
        if (group == "trace") {
            cold();
            trace(add);
            return 0;
        }
        if (group == "add") {
            measure("add_cold_operand", cold, add, sum);
        } else if (group == "memory") {
            measure("reload_wait", cold, [&] { a->Reload(); b->Reload(); return a; }, [&](int j) { return x[j]; });
            measure("offload", [&] { a->Reload(); }, [&] { a->Offload(); return a; }, [&](int j) { return x[j]; });
        } else {
            measure("mult_cold_operand", cold, [&] { return cc->EvalMult(a, b); }, [&](int j) { return x[j]*y[j]; });
            measure("rotate_cold_operand", cold, rotate, shifted);
        }
    } else {
        const int degree = std::stoi(argv[14]);
        std::vector<std::complex<double>> coeff;
        if (fe) {
            coeff.resize(degree + 1);
            coeff.at(1) = .5;
            coeff.at(degree) += .125;
        }
        auto bootstrap = [&] { return fe ? cc->EvalFEFuncBootstrap(a, coeff) : cc->EvalBootstrap(a); };
        auto expected = [&](int j) {
            double t = std::numbers::pi * x[j];
            return fe ? std::cos(t) + .25 * std::cos(degree*t) : x[j];
        };
        {
            auto primed = fe || level == depth - 1 ? bootstrap() : cc->EvalBootstrap(encrypt(x, depth - 1));
            cc->Synchronize();
            refreshed_state = {primed->GetLevel(), primed->GetNoiseScaleDeg()};
            if (!fe && refreshed_state.first >= size_t(depth - 1))
                throw std::runtime_error("bootstrap did not restore the depleted reference input");
        }
        resident = material();
        if (!resident.first || !resident.second) throw std::runtime_error("missing resident bootstrap keys or matrices");
        std::cout << "BOOT_BYTES " << resident.first << ' ' << resident.second << '\n';
        auto operand_cold = [&] {
            a->Offload();
            if (!a->IsOffloaded() || material() != resident)
                throw std::runtime_error("expected offloaded operand and resident bootstrap material");
        };
        auto key_cold = [&] {
            cc->OffloadRotationKeys();
            cc->OffloadBootstrapPrecomputation();
            if (a->IsOffloaded() || material() != decltype(resident){})
                throw std::runtime_error("expected resident input and evicted bootstrap material");
        };
        if (group.ends_with("_trace")) {
            key_cold();
            trace(bootstrap);
            if (material() != resident) throw std::runtime_error("trace did not restore bootstrap material");
            return 0;
        }
        measure(group, ready, bootstrap, expected);
        measure(group + "_cold_operand", operand_cold, bootstrap, expected);
        measure(group + "_cold_key", key_cold, bootstrap, expected);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
