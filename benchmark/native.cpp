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
    if (argc != 12) throw std::invalid_argument("Run via benchmark/run.py");
    const std::string group = argv[1];
    const int log_n = std::stoi(argv[2]), slots = std::stoi(argv[3]), depth = std::stoi(argv[4]);
    const std::vector<uint32_t> budget{uint32_t(std::stoul(argv[5])), uint32_t(std::stoul(argv[6]))};
    const int warmup = std::stoi(argv[10]), repeats = std::stoi(argv[11]);
    const bool leveled = (group == "leveled" || group == "trace" || group == "key_trace"), fe = group == "fe_fbt" || group == "fe_fbt_trace";
    const std::vector<std::complex<double>> coeff{0, .5, 0, 0, 0, .125};
    CCParams<CryptoContextCKKSRNS> p;
    p.SetSecurityLevel(HEStd_NotSet);
    p.SetRingDim(1u << log_n);
    p.SetBatchSize(slots);
    p.SetMultiplicativeDepth(depth);
    p.SetFirstModSize(std::stoi(argv[7]));
    p.SetScalingModSize(std::stoi(argv[8]));
    p.SetNumLargeDigits(std::stoi(argv[9]));
    p.SetSecretKeyDist(fe ? SPARSE_ENCAPSULATED : UNIFORM_TERNARY);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetCKKSDataType(REAL);
    p.SetDevices({0});
    auto cc = GenCryptoContext(p);
    for (auto feature : {PKE, KEYSWITCH, LEVELEDSHE, ADVANCEDSHE, FHE}) cc->Enable(feature);
    if (fe) cc->EvalFEFuncBootstrapSetup(budget, {0, 0}, slots);
    if (group == "bootstrap" || group == "bootstrap_trace") cc->EvalBootstrapSetup(budget, {0, 0}, slots);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->SetRotationKeyCache(size_t{1} << 40);
    if (leveled) {
        cc->EvalRotateKeyGen(keys.secretKey, {1, 2});
    }
    else {
        cc->SetBootstrapCache(size_t{1} << 40);
        cc->EvalBootstrapKeyGen(keys.secretKey, slots);
    }
    cc->LoadContext(keys.publicKey);
    char bus[32];
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), 0) != cudaSuccess) throw std::runtime_error("GPU identification failed");
    std::cout << "PCI " << bus << '\n';
    const int level = leveled ? 0 : depth - (fe ? budget[1] + 1 : 1);
    std::vector<double> x(slots), y(slots);
    for (int i = 0; i < slots; ++i) {
        x[i] = ((i % 31) - 15) / 64.;
        y[i] = ((i % 19) + 1) / 64.;
    }
    auto encrypt = [&](const auto& values) {
        auto pt = cc->MakeCKKSPackedPlaintext(values, 1, level, nullptr, slots);
        return cc->Encrypt(keys.publicKey, pt);
    };
    auto a = encrypt(x);
    auto bytes = cc->GetCiphertextCacheResidentBytes();
    auto b = leveled ? encrypt(y) : Ct{};
    std::cout << std::setprecision(15);
    auto material = [&] {
        return std::pair{cc->GetRotationKeyCacheResidentBytes(), cc->GetBootstrapCacheResidentBytes()};
    };
    decltype(material()) resident{};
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
            if (!leveled && out->GetLevel() >= a->GetLevel())
                throw std::runtime_error("bootstrap did not restore levels");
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
                      << Ms(end-start).count() << ' ' << error << '\n';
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
        measure("add", ready, add, sum);
        measure("mult", ready, [&] { return cc->EvalMult(a, b); }, [&](int j) { return x[j]*y[j]; });
        auto rotate = [&] { return cc->EvalRotate(a, 1); };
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
        auto shifted = [&](int j) { return x[(j+1)%slots]; };
        measure("rotate", resident_key, rotate, shifted);
        if (group == "key_trace") {
            missing_key();
            trace(rotate);
            resident_key();
            return 0;
        }
        measure("rotate_cold_key", missing_key, rotate, shifted);
        resident_key();
        if (!bytes) throw std::runtime_error("missing cache accounting");
        cc->SetCiphertextCache(3 * bytes);
        std::vector<Ct> fillers;
        for (int i = 0; i < 3; ++i) fillers.push_back(encrypt(y));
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
        measure("add_cold_operand", cold, add, sum);
        measure("mult_cold_operand", cold, [&] { return cc->EvalMult(a, b); }, [&](int j) { return x[j]*y[j]; });
        measure("rotate_cold_operand", cold, rotate, shifted);
        measure("reload_wait", cold, [&] { a->Reload(); b->Reload(); return a; }, [&](int j) { return x[j]; });
        // Validate the offloaded value after the timer (Decrypt implicitly reloads).
        measure("offload", [&] { a->Reload(); }, [&] { a->Offload(); return a; }, [&](int j) { return x[j]; });
    } else {
        auto bootstrap = [&] { return fe ? cc->EvalFEFuncBootstrap(a, coeff) : cc->EvalBootstrap(a); };
        auto expected = [&](int j) {
            double t = std::numbers::pi * x[j];
            return fe ? std::cos(t) + .25 * std::cos(5*t) : x[j];
        };
        bootstrap();
        cc->Synchronize();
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
