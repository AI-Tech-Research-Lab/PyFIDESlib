# GPU latency and memory pressure

From the repository root, using a Python interpreter suitable for building PyFIDESlib:

```bash
python3 benchmark/run.py --trace --output benchmark/results/h100
```

The runner configures the project's Release build and compiles the Python module and a
standalone C++ executable linked directly against the same fetched FIDESlib. The normal
project build prerequisites apply. Only the optional trace requires NVIDIA Nsight Systems
(`nsys` on PATH). Each backend and HE context runs in a fresh process, sequentially, on
one GPU. The default device is the first entry in CUDA_VISIBLE_DEVICES, or 0. Override with
`--device GPU-...` or a physical CUDA ordinal. OMP_NUM_THREADS defaults to 4.

Each ring-size preset expands into two independent workloads. Full packing uses
N/2 real slots and half packing uses N/4. Both backends fill every active slot.

| logN | Half packing | Full packing |
|---|---:|---:|
| 16 | 16,384 | 32,768 |
| 17 | 32,768 | 65,536 |

The HEStd_NotSet presets use explicit parameters without a security estimate.
The leveled context uses depth 6. Standard and functional bootstrap use depth 24
and the FIDESlib API default transform budgets [5, 4]. Both presets record the
budgets explicitly so each report identifies the parameters used.
Both backends use HYBRID, FLEXIBLEAUTO and REAL. The standard
and leveled contexts use UNIFORM_TERNARY, FE uses SPARSE_ENCAPSULATED. Add a custom
profile by copying a preset and passing `--profile path/to/file.json` (repeatable).
A preset can select one or both modes with `packings`, or specify a fixed `slots` count.
Bootstrap key setup at logN 17 can require tens of GiB of RAM and VRAM.

## Reading each profile

The operation tables place cold variants directly under their resident operation.
**cold_operand** means the required input ciphertexts start in host RAM.
**cold_key** means the input stays in VRAM while the evaluation material starts
in host RAM. For rotate this is the +1 key. For bootstrap and FE-FBT it includes
both the cached rotation keys and the cached transform matrices used by that
operation. The multiplication API exposes no eviction of its relinearization key.
A ratio beside a cold wall mean compares it to the resident mean for that
operation and backend. For a shorter leveled-only run use `--memory-only`.

## Workloads and timing

- Add and multiply use two independently encrypted vectors at level 0. Rotation is
  by +1. The input values, levels and slot order are identical across backends.
- Standard bootstrap takes an input at depth minus 1. FE-FBT starts at depth minus
  (the second level budget plus 1) and evaluates cos(πx) + 0.25 cos(5πx).
- Each sample drains the GPU, calls the operation once and synchronizes again.
  **Submit** measures host time through API return, including any blocking inside
  FIDESlib. **Wall** includes the final synchronization. Context setup, keys,
  encryption, decryption and slot checks are outside the timed interval. Each
  measured output is decrypted and compared with its expected slots (tolerance 1e-3).
  Both bootstrap cases must also restore levels.
- The resident leveled operations have unlimited ciphertext cache. For pressure, five live input
  ciphertexts compete for a cache sized to three ciphertexts using FIDESlib's byte
  accounting. Between samples, operations on the three other ciphertexts drive
  eviction. Both operands must report offloaded before each two-input cold operation or reload test.
  The cold add reloads implicitly. Cold minus resident wall time measures the
  application-visible penalty including eviction, copies and cache management.
- For the rotation pair the ciphertext cache is unbounded. The worker generates
  +1 and +2 keys, measures the resident bytes of +1, then sets the key budget to
  exactly that size. The resident run checks that +1 is present. Before each miss
  an untimed +2 rotation displaces +1. The worker verifies that +2 and the input
  ciphertext are resident and +1 is absent, then times the identical +1 rotation.
  For rotate_cold_operand the +1 key remains resident.
- For standard bootstrap and FE-FBT, both cache budgets are made finite before
  loading the context so FIDESlib retains host snapshots. The budget is 1 TiB,
  enough to hold the working set on supported GPUs. One untimed bootstrap primes
  the caches, even with zero warm-ups. Before each cold_key sample the worker
  calls OffloadRotationKeys and OffloadBootstrapPrecomputation, checks both
  resident-byte counters are zero, and checks that the ciphertext is resident.
  For cold_operand it offloads only the ciphertext. After each call it checks the
  resident bytes against the primed values and verifies the matrix reload count
  in bytes (zero for resident and cold_operand, the full primed size for cold_key).
  The JSON records both material sizes per profile, backend and bootstrap type.
  Context setup, priming and eviction are outside the timed interval.
- **reload_wait** drains prior GPU work and synchronously readies both cold operands.
  This measures the critical-path wait for a consumer with no independent work.
  **offload** times the reverse transfer for one resident ciphertext. Timings include
  FIDESlib and synchronization. Cache accounting bytes in JSON describe residency.
- **--trace** captures add_cold_operand, rotate_cold_key, bootstrap_cold_key and
  fe_fbt_cold_key in separate processes under Nsight Systems.
  Only the synchronized cold operation is captured. Across all streams of the
  benchmark process, we take the union of H2D and D2H copy intervals and subtract
  intervals covered by any kernel. The remaining milliseconds are observed copy
  time with compute idle in this workload. The trace also reports actual transfer
  bytes by direction and the union of active host/device copy intervals. For aggregate
  throughput in decimal GB/s, divide total transfer bytes by `copy_active_ms * 1e6`.
  Host launch gaps and other processes' kernels are outside
  this metric. Use an otherwise idle GPU. Profiled samples are excluded from the
  ordinary latency distributions.

## Comparing runs

Use the same JSON, software revisions, thread count, warm-up and repetition counts.
The defaults are five discarded warm-ups and 21 individually synchronized timed calls
per operation, backend and packing. Each profile has one table showing the arithmetic mean ± sample standard deviation
(n − 1), in milliseconds to two decimal places. With a single repetition the
standard deviation is undefined. The JSON retains full-precision samples.
Each optional trace is a separate single capture. Adjust `--warmup` and increase
`--repeats` when comparing small differences and use a separate output directory
for each machine or run. The signed difference between backend means estimates
the observed Python-call overhead. Clock variation and scheduling can give negative
deltas, especially for short calls. Inspect the individual samples in results.json.

The runner updates results.md and results.json after each worker. A worker failure
is recorded with its backend and profile; the remaining cases run and the command
exits nonzero if any case failed.
