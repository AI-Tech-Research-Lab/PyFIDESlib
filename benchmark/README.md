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

Each TOML preset uses the largest multiplicative depth accepted by the pinned
OpenFHE build at its default `HEStd_128_classic` setting for that ring, modulus
sizes and HYBRID digit count. All use `SPARSE_ENCAPSULATED` keys. OpenFHE
supplies the remaining CKKS defaults, including FLEXIBLEAUTOEXT, HYBRID and REAL.

| Preset | First / scaling modulus (bits) | HYBRID digits | mult_depth | Standard bootstrap, add, rotate and mult | FE-FBT |
|---|---:|---|---:|---|---|
| `logn16_digits3` | 60 / 59 | 3 | 20 | 19, 15, 12 | 14, 10, 7 |
| `logn16_digits7` | 56 / 55 | 7 | 26 | 25, 19, 15, 12 | 14, 10, 7 |
| `logn17` | 60 / 59 | 3 | 43 | 42, 38, 35 | 37, 33, 30 |

`at_levels` lists actual input ciphertext `GetLevel()` values. Larger numbers
mean more of the chain has been consumed. The workers encrypt independent inputs at each requested level and
check their level and scale degree before timing. FLEXIBLEAUTOEXT adds a top
modulus, so the OpenFHE **plaintext encoding level** used here is the requested
FIDESlib GPU ciphertext level plus one.

Copy a preset and pass `--profile path/to/file.toml` (repeatable) to change the
levels or HE parameters. `secret_key_dist` accepts `SPARSE_ENCAPSULATED`,
`SPARSE_TERNARY` or `UNIFORM_TERNARY`. Omitting the distribution, either modulus
size or the large-digit count leaves that choice to OpenFHE. FE-FBT requires
the first modulus to be one bit larger than the scaling modulus on this backend.
A preset can select one or both modes with `packings`, or specify a fixed
`slots` count. Bootstrap key setup at logN 17 can require tens of GiB of RAM
and VRAM.

## Reading each profile

Each preset and packing has one table. Level-zero add, cold add, reload and offload appear
first. The remaining rows are ordered by decreasing input `GetLevel()`, with
names such as `lvl_19_mult`, `lvl_19_mult_cold_operand` and `lvl_14_fe_fbt`.
Each cold variant appears directly under its resident operation or its other cold variant.
**cold_operand** means the required input ciphertexts start in host RAM.
**cold_key** means the input stays in VRAM while the evaluation material starts
in host RAM. For rotate this is the +1 key. For bootstrap and FE-FBT it includes
both the cached rotation keys and the cached transform matrices used by that
operation. The multiplication API exposes no eviction of its relinearization key.
A ratio beside a cold wall mean compares it to the resident mean for that
operation and backend. For a shorter leveled-only run use `--memory-only`.
Use `--add-only` to measure just add and add_cold_operand at the preset’s `at_levels`.

## Workloads and timing

- Reload and offload run at ciphertext level 0. Addition, rotation by +1,
  ciphertext-ciphertext multiplication and standard bootstrap run at every
  configured input level, with the same hot and cold variants at each level.
  Add and add_cold_operand also run at level 0 as a fresh-input reference.
  Both inputs to addition and multiplication are encrypted independently.
- FE-FBT evaluates cos(πx) + 0.25 cos(dπx) at each input in `fe_fbt_at_levels`.
  Set the Fourier degree with `fe_fbt_degree` (default 5). For degree 1 the two
  terms combine into 1.25 cos(πx). Higher degrees can require more multiplicative
  depth on the refreshed chain.
  Its deepest degree-one input is depth minus the effective SlotsToCoeffs budget
  minus two under FLEXIBLEAUTOEXT. Each configured level includes resident, cold-operand
  and cold-key measurements. Custom profiles
  that omit this field use the deepest valid input.
- Each sample drains the GPU, calls the operation once and synchronizes again.
  **Submit** measures host time through API return, including any blocking inside
  FIDESlib. **Wall** includes the final synchronization. Context setup, keys,
  encryption, decryption and slot checks are outside the timed interval. Each
  measured output is decrypted and compared with its expected slots (tolerance 1e-3).
  Each standard bootstrap must return the same level and scale degree as a
  reference refresh on a depleted input. Inputs early in the chain can have more
  levels available than the refreshed output. JSON samples include the measured
  output level and scale degree. Each level-prefixed row identifies its input level, and the
  cold/hot ratios and optional traces refer to that same level.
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

Use the same TOML profiles, software revisions, thread count, warm-up and repetition counts.
The defaults are five discarded warm-ups and 21 individually synchronized timed calls
per operation, backend, packing and input level. Each table shows the arithmetic
mean ± sample standard deviation (n − 1), in milliseconds to two decimal places. With a single repetition the
standard deviation is undefined. The JSON retains full-precision samples.
Each optional trace is a separate single capture. Adjust `--warmup` and increase
`--repeats` when comparing small differences and use a separate output directory
for each machine or run. The signed difference between backend means estimates
the observed Python-call overhead. Clock variation and scheduling can give negative
deltas, especially for short calls. Inspect the individual samples in results.json.

The runner updates `results.md`, `results.json` and `results.csv` after each worker.
The CSV combines all Markdown tables into one, with a row per profile, packing,
input level and operation. It includes the HE parameters and separate numeric
columns for Python and C++ timings, their differences (Python minus C++),
cold/resident wall-time ratios and trace measurements. Empty cells indicate
unavailable or inapplicable values. A worker failure
is recorded with its backend and profile; the remaining cases run and the command
exits nonzero if any case failed.

## Repeated graphs and memory planning

Build the [planner-enabled extension](../README.md#memory-planner) first. Run from
the PyFIDESlib root on a single idle GPU. These measurements use the existing
extension and do not rebuild it.

```bash
python3 benchmark/planner.py --device 0 --output benchmark/results/planner
python3 benchmark/planner.py --device 0 --output benchmark/results/planner --trace-only
python3 benchmark/planner.py --device 0 --cases cycle3 epoch-cache epoch \
    --no-auto-bind --output benchmark/results/planner-key-only
```

The optional second command requires Nsight Systems. Use `--trace` to run it after
the timings in one invocation. For a smoke test use `--cases cycle3 --blocks 1
--warmup 1 --repeats 2`. Each block runs one fresh process per workload and
policy. The second block reverses the order. The worker uses GPU 0 within
`CUDA_VISIBLE_DEVICES` and defaults to four OpenMP threads. Inputs come from
the same seeded distribution in every process. Key generation and encryption
retain their normal randomness. Small test rings use `HEStd_NotSet` for speed.

| Case | One execution | Cache pressure |
| --- | --- | --- |
| `cycle1`, `cycle3`, `cycle5` | Rotate one vector by 1 through 5 twice and sum all ten terms | One, three or five keys |
| `reuse3` | Rotate by 1, 2, 3, 4, 2, 3, 5 and sum | Three keys |
| `hoist3` | Sum four pairs from EvalFastRotation, (1,2), (3,4), (2,3), (4,5) | Three keys, soft during groups |
| `epoch-cache` | Five encrypted batches, each multiplied by its own plaintext weight and rotated, twice, with a running sum | Three keys, three encoded weights and six full-size ciphertexts |
| `epoch` | Same repeated batches and weights in one execution scope | Shared budget of the cold tracked footprint plus eight key sizes |
| `bootstrap` | Two-iteration EvalBootstrap of a depleted ciphertext | Half the transform blocks by bytes, rotation keys resident |

The epoch is a synthetic linear computation. Each pass reuses all external
inputs and creates new intermediates. `Demand` leaves the planner off.
`Flush` also evicts managed families before each term or hoisted group inside
the measurement. Bootstrap has no such boundary. `Trace`, `NextUse` and
`Prefetch` use the same graph with default planner options. The optional
`--no-auto-bind` isolates the cost of automatic operand discovery and
retention, leaving ordinary operand caching active.

After one untimed demand pass to prime the runtime, each worker measures a
cold first pass, a cold first replay, then warm and cold series. Each series
has three untimed warm-ups and 15 samples per block by default. The cold
reset only evicts the families under test and is outside the measurement.
Wall time includes Python, BeginExecution through EndExecution when enabled,
and a final GPU synchronization. Entry time on first replay includes lazy
plan preparation and initial transfers. It cannot isolate compiler CPU time.
Setup, counters, decryption and comparison of all output slots with the
plaintext reference (absolute tolerance 1e-5) are outside the interval.
No measured duration feeds the scheduling policy.

- `samples.csv` retains first passes, replays and individual samples. Check
  `effective`, `fallback`, `divergences` and `reusedTransferPlan` before
  attributing a speedup. Late prefetches are pending when the host requests
  the object. They do not measure GPU stall time.
- `summary.csv` gives medians, nearest-rank p95 and population standard deviation.
  Peak and excess columns use maxima. Tracked peaks are allocator observations.
  Per-family excess and pinned host bytes are sampled at the end of each pass.
  Copy counters cover logical payloads.
- `comparisons.csv` compares Prefetch with the fastest synchronous median per
  case and cache state. Positive reduction means faster. Further steps are the
  ceiling of the positive extra cost of the first two cold passes divided by
  the per-step saving. A blank means there is no positive steady saving.
- `environment.json` identifies the device, local checkouts, interpreter and
  binary. Use separate output directories for different configurations.
- `traces.csv` and `trace-environment.json` cover separate warm captures of
  Demand, NextUse and Prefetch, skipping cycle5 and hoist3 with no warm key
  traffic. Copy time is the union of H2D and D2H activity across streams.
  Gaps between kernels and host transfers can include other device work.
  Host synchronization includes the final drain and can overlap GPU work.
