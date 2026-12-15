# Ore Siege performance checkpoint

The comparison starts at `75b0ea8` (the carved-fort preview). These
checkpoints were measured while the successive native paths were opt-in.
Acceleration is now automatic on supported Linux x86-64 installs; see
[the setup instructions](../README.md#ore-siege-acceleration). There are no changes to the renderer, the encoder settings,
the simulated time step, the ant or event rules, or the seed.

## Measures

Cloud AMD EPYC 9V74, Linux, CPython 3.12.16, NumPy 2.5.5,
Numba 0.68.1, Pygame 2.6.1, FFmpeg 7.1.6. Each row is the median of
three wall-clock runs on a pinned core, with the optimized build using
the optional Cython bridge. Each run starts a new match from its seed,
including cave and pool setup. Warm timings exclude first-time compilation,
drawing, and video encoding. No saved match or rendered output is reused.

| Seed | Original | Native | Speedup |
| --- | ---: | ---: | ---: |
| 1820, Amethyst | 9.482 s | 0.638 s | 14.9× |
| 1830, Copper cave-in | 13.501 s | 0.531 s | 25.4× |
| 1952, Glacier flood | 11.563 s | 0.645 s | 17.9× |
| 901, long high-population match | 31.873 s | 1.187 s | 26.9× |

A fresh process with disk caches took 1.089 s for seed 1820. With a
freshly empty Numba cache it took 5.364 s, including compilation and imports.
The same checkout's non-native path took a 7.370 s median.

A 72-second, 1080×1920, 30 fps full export of seed 1952, with sound and carved
forts, took **47.477 s before and 31.216 s after** on the same four-CPU
affinity mask. The two MP4 files are byte-identical:
`87099e271779226e46ec0df104029b0a2a3386fd81eec75a03659b089587807e`.

## Equivalence

The independent check hashes the ordered contents of each tick
(float positions, health and ore, fort ownership and capture state, all
three RNG streams, pheromones, cave tiles, event records), then hashes
the renderer's actual preplay cue and camera plans. All matched for the
four seeds above (8,038 simulation steps in total). Separate raw-frame instrumentation confirmed 1,830
identical RGB frames for seed 1820 before H.264 encoding. A threaded
encode of that seed was not consistently byte-identical between runs,
so seed 1952 is the full-file comparison.

```sh
# Copy benchmark_ore_siege.py to the original checkout, then run with
# the same interpreter/dependencies and the same available core.
OPENBLAS_NUM_THREADS=1 taskset -c 1 python benchmark_ore_siege.py \
  --seeds 1820 --repeat 3 --check-state
OPENBLAS_NUM_THREADS=1 ANT_SIM_ACCEL=1 taskset -c 1 python benchmark_ore_siege.py \
  --seeds 1820 --repeat 3 --check-state
# Use the same flags in both checkouts, setting ANT_SIM_ACCEL=1 only after.
python render_reel.py --mode ore-siege --seed 1952 --theme glacier \
  --hero-event --cave-in-event --carved-forts --output check.mp4
```

## Bound, not a global floor

On seed 1820 the original serial draw/UI loop used 17.325 CPU-seconds
and producing and feeding RGB bytes used another 2.526 CPU-seconds.
Timers excluded preplay, replay ticks, pool/fog observation, initialization,
and blocked time. The instrumented run produced the same MP4. On the same
machine, keeping those serial stages unchanged costs about 19.852 seconds
even if simulation is free. The 44.470 s baseline therefore allows at most
about **2.24×** full-export speedup from simulation changes alone on this
case; a 50× export would have to take 0.889 s.

This is a bound on the existing render path, not a lower bound on the
simulation or on a rewritten renderer. A native profile showed that Python
bookkeeping and converting between game objects and native arrays now
take more time than the arithmetic kernels. An additional compiled worker
economy experiment did not meaningfully lower total runtime. To go further,
keep state in native arrays across ticks rather than optimizing individual
distance calculations again. The **50× simulation target is unmet**.

## Follow-up: smaller kernel pass

The follow-up reuses neighborhood bitsets within each movement or attack
pass, intersects them with faction masks, and avoids the norm/divide
path for rays that are provably one or two samples long. The bitsets
still enumerate ant indices in the original order; rays close to any
sample-count boundary still use the exact reference rounding.

In ten matched, interleaved warmed runs per seed on one pinned cloud
CPU, this took **6.1%, 6.3%, 8.0%, and 11.9% less time** on seeds
1820, 1830, 1952, and 901 respectively, using the median paired ratio.
For example, the long match's separate medians were 1.230 s and 1.083 s.
This compares to the **first native checkpoint**, not the original
Python baseline. All four state and cue fingerprints matched again, and all 2,160 raw RGB frames plus the source WAV matched the original
Glacier render before encoding. The ordered frame-hash list SHA-256 is
`67602660f79e7e2ff03a5609ec6388b9d418fb78546008b8b5a5f34b8aff47a8`.
The source WAV SHA-256 is
`39d6b8f372d75d49176f0e1ef3059cec197d8af69344844e2c5ad3d8a63399cc`.
All 229 tests passed.

A persistent-array mirror reduced complete ant-object packs from 1,532
to 622 on seed 1820, but reduced median runtime by only about 4%.
It was not retained: making every event explicitly invalidate the mirror
is not worth that improvement. The separate worker-action queue also
did not improve all seeds.

A second conditional bound explains why: timing the first native
checkpoint with disjoint CPU-time counters yielded a 0.462 s median
for seed 1820. After excluding the *entire* native advance boundary
(including object marshalling) and the post-move fort-mask call, the
median remainder was 0.223 s. The 50× budget on that seed is
9.482 / 50 = 0.190 s. At those measured costs, making those two calls
instant still would not meet the target unless the remaining setup and
match bookkeeping also changed. This is not a hardware or algorithmic
floor for another implementation.

To reproduce that measurement on the first native checkpoint, set
`ANT_SIM_ACCEL=1`, warm the process, and measure `process_time()` around
each call to `SiegeKernels.advance` and
`SiegeKernels.update_fort_masks`. Subtract their sums from the CPU-time
measurement of the entire `war_match_length` call in each repetition,
then take the median of those remainders. The two methods are serial
and non-nested. That measurement includes no drawing or encoding.

## Follow-up: native match bookkeeping

The next pass keeps the Python reference and adds a second opt-in layer:
`ANT_SIM_ACCEL=1 ANT_SIM_TICK=1`. Rebuild the optional Cython bridge
for this layer; without the matching bridge the flag falls back to the
existing accelerated path.

- Ordered strike collection and simultaneous damage/knockback are handled
  by the compiled bridge, still using the same Python combat/healing RNGs.
- Worker mining, sequential depletion, and delivery decisions are evaluated
  in the numeric kernel. Ordered deliveries and ore extractions are committed
  through the same Python event/spawn handlers. A fort transfer or a Last
  Stand shockwave invalidates the numeric snapshot and uses the reference
  worker loop for that tick.
- Quiet siege progress is compiled. Warnings, saves, ownership transfers,
  and active truces still run the reference path. No event is emitted by
  both paths.
- Scent samples with a value of zero skip the visibility test, which cannot
  change their contribution.

Ten warm samples per checkout, alternated in batches on one CPU, compared
to the previous spatial-kernel checkpoint:

| Seed | Prior optimized | Native tick | Less time |
| --- | ---: | ---: | ---: |
| 1820 | 0.445 s | 0.369 s | 17% |
| 1830 | 0.549 s | 0.412 s | 25% |
| 1952 | 0.573 s | 0.480 s | 16% |
| 901 | 0.996 s | 0.833 s | 16% |

For seed 1820 the experimental layer processed the economy on 1,513 of
1,532 ticks and the quiet siege step on 1,497. This confirms the fast
path was actually exercised. All four original match/cue fingerprints
matched again. In a fresh Glacier encode, all 2,160 frames supplied to
FFmpeg, the WAV, and the resulting MP4 were byte-identical to the original
comparison (`87099e271779226e46ec0df104029b0a2a3386fd81eec75a03659b089587807e`
for the MP4).

```sh
CC=gcc python build_siege_bridge.py build_ext --inplace
ANT_SIM_ACCEL=1 ANT_SIM_TICK=1 python benchmark_ore_siege.py \
  --seeds 1820 1830 1952 901 --repeat 3 --check-state
```

Fresh original-versus-latest runs on the same respective pinned cores
(three warmed matches per side) were **9.540 → 0.335 s (28.5×)** on
Amethyst and **32.276 → 0.920 s (35.1×)** on the long battle. The
Amethyst time outside the two previously profiled movement/mask methods
fell to about **0.160 CPU-seconds** in a separate instrumented run.
The earlier 0.223 s conditional boundary no longer applies to the
current architecture, but the actual match still exceeds its ~0.19 s
50× budget. No absolute floor was established.

These measurements are for the cloud CPU, not for a Raspberry Pi.
The same reference checkpoints still guard gameplay and visual parity.
The 50× target remains open.

## Follow-up: authoritative ant storage

The optional state layer gives each spawned worker or warrior a stable
native slot. Poses, target inputs, and digging progress stay in those
rows across ticks. Python's actor objects view those same values, so
event and rendering code can still read and update them. Rows are not
reused while an old actor might still be referenced by a flood or hero
record. Iteration order still comes from the original live ant list,
not from slot numbers.

Numbers computed during movement are published while the combat grid
is built. There is no longer a separate per-ant Python packing or pose
assignment loop on this path. Combat retains frozen contact positions
and ordered RNG calls. A conservative stencil omits impossible siege
and delivery sites, and the exact checks still run at the boundaries.
No renderer or encoder settings were changed.

Enable all three previews after rebuilding the Cython bridge:

```sh
CC=gcc python build_siege_bridge.py build_ext --inplace
ANT_SIM_ACCEL=1 ANT_SIM_TICK=1 ANT_SIM_STATE=1 python benchmark_ore_siege.py \
  --seeds 1820 1830 1952 901 --repeat 3 --check-state
```

If this bridge is unavailable, the previous engine remains usable.
The default path remains unchanged. The parity checker snapshots the
same reference fields and order from either actor representation.

Ten warmed headless matches per checkout, alternated in batches on
the same pinned cloud core, measured the following:

| Seed | Prior native tick | Authoritative storage |
| --- | ---: | ---: |
| 1820 | 0.370 s | 0.308 s |
| 1830 | 0.414 s | 0.319 s |
| 1952 | 0.431 s | 0.344 s |
| 901 | 0.794 s | 0.614 s |

Direct original-versus-current runs on the same respective cores:

- Amethyst (1820): 9.946 s original median vs 0.259 s current median, **38.4×**.
- Long battle (901): 29.984 s original median vs 0.581 s current median,
  **51.6×** in the first series. A repeat with one warmed original sample
  (29.467 s) and five warmed optimized samples (0.613 s median) gave
  **48.1×**. This crosses 50× in one benchmark series, not consistently
  and not on all maps. Setup is included; first-use compilation and
  video export are not part of these warmed simulation times.

All four main seed state and cue hashes matched. The Glacier export
matched all 2,160 source frames, source audio, and the encoded MP4
byte for byte against the original. Its MP4 SHA-256 was
`87099e271779226e46ec0df104029b0a2a3386fd81eec75a03659b089587807e`.
235 default tests and 57 accelerator-enabled tests passed. None of
these measurements establish a global performance floor.

## Follow-up: cave setup and event population counts

A warmed Amethyst profile put repeated Python route searches and the
per-tile pond traffic sum among the largest costs outside the update
loop. The native-state preview now uses compact breadth-first distance
fields for the map-planning calls. The original neighbor and tie order
is unchanged; the map's existing terrain revision invalidates fields.
Parent dictionaries are materialized only when an operation needs them.
For the seeded random ponds, one exact integer 5×5 traffic sum per tile
is reused for each pond, keeping the original component traversal and
placement ties. Hero and truce checks count currently live warriors
directly in the optional native store. The reference route and count
paths remain available without the native preview.

Eight warmed matches per checkout per seed, alternating batches on
cloud CPU 6 (previous commit `7d448e7` vs. this pass):

| Seed | Prior native state | This pass | Runtime reduction |
| --- | ---: | ---: | ---: |
| 1820 (Amethyst) | 0.266 s | 0.213 s | 20% |
| 1830 | 0.354 s | 0.239 s | 32% |
| 1952 (Glacier) | 0.327 s | 0.283 s | 13% |
| 901 (long battle) | 0.623 s | 0.532 s | 15% |

No matches, maps or paths were cached across runs. Each warmed
measurement includes map setup and pool placement, but excludes
imports, JIT compilation and video export. The earlier Glacier reel
remains a valid comparison: all 2,160 source frames, audio and the
encoded MP4 matched the original byte for byte again. 238 default
tests and 69 focused tests with acceleration enabled passed.

A separate direct comparison on the same pinned core against the original
engine (`75b0ea8`) used two original and eight updated warmed runs per seed:
- Amethyst (1820): 9.993 s → 0.241 s, **41.4×**.
- Long battle (901): 31.410 s → 0.537 s, **58.5×**.

The four full state/RNG/cue fingerprints matched over 8,038 simulation
ticks. The benchmark shows workload-dependent gains, not a global floor
or a repeatable 50× on all maps.

## Follow-up: per-ant movement

The native-state path now certifies 3×3 areas of playable floor after
each terrain revision. Inside one of those areas, a short slide cannot
touch a wall and the first wander probe cannot be blocked. Moves
outside the certificate still use the original ray tests. Turn angles,
RNG consumption, positions and their arithmetic are unchanged.

Carriers reuse the first nearest owned fort for their current tile.
This cached answer uses original fort order for ties (including paths
that are unreachable) and is dropped whenever ownership or the
terrain revision changes. It doesn't change the route or delivery rules.
The non-native path still uses the reference checks. This pass needs
no bridge rebuild beyond what the native-state preview already needs.

Tests cover movement near walls and cave edges, and cache invalidation
after fort transfers and terrain changes. The four main replays still
match state, RNG and presentation cues across 8,038 ticks. Glacier's
2,160 source frames, source audio and encoded MP4 again match the
original exactly. 240 default and 71 focused accelerated tests passed.

Experiments with a rectangular wall index, memoized warrior headings
and per-tile sensing masks did not justify inclusion in this pass.

Ten warmed headless matches per checkout per seed, alternating batches
on cloud CPU 1, with the previous commit (`8f4eff9`) as the control:

| Seed | Previous full match | Updated full match | Time saved |
| --- | ---: | ---: | ---: |
| 1820 | 0.261 s | 0.239 s | +8.4% |
| 1830 | 0.256 s | 0.262 s | -2.4% |
| 1952 | 0.329 s | 0.292 s | +11.5% |
| 901 | 0.565 s | 0.517 s | +8.4% |

A separate timed wrapper around only the movement kernel used twelve
new warmed matches per checkout on CPU 5 (process CPU time):

| Seed | Previous movement | Updated movement | Time saved |
| --- | ---: | ---: | ---: |
| 1820 | 0.0801 s | 0.0750 s | +6.4% |
| 1830 | 0.0896 s | 0.0920 s | -2.6% |
| 1952 | 0.0921 s | 0.0885 s | +3.9% |
| 901 | 0.2602 s | 0.2519 s | +3.2% |

Direct comparisons to original commit `75b0ea8` use two warmed
original matches bracketed by twelve warmed updated matches:

- 1820, CPU 6: 9.760 s → 0.249 s (**39.2×**).
- 901, CPU 6: 30.847 s → 0.537 s (**57.5×**).
- 1820, CPU 7 repeat: 9.766 s → 0.228 s (**42.9×**).

These timings exclude rendering and encoding. The direct ratios vary
between sessions; they do not establish a universal 50× speedup or
a performance floor.
