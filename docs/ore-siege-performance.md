# Ore Siege performance checkpoint

The comparison starts at `75b0ea8` (the carved-fort preview). The native
path is opt-in. There are no changes to the renderer, the encoder settings,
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
