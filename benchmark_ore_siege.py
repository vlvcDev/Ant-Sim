"""Time complete Ore Siege preplays; optionally fingerprint all ticks and cues.

Run this file from each checkout. Timing excludes drawing, encoding, and
fingerprinting. Cold is the first match in a fresh Python process (including
engine imports; any on-disk JIT cache remains); warm matches start new arenas.
"""
import argparse
from collections import deque
from hashlib import sha256
import json
import marshal
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
from time import perf_counter, process_time
from unittest.mock import patch


# Gameplay and visible/audio event state, not disposable path/acceleration caches.
STATE = """
    tick ants forts teams nests food maps scores fallen targets last_loss
    truce truce_ended _truce_candidate _truce_since hero_arrival hero_unit
    hero_exit hero_defeats hero_impacts capture_marks hit_marks births taken
    recruited siege_cues economy_rng rng heal_rng cave_in flash_flood _spillways
    stand_waves last_stands ore_flashes noncombat_defeats first_hit knockback_breaks
    first_territory_hits rallies tunnel tunnel_at duel_at ore_delivered last_ore
    _last_ore_flash conversions
""".split()


def canonical(value):
    if isinstance(value, Random):
        return value.getstate()
    if isinstance(value, dict):
        return tuple((canonical(k), canonical(v)) for k, v in value.items())
    if isinstance(value, (list, tuple, deque)):
        return tuple(map(canonical, value))
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(map(canonical, value), key=lambda x: marshal.dumps(x, 2)))
    if hasattr(value, "dtype") and hasattr(value, "tobytes"):
        return value.dtype.str, value.shape, value.tobytes()
    if hasattr(value, "reel_state_snapshot"):
        name, state = value.reel_state_snapshot()
        return name, canonical(state)
    if hasattr(value, "__dict__"):
        return type(value).__name__, canonical(vars(value))
    return value


def check_state(engine, seed, kwargs):
    import numpy as np

    digest = sha256()
    engine_class = engine.OreSiege
    match = None

    def snapshot():
        # marshal v2 keeps exact IEEE floats and does not encode object aliases.
        digest.update(marshal.dumps((
            tuple(canonical(getattr(match, key)) for key in STATE),
            np.asarray(match.cave, dtype=np.uint8).tobytes(),
            match.finished,
        ), 2))

    class TracedSiege(engine_class):
        def __init__(self, *args, **options):
            nonlocal match
            super().__init__(*args, **options)
            match = self

        def step(self):
            snapshot()
            super().step()

    outputs = {key: [] for key in ("pool_sites", "siege_cues", "tunnel_ticks",
                                    "event_ticks", "playback", "closeups", "truce_cues",
                                    "playback_rates")}
    with patch.object(engine, "OreSiege", TracedSiege):
        engine.war_match_length(seed, **(kwargs | outputs))
    snapshot()  # Include the final tick; intermediate snapshots follow flood setup.
    digest.update(marshal.dumps(canonical(outputs), 2))
    return {"sha256": digest.hexdigest(), "ticks": match.tick, "scores": match.scores}


def timings(start):
    return {key: end - t for (key, end), t in
            zip((("wall_s", perf_counter()), ("cpu_s", process_time())), start)}


def benchmark(seed, repetitions, verify):
    start = perf_counter(), process_time()
    import render_reel as engine

    kwargs = dict(hybrid=True, hero_event=True, cave_in_event=True,
                  flash_flood=engine.flood_roll(seed))
    replay_length = engine.war_match_length(seed, pool_sites=[], **kwargs)
    cold = timings(start)
    warm = []
    for _ in range(repetitions):
        start = perf_counter(), process_time()
        length = engine.war_match_length(seed, pool_sites=[], **kwargs)
        warm.append(timings(start))
        if length != replay_length:
            raise RuntimeError(f"non-deterministic replay length for seed {seed}")
    result = dict(seed=seed, cold=cold, warm=warm,
                  replay_s=replay_length,
                  warm_median={k: median(r[k] for r in warm) for k in cold})
    if verify:
        result["state"] = check_state(engine, seed, kwargs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1820, 1830, 1952])
    parser.add_argument("--repeat", type=int, default=3, help="warm repetitions per seed")
    parser.add_argument("--check-state", action="store_true", help="hash a separate untimed run")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least one")
    if args.worker is not None:
        print(json.dumps(benchmark(args.worker, args.repeat, args.check_state)))
        return
    print(json.dumps({"python": sys.version.split()[0],
                      "accel_requested": os.environ.get("ANT_SIM_ACCEL", "auto")}), flush=True)
    for seed in args.seeds:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(seed),
               "--repeat", str(args.repeat)]
        if args.check_state:
            cmd.append("--check-state")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
