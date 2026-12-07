# Ant-Sim

Four nests, one cave, and no player in charge. **Ant-Sim** is a Pygame sandbox where ant colonies compete for food. Workers forage and leave fading pheromone trails, soldiers hunt rival ants, and colonies spend their haul to grow.

![Ant-Sim running: colored nests and pheromone trails among white food deposits in a cave](docs/ant-sim.png)

*Captured from the running simulation. Colored squares are nests, white circles are food deposits, and colored trails show where ants have traveled.*

## Run it locally

Tested with **Python 3.12 on Linux**. Use a desktop session to open the Pygame window.

```sh
git clone https://github.com/vlvcDev/Ant-Sim.git
cd Ant-Sim
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install pygame numpy numba noise cupy-cuda12x
python main.py
```

The current code imports CuPy even on the CPU path. If it can't use a compatible CUDA device, it falls back to CPU pheromone diffusion. The first CPU run may pause briefly while Numba compiles the diffusion code. If pip needs to build `noise` from source, you'll need a C compiler and Python development headers.

## What to watch

- **The map changes every run.** Cave walls, nests, and food deposits are generated at startup. Colonies get different sensing angles, pheromone strengths, and worker-to-soldier ratios.
- **Food turns into more ants.** A colony spends five resources to spawn a worker or soldier. The HUD shows the colony's current stockpile, not everything it has collected.
- **The soldiers can change the balance.** They chase and capture rival ants. Watch the populations and capture counters to see which nests are growing or losing ground.

## Controls

| Control | Action |
| --- | --- |
| `+` / `=` | Speed up the simulation |
| `-` | Slow it down |
| **Text** button | Toggle colony stats and food amounts |
| **Pheromones** button | Toggle trail visibility without changing the simulation |

To experiment, change the map size or number of colonies and food sites in [`main.py`](main.py). Ant behavior lives in [`ant.py`](ant.py), and cave generation lives in [`map_gen.py`](map_gen.py).

## Render an Ant Arena Reel

Use the headless renderer to make a 30-second, 1080 × 1920 MP4. It runs on
the CPU and does not need CuPy, CUDA, or a display. Install FFmpeg (with
`libx264`) and put it on your PATH, then use a Python 3.12 virtual environment:

```sh
python -m pip install pygame numpy numba
python render_reel.py --seed 30 --output ant-arena.mp4
```

The opening card gives viewers three seconds to pick a colony. Over the next
23 seconds, the four colonies race to bring food home in an edge-to-edge cave. Each
worker delivery adds one point, even after the nest spends that food to spawn
ants. Soldiers'
captures may help the nest grow, but aren't Reel points. Equal high scores are
declared a tie. The HUD shows the current leader's margin, measured against
second place. Workers carrying ore have a bright center; a pulse and a
`+1` (or a combined total for quick deliveries) mark the delivery at both
the nest and the scoreboard. Deposits use seeded quartz, amber, rose, or jade
outcrops; smaller shards disappear first as the ore runs out. Their color and
shape are cosmetic. The last four seconds show the result.

Each seed rolls a four-team palette and a mix of straight-faced and goofy
names. A name joins a required prefix, an optional space, and an optional
postfix: `Spud` + empty + `sworth` gives `Spudsworth`; `Spud` + space +
`Jr.` gives `Spud Jr.`; an empty ending gives `Spud`. The opener shows
full names, while the scoreboard uses each ant's unique prefix. Reusing a
seed preserves both the roster and the race.

Change `--seed` for a different lineup, starting positions, and ore layout.
By default the seed picks one of three layouts: scattered small sites,
two rich pockets with a few smaller sites, or a single large center deposit.
Use `--layout motherlode` to force the center-only race, or choose
`--layout scatter` or `--layout pockets`. Use `--silent` if you
plan to add your own audio. The export refuses to overwrite an existing file.
The original desktop simulation still runs with `python main.py`.
