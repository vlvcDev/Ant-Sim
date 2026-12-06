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
