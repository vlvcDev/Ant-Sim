# Acid Spitter liquid presentation

Acid Spitters remain a one-shot five-spoke, no-damage species event. The
existing 30-second slow footprint, movement multiplier, half-rate hostile
attack recovery, targeting, cutaway and sounds stay unchanged. A faint
acidic wet film represents that entire active footprint immediately, while
a much thicker liquid splash flows over it. The simulation is visual only.

The surface uses a tile-resolution conservative, damped shallow-liquid
height field. Inspired by the virtual-pipe shallow-water model of Mei,
Decaudin and Hu, [Fast Hydraulic Erosion Simulation and Visualization
on GPU](https://evasion.inrialpes.fr/Publications/2007/MDH07/index.html)
(2007). Signed face fluxes accelerate down the free-surface gradient,
are damped by viscosity, and are limited by the available donor volume.
Cave rock and the existing slow-zone boundary are impermeable. A seeded
micro-height field provides low places to pool without changing cave
geometry. Initial depth is deposited at the actual five impact points with
forward momentum. Volume is conserved until late absorption begins.

The surface shader renders at chunky two-world-pixel increments with
depth-based color, slope-driven specular glints, wet edges and bubbles whose
visibility follows liquid depth. Ant footprints make small local surface
displacements. Ballistic liquid ribbons detach into satellite droplets;
the landing creates gravity-driven parcels with drag and wall collision.
The renderer interpolates cached ticks during slow-motion footage. No
simulation RNG, movement or hit points are altered. Rock and fog clipping
are respected. The small local grid uses portable NumPy on the CPU; no GPU
is required. Acid Spitters rotate by default with Fire Trio; use
`--no-acid-spitters` to disable them or `--acid-spitters-preview` to force a
match showcase.
