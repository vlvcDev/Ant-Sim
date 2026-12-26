# Fire Trio: tile-grid fluid fire and smoke
The three jets reach 25 tiles instead of 15; their wall-clipped hit footprint
uses that same range so visible fire and damage agree. Formation, one-shot
damage, width, ignition, retreat and scar treatment are unchanged. The fluid
jet has greater forward momentum and retains heat longer. Heat drives an
eight-tile warm light field with wall containment, illuminating nearby
terrain, ore, forts and ants before the flame is composited; smoke emits
no light. The camera widens to fit the complete longer jet. Actual fire hits
emit incandescent fragments; fatalities briefly show a shrinking worker dot
or warrior diamond at the regular battlefield scale and leave ash rather
than the generic blood splat. Ash drifts along the actual incoming jet's
direction, is entrained by the actual cached fluid velocity, slides against
solid cave walls and settles downwind. Ash and charcoal silhouettes are
composited beneath the gas so hot flame occludes them and thinning smoke
reveals them naturally; only incandescent sparks render above the plume.
Individual ash grains and contact residue have a 25% alpha cap; body
silhouettes and sparks keep their previous opacity. Survivors receive sparks
only. These are render-only records, not additional damage.

One fluid cell equals one 10-by-10 logical cave tile (20-by-20 at 1080p before
camera enlargement). The local grid extends eight tiles beyond the original
blast box. Cave rock is an impermeable obstacle; the original hit fan is
used only for line-of-sight emission and the ground scorch mark. The soot
and glowing ground fragments share a narrowing nine-tile distal fade,
with a short fade at the nozzle; wall and fog masking are unchanged. Heat
and smoke can flow outside the hit fan into connected open cave tiles, but
do no damage.
Backtraced advection stops at solid cells and normalizes its fluid-only
bilinear samples; pressure has a solid-wall boundary condition. Any newly
solid tile is excluded from the composite. Discovered tiles alone receive
the visible effect.

Each cell carries 2-D velocity, temperature and smoke density. Two substeps
per tick perform semi-Lagrangian advection, buoyancy, vorticity confinement,
cooling and smoke production, followed by a 16-iteration Jacobi pressure
projection. This is a stylized incompressible-flow/combustion surrogate, not a
full chemical flame simulation. Hot emission fades over 1.5 seconds; cool
gray ash continues flowing and fades to zero by 5.5 seconds. The fluid cache
preserves repeated/skipped ticks without modifying simulation state or RNG.
The Fire Trio close-up now plays at normal speed rather than the previous
0.62x slow motion, so the tile flow updates once per picture. Other event
slow motion is unchanged. Fire Trio rolls by default in Ore Siege (25%
chance to attempt); `--no-fire-ant` disables it.

References: Jos Stam, *Stable Fluids* (SIGGRAPH 1999); Mark Harris,
[Fast Fluid Dynamics Simulation on the GPU](https://developer.nvidia.com/gpugems/gpugems/part-vi-beyond-triangles/chapter-38-fast-fluid-dynamics-simulation-gpu).
The supplied Magos video also describes Stam's method visually.

By default the renderer tries a hardware OpenGL 4.3 compute device (EGL on
Linux) if the optional `moderngl` package is installed. Install with
`python -m pip install moderngl`. All pressure, transport and force passes are
GPU compute dispatches; the final tile grid is read back for Pygame. CPU
NumPy is the fallback without a hardware GPU or the optional dependency. Set
`ANT_FIRE_BACKEND=cpu` for reproducible CPU images or
`ANT_FIRE_BACKEND=gl` to require and test a compute context (including software
OpenGL). No GPU is required for ordinary rendering or Raspberry Pi usage.
