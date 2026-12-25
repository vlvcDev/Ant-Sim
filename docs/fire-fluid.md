# Fire Trio: fluid fire presentation
The one-shot Fire Trio's game event is unchanged (including its wall-clipped
hit footprint, ignition tick, damage, formation, retreat, and scar). Only the
rendered gas moves. Each cell of a cropped pixel-grid carries 2-D velocity,
temperature and smoke density. Two substeps per simulation tick perform
semi-Lagrangian advection, buoyancy, vorticity confinement, cooling and smoke
production, followed by a 16-iteration Jacobi pressure projection. This is a
stylized incompressible-flow/combustion surrogate, not a full chemical flame
simulation. The color ramp maps temperature to emissive flame and soot. The
wall/footprint mask is fixed at ignition; the cache preserves repeated and
skipped playback ticks and has no simulation RNG.

References: Jos Stam, *Stable Fluids* (SIGGRAPH 1999); Mark Harris,
[Fast Fluid Dynamics Simulation on the GPU](https://developer.nvidia.com/gpugems/gpugems/part-vi-beyond-triangles/chapter-38-fast-fluid-dynamics-simulation-gpu).
The supplied Magos video also describes Stam's method visually.

By default the renderer tries a hardware OpenGL 4.3 compute device (EGL on
Linux) if the optional `moderngl` package is installed. Install with
`python -m pip install moderngl`. All pressure, transport and force passes are
GPU compute dispatches; the final grid is read back for Pygame. CPU NumPy is
the fallback without a hardware GPU or the optional dependency. Set
`ANT_FIRE_BACKEND=cpu` for reproducible CPU images or
`ANT_FIRE_BACKEND=gl` to require and test a compute context (including software
OpenGL). No GPU is required for ordinary rendering or Raspberry Pi usage.
The Fire Trio event remains opt-in.
