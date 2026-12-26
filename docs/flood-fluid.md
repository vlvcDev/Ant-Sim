# Physics-driven flash flood

The Flash Flood and Acid Spitters share the same portable, conservative
tile-scale shallow-water/virtual-pipe solver in `reel_shallow_water.py`.
The design is inspired by [Mei, Decaudin and Hu (2007)](https://evasion.inrialpes.fr/Publications/2007/MDH07/index.html).
The flood uses stronger downhill pressure, lower viscosity and a supplied
pond outlet, whereas acid uses a thicker, slowly settling liquid.

A deterministic preselected spillway still determines the eligible
connected cave floor and original arrival schedule. An incoming thin film
is admitted as each layer becomes active; stronger volume and momentum
enter from the pond mouth and flow through shared cell faces. Each face
uses equal and opposite volume transfers, with a donor limit preventing
negative depths. Rock, dry/unreached tiles, and newly blocked tiles stop
the flow. Once supply stops, water drains and the original wet-floor
aftermath remains. Supply and drainage are explicitly accounted for.

The actual calculated velocity bends the movement of ants being carried
by the flood. The original downstream impulse, carry speed, drowning
damage, timing, source selection and connectivity constraints remain in
place. Match RNG is unchanged; match outcomes can change due to the local
current. Neither fog nor rendering controls the physics.

The surface retains the original pond-tinted cave texture with
stable opacity, broad low-contrast swells following the spillway arrival
coordinate, and spatially fixed foamy crest shoulders and wall-contact
eddies. Depth and current shading use a causal seven-tick filter of cached
physics frames; they cannot change wave phase. Small directional wakes
remain around swept ants, tied to their actual interpolated sprite positions.
Carry/submersion records for externally removed ants are pruned at the end
of each simulation tick; rendering additionally checks live membership.
This avoids stale fish-shaped wakes and noisy per-tick velocity highlights.
Foam and droplets are clipped to revealed floor. The local grid uses
NumPy, so GPU access is not necessary. The effect is the regular flash
flood implementation, still controlled by the existing seeded roll or
the `--flash-flood` and `--no-flash-flood` switches.

For an isolated example with the original cutaway, without competition
from other event cameras:

```sh
python render_reel.py --mode ore-siege --seed 12180130 --flash-flood \
  --flood-cutscene --no-cave-in-event --no-hero-event --no-fire-ant \
  --no-acid-spitters --output flood.mp4
```
