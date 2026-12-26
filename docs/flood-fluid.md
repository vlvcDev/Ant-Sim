# Physics-driven flash flood

The Flash Flood and Acid Spitters share the same portable, conservative
tile-scale shallow-water/virtual-pipe solver in `reel_shallow_water.py`.
The design is inspired by [Mei, Decaudin and Hu (2007)](https://evasion.inrialpes.fr/Publications/2007/MDH07/index.html).
The flood uses stronger downhill pressure, lower viscosity and a supplied
pond outlet, whereas acid uses a thicker, slowly settling liquid.

A deterministic preselected spillway defines only the eligible connected
cave floor and the event time budget. The reservoir at the pond mouth is
the sole source. A depth contour with wet/dry hysteresis (0.18/0.065) follows
the pressure-driven face flux into initially dry cells. Every WarMap has a
reusable lazy elevation field: seeded broad shelves, clearance-derived
chamber depressions and several lower basins. It is rendered independently
of cave art and remains stable when a boulder becomes a solid obstacle.
Ore Siege now grades the existing floor color visibly but gently by the same
physical elevations (up to 28% darker cool lowlands and 26% brighter
warm upper shelves, plus a small color-temperature shift). Walls stay
identical; pond coloring uses the graded floor, and a lazy bed is frozen before changes to solid geometry in both
headless preplay and rendered matches.
Each face uses
equal and opposite volume transfers with a donor limit preventing negative
depths. Rock and new boulders stop flow. Incoming normal momentum
reflects from an impermeable bank at 75% restitution while tangential flow
continues. A passive foam tracer follows the exact signed face transfers,
with spray emitted at recorded impact faces. Acid retains its original
solver parameters; it can use the elevation field in a later experiment.
Each tile's recorded first actual
wetting time controls the gameplay and art; a disconnected cell never
receives a scripted film or magically becomes wet.
The reservoir tapers and stops at the end of the arriving crest. Water
then travels toward spaced outlets selected from the lowest terrain
heights rather than waiting for a global opacity fade. Small residual
films seep away; individually recorded last-wet times reveal the dark
floor as each tile dries. Source and drainage mass are accounted for.

The actual calculated velocity bends the movement of ants being carried
by the flood. The original downstream impulse, carry speed envelope,
source selection and connectivity constraints remain in
place, with a depth/current-dependent carry strength boost up to 45%.
The first wetting time and retreat of the physical water set
the carry/damage start and end. Exposure is determined by actual depth
and current speed, not the old interior-footprint test. Strong contact
can kill a normal warrior immediately; continuing exposure deals frequent
damage. Shallow and slow water pauses the exposure; a dry bank clears it. Match RNG is unchanged; outcomes can change.
Neither fog nor rendering controls the physics.

The surface uses the exact same local cave-floor tint function as the
static ponds, with a palette-relative light accent and depth-dependent
coverage instead of distinct fixed teal. It retains broad low-contrast swells following the physical arrival
coordinate, and spatially fixed foamy crest shoulders and wall-contact
eddies. Depth and current shading use a causal seven-tick filter of cached
physics frames; they cannot change wave phase. Impact foam visibly washes back from the wall without random shimmer. Small directional wakes
remain around swept ants, tied to their actual interpolated sprite positions.
Swept ants now have deterministic presentation-only angular momentum,
with staggered spin direction and rates, wall-impact torque, six flailing
legs, fractional-frame poses and a short recovery when they regain a bank.
The spin does not mutate actual ant positions, heading, combat or RNG.
Strong carried movement into a real solid wall is now a distinct fatal
impact: a measured blocked normal displacement emits colored splash and
a persistent bank decal. Fatal submersion snapshots the actual colony
actor, spins and sinks it below the water tint over 22 ticks, then leaves
a few bubbles for a further five ticks. Neither dead actor remains in
the living list or produces a trailing ant wake.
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
