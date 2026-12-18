# Ore Siege Hero motion

Ore Siege enables Hero strike animation by default. It uses recorded Hero attack ticks
to brace the front legs and pull the upper body back, then drive the body and
head forward on contact before settling. It only affects the layered sprite
in existing close-ups. Hero position, hit timing, damage and camera are unchanged.

```sh
python render_reel.py --mode ore-siege --seed 12154007 --theme moss \
  --cave-layout classic --hero-cutscene --output hero.mp4
```

Use `--no-hero-strike-animation` to render the original pose for comparison.

## Ore Siege effects

- Hero foot dust: a short, grounded spray from the Hero's feet on selected
  real strike ticks in close-ups, with cooldown to avoid visual clutter.
- Flood aftermath: swept floor darkens as the crest drains and dries unevenly
  over several seconds. Drawn below the fog, pools, and ants; no gameplay changes.
- Flood spray: short white droplets kick up from advancing foam edges. Fogged
  tiles and walls do not emit or show droplets.

These are on by default when their associated events are enabled. Use
`--no-hero-foot-dust`, `--no-flood-wet-floor`, or `--no-flood-spray` for
matched controls. `--flash-flood` can preview a flood on a seed with a valid spillway.

## Pond wakes and ant reflections

Moving ants leave an open crest paired with a trough and a softer second ripple, oriented
opposite travel. A short V follows the ant before the wake spreads. The wake starts at half
its usual span from tip to tip and eases outward over nine ticks. Stroke
thickness stays the same. The wake fades out over 20 ticks. The crest, trough, and
tips fade into the underlying water rather than ending in a hard outline. Multiple patches
can ripple at once, with per-ant and local spacing to avoid clutter. Faint mirrors of
the ant sprites sit beneath their feet in pond close-ups only. Both effects are clipped
to explored water and do not affect the simulation.

Both are on by default in Ore Siege with ponds enabled. Use `--no-directional-pond-wakes`
or `--no-pond-ant-reflections` to compare against the previous ripples or omit reflections.

## Close-up ore and ant lighting

Ore Siege shows mineral-colored chips on real extractions. The burst follows the
vein's silhouette, and the worker follow shot uses a matching shard with one brief
glint. Busy veins have a short burst cooldown. Existing cave light tints the upper
shells, with small contact shadows below the feet. Neither option changes the
simulation, the wide view, or cutaway selection.

Both effects are on by default in Ore Siege. Use `--no-ore-pickup-art` and
`--no-ant-cave-lighting` for separate visual controls.

## Light shafts preview

`--light-shafts` adds a few seeded, slanted beams from suitable rock lips in
Ore Siege. The feathered beams stay fixed in cave coordinates and blend into
open floor. Walls block the light, and fogged tiles remain hidden. This is
render-only and off by default.

`--large-light-shafts` selects the separate broad preview instead. It tries one
or two pools of light targeting about 50 floor tiles each after wall occlusion.
Narrow or blocked caves can have fewer beams. The threshold counts noticeably
lit floor tiles, not the fainter penumbra; in play, fog still hides unexplored portions.

`--cave-skylight` is a third, separate opt-in profile. It opens up the look of
one suitable chamber with a faint spill targeting 15% of the full map and a
brighter diagonal core. Rock casts a shadow into the footprint. The light is
composited over the complete cave scene, including ants, forts, ore, and water,
and attenuated by the same fog fade. It stays below the HUD and does not change
the map, simulation, fog discovery, or camera. Tiny seeded dust motes drift
and glint inside the beam; the same light mask hides them in rock shadows and
unexplored fog. If the cave has no suitable opening it
falls back to the broad shafts instead of lighting through walls.

`--ceiling-skylight` is a separate comparison profile. Instead of starting on
the wall, it leaves a strip of unlit floor, fades a tighter shaft into the air
over the room, then spreads the light out across the floor. The roof opening
is implied, not a new tile or an extra object. The beam and dust still respect
rock occlusion and discovery fog. The direct beam is 30% dimmer than the first
ceiling preview. If it hits a suitable rock face downstream, it adds one
weak, diffuse reflection, attenuated by the same fog. Each map seed rolls a
fixed 30–62-tile reach and a left or right tilt about 4–38 degrees from
vertical. A blocked roll can mirror, flatten or shorten to fit the chamber;
cave colors never reroll the shape. This does not create a
second shaft or propagate through walls. The reference is the vertical skylight over
a dark chamber in [Elena Bobrova's photo of Grubug Cave](https://www.nationalgeographic.com/photo-of-the-day/photo/light-of-heaven-jomblang-cave).


Ore Siege now defaults to a seeded rotation with three equally likely rolls:
no shafts, one ceiling shaft, or two smaller ceiling shafts. A small pair
uses separate openings and 10–16-tile reaches; tight caves can use a compact
single where a full shaft does not fit. The roll does not touch gameplay or
change when the palette does. Use `--no-light-shafts` for a clean comparison,
`--ceiling-skylight` to force one shaft, or `--two-small-shafts`
to preview the pair. These overrides replace the rotation.

Ceiling shafts independently roll a warm, neutral, or cool color per seed.
Both shafts in a pair share the same color, and any wall bounce or dust takes
on part of that tint. Approximate added brightness stays the same; this does
not recolor the underlying cave or affect gameplay. Force a look with
`--skylight-temperature warm`, `neutral`, or `cool`.


Ore Siege still has at most one four-second event cutaway per reel, separate
from the victory flag. The seed makes an equal draw among event types that
actually happened, earned a camera close-up, and have a usable playback frame.
Multiple events of one type do not add tickets. A requested event-specific
cutaway takes precedence if eligible; disabling cutaways leaves the events
and their zooms intact.


The cave-in has separate procedural stone sounds for the warning and the
actual collapse. The cutaway adds a rising grind and increasingly close
fractures, then goes quiet before the impact. The live collapse supplies
the crack, body, and falling rubble whether or not a cutaway is selected.

The flood warning is a muffled, rising gurgle. Its optional cutaway builds
from trickling water into a rush with a brief dip before the wave arrives.
The live surge layers the wave front, churning water and trailing spray
regardless of whether the cutaway was selected.

The Trapped Nest cutaway uses soft footfalls, a click on the pressure-plate
shot, and a brief crackle following the glow. It goes quiet before the
in-match cue: a short crack and thump with a glassy tail, distinct from the
cave-in's longer rubble sound.

The Hero cutaway builds from retreating feet to the Hero's planted steps
and a sharp mandible snap. The live spawn has a heavy double step in
place of the chime. Death uses a shell buckle, body drop, and two quiet
plate rattles. Regular strikes still have no dedicated sound.

Last Stand uses uneven stone drags and two heavy clacks synchronized to the
slabs settling. The cutaway leaves a short quiet brace before the live
shockwave, which is a single pressure hit with a fast-decaying air tail.

A neutral camp handoff uses a small dry click, a fort capture uses a
heavier latch and brief hollow ring, and the loss of a colony uses a
descending thud rather than stacking the other capture sounds.

Ore Siege has an original procedural score. Pick a Color opens with a
syncopated call and answer, while the match uses low plucks and sparse
percussion. Victory gets its own rising brass fanfare and a drum pickup;
the full chord lands when the flagpole settles. Event cues, cutaway audio,
and their timing stay unchanged; the other modes retain the arcade score.


`--boulder-cave-in` is an opt-in Ore Siege experiment. A single boulder
replaces the normal collapse family, lands on a compact 21-tile footprint,
and stays as a permanent obstacle. Landing sites avoid forts and veins
and must leave neighboring passages connected. Unsafe or quiet maps may
not trigger it. Both collapse types share the same cutaway: a rushing group
and one ant braking and looking up as a hairline branches overhead. The
actual collapse or boulder first appears on the gameplay camera. Regular
collapses retain their normal simulation rules.

Ore Siege's stacked ant rig now rolls a shared look from each full colony
name. Abdomen proportions, antennae, warrior mandibles, shell markings and
thorax ornaments are deterministic and independent of match RNG and team
color. The Pick a Color portraits, zoomed-in workers, warriors and hero,
pond reflections, all event cutaways, and the victory flag raise reuse the
same profile. Roles keep their visual cues. The wide-shot silhouettes,
specialty invader models, and simulation mechanics are unchanged.
Warriors also get one of five name-seeded pairs of mandibles: cleaver,
sickle, trap-jaw, sawtooth, or broad pincer. These are projected with the
head in close-ups and portraits, not drawn on top of a flat sprite. The
Hero uses its colony's jaws on the stacked rig with its existing gold trim.
Worker silhouettes and combat behavior are unchanged. Stronger dark and
light shell motifs keep their team hue. Forward-set outline-black compound
eyes carry the same subtle glint in portraits and cinematic close-ups.
The scenes retain their choreography and use the real sides' full names;
the Hero entrance adapts its planted feet and snap to the shared rig.


The flood cutaway stages ten ants in staggered streams: a lookout stalls,
nearby ants turn early, and the rest take different dry exits as the
wave advances. The Hero entrance stages nine attackers whose approach,
hesitation, and retreat overlap without resetting their positions. Cutaway
lengths, sound timing, and the simulation payoffs are unchanged. Every
fleeing ant runs past the frame edge without stopping in view.

All seven cutaways use a scene-specific lens: soft contact and cast shadows,
darker edges around a clear subject, sparse out-of-focus foreground lights,
and a slight push in. Camera recoil is tied to individual beats (cracks,
heavy steps, the surge, sliding stones, or the flagpole settling), not
constant shake. The victory title stays fixed. The lens does not run during
gameplay, change the event timing, or change the audio.
