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

Use the headless renderer to make a 1080 × 1920 MP4 (30 seconds by default). It runs on
the CPU and does not need CuPy, CUDA, or a display. Install FFmpeg (with
`libx264`) and put it on your PATH, then use a Python 3.12 virtual environment:

```sh
python -m pip install pygame numpy numba
python render_reel.py --seed 30 --output ant-arena.mp4
```

Each seed also picks a cave palette and four contrasting colony colors. Use
`--theme copper|moss|amethyst|glacier|ember` to pin a look in either mode,
or `--theme classic` to reproduce the original navy cave and team colors.
Changing the theme does not change the map, colony names, or match outcome.

The opening card gives viewers three seconds to pick a colony. Four colonies
then race to bring ore home in an edge-to-edge cave. Each worker delivery
adds one point, even after the nest spends that ore to spawn ants. Soldiers'
captures may help the nest grow, but aren't Reel points. Equal high scores
are declared a tie. The live HUD tracks each colony's remaining ants, separate
from its ore score. Diamonds are soldiers. A hit sparks at the point of contact
and leaves a brief, team-colored cross where the defeated ant fell. A colony
with no ants is marked OUT, but any ore it already delivered still counts.

The scoreboard shows the leader's margin over second place. A bright center
marks workers carrying ore, and a small counter at the nest marks deliveries.
When a colony takes the lead after the early scramble, its nest and
ore-carrying workers get a brief highlight. Deposits use four editable ore
SVGs in `assets/ore/`: quartz spires, banded amber, rose crystal fans, and
jade shelves. Outer pieces disappear first as the ore runs out. Their color
and shape are cosmetic. The last four seconds show the result.

Each seed rolls a four-team palette and roster. Every Ore Siege lineup has a
deadpan name and an oddball, and most give those styles three of the four
slots. The rest are cavemen or internet jokes: think `John Ant`, `Glen From IT`,
`Spatula Esq.`, or `Gorpjaw`. Most names are one word. About half of lineups
include one longer name, and the other half use four one-word names. Ant War and Resource
Battle keep their history-and-fantasy rosters. Names still join a
prefix, an optional space, and an optional postfix. The opener shows full
names; the scoreboard uses the unique prefix as each ant's callsign.

The four opener portraits in `assets/portraits/` are editable SVGs. The renderer swaps
their base, shadow, and highlight colors to match the roster, then rasterizes
them with Pygame (no separate SVG tool needed). Reusing a seed preserves the
roster and the race within a version of the generator.

Change `--seed` for a different lineup, starting positions, and ore layout.
By default the seed picks one of three layouts: scattered small sites,
two rich pockets with a few smaller sites, or a single large center deposit.
Use `--layout motherlode` to force the center-only race, or choose
`--layout scatter` or `--layout pockets`. Use `--silent` if you
plan to add your own audio. The export refuses to overwrite an existing file.
Use `--duration 60` for a one-minute video, including the same three-second
opening and four-second reveal. You can choose any whole number from 15 to 120.
Changing duration gives the ants more or less time to play, so it can change
the winner; it does not speed up the footage.

Scout seeds without rendering video or installing FFmpeg:

```sh
python scout_reels.py --start 0 --count 90 --duration 60 --top 14 --balance-layouts
python render_reel.py --seed 51 --layout motherlode --duration 60 --output motherlode-60.mp4
```

The JSON shortlist favors tight finishes, lead changes (especially late ones),
and ore deliveries near the end. It never ranks by winner or color.
`--balance-layouts` interleaves the best candidates from each represented format.
Use each candidate's exact seed, layout, and duration to reproduce the result.
For a posting test, alternate which duration gets each time slot and compare
both average watch time and completion rate within the same layout.

The original desktop simulation still runs with `python main.py`.

### Ant War: Last Colony Standing

```sh
python render_reel.py --mode war --seed 219 --output ant-war.mp4
```

War uses the same cave generator as the ore battles and selects a broad,
connected cavern. Both the rock formations and the positions of the four
fortresses and five camps vary by seed. The seed chooses compact starts,
wide starts near opposite ends of the cave, or staggered starts spread
over four levels. Override it with `--fortresses compact`, `wide`, or
`staggered`. Sites have clear capture rings and no isolated starts.

All four colonies start with the same number of ants, drawn from 24–64
per colony (96–256 total). The seed determines the count so replays
match. Override it with `--starting-ants` from 14 to 64. This only changes
the opening squads, not fort production.
Ants route around cave walls, which block both hits and knockback. Hold a
camp uncontested for 1.5
seconds to claim it and gain four soldiers immediately; two guard it. A rival
can take it and get its own four. Starting fortresses need a 3-second hold
and change hands instead of disappearing. Every held site, including a
captured camp, spawns reinforcements every four seconds for its current owner.
A fort sends three ants if the colony has 0–5 alive, two if it has 6–11, and
one if it has 12 or more. Forts due on the same tick use the same pre-spawn
population. Camp capture and Last Stand bonuses are unchanged.

A defender, a third colony, or an empty ring resets a capture attempt. The
ring fills in the attacker's color. A held fort's ring pulses with a low tick
in the final half-second before capture. If knockback or a defender breaks
that hold, the ring snaps dark with a short sound. Every ant has four health; hits spark and
can knock an attacker out of the ring. When a surviving ant lands a hit, it
has an 80% chance to heal one health, up to four. A mint plus marks a heal.

Each seed deals four different opening strategies from a set of five: split
push, camp sweep, fort rush, delayed counter, and two-front raid. Squads follow
their own objectives for the opening nine seconds or until they capture them.
The strategies have no labels or route overlays in the video.

On some seeds, a wall cracks and opens into a shortcut mid-match. The ants
can use the new route immediately. The opening only happens if the cave has
a suitable wall and the breach would shorten a route ants are using.

**Last Stand:** Once per colony, if its only fort is under capture pressure
and the largest rival has at least twice as many ants, six ants rally.
Two defend the fort and four attack the nearest enemy fort by walking
distance. This does not change the fort's regular spawn timer.

A colony only goes OUT after losing **all** its forts. It can lose its
starting fort, keep spawning from another, and take forts back. When two
colonies remain, their raiders push directly toward an enemy fort. After one
full minute of fighting (not counting the opener), overtime turns off
lifesteal. The match continues without a timer cutoff until only one colony
holds forts. `--duration` sets the length of ore races only; Ore remains the
default mode.

Quiet stretches in both siege modes ease up toward 2× and ease back to
normal before fights or major events. Selected close-ups slow down for
about two seconds at the payoff, then return to normal. Extra frames
interpolate motion instead of holding the same picture. The small
indicator shows the current pace. Use `--real-time` to keep the entire
match at 1×. These are editing choices, not gameplay changes.

#### Scout seeds before rendering

```sh
python scout_war.py --start 220 --count 88 --workers 4 --json war-seeds.json
```

This simulates seeds without rendering, then looks for an underdog
counterattack, a final-half-second siege save, and a contested last duel.
A counterattack needs a real fort capture followed by a win or at least
six seconds of survival. A duel can qualify through parity or a late fort flip. It measures the
**edited** video length, including the opener and reveal, and tries to pair
each story across the default 35–45s and 60–75s bands. It favors similar
fortress layouts and starting counts within a pair, varied layouts across
the slate, and never reuses a seed in one slate.
You can set the bands with `--short MIN MAX` and `--long MIN MAX`. A seed
unresolved by the scouting limit is skipped, never rendered as a draw.
The shortlist includes video timestamps; render any pick with its seed.

### Ore Siege

```sh
python render_reel.py --mode ore-siege --seed 41 --theme moss --output ore-siege.mp4
```

Each seed rolls 16–32 unarmed starting workers per colony, the same count
for all four colonies. No warriors start on the map. Use `--starting-workers 16`
(or another fixed count) to override the roll when comparing replays. Workers explore
without a map of the ore: they detect only nearby, visible veins and follow
color-coded pheromones left by their own returning carriers. Unused trails
fade. Twelve veins are spread through the cave, including a central pocket.
Every vein is at least 10 tiles from every starting fort center. Each
shard brought to a held fort creates exactly one warrior. Warriors attack rivals and take forts; ore is not a victory score.
Ore Siege ants move 10% faster at base speed; harvest, attack, and capture timers
are unchanged. This does not affect Ant War or Resource Battle.

Small neutral camps can be captured by warriors. Every camp capture or
recapture immediately grants four unarmed workers to the new owner. Held
camps count as forts for survival and ore delivery. In standard Ore Siege
renders, newly taken forts wait eight seconds before accepting ore, unless
the site is the colony's only remaining fort. Use
`--no-capture-ore-cooldown` for the original immediate drop-offs.
Capturing an enemy site posts up to four existing warriors there for ten
seconds. First captures of neutral camps don't post guards. Use
`--no-capture-garrison` for comparison runs. See the [paired balance trial](docs/ore-siege-garrison.md).
A team loses only when
it holds neither a starting fort nor a camp. There are no passive warrior
spawns. Veins replenish after a short pause. Every four seconds, each living
colony spawns one worker at a held site, regardless of how many sites it owns.
If its last site is under siege by a colony with at least twice its living
warriors, it can trigger Last Stand once per match. Existing warriors heal
to full and deal double damage for eight seconds. No new warriors spawn and
their orders do not change. The activation also sends out one shockwave
that knocks nearby enemy workers and warriors away without damaging them.
Walls stop the push. Use `--no-last-stand` to disable the boost and pulse.
Warriors inside an owned fort or camp ring deal double damage. That bonus
multiplies with Last Stand for four damage per hit. Workers remain unarmed.
Use `--no-territory-bonus` for a comparison render.
If a seed takes more than 150 simulation seconds to resolve, the renderer
rejects it instead of cutting off the match or naming an artificial winner.

Use `--fort-workers` to try the experimental economy: every held fort spawns
one worker every four simulation seconds, even when the colony is at full
strength. A captured fort spawns for its current owner. Ore still funds
every warrior. Leave the flag off for the standard one-worker-per-colony cap.

Add `--convert-survivors` to try survivor conversion: losing the last held
fort or camp flips every surviving worker and warrior to the captor.
Converted ants keep their health and carried ore, but drop their old orders.
If multiple captures eliminate the same colony on one tick, a home-fort
capture takes priority, then the lowest site index breaks ties. Conversion
does not revive dead ants or create new warriors.

Ore Siege reels enable the Hero by default. Use `--no-hero-event` to disable it. After 15 seconds, the
first eligible colony whose last site is under siege by at least ten enemy
warriors and whose army is at most half the attacker's gets one Hero. The
Hero has 24 HP, can strike up to three nearby enemies for four damage
each, and stays until killed or its colony falls. There is no time limit.

Last Stand also musters ten 16-HP guards at the defended fort. The regular
Last Stand damage boost still ends after eight seconds, but surviving guards
keep their current health and stay at the fort. If their colony holds another
site when this fort is captured, surviving guards resume ordinary orders.
The arrival has a gold burst and landed knockouts flash at the impact point.
A fallen Hero leaves a separate particle burst at its final
position. The compact Ore Siege scoreboard shows warriors and forts, with
brief event headlines instead of event countdowns or ore totals.

Ore Siege aims for a truce in about half of matches. A seed-based roll
decides whether a match is open to a truce, but the armies still have to
qualify: after 15 seconds, a leader with at least 16 warriors must outnumber
each of two smaller colonies by at least 2:1 for two seconds. Each partner
needs at least three warriors. Use `--no-truce` to disable truces, or
`--truce-event` to skip the roll and allow a truce whenever the armies
qualify. Only one truce can form per match. The allies stop
attacking each other and target the leader's sites for up to 12 seconds.
They can help hold an ally's fort or work together in an enemy siege, but
their ore, troops, and captures stay separate. The truce ends early if any
of the three colonies is eliminated, and only one colony can win. When the
truce begins, each allied fort briefly pulses in its partner's color without
changing ownership or moving the camera. If a truce overlaps a major event
or a close-up, the replay gives its banner, fort pulse, and chime one later
beat together. The alliance itself still starts on the original tick, and
a truce that ends before there is room to show it is not announced late.

Ore Siege reels enable cave-ins by default. Use `--no-cave-in-event` to disable them. From 16 seconds in,
a narrow tunnel with at least six ants in the collapse zone can crack.
After two-thirds of a second, falling rock crushes any ants still inside
and permanently blocks the shortcut. A selected close-up starts before the warning and holds through impact; falling rubble and
colony-colored fragments show the losses without changing the simulation.
The event picks by traffic, not the score, and only closes a route if
all remaining walkable tiles can still reach each other. Forts and ore
sites are protected. At most one collapse can happen per match; some
maps or matches never qualify. A separate seeded roll makes one quarter of
cave-in-enabled matches eligible for a larger 3×5 collapse at a junction.
It requires at least 12 ants in the zone and the same connectivity check.
Eligible maps give the larger event an eight-second head start before
ordinary cave-ins can trigger.

Discovery fog is on by default in Ore Siege. Its pixel-stepped edge fades on
the explored side without light spilling into undiscovered passages. Ants reveal nearby passages
and ore as they explore; neutral camps stay hidden until they are found.
Use `--no-fog` for a fully visible map from the start.

Wider event lighting is on by default in Ore Siege, including automated
renders. The Hero's arrival and cave-in briefly light up nearby rock
faces when those events are enabled. Light catches the lip facing the event,
then drops quickly into the rock; with fog enabled, the passage in front of
that lip must also be discovered. Use `--no-event-lighting` for the unlit
comparison. This does not affect the simulation.

Use `--cave-depth` to preview hard-edged wall shadows and narrow rock
highlights. Ant contact shadows show only in close-ups. This is visual only
and off by default.

Ore Siege always uses centered, carved forts and smaller stone camps. As
a site is captured, the attacker's color takes over the inlaid bands and
capture ring; the ring briefly brightens at the moment of capture. Ant War
keeps its separate fort artwork.

Add `--settling-rubble` with `--cave-in-event` to preview larger rock chips
that bounce off the tunnel walls and settle beneath the ants. This is
visual only and off by default, including for automated renders.

Ore Siege rolls 0–4 decorative pools by default, each 50–264 tiles.
Rolls that do not fit are skipped. A dry tile separates water from walls
and neighboring pools, including corners. Use `--no-shallow-pool` to
skip the roll or `--pool-tiles 250` to override it with one pond.
Water emerges from fog and ripples when crossed; it does not affect
movement or pathing.

Try `--shelf-chambers` for an experimental terrain variant in Ore Siege.
It adds a narrow shelf that curves around a rock spine and a broader,
longer chamber route. Both lead to the same neutral camp. The cave generator skips the feature when
it cannot fit without crowding other sites or breaking connectivity.

Ore Siege mixes a second stone into cave walls and floors by default.
Each seed picks a palette-matched color, a coverage target of 8.5%, 13.5%,
or 18.5% of tiles, and banded, ridged, or fractured noise. The diagonal seams carry across both
surfaces, respect discovery fog, and are visual only. Use
`--no-stone-veins` for the plain cave texture.

Try `--living-bridge` in Ore Siege to let three workers link together
over a narrow flooded fissure when they can shorten a carrying route.
The crew stops gathering for ten simulation seconds, the old route stays
open, and rivals can also cross. The event is experimental and off by default.

Flash floods are part of the default Ore Siege event mix. A 30% seeded
roll makes a match eligible, but a pond still needs a contested stretch of
connected cave floor to spill into. A short warning gives way to
pond-colored water and a foam front that shoves ants without damage or
terrain changes. The thin foam lip briefly thickens against the inside of a
bend, then disappears with the advancing edge. No streaks are drawn across
the water. There is at most one flood per match.
Use `--no-flash-flood` to disable it, or `--flash-flood` to bypass the
seed roll without bypassing the pond and fight requirements.

Reels use at most two close-ups, with at least three seconds of wide view
between them. Once the match has played out, the editor looks for meaningful
events and starts the shot early enough to see the setup. A Last Stand shot
stays wide enough for the fort and the displaced ants, and slows briefly at the
push rather than at the start of the zoom. The Hero can be followed through
its first knockout and briefly recoils in its close-up sprite. Unselected
events stay wide and the scoreboard stays fixed. In Ore Siege, workers and warriors keep their
simple silhouettes in wide shots and switch to segmented, six-legged sprites
once the camera reaches 1.8× magnification. In close-up, three pairs of short,
jointed legs attach to the thorax and alternate as the ant walks. Ore markers and the Hero's gold
silhouette remain visible at both scales. Ore Siege also uses theme-colored
light on exposed rock lips, slow dust away from busy paths, and occasional
glints on a single occupied crystal facet. These are visual only. In Ore Siege, defeats use
a short burst of chunky, colony-colored pixels and a muted ground stain that
fades under living ants over 25 seconds of match time. Both combat and cave-in deaths use splats
instead of X markers. Damage throws a few droplets in the struck colony's
color instead of a white flash. Droplets arc, bounce off rock, and fade as
they settle. They stay within revealed terrain and do not affect combat.
Converted survivors leave no death effect. Ore deliveries send a short
spark toward the fort, and newly captured forts and camps get
one quick ripple in the new owner's color.

Major events have their own original synth cues in the exported audio:
Hero arrival and defeat; Last Stand; truce beginning and ending;
cave and tunnel events; camp and fort captures; and colony eliminations.
Ore races also cue lead changes, raids, and captured rivals. The sounds
follow the edited match frames even when quiet travel speeds up. Ordinary
hits and ore deliveries do not compete with the music. Use `--silent`
for a reel without music or event sounds.


## Ore Siege species events

### Fire Ant Trio: one burst

Regular Ore Siege matches have a 25% seeded chance to attempt a Fire Ant
Trio event; no extra option is needed. Three ants step out of one fort, plant themselves in a fan, then
fire once and retreat. The overlapping flame fans deal one hit per enemy
and stop at cave walls. Their own colony and active truce partners are safe.
The cinematic reveal uses the mid-match cutaway; the burst plays live.

To try it without the seed roll, use `--fire-ant-preview` (or `--invader fire`).
The trio still needs a viable fort and nearby enemies to come out.

```sh
python render_reel.py --mode ore-siege --seed 12180130 \
  --fire-ant-preview --no-flash-flood --output fire-preview.mp4
```

Fire Ant Trio is enabled by default in regular and scheduled Ore Siege
reels. Use `--no-fire-ant` to disable it. Selecting an explicit Bullet Ant or
Acid Spitter showcase suppresses the default Fire Ant roll.

### Acid Spitters: one volley

The impact and pooled acid use a [physics-driven shallow liquid field](docs/acid-fluid.md).

Acid Spitters also roll by default, including in scheduled reels. Five
ants emerge at one fort, plant their feet, and lob five shots across a
100-degree fan before retreating. The pools last 30 in-game seconds. Enemies
inside move at 52% speed and recover between attacks at 50% speed, without taking
acid damage. Cave walls contain the splash. Allies and active truce partners
are unaffected. The cutaway ends before the real launch.

Use `--acid-spitters-preview` (or `--invader acid`) to skip the seed roll.
A suitable fort and nearby targets are still required. Fire and Acid share
one species slot: Fire keeps its existing 25% seeded roll, and Acid rolls
at 25% on the remaining matches (about 19% of all seeds). Use
`--no-acid-spitters` to disable Acid, or `--acid-spitters` for an Acid-only
seeded showcase. Bullet Ant remains opt-in.

```sh
python render_reel.py --mode ore-siege --seed 12180146 \
  --acid-spitters-preview --no-flash-flood --output acid-preview.mp4
```

### Bullet Ant: one shot

Enable `--bullet-ant` to add a seeded chance of a Bullet Ant event.
One giant, colony-colored ant emerges from a fort, charges an arena-wide
five-tile beam, fires once, and retreats underground. It aims at the largest
colony by live ant count (workers and warriors) when it emerges.
If no eligible fort can line up a shot at that colony, it waits rather than
aiming at a smaller colony. The beam eliminates
enemies along its path, spares its own colony and active truce partners, and
leaves a permanent scorch on the cave floor. The anime reveal uses the one
mid-match cutaway slot; the actual shot plays on the battlefield.

Use `--bullet-ant-preview` (or the former `--invader bullet` option) to
bypass the seed roll for a preview. The match must still reach a viable
deployment. Use `--no-event-cutscene` to show only the battlefield action.
The event is not used by default or in scheduled reels.

## Optional Buffer publishing

The [Buffer publisher setup](docs/buffer-publishing.md) explains how to scout
and render Ore Siege clips, run an offline dry run, and opt in to automatic
Instagram Reels and YouTube Shorts twice daily on an Ubuntu/Linux host.

### Ore Siege battle music

The default `--music auto` rotates **March** (the original cave score),
**Overclock** (136 BPM, half-time electro), **Neon Rush** (148 BPM, trance),
and **Trip-Hop** (92 BPM, swung keys and bass) by match seed. Pin a track
with `--music march`, `--music overclock`, `--music neon-rush`, or
`--music trip-hop`.

Seven original genre previews are selectable with `--music rock`,
`--music neoclassical`, `--music jungle`, `--music dnb`,
`--music fault-step`, `--music glass-circuit`, and `--music redline`.
The last three use drum grooves and quiet chords without a lead or bass.
Try `--music variety` to rotate all eleven by seed. The opening motif, victory
fanfare, and cutaway/event sounds are independent of the battle music.

### Ore Siege acceleration

Ore Siege automatically uses the fast engine on Linux x86-64 with CPython
3.12 and NumPy 2. It runs the full optimized engine if the native bridge
is built, and the Numba-only engine otherwise. Other environments and the
Living Bridge experiment use the portable engine by default. First use
compiles the Numba kernels; later processes can reuse the disk cache.

To install the full engine, run this **once** in the same virtual
environment and repo checkout used to render or scout. Linux needs a C
compiler and Python development headers. No optimization flags are needed
after installing:

```bash
python -m pip install setuptools Cython
CC=gcc python build_siege_bridge.py build_ext --inplace
python render_reel.py --mode ore-siege --seed 1820 --hero-event --cave-in-event
```

Use `ANT_SIM_ACCEL=0` to force the reference engine for debugging or
comparison. This does not change reel settings or the seed. On another
platform, `ANT_SIM_ACCEL=1` permits explicit testing with CPython 3.12 and
NumPy 2; the portable engine remains the default until verified there.

Benchmark a full match, including cave and pool setup but not video export.
Use the same command with and without `ANT_SIM_ACCEL=0` for a comparison:

```bash
python benchmark_ore_siege.py --seeds 1820 1830 1952 --repeat 3 --check-state
```

See [the benchmark checkpoints](docs/ore-siege-performance.md) for results.

### Trapped Nest

By default, each completed hostile capture of an occupied Ore Siege site has a
6% chance to trigger a trap instead. Its captors inside the siege ring die,
and the site becomes a permanent ruin: no capture, worker spawns, deliveries,
or defense bonus. Neutral camps and workers cannot trigger a trap. The roll
uses a separate seeded stream. The live blast kicks out a low dust ring,
throws glowing debris, and rises into a brief mushroom-shaped smoke plume.
The effect does not change the trap radius or timing. Use
`--no-trapped-nest` to disable the event.

```sh
python render_reel.py --mode ore-siege --seed 12143018 --theme moss \
  --no-truce --no-flash-flood --output trapped-nest.mp4
```

### Event cutscenes

Ore Siege reels can insert **one four-second cutaway** for a real flood,
cave-in, Hero arrival, Last Stand, or Trapped Nest that earns a camera
close-up. If none qualifies, the match continues without a cutaway. Pick a
Color still opens the reel, and the flag-raising victory ending remains
separate. No simulation time is advanced during a cutaway, and the real
event resumes on its original playback frame.

The `--flood-cutscene`, `--cave-in-cutscene`, `--hero-cutscene`, and
`--last-stand-cutscene` preview flags prioritize a requested eligible
scene. Use `--no-event-cutscene` only for an explicit comparison export;
it leaves the actual game events enabled.

```sh
python render_reel.py --mode ore-siege --seed 12143007 --theme moss \
  --hero-cutscene --output last-guard.mp4
```
