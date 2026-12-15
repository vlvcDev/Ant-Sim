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

## Directional pond wakes preview

`--directional-pond-wakes` changes only the visual water response. Moving ants
leave an open bright crest paired with a dark trough and a softer second
ripple, oriented opposite travel. Separate patches can ripple at once, with
per-ant and local spacing to avoid a white mass. Wake pixels stop
at the shore and fog, and motion and simulation are unchanged. This preview
flag is off by default.

Directional wakes also have a short split head that follows the ant's movement
before it spreads into the detached crescents. `--pond-ant-reflections` separately
enables a faint, compressed mirror of the existing ant sprites in pond close-ups.
The reflection is drawn below the ants and clipped to explored water. It does
not appear in overhead shots, and neither pond preview changes gameplay.
