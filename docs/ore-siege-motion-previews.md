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

## Optional effects in review

- `--hero-foot-dust`: a short, grounded spray from the Hero's feet on selected
  real strike ticks in close-ups, with cooldown to avoid visual clutter.
- `--flood-wet-floor`: swept floor darkens as the crest drains and dries unevenly
  over several seconds. Drawn below the fog, pools, and ants; no gameplay changes.
  Use alongside `--flash-flood` to preview on a seed with a valid spillway.

Neither flag is on by default.
