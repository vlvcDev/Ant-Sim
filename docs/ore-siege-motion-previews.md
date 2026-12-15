# Ore Siege motion previews

Both render experiments are off by default. They do not add camera shots, cutaways
or simulation rules.

- `--foreground-parallax` adds a near rock cheek to the existing ore-follow shot.
  It selects connected wall tiles from the real cave and offsets them slightly
  faster than the camera. The result feathers out before the center of the frame
  and fades if the followed ant approaches it. The wide view remains unchanged.
- `--hero-strike-animation` uses recorded Hero attack ticks to brace the front
  legs, reach on contact, and settle into the normal pose. The Hero's position,
  hit timing, damage and camera are unchanged. It only affects the layered sprite
  when the Hero is already in a close-up.

```sh
python render_reel.py --mode ore-siege --seed 12143002 --theme moss \
  --cave-layout anthill --foreground-parallax --output foreground.mp4
python render_reel.py --mode ore-siege --seed 12154007 --theme moss \
  --cave-layout classic --hero-cutscene --hero-strike-animation --output hero.mp4
```

For matched controls, remove only `--foreground-parallax` or
`--hero-strike-animation`. The preview runs use the normal camera timeline.
