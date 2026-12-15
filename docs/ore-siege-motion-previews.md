# Ore Siege Hero motion preview

`--hero-strike-animation` is off by default. It uses recorded Hero attack ticks
to brace the front legs and pull the upper body back, then drive the body and
head forward on contact before settling. It only affects the layered sprite
in existing close-ups. Hero position, hit timing, damage and camera are unchanged.

```sh
python render_reel.py --mode ore-siege --seed 12154007 --theme moss \
  --cave-layout classic --hero-cutscene --hero-strike-animation --output hero.mp4
```

For a matched control, omit `--hero-strike-animation`.
