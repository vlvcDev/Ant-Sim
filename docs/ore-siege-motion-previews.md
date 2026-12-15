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
