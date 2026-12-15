# Ore Siege cave layouts

A standard Ore Siege reel selects one of Classic, Grand Caverns, Broken Ring
or Cavern Chain using a separate, deterministic seed roll. Buffer's scout
uses the same selection as export. This doesn't change other game modes.
An explicit fortress layout keeps the original cave generator.

Use `--cave-layout classic` to rerender a pre-rotation match with its original
geometry; use `grand-caverns`, `broken-ring`, or `cavern-chain` to pin a new one.
The tighter Anthill preview is opt-in and is not yet in the default rotation:

```sh
python render_reel.py --mode ore-siege --seed 12154007 --theme moss \
  --cave-layout anthill --output anthill.mp4
```

Anthill uses small rooms and winding passages around four to five tiles wide,
with two outer routes and a central connection. Combat and economy rules are the
same as for the other layouts. The generator checks that all forts and camps
are reachable. The exporter still rejects matches that exceed its time limit.
