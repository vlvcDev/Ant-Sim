# Ore Siege cave layouts

A standard Ore Siege reel selects Classic, Grand Caverns, Broken Ring,
Cavern Chain, or Anthill by seed. One fifth of seeds select Anthill; the
rest retain their previous layout. Buffer's scout
uses the same selection as export. This doesn't change other game modes.
An explicit fortress layout keeps the original cave generator.

Use `--cave-layout classic` to rerender a pre-rotation match with its original
geometry; use `grand-caverns`, `broken-ring`, `cavern-chain`, or `anthill` to
pin one of those layouts. Fault Lines has staggered breaks in diagonal
shelves and smaller outcrops in the open lanes. It stays out of the rotation:

```sh
python render_reel.py --mode ore-siege --seed 12154007 --theme moss \
  --cave-layout fault-lines --output fault-lines.mp4
```

Anthill uses small rooms and winding passages around four to five tiles wide,
with two outer routes and a central connection. Combat and economy rules are the
same as for the other layouts. The generator checks that all forts and camps
are reachable. The exporter still rejects matches that exceed its time limit.
