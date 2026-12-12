"""Seeded Reel arena plans, independent of the race's movement RNG."""

from random import Random

WIDTH, HEIGHT = 54, 96
LAYOUTS = ("scatter", "pockets", "motherlode")
CENTER = WIDTH // 2, HEIGHT // 2


def make_layout(seed, mode="auto"):
    rng = Random(f"ant-arena/layout/v2/{seed}")
    # Consume the same choice for explicit and auto mode so a shortlist can
    # be replayed with the resolved layout without changing any positions.
    sampled_mode = rng.choice(LAYOUTS)
    if mode == "auto":
        mode = sampled_mode
    elif mode not in LAYOUTS:
        raise ValueError(f"Unknown arena layout: {mode!r}")
    cx, cy = CENTER

    if mode == "motherlode":
        # Rotate between diagonal and compass starts. Keep comparable distances
        # to the center, with seeds giving slightly different approaches.
        variants = (
            ((-9, -9), (9, -9), (-9, 9), (9, 9)),
            ((0, -12), (-12, 0), (12, 0), (0, 12)),
        )
        nests = [(cx + dx - 1 + rng.randint(-1, 1), cy + dy - 1 + rng.randint(-1, 1))
                 for dx, dy in rng.choice(variants)]
        deposits = [(cx - 4, cy - 4, 8, 240)]
    else:
        # Sample one nest in each sector. Then shuffle identity at the sites.
        nests = [(rng.randint(xlo, xhi), rng.randint(ylo, yhi))
                 for xlo, xhi in ((7, 19), (32, 43))
                 for ylo, yhi in ((19, 36), (57, 77))]
        if mode == "scatter":
            deposits = [(x + rng.randint(3, 6) * (1 if x < cx else -1),
                         y + rng.randint(-2, 2), 2, rng.randint(28, 42))
                        for x, y in nests]
            deposits += [(rng.randrange(8, WIDTH - 9), rng.randrange(24, HEIGHT - 16),
                          rng.choice((2, 3)), rng.randint(24, 56)) for _ in range(rng.randint(5, 10))]
        else:
            deposits = [(rng.randint(19, 30), y + rng.randint(-4, 4), 4, rng.randint(65, 85))
                        for y in (34, 63)]
            deposits += [(x, y + rng.randint(-3, 3), 2, rng.randint(18, 32))
                         for x in (10, 39) for y in (38, 58)]
    rng.shuffle(nests)
    return mode, nests, deposits
