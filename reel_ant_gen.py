"""Stable, renderer-only traits for a colony's shared stacked-sprite rig."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2s
from unicodedata import normalize


@dataclass(frozen=True)
class AntLook:
    abdomen_length: float
    abdomen_width: float
    antenna_length: float
    antenna_flare: float
    mandible: float
    marking: int
    trim: int


@lru_cache(maxsize=512)
def _roll(name: str) -> AntLook:
    # Versioned digest rather than Python's process-salted hash or game RNG.
    a, b, c, d, e, f, g = blake2s(
        name.encode("utf-8"), person=b"AntRigV1", digest_size=7
    ).digest()
    return AntLook(
        abdomen_length=(.88, 1., 1.13, 1.20)[a % 4],
        abdomen_width=(.86, 1., 1.15)[b % 3],
        antenna_length=(.78, 1., 1.21)[c % 3],
        antenna_flare=(.81, 1., 1.21)[d % 3],
        mandible=(.85, 1., 1.22)[e % 3],
        marking=f % 6,
        trim=g % 3,
    )


def ant_look(colony_name: str) -> AntLook:
    """Seed from the full displayed name, not callsign, color, slot or match."""
    name = " ".join(normalize("NFKC", colony_name).casefold().split())
    return _roll(name)


# Shapes in shell coordinates, then projected with the abdomen (not decals
# pasted on the rendered sprite). Kept chunky enough for gameplay close-ups.
SHELL_MARKS = (
    ((-8.95, -1.9), (-7.75, -2.3), (-7.25, 0.), (-7.75, 2.3), (-8.95, 1.9), (-8.4, 0.)),
    ((-9.65, 0.), (-8.25, -1.8), (-6.25, -.96), (-4.9, 0.), (-6.25, .96), (-8.25, 1.8)),
    ((-8.65, -1.78), (-6.75, -2.4), (-6.05, -1.18), (-7.55, -.32), (-8.65, -.9)),
    ((-8.9, -.9), (-6.65, -1.52), (-5.15, -1.25), (-5.15, 1.25), (-6.65, 1.52), (-8.9, .9)),
    ((-9.25, 0.), (-7.65, -2.08), (-6.86, -1.75), (-7.55, 0.), (-6.86, 1.75), (-7.65, 2.08)),
    ((-9.61, -.42), (-8.55, -1.84), (-7.75, -1.92), (-7.75, 1.92), (-8.55, 1.84), (-9.61, .42)),
)
