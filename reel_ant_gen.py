"""Stable, renderer-only traits for a colony's shared stacked-sprite rig."""
from dataclasses import dataclass, replace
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
    jaw_style: int
    hat: str | None = None
    hat_variant: int = 0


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
        # Roll separately so the colony keeps its original cosmetic traits.
        jaw_style=blake2s(name.encode("utf-8"), person=b"AntJawV1",
                          digest_size=1).digest()[0] % len(JAW_PROFILES),
    )


@lru_cache(maxsize=512)
def _hatted(name: str) -> AntLook:
    from reel_hat_traits import colony_hat, colony_hat_variant
    return replace(_roll(name), hat=colony_hat(name), hat_variant=colony_hat_variant(name))


def ant_look(colony_name: str, *, hats=None) -> AntLook:
    """Seed from the full displayed name, not callsign, color, slot or match."""
    name = " ".join(normalize("NFKC", colony_name).casefold().split())
    if hats is None:
        from reel_hat_traits import colony_wears_hat
        hats = colony_wears_hat(name)
    return _hatted(name) if hats else _roll(name)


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


# Mirrored pairs in head-local coordinates. Each shape includes a solid root
# under the face and an open central bite; no extra limbs or screen stickers.
JAW_NAMES = ("Cleaver", "Sickle", "Trap-jaw", "Sawtooth", "Broad pincer")
JAW_PROFILES = (
    ((7.,.70),(8.2,2.7),(11.,2.8),(11.,1.05),(9.55,1.35),(8.9,.63)),
    ((7.,.68),(8.6,2.35),(11.1,2.65),(12.1,1.55),(11.9,.3),
     (10.85,1.40),(9.15,1.53),(8.4,.67)),
    ((7.,.72),(8.2,1.9),(12.25,2.25),(13.,1.15),(11.75,1.15),
     (9.6,.98),(8.,.50)),
    ((7.,.69),(8.55,2.55),(11.15,2.82),(12.3,1.45),(11.2,.69),
     (10.92,1.44),(10.,.78),(9.76,1.48),(8.8,.65)),
    ((7.,.72),(8.65,3.22),(10.4,3.6),(11.6,2.55),(11.55,.63),
     (10.6,1.66),(9.3,1.74),(8.45,.64)),
)
