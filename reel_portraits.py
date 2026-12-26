"""Load editable SVG portraits in each episode's colony palette."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import pygame

from reel_ant_sprites import layered_sprite

PORTRAIT_DIR = Path(__file__).resolve().parent / "assets" / "portraits"
PORTRAITS = ("forager", "major", "runner", "digger")


def _hex(color):
    return "#{:02x}{:02x}{:02x}".format(*color)


@lru_cache(maxsize=len(PORTRAITS))
def _source(index):
    path = PORTRAIT_DIR / f"{PORTRAITS[index]}.svg"
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=80)
def ant_portrait(index, color):
    """Tint and rasterize once per geometry/color pair using Pygame's SVG loader."""
    shadow = tuple(round(.53 * c + .47 * ink) for c, ink in zip(color, (16, 22, 37)))
    light = tuple(round(.60 * c + .40 * paper) for c, paper in zip(color, (255, 243, 211)))
    svg = (_source(index)
           .replace("#dc9d54", "BODY_PALETTE")
           .replace("#805337", "SHADOW_PALETTE")
           .replace("#f7cf93", "LIGHT_PALETTE")
           .replace("BODY_PALETTE", _hex(color))
           .replace("SHADOW_PALETTE", _hex(shadow))
           .replace("LIGHT_PALETTE", _hex(light)))
    return pygame.image.load(BytesIO(svg.encode("utf-8")), "portrait.svg")


# Authored poses. The nearest-neighbor 2x keeps the same sharp pixels as the
# cave, while the rig's 4x internal grid gives the large shells clean edges.
INTRO_POSES = (("worker",20),("warrior",16),("warrior",21),("worker",15))
FEELER_POSES = (0., .45, .83, .45, 0., -.45, -.83, -.45)


@lru_cache(maxsize=128)
def layered_portrait(index, color, pose, *, look=None):
    role, facing = INTRO_POSES[index]
    # Anchor every portrait on the thorax, so moving antennae never resize
    # the ant or jitter its placement relative to the label.
    small = layered_sprite(color, role, facing, -1, density=4, pitch=.82,
                           feelers=FEELER_POSES[pose], look=look)
    tile = pygame.transform.scale_by(small,2)
    portrait = pygame.Surface((168,175),pygame.SRCALPHA)
    portrait.blit(tile,tile.get_rect(center=(84+(0,0,-6,6)[index],99)))
    return portrait
