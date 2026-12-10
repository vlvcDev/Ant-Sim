"""Pixel-snapped event lighting on the cave lips facing the light."""
from functools import lru_cache
from math import ceil, hypot

import pygame as pg

from reel_timing import FPS

GOLD = (202, 143, 60)
EMBER = (221, 121, 51)
HERO_FRAMES = 6 * FPS // 5
FALL_FRAMES = 4 * FPS // 5
HERO_RADIUS = 15
FALL_RADIUS = 17
FACE_TONES = (1., .81, .30, .30, .10)
DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))


def fall_light(age):
    if not 0 <= age < FALL_FRAMES:
        return 0.
    return (1 - max(0, age-3)/(FALL_FRAMES-3)) ** 1.5


def clear_path(cave, start, end, rubble=()):
    """Trace to the open side of a rock face, not through a solid wall."""
    ax, ay = start
    bx, by = end
    steps = max(1, ceil(hypot(bx-ax, by-ay)*4))

    def solid(x, y):
        return cave[y][x] and (x, y) not in rubble

    px, py = int(ax), int(ay)
    for i in range(steps+1):
        x, y = int(ax+(bx-ax)*i/steps), int(ay+(by-ay)*i/steps)
        if solid(x, y) or (x != px and y != py and solid(px, y) and solid(x, py)):
            return False
        px, py = x, y
    return True


def facing_edges(cave, source, radius, rubble=()):
    """Map exposed wall lips to distance and how directly they face the light."""
    sx, sy = source
    height, width = len(cave), len(cave[0])
    for y in range(max(0, int(sy-radius)), min(height, ceil(sy+radius))):
        for x in range(max(0, int(sx-radius)), min(width, ceil(sx+radius))):
            if not cave[y][x]:
                continue
            for axis, (dx, dy) in enumerate(DIRECTIONS):
                nx, ny = x+dx, y+dy
                if not (0 <= nx < width and 0 <= ny < height) or cave[ny][nx]:
                    continue
                vx, vy = sx-(x+.5+dx*.5), sy-(y+.5+dy*.5)
                distance = hypot(vx, vy)
                if distance >= radius:
                    continue
                facing = (vx*dx+vy*dy)/max(.15, distance)
                # Aim just outside the lip, rather than the center of its
                # neighboring tile: a corner can hide the lip but not that center.
                out = x+.5+dx*.53, y+.5+dy*.53
                if facing <= 0 or not clear_path(cave, source, out, rubble):
                    continue
                falloff = (1-distance/radius)**1.05
                yield x, y, axis, distance, falloff*(.28+.72*facing**.75)


@lru_cache(maxsize=144)
def edge_texture(cell, axis, tint, level):
    # Two crisp rim pixels, then a darker step back into rock. This changes
    # the wall silhouette in a flash without painting over the stone grain.
    depth = min(cell, len(FACE_TONES))
    side = axis >= 2
    tile = pg.Surface((depth, cell) if side else (cell, depth))
    for i, scale in enumerate(FACE_TONES[:depth]):
        pos = depth-1-i if axis % 2 else i
        color = tuple(round(c*scale*level/8) for c in tint)
        tile.fill(color, (pos, 0, 1, cell) if side else (0, pos, cell, 1))
    return tile


class EventLight:
    def __init__(self, cell):
        self.cell = cell
        self.faces = {}
        self.fall_tick = None

    def draw(self, surface, race, collapse, collapse_center, *, visible=None):
        """Draw behind ants/HUD. A separate fog layer may supply tile visibility."""
        tick = race.tick
        # A collapse changes wall topology. Don't reuse the Hero's old face list.
        fall_tick = collapse.fell_at if collapse is not None else None
        if self.fall_tick != fall_tick:
            self.faces.clear()
            self.fall_tick = fall_tick
        if race.hero_arrival:
            when, _, fort, *_ = race.hero_arrival
            age = tick-when
            if 0 <= age < HERO_FRAMES:
                self._cast(surface, race.cave, ("hero", when), race.forts[fort].center,
                           HERO_RADIUS, GOLD, age, visible=visible)
        if fall_tick is not None:
            age = tick-fall_tick
            if fall_light(age):
                self._cast(surface, race.cave, ("fall", fall_tick), collapse_center,
                           FALL_RADIUS, EMBER, age, rubble=frozenset(collapse.cells), visible=visible)

    def _cast(self, surface, cave, key, source, radius, tint, age, *, rubble=(), visible=None):
        if key not in self.faces:
            self.faces[key] = tuple(facing_edges(cave, source, radius, rubble))
        cell = self.cell
        depth = min(cell, len(FACE_TONES))
        for x, y, axis, distance, power in self.faces[key]:
            dx, dy = DIRECTIONS[axis]
            # Revealing the near side of a rock tile must not expose its far side.
            if visible is not None and not (visible(x, y) and visible(x+dx, y+dy)):
                continue
            if key[0] == "hero":
                # Gold runs outward along the faces, then dies away.
                dt = age-distance*.9
                energy = 0 if dt < 0 else min(1, (dt+1)/4)*max(0, 1-dt/(HERO_FRAMES*.8))
            else:
                energy = fall_light(age)
            level = min(8, round(14*energy*power))
            if level:
                pos = (x*cell+(cell-depth if axis==3 else 0),
                       y*cell+(cell-depth if axis==1 else 0))
                surface.blit(edge_texture(cell, axis, tint, level), pos,
                             special_flags=pg.BLEND_RGB_ADD)
