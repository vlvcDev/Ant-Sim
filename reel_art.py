"""Pixel cave art, race HUD, and opening and result cards."""

import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pygame as pg

from reel_race import HEIGHT, TEAMS, WIDTH

SIZE = 540, 960
CELL = 8
FIELD = pg.Rect(32, 194, WIDTH * CELL, HEIGHT * CELL)
MIDDLE = FIELD.centerx
INK = (11, 16, 31)
PANEL = (18, 26, 45)
RIM = (50, 67, 98)
WHITE = (243, 246, 255)
MUTED = (152, 174, 205)
ORE = (102, 247, 174)
ORE_LIGHT = (226, 255, 208)


def mix(a, b, amount):
    return tuple(round(x + (y - x) * amount) for x, y in zip(a, b))


@lru_cache(maxsize=None)
def font(size, face):
    families = {
        "heavy": ("lato/Lato-Heavy.ttf", "dejavusans"),
        "normal": ("lato/Lato-Regular.ttf", "dejavusans"),
        "mono": ("dejavu/DejaVuSansMono-Bold.ttf", "dejavusansmono"),
    }
    file, fallback = families[face]
    path = Path("/usr/share/fonts/truetype", file)
    if path.is_file():
        return pg.font.Font(str(path), size)
    return pg.font.SysFont(fallback, size, bold=face != "normal")


@lru_cache(maxsize=512)
def label(value, size, color, face):
    return font(size, face).render(str(value), True, color)


def text(s, value, x, y, size, color=WHITE, face="heavy", align="left"):
    img = label(value, size, color, face)
    if align == "center":
        x -= img.get_width() // 2
    elif align == "right":
        x -= img.get_width()
    s.blit(img, (x, y))


def panel(s, rect, stroke=RIM, bg=PANEL, radius=12):
    pg.draw.rect(s, bg, rect, border_radius=radius)
    pg.draw.rect(s, stroke, rect, width=1, border_radius=radius)


def gem(s, x, y, scale=2, color=ORE):
    def points(coords):
        return [(x + a * scale, y + b * scale) for a, b in coords]

    pg.draw.polygon(s, mix(INK, color, .65),
                    points([(-3, 0), (-3, -3), (0, -6), (3, -3), (3, 0), (0, 3)]))
    pg.draw.polygon(s, color, points([(-3, -3), (0, -6), (1, -2), (0, 3), (-1, 0)]))
    pg.draw.polygon(s, mix(color, WHITE, .65),
                    points([(-3, -3), (0, -6), (1, -2), (-1, -1)]))


def nest_icon(s, x, y, color, k=3):
    for row, (offset, length) in enumerate([(2, 5), (1, 7), (1, 7), (0, 9), (0, 9)]):
        pg.draw.rect(s, mix(INK, color, 1 - row * .10),
                     (x + offset * k, y + row * k, length * k, k))
    pg.draw.rect(s, INK, (x + 3 * k, y + 3 * k, 3 * k, 2 * k))
    pg.draw.rect(s, WHITE, (x + 3 * k, y + k, 2 * k, k))


class Art:
    def __init__(self, race, seed):
        self.terrain = pg.Surface(FIELD.size).convert()
        rng = random.Random(seed)
        rock, floor = (40, 54, 77), (15, 28, 44)
        for y, row in enumerate(race.cave):
            for x, tile in enumerate(row):
                xx, yy = x * CELL, y * CELL
                color = mix(INK, rock if tile == 1 else floor, rng.uniform(.67, 1))
                self.terrain.fill(color, (xx, yy, CELL, CELL))
                if tile == 1 and y and race.cave[y - 1][x] != 1:
                    self.terrain.fill(mix(color, MUTED, .19), (xx, yy, CELL, 1))
                if rng.random() < (.22 if tile == 1 else .10):
                    self.terrain.fill(mix(color, MUTED, rng.uniform(.08, .22)),
                                      (xx + rng.randrange(6), yy + rng.randrange(7), 2, 1))
        self.base = pg.Surface(SIZE).convert()
        for y in range(SIZE[1]):
            shade = mix((22, 31, 56), INK, min(y / 700, 1))
            self.base.fill(shade, (0, y, SIZE[0], 1))
        self.flecks = [(rng.randrange(33, 467), rng.randrange(110, 800),
                        rng.randrange(2, 5), rng.randrange(110)) for _ in range(96)]
        self.trail_grid = pg.Surface((WIDTH, HEIGHT)).convert()
        self.trail_pixels = pg.Surface(FIELD.size).convert()
        self.darkener = pg.Surface(SIZE).convert()
        self.darkener.fill((4, 7, 16))
        self.darkener.set_alpha(177)

    def cave(self, s, race, tick):
        panel(s, FIELD.inflate(8, 8), stroke=(74, 98, 134), radius=4)
        s.blit(self.terrain, FIELD)
        trails = np.zeros((WIDTH, HEIGHT, 3), dtype=np.float32)
        for grid, (_, color) in zip(race.maps, TEAMS):
            strength = np.minimum(grid.T / 155, 1) * .49
            trails += strength[..., None] * np.array(color, dtype=np.float32)
        pg.surfarray.blit_array(self.trail_grid, np.minimum(trails, 255).astype(np.uint8))
        pg.transform.scale(self.trail_grid, FIELD.size, self.trail_pixels)
        s.blit(self.trail_pixels, FIELD, special_flags=pg.BLEND_RGB_ADD)

        for deposit in race.food:
            x, y = deposit["position"]
            x, y = FIELD.x + x * CELL + 2, FIELD.y + y * CELL + 2
            size = deposit["size"] * CELL
            remaining = deposit["value"] / deposit["initial"]
            pg.draw.rect(s, (23, 60, 62), (x - 1, y - 1, size - 2, size - 2))
            pg.draw.rect(s, (53, 105, 99), (x - 1, y - 1, size - 2, size - 2), 1)
            for j, (ox, oy, scale) in enumerate([(5, 10, 1), (11, 7, 1), (11, 16, 1), (4, 17, 1)]):
                if j < math.ceil(remaining * (4 if size >= 24 else 2)):
                    gem(s, x + ox, y + oy, scale)
            if (tick + x + y) % 53 < 6 and remaining > .5:
                pg.draw.line(s, ORE_LIGHT, (x + 7, y + 1), (x + 12, y + 1))

        for nest in race.nests:
            x, y = nest["position"]
            x, y = FIELD.x + x * CELL, FIELD.y + y * CELL
            c = nest["color"]
            pg.draw.rect(s, mix(INK, c, .3), (x - 2, y - 2, 28, 28))
            pg.draw.rect(s, mix(INK, c, .8), (x - 2, y - 2, 28, 28), 1)
            nest_icon(s, x + 3, y + 7, c, 2)
            pulse = race.pulses[nest["id"]]
            if pulse > 0:
                span = (14 - pulse) // 2
                pg.draw.rect(s, mix(RIM, c, pulse / 14),
                             (x - 3 - span, y - 3 - span, 30 + 2 * span, 30 + 2 * span), 1)

        old_clip = s.get_clip()
        s.set_clip(FIELD)
        for ant in race.ants:
            x, y = FIELD.x + int(ant.x * CELL), FIELD.y + int(ant.y * CELL)
            color = ant.colony["color"]
            pg.draw.rect(s, (4, 11, 22), (x - 3, y - 3, 9, 8))
            pg.draw.rect(s, color, (x - 2, y - 1, 7, 3))
            pg.draw.rect(s, mix(color, WHITE, .55), (x, y - 2, 2, 5))
            if ant.has_resource:
                s.fill(ORE_LIGHT, (x + 3, y - 2, 3, 3))
        s.set_clip(old_clip)

    def hud(self, s, race, elapsed, seconds):
        gem(s, 43, 71, 2)
        text(s, "ANT ARENA", 60, 52, 28)
        text(s, "FOOD RACE", 462, 62, 15, MUTED, "mono", "right")
        leaders = race.leaders() if any(race.scores) else ()
        for i, (name, color) in enumerate(TEAMS):
            x = FIELD.x + i * 110
            current = i in leaders
            panel(s, (x, 104, 102, 69), stroke=color if current else RIM,
                  bg=mix(PANEL, color, .10) if current else PANEL, radius=8)
            pg.draw.rect(s, color, (x + 10, 117, 8, 8))
            text(s, name, x + 23, 112, 13, color, "mono")
            text(s, race.scores[i], x + 10, 131, 27)
            if current:
                text(s, "•", x + 84, 136, 16, color)
        fraction = max(0, 1 - elapsed / seconds)
        pg.draw.rect(s, PANEL, (32, 770, FIELD.width, 5), border_radius=2)
        pg.draw.rect(s, ORE if fraction > .24 else TEAMS[1][1],
                     (32, 770, round(FIELD.width * fraction), 5), border_radius=2)
        text(s, f"00:{math.ceil(seconds * fraction):02d}", 462, 787, 21, WHITE, "mono", "right")
        event = race.event
        if event and race.tick - event[0] < 50:
            _, action, team = event
            name, color = TEAMS[team]
            text(s, f"{name}  {action}", 32, 790, 15, color, "mono")
        else:
            text(s, "MOST FOOD BROUGHT HOME WINS", 32, 790, 14, MUTED, "mono")

    def opening(self, s, tick):
        s.blit(self.darkener, (0, 0))
        box = pg.Rect(32, 238, 432, 453)
        panel(s, box, (76, 99, 143), (14, 21, 40), 20)
        text(s, "ANT ARENA  /  FOOD RACE", MIDDLE, 264, 15, ORE, "mono", "center")
        text(s, "PICK A", MIDDLE, 296, 55, WHITE, "heavy", "center")
        text(s, "COLOR", MIDDLE, 352, 66, WHITE, "heavy", "center")
        for i, (name, color) in enumerate(TEAMS):
            x = 53 + (i % 2) * 207
            y = 454 + (i // 2) * 63
            strength = .14 + .035 * math.sin(tick / 8 + i * 1.5)
            panel(s, (x, y, 185, 50), color, mix(PANEL, color, strength), 9)
            nest_icon(s, x + 14, y + 17, color, 3)
            text(s, name, x + 55, y + 13, 20, color, "mono")
        text(s, f"RACE STARTS IN  {3 - tick // 30}", MIDDLE, 605, 18, WHITE, "mono", "center")
        for i in range(3):
            pg.draw.rect(s, ORE if i <= tick // 30 else RIM,
                         (MIDDLE - 44 + i * 32, 647, 24, 4), border_radius=2)

    def result(self, s, race, tick):
        s.blit(self.darkener, (0, 0))
        leading = race.leaders()
        color = TEAMS[leading[0]][1] if len(leading) == 1 else ORE
        winner = TEAMS[leading[0]][0] if len(leading) == 1 else "TIE GAME"
        box = pg.Rect(32, 248, 432, 443)
        for x, y, size, drift in self.flecks:
            pos = (x, 164 + (y + 2 * tick + drift) % 588, size, size)
            pg.draw.rect(s, mix(color, TEAMS[drift % 4][1], .65), pos)
        panel(s, box, color, (14, 21, 40), 20)
        gem(s, MIDDLE, 313, 4, color)
        text(s, "FINAL RESULTS", MIDDLE, 342, 16, MUTED, "mono", "center")
        text(s, winner, MIDDLE, 366, 62, color, "heavy", "center")
        if len(leading) == 1:
            text(s, "WINS THE FOOD RACE", MIDDLE, 436, 22, WHITE, "heavy", "center")
        else:
            names = " / ".join(TEAMS[i][0] for i in leading)
            text(s, names, MIDDLE, 438, 15, WHITE, "mono", "center")
        ranking = sorted(range(len(TEAMS)), key=lambda i: (-race.scores[i], i))
        for row, i in enumerate(ranking):
            name, team_color = TEAMS[i]
            y = 490 + row * 32
            pg.draw.rect(s, team_color, (72, y + 8, 9, 9))
            text(s, name, 97, y, 18, team_color, "mono")
            text(s, race.scores[i], 424, y - 1, 22, WHITE, "heavy", "right")
        text(s, "DID YOUR COLOR WIN?", MIDDLE, 647, 16, MUTED, "mono", "center")
