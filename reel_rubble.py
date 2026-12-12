"""Deterministic, cosmetic cave-in rubble. Does not alter the cave or ants."""
from dataclasses import dataclass
from math import ceil, cos, floor, hypot, pi, sin
from random import Random

import pygame as pg

from reel_event_light import fall_light
from reel_motion import pose_at
from reel_timing import FPS

MAX_CHUNKS = 20
FLIGHT_TICKS = 4 * FPS // 3


def mix(a, b, f):
    return tuple(round(x+(y-x)*f) for x, y in zip(a, b))


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    lift: float


@dataclass(frozen=True)
class Chunk:
    radius: int
    phase: int
    track: tuple[Pose, ...]


def trajectory(x, y, lift, vx, vy, vz, passable, cell):
    """A heavy first impact and one smaller hop; ground travel slides to a stop."""
    poses = []
    bounced = grounded = False
    for _ in range(FLIGHT_TICKS):
        poses.append(Pose(x, y, lift))
        steps = max(1, ceil(max(abs(vx), abs(vy))/(cell/4)))
        for _ in range(steps):
            nx = x + vx/steps
            if passable(nx, y):
                x = nx
            else:
                vx *= -.46
            ny = y + vy/steps
            if passable(x, ny):
                y = ny
            else:
                vy *= -.46
        if grounded:
            vx, vy = vx*.74, vy*.74
            if hypot(vx, vy) < .18:
                break
        else:
            vz -= 1.05
            lift += vz
            if lift <= 0:
                lift = 0.
                vx, vy = vx*.66, vy*.66
                if not bounced:
                    vz = max(1.5, -vz*.32)
                    bounced = True
                else:
                    grounded = True
    poses.append(Pose(x, y, 0.))
    return tuple(poses)


def make_rubble(cave, cells, seed, cell):
    if not cells:
        return ()
    cells = tuple(sorted(cells))
    footprint = frozenset(cells)
    rng = Random(f"ore-siege/rubble/v1/{seed}/{cells}")
    width, height = len(cave[0]), len(cave)
    cx = sum(x+.5 for x, _ in cells)/len(cells)
    cy = sum(y+.5 for _, y in cells)/len(cells)

    def passable(px, py):
        x, y = floor(px/cell), floor(py/cell)
        return (0 <= x < width and 0 <= y < height and
                (not cave[y][x] or (x, y) in footprint))

    chunks = []
    order = list(cells)
    rng.shuffle(order)
    count = min(MAX_CHUNKS, 7+len(order))
    for i in range(count):
        tx, ty = order[i%len(order)]
        x, y = tx+rng.uniform(.23,.77), ty+rng.uniform(.23,.77)
        dx, dy = x-cx, y-cy
        distance = hypot(dx, dy)
        if distance < .25:
            angle = rng.random()*2*pi
            dx, dy, distance = cos(angle), sin(angle), 1.
        pace = rng.uniform(.27,.53)*cell
        vx, vy = dx/distance*pace, dy/distance*pace
        track = trajectory(x*cell, y*cell, rng.uniform(.9,1.75)*cell,
                           vx, vy, rng.uniform(.30,.53)*cell, passable, cell)
        chunks.append(Chunk(rng.randint(3, 7), rng.randrange(2), track))
    return tuple(chunks)


def draw_rubble(surface, chunks, age, palette, cell, *, lit=False, visible=None):
    if age < 0:
        return
    flash = fall_light(age) if lit else 0.
    for chunk in chunks:
        pose = pose_at(chunk.track, age)
        if visible is not None and not visible(floor(pose.x/cell), floor(pose.y/cell)):
            continue
        settle = min(1., max(0., (age-len(chunk.track)+1)/8))
        x, floor_y = round(pose.x), round(pose.y)
        y = floor_y-round(pose.lift)
        r = chunk.radius
        pg.draw.ellipse(surface, mix(palette.floor, palette.shadow, .75),
                        (x-r, floor_y-2, 2*r, 4))
        if settle:
            r -= round(settle*(1 if r < 5 else 2))
        turn = chunk.phase if settle else (chunk.phase + age//4) % 2
        top = -r if turn else -r+1
        shape = ((x-r, y+1), (x-r+2, y+top), (x+1, y+top),
                 (x+r, y-1), (x+r-1, y+r-2), (x-1, y+r-1))
        stone = mix(palette.rock, palette.edge, .46-.28*settle)
        stone = mix(stone, (255, 195, 126), .46*flash)
        rim = mix(stone, palette.edge, .48-.32*settle)
        pg.draw.polygon(surface, palette.shadow, shape)
        pg.draw.polygon(surface, stone, (shape[0], shape[1], shape[2], shape[3],
                                         (x+1,y+1), shape[5]))
        pg.draw.lines(surface, rim, False, shape[1:4])
