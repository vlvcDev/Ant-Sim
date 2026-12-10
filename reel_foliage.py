"""Seeded cave growth painted into the terrain, never the simulation."""
from dataclasses import dataclass
from math import hypot
from random import Random

import pygame as pg

from reel_pool import NEIGHBORS, mix


@dataclass(frozen=True)
class Growth:
    kind: str
    tile: tuple[int, int]
    toward: tuple[int, int]


def growth_sites(cave, forts, food, pools, feature, seed):
    """Follow wall lips and dry banks, leaving gaps between clusters."""
    rng = Random(f"ore-siege/foliage/v1/{seed}")
    wet = {p for pool in pools for p in pool.cells}
    ore = {(x, y) for v in food for x in range(v["position"][0], v["position"][0] + v["size"])
           for y in range(v["position"][1], v["position"][1] + v["size"])}
    height, width = len(cave), len(cave[0])

    def clear(p):
        x, y = p
        return (p not in wet and p not in ore and
                all(hypot(x+.5-f.center[0], y+.5-f.center[1]) > f.radius+.6 for f in forts))

    lips = []
    for y in range(17, height - 2):
        for x in range(2, width - 2):
            if not cave[y][x] or not clear((x, y)):
                continue
            for dx, dy in NEIGHBORS:
                floor = (x + dx, y + dy)
                if not cave[floor[1]][floor[0]] and clear(floor):
                    lips.append(((x, y), (dx, dy), floor))

    def distance(a, b):
        return hypot(a[0] - b[0], a[1] - b[1])

    chosen = []
    occupied = set()
    # A few focal patches, not a continuous trim along every corridor.
    home = [f.center for f in forts if f.home]
    water = [pool.center for pool in pools]
    targets = []
    if feature is not None:
        targets.append(("root", feature.entrance))
    if water:
        targets.extend((("root", water[0]), ("fungus", water[0])))
    if feature is not None:
        targets.append(("fungus", feature.camp))
    preferred = min(home, key=lambda p: min((distance(p, q) for q in water), default=p[1]))
    targets.extend((("root", preferred), ("fungus", preferred)))
    centers = []
    for kind, target in targets:
        candidates = [(wall, normal, floor) for wall, normal, floor in lips
                      if wall not in occupied and all(distance(wall, p) > 4 for p in centers)]
        if not candidates:
            break
        wall, normal, _ = min(candidates, key=lambda edge:
                              distance(edge[0], target) + rng.random()*2.2)
        centers.append(wall)
        # Follow an edge or around its corner, never jump to a second wall.
        neighbors = [edge for edge in lips if distance(edge[0], wall) <= 2.25]
        neighbors.sort(key=lambda edge: distance(edge[0], wall) + rng.random()*.8)
        for member, face, _ in neighbors:
            if member in occupied:
                continue
            queued = sum(distance(g.tile, wall) < 2.3 and g.kind == kind for g in chosen)
            if queued >= (5 if kind == "root" else 4):
                break
            occupied.add(member)
            chosen.append(Growth(kind, member, face))

    for pool in pools:
        shore = {}
        for x, y in sorted(pool.cells):
            for dx, dy in NEIGHBORS:
                p = x + dx, y + dy
                if (17 <= p[1] < height - 2 and 1 <= p[0] < width - 1
                        and not cave[p[1]][p[0]] and clear(p)):
                    shore.setdefault(p, (-dx, -dy))
        banks = sorted(shore)
        if not banks:
            continue
        pivot = rng.choice(banks)
        other = [p for p in banks if distance(p, pivot) > 6]
        for anchor in (pivot, *([rng.choice(other)] if other else [])):
            fringe = sorted((p for p in banks if distance(p, anchor) < 3.25),
                            key=lambda p: distance(p, anchor) + rng.random())
            for p in fringe[:9]:
                chosen.append(Growth("moss", p, shore[p]))
    return tuple(chosen)


def paint_growth(surface, sites, cell, palette, seed):
    """Pixel strokes over existing rock/floor grain, under fog and units."""
    rng = Random(f"ore-siege/foliage-ink/v1/{seed}")
    clip = surface.get_clip()
    for growth in sites:
        x, y = growth.tile
        dx, dy = growth.toward
        left, top = x*cell, y*cell
        surface.set_clip(clip.clip(pg.Rect(left, top, cell, cell)))
        base = surface.get_at((left + cell//2, top + cell//2))[:3]
        # Local coordinates follow the face: u is across it, v goes toward it.
        def point(u, v):
            return (left + round((cell-1)*(.5+(-dy*(u-.5)+dx*(v-.5)))),
                    top + round((cell-1)*(.5+(dx*(u-.5)+dy*(v-.5)))))
        def stroke(color, points, width=1):
            pg.draw.lines(surface, color, False, [point(*p) for p in points], width)

        if growth.kind == "root":
            umber = mix(base, (91, 63, 53), .72)
            pale = mix(palette.edge, (156, 117, 77), .62)
            start = rng.uniform(.14, .67)
            sign = 1 if start < .5 else -1
            stem = [(start, .02), (start+.13*sign, .29),
                    (start+.08*sign, .57), (start+.29*sign, .88)]
            stroke(mix(base, palette.shadow, .68), stem, 3)
            stroke(umber, stem, 2)
            stroke(mix(umber, pale, .58), stem)
            stroke(mix(umber, pale, .56), [stem[1], (start-.12*sign, .52),
                                           (start-.08*sign, .80)])
            if rng.random() < .47:
                surface.set_at(point(start+.29*sign, .88), pale)
        elif growth.kind == "fungus":
            clay = (171, 132, 98) if rng.random() < .32 else (169, 157, 121)
            stem = mix(base, (88, 64, 54), .72)
            cap = mix(palette.edge, clay, .84)
            light = mix(cap, (204, 182, 137), .30)
            shift = rng.choice((-.08, .04, .1))
            for u, v, size in ((.43+shift, .41, .30), (.64-shift, .74, .24)):
                stroke(stem, [(u, v-.26), (u, v+.08)])
                pg.draw.polygon(surface, cap, [point(u-size, v), point(u-size*.47, v+.18),
                                               point(u+size*.54, v+.18), point(u+size, v)])
                stroke(mix(stem, cap, .32), [(u-size*.78, v), (u+size*.80, v)])
                surface.set_at(point(u, v+.18), light)
        else:
            green = mix(base, (69, 96, 63), .68)
            tip = mix(green, (137, 154, 96), .60)
            for i in range(rng.randint(12, 19)):
                u, v = rng.uniform(.08, .92), rng.uniform(.38, .98)
                if v < .57 and rng.random() < .60:
                    continue
                # Broken dark mats with small sprigs, leaving floor grain between.
                color = mix(base, tip if i % 4 == 0 else green, rng.uniform(.64, 1))
                surface.set_at(point(u, v), color)
                if i % 3 == 0:
                    stroke(color, [(u, v), (min(u+.19, .98), max(.04, v-.15))])
    surface.set_clip(clip)
