"""Root terrain: connected cave tiles with shared edges and a taper."""
from dataclasses import dataclass
from math import hypot
from random import Random

from reel_pool import NEIGHBORS, mix


# Coordinates are (away from rock, along rock). The first point is a wall
# anchor, and each fork starts at a joint on the trunk.
PATTERNS = (
    (((0, 0), (1, 0), (2, 0), (2, 1), (3, 1), (3, 2), (4, 2), (4, 3), (4, 4)),
     ((2, 0), (2, -1), (3, -1), (3, -2), (4, -2))),
    (((0, 0), (1, 0), (1, 1), (1, 2), (2, 2), (2, 3), (2, 4), (3, 4), (4, 4)),
     ((1, 1), (2, 1), (3, 1), (3, 0), (4, 0), (5, 0))),
    (((0, 0), (1, 0), (2, 0), (3, 0), (3, -1), (4, -1), (5, -1), (5, -2)),
     ((2, 0), (2, 1), (2, 2), (3, 2), (3, 3), (4, 3))),
)


@dataclass(frozen=True)
class Root:
    trunk: tuple[tuple[int, int], ...]
    fork: tuple[tuple[int, int], ...]

    @property
    def tiles(self):
        return frozenset(self.trunk + self.fork)


def root_sites(cave, forts, food, pools, feature, seed):
    """Find sparse rock-anchored roots; never replace collision tiles."""
    height, width = len(cave), len(cave[0])
    rng = Random(f"ore-siege/root-tiles/v1/{seed}")
    wet = {p for pool in pools for p in pool.cells}
    ore = {(x, y) for v in food for x in range(v["position"][0], v["position"][0] + v["size"])
           for y in range(v["position"][1], v["position"][1] + v["size"])}
    free = {(x, y) for y in range(18, height-2) for x in range(2, width-2)
            if not cave[y][x] and (x, y) not in wet and (x, y) not in ore
            and all(hypot(x+.5-f.center[0], y+.5-f.center[1]) > f.radius+.8 for f in forts)}
    anchors = []
    for y in range(19, height-3):
        for x in range(3, width-3):
            if not cave[y][x]:
                continue
            for dx, dy in NEIGHBORS:
                if (x+dx,y+dy) in free:
                    anchors.append((x, y, dx, dy))

    near_wall = {p for p in free if any(cave[p[1]+dy][p[0]+dx]
                                        for dx, dy in NEIGHBORS)}
    candidates = []
    for x, y, dx, dy in anchors:
        for sign in (-1, 1):
            for trunk, fork in PATTERNS:
                def at(p):
                    u, v = p
                    return x+u*dx-v*dy*sign, y+u*dy+v*dx*sign
                root = Root(tuple(map(at, trunk)), tuple(map(at, fork)))
                floor = root.tiles - {(x,y)}
                if floor <= free:
                    # Prefer ledges rather than loose shapes in open chambers.
                    fit = len(floor & near_wall)*.7 + rng.random()*2.1
                    candidates.append((root, fit))

    home = [f.center for f in forts if f.home]
    targets = []
    if pools:
        targets.append(pools[0].center)
    if feature is not None:
        targets.append(feature.entrance)
    if home:
        nearest = targets[0] if targets else (width/2, height/2)
        home.sort(key=lambda p: hypot(p[0]-nearest[0], p[1]-nearest[1]))
        targets.extend(home[:2])
    if not targets:
        targets = [(width/2, height/2)]

    roots = []
    for tx, ty in targets:
        if not candidates or len(roots) >= 3:
            break
        root, _ = max(candidates, key=lambda pair: pair[1]
                      - 1.5*min(hypot(x-tx, y-ty) for x,y in pair[0].tiles))
        roots.append(root)
        buff = {(x+i,y+j) for x,y in root.tiles for i in range(-4,5) for j in range(-4,5)}
        candidates = [pair for pair in candidates if pair[0].tiles.isdisjoint(buff)]
    return tuple(roots)


def paint_roots(surface, roots, cell, palette, seed):
    """Build one solid silhouette per root, with taper and cave grain."""
    rng = Random(f"ore-siege/root-ink/v1/{seed}")
    mid = cell//2
    for root in roots:
        widths = {}
        links = {}
        for branch, main in ((root.trunk, True), (root.fork, False)):
            for i, tile in enumerate(branch):
                w = (3 if main and i < len(branch)-3 else 2) if i < len(branch)-1 else 1
                widths[tile] = max(w, widths.get(tile, 0))
                links.setdefault(tile, set())
                if i:
                    prev = branch[i-1]
                    links[tile].add(prev)
                    links[prev].add(tile)
        mask, grain = set(), set()
        for (x,y), w in widths.items():
            for v in range(cell):
                for u in range(cell):
                    # A chunky, bevelled joint; limbs continue all the way
                    # through shared edges instead of looking like stamps.
                    a,b = u-mid,v-mid
                    inside = max(abs(a),abs(b)) <= w and abs(a)+abs(b) <= w*2-1
                    for xx,yy in links[x,y]:
                        dx,dy = xx-x,yy-y
                        half = min(w,widths[xx,yy])
                        inside |= a*dx+b*dy >= 0 and abs(a*dy+b*dx) <= half
                    if inside:
                        p = x*cell+u,y*cell+v
                        mask.add(p)
                        if u == mid-1 or v == mid-1:
                            grain.add(p)
        bark = mix((139, 97, 67), palette.edge, .19)
        dark = mix(bark, palette.shadow, .49)
        for x,y in sorted(mask):
            if not surface.get_clip().collidepoint(x,y):
                continue
            edge = any((x+dx,y+dy) not in mask for dx,dy in NEIGHBORS)
            base = surface.get_at((x,y))[:3]
            pigment = dark if edge else bark
            if not edge and (x,y) in grain and rng.random() < .66:
                pigment = mix(bark, (190, 147, 101), .38)
            surface.set_at((x,y), mix(base, pigment, .78 if edge else .72))
