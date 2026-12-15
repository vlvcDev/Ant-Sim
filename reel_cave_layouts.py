"""Opt-in cave silhouettes for Ore Siege; each uses a private seed stream."""
from math import sin
from random import Random

import numpy as np

from map_gen import generate_cave_map

_ORIGINAL_ROTATION = ("classic", "grand-caverns", "broken-ring", "cavern-chain")
CAVE_ROTATION = _ORIGINAL_ROTATION + ("anthill", "fault-lines")
CAVE_LAYOUTS = CAVE_ROTATION


def select_cave_layout(seed, requested="auto", *, ore_siege=True, fortress_layout="auto"):
    if requested == "auto":
        if not ore_siege or fortress_layout not in (None, "auto"):
            return "classic"
        # Give Fault Lines one share and keep the existing layout on other seeds.
        if Random(f"ant-arena/ore-siege/fault-lines-rotation/v1/{seed}").randrange(6) == 0:
            return "fault-lines"
        if Random(f"ant-arena/ore-siege/anthill-rotation/v1/{seed}").randrange(5) == 0:
            return "anthill"
        return Random(f"ant-arena/ore-siege/cave-rotation/v1/{seed}").choice(_ORIGINAL_ROTATION)
    if requested not in CAVE_LAYOUTS:
        raise ValueError(f"Unknown cave layout: {requested!r}")
    if requested != "classic" and not ore_siege:
        raise ValueError("Experimental cave layouts require Ore Siege.")
    if requested != "classic" and fortress_layout not in (None, "auto"):
        raise ValueError("This cave layout uses its own fortress anchors.")
    return requested


def build_layout(style, width, height, bounds, rng):
    """Return terrain plus anchors; WarMap still validates and places sites."""
    left, right, top, bottom = bounds
    yy, xx = np.indices((height, width), dtype=float)
    phase = rng.uniform(0, 6.283185)
    wx = xx + 1.7*sin(phase)*np.sin(yy*.37) + 1.05*np.sin(yy*.73+phase)
    wy = yy + 1.6*np.sin(xx*.44+phase) + .86*np.cos(xx*.91-yy*.34)
    play = (xx >= left) & (xx <= right) & (yy >= top) & (yy <= bottom)

    def room(cx, cy, rx, ry):
        return ((wx-cx)/rx)**2 + ((wy-cy)/ry)**2 <= 1

    def tube(points, radius):
        mask = np.zeros(xx.shape, dtype=bool)
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            dx, dy = bx-ax, by-ay
            t = np.clip(((wx-ax)*dx + (wy-ay)*dy)/(dx*dx+dy*dy), 0, 1)
            mask |= (wx-ax-t*dx)**2 + (wy-ay-t*dy)**2 <= radius**2
        return mask

    if style == "grand-caverns":
        # Cellular terrain at coarser resolution makes wider bands of rock.
        coarse = np.asarray(generate_cave_map((width+2)//3, (height+2)//3,
                                               rng.uniform(.47,.52), 3, rng=rng))
        cells = coarse[np.clip((wy/3).astype(int), 0, coarse.shape[0]-1),
                       np.clip((wx/3).astype(int), 0, coarse.shape[1]-1)] == 0
        forts = [(10,31),(43,31),(10,81),(43,81)]
        camps = [(27,32),(27,79),(12,57),(40,59),(27,54)]
        halls = room(26,33,23,10) | room(26,78,23,11) | room(27,56,18,9)
        passages = (tube([(9,36),(12,45),(6,54),(12,65),(11,76)],4.4)
                    | tube([(42,34),(46,46),(43,59),(46,67),(39,78)],4.7)
                    | tube([(29,36),(25,46),(31,56),(27,66),(28,78)],3.6))
        # Keep the cellular grain around the halls without letting it fill
        # the horizontal rock shelves which define the silhouette.
        fringe = (room(26,35,27,15) | room(27,55,24,13) | room(26,77,27,17))
        shelf = (np.abs(wy - (45 + 2*np.sin(wx*.28))) < 2.5
                 ) | (np.abs(wy - (67 + 2*np.sin(wx*.34+2.))) < 2.5)
        floor = halls | passages | (cells & fringe & ~shelf)

    elif style == "broken-ring":
        forts = [(10,34),(43,34),(10,77),(43,77)]
        camps = [(26,31),(25,84),(11,57),(43,56),(27,57)]
        outer = room(26,55,26,36) | room(26,57,24,37)
        # One large asymmetric rock mass. Crosscuts create shortcuts but leave
        # a substantial stone silhouette on both sides of the shorter lane.
        core = room(26,55,12.5,19.5) | room(29,58,8,18)
        cross = (tube([(13,53),(20,51),(27,56),(34,56),(40,61)],2.9)
                 | tube([(14,68),(21,67),(27,69),(35,68),(42,65)],2.4))
        floor = (outer & ~core) | cross

    elif style == "cavern-chain":
        forts = [(11,32),(42,47),(11,66),(42,82)]
        camps = [(28,31),(25,47),(26,66),(25,83),(34,66)]
        chambers = [(23,32,20,8),(31,47,19,7.3),
                    (23,66,21,8.1),(31,82,19,7.7)]
        floor = np.logical_or.reduce([room(*shape) for shape in chambers])
        for i, ((a, y, _, _), (b, z, _, _)) in enumerate(zip(chambers,chambers[1:])):
            for sign, radius in ((-1,2.65),(1,3.0)):
                m = (y+z)/2
                side = a + 12*sign
                other = b + 12*sign
                # Separate inner and outer paths between every pair of rooms.
                floor |= tube([(side,y),(side + sign*(4 if i%2 else 6),m-2),
                               (other + sign*2,m+2),(other,z)],radius)
    elif style == "anthill":
        # Small rooms on staggered levels, connected with independent routes
        # on either side of the main shaft. Rock is intentional negative space.
        forts = [(10,31),(43,33),(11,80),(43,81)]
        camps = [(25,30),(15,54),(39,57),(25,80),(27,60)]
        pockets = [(10,31,7.,5.6),(43,33,7.2,5.9),(25,30,6.8,4.7),
                   (15,54,7.0,5.2),(39,57,6.5,5.3),(27,60,6.,4.5),
                   (11,80,7.1,5.3),(43,81,6.9,5.6),(25,80,6.9,5.0),
                   (9,43,4.0,3.8),(44,45,4.4,4.1),(12,68,4.4,3.9),
                   (42,70,4.4,4.1),(25,43,4.8,3.5)]
        floor = np.logical_or.reduce([room(*shape) for shape in pockets])
        for path, radius in (
            ([(10,31),(17,27),(25,30),(34,35),(43,33)],2.0),
            ([(10,31),(7,37),(9,43),(11,47),(15,54),(7,61),(12,68),(15,73),(11,80)],2.05),
            ([(43,33),(47,39),(44,45),(36,49),(39,57),(46,64),(42,70),(37,76),(43,81)],1.98),
            ([(11,80),(18,84),(25,80),(33,76),(43,81)],2.05),
            ([(25,30),(29,36),(25,43),(23,50),(27,60),(23,69),(25,80)],1.92),
            ([(15,54),(22,56),(27,60),(35,62),(39,57)],1.92),
        ):
            floor |= tube(path,radius)
    elif style == "fault-lines":
        # Two long, fractured shelves separate three broad floors. The gaps
        # are offset between the shelves, so crossing means changing lanes.
        forts = [(10,28),(43,35),(11,77),(43,84)]
        camps = [(28,32),(12,52),(42,60),(26,55),(27,82)]
        slope = rng.uniform(.51,.66)
        upper = 46+slope*(wx-26) + 1.7*np.sin(wx*.19+phase)
        lower = 66+slope*(wx-26) + 1.9*np.sin(wx*.23+phase+1.5)
        gate = [(13+rng.randint(-2,2),38+rng.randint(-2,2)),
                (10+rng.randint(-2,2),29+rng.randint(-2,2))]
        envelope = (room(25,34,26,18) | room(26,56,26,22) | room(26,78,26,18))
        shelves = np.zeros(xx.shape,dtype=bool)
        for i,(line,gaps) in enumerate(zip((upper,lower),gate)):
            dist = wy-line
            edge = 2.8+.55*np.sin(wx*.7+phase+i)
            blocked = np.abs(dist)<=edge
            for j,x in enumerate(gaps):
                tilt = -.35 if (i+j)%2 else .42
                blocked &= np.abs(wx-x-tilt*dist) > 2.25+.45*((i+j)%2)
            shelves |= blocked
        # Broken pieces of the same rock seam form islands in the open
        # lanes. Put them between the anchors and offset from the gate mouths.
        # A seed-dependent edge warp keeps them from reading as placed ovals.
        variation = Random()
        variation.setstate(rng.getstate())
        outcrops = np.zeros(xx.shape, dtype=bool)
        for cx, cy, length, thickness in (
                (19, 34, 5.8, 2.6), (38, 43, 6.0, 2.8),
                (18, 55, 4.0, 2.45), (34, 55, 4.3, 2.6),
                (18, 71, 5.5, 2.8), (36, 76, 5.0, 2.6)):
            center_x = cx+variation.uniform(-.8,.8)
            center_y = cy+variation.uniform(-.75,.75)
            dx,dy = wx-center_x,wy-center_y
            along = dx+slope*dy
            across = dy-slope*dx
            outcrops |= (along/length)**2+(across/thickness)**2 < 1
        floor = envelope & ~(shelves | outcrops)

    else:
        raise ValueError(f"Unknown experimental cave layout: {style!r}")

    if rng.randrange(2):
        floor = floor[:, ::-1]
        forts = [(width-1-x,y) for x,y in forts]
        camps = [(width-1-x,y) for x,y in camps]
    # Floor pockets guarantee clear builds while keeping the seeded cave edges.
    for i,(x,y) in enumerate(forts+camps):
        floor |= (xx-x+.5)**2+(yy-y+.5)**2 <= (5.6 if i < 4 else 4.2)**2
    decorative = np.asarray(generate_cave_map(width,height,.46,rng=rng),dtype=bool)
    return np.where(play, ~floor, decorative).astype(np.uint8).tolist(), forts, camps
