"""Strict float64 Ore Siege kernels; Python still owns the match and its RNGs."""

from math import atan2, ceil, cos, hypot, pi, sin, sqrt
from os import environ

import numpy as np
from numba import njit
from numba.core import types
from numba.extending import intrinsic

from reel_layout import HEIGHT, WIDTH
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP


try:
    import reel_siege_bridge as bridge
except ImportError:
    bridge = None
if getattr(bridge, "HERO_FLAG_API", 0) != 1:
    bridge = None  # An old build expects a Hero expiry field; rebuild to use it.
if getattr(bridge, "LIFESTEAL_CUTOFF_API", 0) != 1:
    bridge = None  # Older builds cannot honor the Hero lifesteal cutoff.


def make_native_state():
    if getattr(bridge, "TICK_API", 0) != 1 or getattr(bridge, "STATE_API", 0) != 2:
        return None
    # WarAnt is also the renderer's role marker. Its virtual subtype
    # presents the same gameplay/render attributes without owning a copy.
    from reel_war import WarAnt
    WarAnt.register(bridge.NativeAnt)
    return bridge.NativeState(WIDTH)


@intrinsic
def _fma(typingctx, a, b, c):
    def codegen(context, builder, signature, args):
        from llvmlite import ir
        double = ir.DoubleType()
        f = builder.module.declare_intrinsic("llvm.fma", [double], ir.FunctionType(double, [double]*3))
        return builder.call(f, args)
    return types.float64(types.float64, types.float64, types.float64), codegen


@njit(cache=True, nogil=True)
def _norm(dx, dy):
    """Finite, two-coordinate specialization of CPython 3.12's vector norm.

    From Modules/mathmodule.c: a fixed pair of coordinates uses hardware FMA
    for exact product residuals and IEEE exponent bits for exact scaling.
    See licenses/CPython-3.12.txt for upstream terms.
    """
    largest = max(abs(dx), abs(dy))
    if largest == 0.:
        return 0.
    exponent = (np.float64(largest).view(np.int64) >> 52) & 2047
    scale_bits = np.int64((2045-exponent) << 52)
    scale = scale_bits.view(np.float64)
    dx, dy = dx*scale, dy*scale
    square_x, square_y = dx*dx, dy*dy
    first = 1. + square_x
    total = first + square_y
    products = _fma(dx, dx, -square_x) + _fma(dy, dy, -square_y)
    sums = (square_x - (first-1.)) + (square_y - (total-first))
    root = sqrt((total-1.) + (products+sums))
    negative_square = (-root)*root
    updated = total + negative_square
    products += _fma(-root, root, -negative_square)
    sums += negative_square - (updated-total)
    error = (updated-1.) + (products+sums)
    return (root + error/(2.*root))/scale


@njit(inline="always")
def _open(tiles, x, y):
    return LEFT <= x < RIGHT+1 and TOP <= y < BOTTOM+1 and tiles[int(y), int(x)] == 0


@njit(cache=True, nogil=True)
def _clear(tiles, x, y, tx, ty):
    ddx, ddy = tx-x, ty-y
    square = ddx*ddx+ddy*ddy
    # The normal and exact formulations agree away from a sample-count
    # boundary. Resolve one and two-sample rays before the sqrt/divide path,
    # but defer ties to the reference round-off behavior.
    if square < 1./9.-1e-12:
        return _open(tiles, x+ddx, y+ddy)
    if 1./9.+1e-12 < square < 4./9.-1e-12:
        if not _open(tiles, x+ddx*.5, y+ddy*.5):
            return False
        return _open(tiles, x+ddx, y+ddy)
    distance = sqrt(square)*3.
    upper = ceil(distance)
    # Map-scale differences are bounded well below 128 tiles. IEEE
    # square/add/sqrt rounding is under 1e-10 here; use the exact CPython
    # norm whenever that error could change the integer sample count.
    if min(upper-distance, distance-(upper-1)) < 1e-10:
        upper = ceil(_norm(ddx, ddy)*3)
    steps = max(1, upper)
    dx, dy = ddx/steps, ddy/steps
    for i in range(1, steps+1):
        if not _open(tiles, x+dx*i, y+dy*i):
            return False
    return True


@njit(inline="always")
def _slide(tiles, x, y, tx, ty):
    if _clear(tiles, x, y, tx, ty):
        return tx, ty
    if _clear(tiles, x, y, tx, y):
        return tx, y
    if _clear(tiles, x, y, x, ty):
        return x, ty
    return x, y


@njit(cache=True, nogil=True)
def _open_neighborhood(tiles):
    # A 3×3 square of playable floor certifies every sample of a ray
    # whose origin is in the middle tile and displacement is <= one tile.
    safe = np.zeros_like(tiles)
    for y in range(TOP+1, BOTTOM):
        for x in range(LEFT+1, RIGHT):
            blocked = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    blocked |= tiles[y+dy, x+dx]
            safe[y, x] = blocked == 0
    return safe


@njit(inline="always")
def _move_slide(tiles, x, y, tx, ty, safe):
    # Use a strict margin to stay inside the certified square even after
    # rounding of the sample coordinates. For larger moves use the wall rays.
    if safe and abs(tx-x) < .999999 and abs(ty-y) < .999999:
        return tx, ty
    return _slide(tiles, x, y, tx, ty)


@njit(cache=True, nogil=True)
def _fill_route(tiles, goal, path, depth, queue):
    # The reference visits +x, +y, -x, -y in that exact order.
    path[:] = -1
    path[goal], depth[goal], queue[0] = goal, 0, goal
    count, take = 1, 0
    while take < count:
        here = queue[take]
        y, x = here // WIDTH, here % WIDTH
        take += 1
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            nx, ny = x+dx, y+dy
            if LEFT <= nx <= RIGHT and TOP <= ny <= BOTTOM:
                there = ny*WIDTH+nx
                if path[there] < 0 and tiles[ny, nx] == 0:
                    queue[count] = there
                    count += 1
                    path[there], depth[there] = here, depth[here]+1
    return count


class _IndexedRoute:
    def __init__(self, path, depth, cells):
        self.path = path
        self.depth = depth
        self.cells = cells

    def distance(self, start):
        sx, sy = start
        if not _grid_cell(sx, sy):
            return float("inf")
        pos = int(sy)*WIDTH + int(sx)
        return int(self.depth[pos]) if self.path[pos] >= 0 else float("inf")

    def as_dicts(self):
        # The queue is in the original breadth-first insertion order.
        parent, distance = {}, {}
        for pos in self.cells.tolist():
            prev = int(self.path[pos])
            cell = pos % WIDTH, pos // WIDTH
            parent[cell] = prev % WIDTH, prev // WIDTH
            distance[cell] = int(self.depth[pos])
        return parent, distance


def _grid_cell(x, y):
    return (0 <= x < WIDTH and 0 <= y < HEIGHT and
            int(x) == x and int(y) == y)


class SetupRouteIndex:
    """Compact distance fields for Python-side cave setup and event planning."""
    def __init__(self, world):
        self.world = world
        self.revision = None
        self.fields = {}
        self.queue = np.empty(WIDTH*HEIGHT, np.int16)

    def for_goal(self, goal):
        gx, gy = goal
        if not _grid_cell(gx, gy):
            return None
        if self.revision != self.world.revision:
            self.fields.clear()
            self.tiles = np.array(self.world.tiles, dtype=np.uint8)
            self.revision = self.world.revision
        field = self.fields.get(goal)
        if field is None:
            path = np.empty(WIDTH*HEIGHT, np.int16)
            depth = np.empty_like(path)
            count = _fill_route(self.tiles, int(gy)*WIDTH + int(gx), path, depth, self.queue)
            field = self.fields[goal] = _IndexedRoute(path, depth, self.queue[:count].copy())
        return field


@njit(inline="always")
def _route(tiles, goal, paths, depths, valid, queue):
    if not valid[goal]:
        _fill_route(tiles, goal, paths[goal], depths[goal], queue)
        valid[goal] = True


@njit(cache=True, nogil=True)
def _waypoint(tiles, x, y, tx, ty, paths, depths, valid, queue):
    if _clear(tiles, x, y, tx, ty):
        return tx, ty
    sx, sy = int(x), int(y)
    tx, ty = int(tx), int(ty)
    if not (0 <= tx < WIDTH and 0 <= ty < HEIGHT and 0 <= sx < WIDTH and 0 <= sy < HEIGHT):
        return sx+.5, sy+.5
    goal = ty*WIDTH+tx
    _route(tiles, goal, paths, depths, valid, queue)
    next_cell = paths[goal, sy*WIDTH+sx]
    if next_cell >= 0:
        nx, ny = next_cell%WIDTH+.5, next_cell//WIDTH+.5
        if _clear(tiles, x, y, nx, ny):
            return nx, ny
    return sx+.5, sy+.5


# Each scalar is float64: geometry is lossless and these game IDs are tiny.
X, Y, TEAM, WORKER, SPEED, ANGLE, RX, RY, CARGO, CELL, SCENT, CAMP, READY, HERO = range(14)
SX, SY, SA, SSITE, SCELL, SSCENT = range(6)


@njit(inline="always")
def _state_row(order, index):
    return index if order is None else order[index]


@njit(cache=True, nogil=True)
def _scout(tiles, units, order, veins, count, result):
    """The only movers that need RNG are workers with no visible ore."""
    for i in range(count):
        row = units[_state_row(order, i)]
        result[i] = -1
        if row[WORKER] and not row[CARGO]:
            x, y = row[X], row[Y]
            best = np.inf
            for j in range(len(veins)):
                tx, ty, ore = veins[j]
                dx, dy = abs(tx-x), abs(ty-y)
                if not ore or dx > 2.6 or dy > 2.6:
                    continue
                dist = _norm(dx, dy)
                if dist <= 2.6 and dist < best and _clear(tiles, x, y, tx, ty):
                    result[i], best = j, dist


@njit(inline="always")
def _scent_read(tiles, grid, x, y, angle):
    dx, dy = cos(angle), sin(angle)
    total = 0.
    for reach in (1., 1.8, 2.8):
        tx, ty = x+reach*dx, y+reach*dy
        if _open(tiles, tx, ty):
            strength = np.float64(grid[int(ty), int(tx)])
            # A dry sample contributes zero with or without a clear ray.
            # Test it first; most of the cave has no scent, especially at launch.
            if strength != 0. and _clear(tiles, x, y, tx, ty):
                total += strength
    return total


@njit(inline="always")
def _wander(tiles, grid, x, y, angle, speed, reads, turn, safe=False):
    if reads:
        best_read, correction = _scent_read(tiles, grid, x, y, angle), 0.
        best = best_read
        for offset in (-pi/3.6, pi/3.6):
            reading = _scent_read(tiles, grid, x, y, angle+offset)
            rank = reading - abs(offset)*2
            if rank > best:
                best, best_read, correction = rank, reading, offset
        if best_read >= 7:
            angle += correction*.51
    angle += turn
    if safe:  # The usual first probe lies entirely on certified floor.
        heading = angle+0.
        return x+speed*cos(heading), y+speed*sin(heading), heading
    for offset in (0., .65, -.65, 1.3, -1.3, pi):
        heading = angle+offset
        dx, dy = cos(heading), sin(heading)
        if _clear(tiles, x, y, x+.55*dx, y+.55*dy):
            return x+speed*dx, y+speed*dy, heading
    return x, y, angle+pi


# Four-tile buckets hold bitsets of original list indices. Traversing the
# union from low bit to high keeps equal-distance ties and addition order.
BUCKET = 4
COLS = (WIDTH + BUCKET - 1) // BUCKET
ROWS = (HEIGHT + BUCKET - 1) // BUCKET


@intrinsic
def _low_bit(typingctx, bits):
    def codegen(context, builder, signature, args):
        from llvmlite import ir
        ty = ir.IntType(64)
        # The loop only calls this on a non-zero word.
        f = builder.module.declare_intrinsic("llvm.cttz", [ty], ir.FunctionType(ty, [ty, ir.IntType(1)]))
        return builder.call(f, [args[0], ir.Constant(ir.IntType(1), 1)])
    return types.int64(types.uint64), codegen


@njit(inline="always")
def _mark_unit(index, x, y, bits):
    gx = min(COLS-1, max(0, int(x/BUCKET)))
    gy = min(ROWS-1, max(0, int(y/BUCKET)))
    bits[gy, gx, index//64] |= np.uint64(1) << np.uint64(index%64)


# Each query is at most four buckets across at this bucket size.
QUERY_SLOTS = ROWS * COLS * 16


@njit(inline="always")
def _bucket_rectangle(x, y, radius):
    return (max(0, int((x-radius-1e-10)/BUCKET)),
            min(COLS-1, int((x+radius+1e-10)/BUCKET)),
            max(0, int((y-radius-1e-10)/BUCKET)),
            min(ROWS-1, int((y+radius+1e-10)/BUCKET)))


@njit(inline="always")
def _candidate_key(bits, x, y, radius, cache, valid_masks, words):
    x0, x1, y0, y1 = _bucket_rectangle(x, y, radius)
    index = ((y0*COLS+x0)*16 + (y1-y0)*4 + x1-x0)
    if not valid_masks[index]:
        valid_masks[index] = True
        for w in range(words):
            mask = np.uint64(0)
            for gy in range(y0, y1+1):
                for gx in range(x0, x1+1):
                    mask |= bits[gy, gx, w]
            cache[index, w] = mask
    return index


@njit(inline="always")
def _speed_floor(dx, dy, floor):
    # Comparisons far inside the floor don't need to compute a norm.
    # Near the representable boundary keep the reference norm rounding.
    if dx*dx+dy*dy < floor*floor-1e-12:
        return floor
    return max(floor, _norm(dx, dy))


@njit(inline="always")
def _movement_home(tiles, x, y, team, forts, paths, depths, valid, queue, homes):
    # A team's choice depends only on the origin cell, terrain and owners.
    # Keep the reference's original fort order, including unreachable ties.
    own = int(y)*WIDTH+int(x)
    index = homes[team, own] if homes is not None else -1
    if index < 0:
        best_depth = WIDTH*HEIGHT+1
        for j in range(len(forts)):
            fx, fy, owner = forts[j]
            if owner != team:
                continue
            goal = fy*WIDTH+fx
            _route(tiles, goal, paths, depths, valid, queue)
            depth = depths[goal, own] if paths[goal, own] >= 0 else WIDTH*HEIGHT
            if depth < best_depth:
                index, best_depth = j, depth
        if homes is not None:
            homes[team, own] = index
    return index


@njit(cache=True, nogil=True)
def _move(tiles, units, order, count, forts, targets, allies, veins, scouts, rng,
          grids, paths, depths, valid, queue, duel, result, buckets, cache, valid_masks, team_words,
          trail_seen=None, open_area=None, homes=None, posts=None, radii=None, ore_forts=None):
    if trail_seen is not None:
        # Until a team's first nonzero splat, every possible reading is
        # zero. Check the actual grid (including edits through Python)
        # once, then awaken the flag immediately on a same-tick deposit.
        for team in range(len(grids)):
            if not trail_seen[team]:
                trail_seen[team] = np.any(grids[team])
    words = (count+63)//64
    buckets[:, :, :words] = 0
    valid_masks[:] = False
    team_words[:, :words] = 0
    for i in range(count):
        _mark_unit(i, units[_state_row(order, i), X], units[_state_row(order, i), Y], buckets)
        team_words[int(units[_state_row(order, i), TEAM]), i//64] |= np.uint64(1) << np.uint64(i%64)
    for i in range(count):
        row = units[_state_row(order, i)]
        x, y, team, speed, angle = row[X], row[Y], int(row[TEAM]), row[SPEED], row[ANGLE]
        cell, scent = int(row[CELL]), int(row[SCENT])
        site = scouts[i]
        rx, ry = row[RX], row[RY]
        safe = (open_area is not None and LEFT <= x < RIGHT+1 and TOP <= y < BOTTOM+1
                and open_area[int(y), int(x)] != 0)
        if row[WORKER]:
            if row[CARGO]:
                new_cell = int(y)*WIDTH+int(x)
                if cell != new_cell:
                    cell = new_cell
                    gx, gy = cell%WIDTH, cell//WIDTH
                    amount = 25 * (1.9 / (1 + scent*.10))
                    grids[team, gy, gx] = min(155., grids[team, gy, gx]+np.float32(amount))
                    if trail_seen is not None:
                        trail_seen[team] = True
                    scent += 1
                options = forts if ore_forts is None else ore_forts
                index = _movement_home(tiles, x, y, team, options, paths, depths,
                                       valid, queue, homes)
                if index < 0:
                    index = _movement_home(tiles, x, y, team, forts, paths, depths,
                                           valid, queue, None)
                tx, ty = float(forts[index, 0]), float(forts[index, 1])
            elif site >= 0:
                tx, ty = veins[site, 0], veins[site, 1]
            else:
                reads = rng[i, 0] and (trail_seen is None or trail_seen[team])
                nx, ny, angle = _wander(tiles, grids[team], x, y, angle, speed, reads, rng[i, 1], safe)
                tx = ty = 0.
            if row[CARGO] or site >= 0:
                tx, ty = _waypoint(tiles, x, y, tx, ty, paths, depths, valid, queue)
                dx, dy = tx-x, ty-y
                pace = speed / _speed_floor(dx, dy, .35)
                if dx or dy:
                    angle = atan2(dy, dx)
                nx, ny = x+pace*dx, y+pace*dy
            nx, ny = _move_slide(tiles, x, y, nx+rx, ny+ry, safe)
        else:
            ally = allies[team]
            post = -1 if posts is None else posts[i]
            defending = post >= 0 and forts[post,2] == team
            goal = post if defending else targets[team]
            gx, gy = float(forts[goal, 0]), float(forts[goal, 1])
            patrol = radii[post]+.55 if defending and radii is not None else 0.
            best = (3.3 if _norm(x-gx, y-gy) <= 4.8 else 1.05) if duel and not defending else 4.4
            enemy_x, enemy_y, found = 0., 0., False
            group = _candidate_key(buckets, x, y, best, cache, valid_masks, words)
            for word in range(words):
                friends = team_words[team, word]
                if ally >= 0:
                    friends |= team_words[ally, word]
                candidates = cache[group, word] & ~friends
                while candidates:
                    j = word*64 + _low_bit(candidates)
                    candidates &= candidates - np.uint64(1)
                    other = units[_state_row(order, j)]
                    dx, dy = x-other[X], y-other[Y]
                    if (abs(dx) < best and abs(dy) < best
                            and dx*dx+dy*dy < best*best+1e-12):
                        dist = _norm(dx, dy)
                        if (dist < best and (not defending or _norm(other[X]-gx,other[Y]-gy) <= patrol)
                                and _clear(tiles, x, y, other[X], other[Y])):
                            best, enemy_x, enemy_y, found = dist, other[X], other[Y], True
            if found:
                tx, ty = enemy_x, enemy_y
            else:
                camp = int(row[CAMP])
                if defending:
                    tx, ty = gx+1.35*cos(angle), gy+1.35*sin(angle)
                elif ally < 0 and not duel and camp >= 0 and forts[camp, 2] != team:
                    tx, ty = forts[camp, 0]+1.25*cos(angle), forts[camp, 1]+1.25*sin(angle)
                else:
                    tx, ty = gx+1.65*cos(angle), gy+1.65*sin(angle)
                tx, ty = _waypoint(tiles, x, y, tx, ty, paths, depths, valid, queue)
            dx, dy = tx-x, ty-y
            scale = 1 / _speed_floor(dx, dy, .55)
            vx, vy = dx*scale, dy*scale
            group = _candidate_key(buckets, x, y, .95, cache, valid_masks, words)
            for word in range(words):
                candidates = cache[group, word] & team_words[team, word]
                while candidates:
                    j = word*64 + _low_bit(candidates)
                    candidates &= candidates - np.uint64(1)
                    other = units[_state_row(order, j)]
                    dx, dy = x-other[X], y-other[Y]
                    if (abs(dx) < .95 and abs(dy) < .95 and j != i
                            and dx*dx+dy*dy < .95*.95+1e-12):
                        dist = _norm(dx, dy)
                        if 0. < dist < .95:
                            vx += dx/dist*(.95-dist)
                            vy += dy/dist*(.95-dist)
            pace = speed*(1.16 if duel and not defending else 1.)/_speed_floor(vx, vy, 1.)
            nx, ny = _move_slide(tiles, x, y, x+vx*pace+rx, y+vy*pace+ry, safe)
        result[i, SX], result[i, SY], result[i, SA] = nx, ny, angle
        result[i, SSITE], result[i, SCELL], result[i, SSCENT] = site, cell, scent


@njit(cache=True, nogil=True)
def _attacks(tiles, units, order, result, count, allies, tick, hits, buckets, cache, valid_masks, team_words, work=None, flags=None, contacts=None):
    words = (count+63)//64
    buckets[:, :, :words] = 0
    valid_masks[:] = False
    for i in range(count):
        x, y = result[i, SX], result[i, SY]
        _mark_unit(i, x, y, buckets)
        if flags is not None:
            # Movement finished simultaneously. Publish while walking the
            # same rows for the combat index; all actors see this view.
            row_index = _state_row(order, i)
            row = units[row_index]
            row[X], row[Y] = x, y
            contacts[row_index, 0], contacts[row_index, 1] = x, y
            row[RX] *= .42
            row[RY] *= .42
            flags[row_index] &= np.uint8(204)
            if row[WORKER]:
                row[ANGLE] = result[i, SA]
                flags[row_index] &= np.uint8(251)
                if row[CARGO]:
                    if row[CELL] != result[i, SCELL]:
                        row[CELL], row[SCENT] = result[i, SCELL], result[i, SSCENT]
                else:
                    site = int(result[i, SSITE])
                    if work[row_index, 0] != site:
                        work[row_index, 0], work[row_index, 1] = site, 0
    for i in range(count):
        hits[i, :] = -1
        row = units[_state_row(order, i)]
        if row[WORKER] or tick < row[READY]:
            continue
        hero = row[HERO] != 0.
        reach = 1.4 if hero else .9
        one = two = three = np.inf
        ally = allies[int(row[TEAM])]
        x, y = result[i, SX], result[i, SY]
        group = _candidate_key(buckets, x, y, reach, cache, valid_masks, words)
        team = int(row[TEAM])
        for word in range(words):
            friends = team_words[team, word]
            if ally >= 0:
                friends |= team_words[ally, word]
            candidates = cache[group, word] & ~friends
            while candidates:
                j = word*64 + _low_bit(candidates)
                candidates &= candidates - np.uint64(1)
                tx, ty = result[j, SX], result[j, SY]
                dx, dy = x-tx, y-ty
                if abs(dx) > reach or abs(dy) > reach:
                    continue
                dist = _norm(dx, dy)
                if dist > reach or (dist >= three if hero else dist >= one):
                    continue
                if not _clear(tiles, x, y, tx, ty):
                    continue
                if dist < one:
                    three, two, one = two, one, dist
                    hits[i, 2], hits[i, 1], hits[i, 0] = hits[i, 1], hits[i, 0], j
                elif dist < two:
                    three, two = two, dist
                    hits[i, 2], hits[i, 1] = hits[i, 1], j
                else:
                    three, hits[i, 2] = dist, j
        if not hero:
            hits[i, 1:] = -1


@njit(cache=True, nogil=True)
def _fort_masks(units, order, result, count, forts, radii, dead, fort_tiles=None):
    masks = np.zeros(len(forts), np.uint8)
    for i in range(count):
        if units[_state_row(order, i), WORKER] or dead[i]:
            continue
        x, y = result[i, SX], result[i, SY]
        gx, gy = int(x), int(y)
        if fort_tiles is not None and 0 <= gx < WIDTH and 0 <= gy < HEIGHT:
            possible = fort_tiles[gy, gx]
        else:
            possible = (np.uint64(1) << np.uint64(len(forts))) - np.uint64(1)
        while possible:
            j = _low_bit(possible)
            possible &= possible - np.uint64(1)
            dx, dy, r = x-forts[j, 0], y-forts[j, 1], radii[j]
            if abs(dx) <= r and abs(dy) <= r and _norm(dx, dy) <= r:
                masks[j] |= 1 << int(units[_state_row(order, i), TEAM])
    return masks


@njit(cache=True, nogil=True)
def _economy_actions(tiles, units, order, result, economy, count, dead, forts, veins,
                     paths, depths, valid, queue, ore, mine_ticks, actions, fort_tiles=None):
    """Run ordered dig/depletion and find ordered deliveries on post-combat positions."""
    emitted = 0
    for i in range(count):
        if not units[_state_row(order, i), WORKER] or dead[i]:
            continue
        x, y = result[i, SX], result[i, SY]
        if units[_state_row(order, i), CARGO]:
            team = int(units[_state_row(order, i), TEAM])
            near = False
            gx, gy = int(x), int(y)
            if fort_tiles is not None and 0 <= gx < WIDTH and 0 <= gy < HEIGHT:
                possible = fort_tiles[gy, gx]
            else:
                possible = (np.uint64(1) << np.uint64(len(forts))) - np.uint64(1)
            # A delivery's 1.25-tile radius is contained in every siege ring.
            while possible:
                j = _low_bit(possible)
                possible &= possible - np.uint64(1)
                if (forts[j, 2] == team and abs(x-forts[j, 0]) <= 1.25
                        and abs(y-forts[j, 1]) <= 1.25):
                    near = True
                    break
            if not near:
                continue
            home, nearest = -1, WIDTH*HEIGHT+1
            start = int(y)*WIDTH+int(x)
            # Identical first-on-tie blocking route selection, not nearest in pixels.
            for j in range(len(forts)):
                if forts[j, 2] != team:
                    continue
                goal = forts[j, 1]*WIDTH+forts[j, 0]
                _route(tiles, goal, paths, depths, valid, queue)
                distance = depths[goal, start] if paths[goal, start] >= 0 else WIDTH*HEIGHT
                if distance < nearest:
                    nearest, home = distance, j
            if _norm(x-forts[home, 0], y-forts[home, 1]) <= 1.25:
                actions[emitted, 0], actions[emitted, 1], actions[emitted, 2] = i, 3, home
                emitted += 1
            continue
        site = int(result[i, SSITE])
        if site < 0:
            continue
        previous = economy[_state_row(order, i), 1] if economy[_state_row(order, i), 0] == site else 0
        progress = 0
        if ore[site] and _norm(x-veins[site, 0], y-veins[site, 1]) <= .65:
            progress = previous + 1
            if progress >= mine_ticks:
                ore[site] -= 1
                actions[emitted, 0], actions[emitted, 1], actions[emitted, 2] = i, 2, site
                emitted += 1
                continue
        if progress != previous:
            actions[emitted, 0], actions[emitted, 1], actions[emitted, 2] = i, 1, progress
            emitted += 1
    return emitted


def _fort_index(forts, radii):
    """A tile can only contain an occupant of forts whose bounding squares touch it."""
    index = np.zeros((HEIGHT, WIDTH), np.uint64)
    x = np.arange(WIDTH)[None, :]
    y = np.arange(HEIGHT)[:, None]
    for i, ((cx, cy, _), radius) in enumerate(zip(forts, radii)):
        inside = (x+1 >= cx-radius) & (x <= cx+radius) & (y+1 >= cy-radius) & (y <= cy+radius)
        index[inside] |= np.uint64(1) << np.uint64(i)
    return index


class SiegeKernels:
    """Renderer and game objects stay at the Python boundary once per tick."""

    def __init__(self, race):
        self.world = race.map
        self.revision = None
        self.tiles = None
        self.grids = np.stack(race.maps)
        race.maps = list(self.grids)
        self.paths = np.empty((WIDTH*HEIGHT, WIDTH*HEIGHT), np.int16)
        self.depths = np.empty_like(self.paths)
        self.valid = np.zeros(WIDTH*HEIGHT, np.bool_)
        self.queue = np.empty(WIDTH*HEIGHT, np.int16)
        self.forts = np.asarray([[*f.center, -1] for f in race.forts], dtype=np.int64)
        self.ore_forts = self.forts.copy() if race.capture_ore_cooldown else None
        self.radii = np.asarray([f.radius for f in race.forts], dtype=np.float64)
        self.fort_indices = {id(f): i for i, f in enumerate(race.forts)}
        self.fort_masks = None
        self.veins = np.asarray([[v["position"][0]+.5, v["position"][1]+.5, 0]
                                 for v in race.food], dtype=np.float64)
        self.targets = np.empty(len(race.teams), np.int64)
        self.allies = np.empty_like(self.targets)
        self.capacity = 0
        self.store = race._native_state
        self.fort_tiles = _fort_index(self.forts, self.radii) if self.store is not None else None
        self.trail_seen = np.zeros(len(race.teams), np.bool_) if self.store is not None else None
        self.open_area = None
        self.homes = (np.full((len(race.teams), WIDTH*HEIGHT), -1, np.int8)
                      if self.store is not None else None)
        self.home_signature = None
        self.indexed_combat = self.store is not None and environ.get("ANT_SIM_INDEXED_COMBAT", "1") == "1"
        if self.indexed_combat:
            from reel_hybrid import OreSiege
            from reel_war import Capture, Hit
            from reel_war_map import WarMap
            self.indexed_combat = (type(race)._strike_damage is OreSiege._strike_damage
                                   and type(race.map) is WarMap)
            self.combat_types = Capture, Hit
        self.native_tick = (getattr(bridge, "TICK_API", 0) == 1
                            and race._native_tick_requested)
        self.economy_refs = None
        self.economy_tick = -1

    def invalidate_economy(self):
        self.economy_tick = -1

    def advance(self, race, duel):
        if self.revision != self.world.revision:
            self.tiles = np.array(self.world.tiles, dtype=np.uint8)
            self.valid[:] = False
            if self.homes is not None:
                self.open_area = _open_neighborhood(self.tiles)
                self.home_signature = None
            self.revision = self.world.revision
        ants = race.ants
        count = len(ants)
        if count > self.capacity:
            self.capacity = count * 2
            self.order = np.empty(self.capacity, dtype=np.int64) if self.store is not None else None
            if self.store is None:
                self.units = np.empty((self.capacity, 14), np.float64)
            self.result = np.empty((self.capacity, 6), np.float64)
            self.rng = np.empty((self.capacity, 2), np.float64)
            self.posts = np.empty(self.capacity, np.int64)
            self.scouts = np.empty(self.capacity, np.int64)
            self.hits = np.empty((self.capacity, 3), np.int64)
            self.dead = np.empty(self.capacity, np.bool_)
            if self.native_tick:
                if self.store is None:
                    self.economy = np.empty((self.capacity, 2), np.int64)
                self.actions = np.empty((self.capacity, 3), np.int64)
                self.ore = np.empty(len(self.veins), np.int64)
            words = (self.capacity+63)//64
            self.buckets = np.empty((ROWS, COLS, words), np.uint64)
            self.query_cache = np.empty((QUERY_SLOTS, words), np.uint64)
            self.query_valid = np.empty(QUERY_SLOTS, np.bool_)
            self.team_words = np.empty((len(race.teams), words), np.uint64)
        self.moved_count = count
        self.economy_tick = -1
        if self.native_tick:
            self.economy_refs = ants
            if count:
                self.economy_tick = race.tick
        self.victim_indices = {}
        if not count:
            self.fort_masks = None
            return {}
        for team, target in race.targets.items():
            self.targets[team] = target
        for team in range(len(race.teams)):
            ally = race._ally(team)
            self.allies[team] = -1 if ally is None else ally
        if self.ore_forts is not None:
            eligible = race._ore_dropoff_owners()
            for i,owner in enumerate(eligible):
                self.ore_forts[i,2] = -1 if owner is None else owner
        if self.homes is not None:
            owners = tuple(fort.owner for fort in race.forts)
            signature = owners if self.ore_forts is None else (owners,eligible)
            if signature != self.home_signature:
                self.home_signature = signature
                self.homes.fill(-1)
        for i, fort in enumerate(race.forts):
            self.forts[i, 2] = -1 if fort.owner is None else fort.owner
        for i, vein in enumerate(race.food):
            self.veins[i, 2] = vein["value"]
        posted = race.stand_guards
        if race.capture_guards:
            posted = posted | {ant: site for ant, (site, _) in race.capture_guards.items()}
        if posted and (self.store is not None or self.native_tick) and not getattr(bridge,"GARRISON_API",0):
            self.invalidate_economy()
            self.fort_masks = None
            return None  # Older optional bridge: keep the portable guard rules.
        if posted:
            for i,ant in enumerate(ants):
                self.posts[i] = posted.get(ant,-1)
        if self.store is not None:
            accepted = (self.store.order(ants,self.order,posted) if posted else self.store.order(ants,self.order))
            if not accepted:
                self.invalidate_economy()
                self.fort_masks = None
                return None
            self.units, self.economy = self.store.units, self.store.economy
        elif self.native_tick:
            accepted = (bridge.pack(ants,self.units,WIDTH,self.economy,posted)
                        if posted else bridge.pack(ants,self.units,WIDTH,self.economy))
            if not accepted:
                self.invalidate_economy()
                self.fort_masks = None
                return None
        elif bridge is not None:
            bridge.pack(ants, self.units, WIDTH)
        else:
            rows = []
            append = rows.append
            for ant in ants:
                worker = ant.worker
                cell = ant.scent_cell if worker else None
                append((ant.x, ant.y, ant.colony["id"], worker, ant.speed, ant.angle,
                        ant.recoil_x, ant.recoil_y, ant.cargo if worker else False,
                        -1 if cell is None else cell[1]*WIDTH+cell[0],
                        ant.scent_steps if worker else 0,
                        -1 if ant.camp_target is None else ant.camp_target,
                        ant.ready, ant.is_hero))
            self.units[:count] = rows
        _scout(self.tiles, self.units, self.order, self.veins, count, self.scouts)
        draws = race.economy_rng.random
        if self.store is not None:
            bridge.draw_indexed(count, self.order, self.units, self.scouts, self.rng, draws)
        elif bridge is not None:
            bridge.draw_randoms(ants, self.scouts, self.rng, draws)
        else:
            explorers = np.flatnonzero((self.scouts[:count] < 0) &
                                       (self.units[:count, WORKER] != 0) & (self.units[:count, CARGO] == 0))
            if explorers.size:
                # Random.uniform(-.23, .23) is -.23 + .46 * random().
                self.rng[explorers] = [(draws() < .84, -.23+.46*draws()) for _ in explorers]
        _move(self.tiles, self.units, self.order, count, self.forts, self.targets, self.allies, self.veins,
              self.scouts, self.rng, self.grids, self.paths, self.depths, self.valid,
              self.queue, duel, self.result, self.buckets,
              self.query_cache, self.query_valid, self.team_words, self.trail_seen,
              self.open_area, self.homes, self.posts if posted else None, self.radii if posted else None,
              self.ore_forts)
        if self.store is not None:
            _attacks(self.tiles, self.units, self.order, self.result, count, self.allies,
                     race.tick, self.hits, self.buckets, self.query_cache, self.query_valid,
                     self.team_words, self.economy, self.store.flags, self.store.contacts)
        else:
            _attacks(self.tiles, self.units, self.order, self.result, count, self.allies,
                     race.tick, self.hits, self.buckets, self.query_cache, self.query_valid,
                     self.team_words)
        if self.store is None and bridge is not None:
            bridge.apply(ants, self.units, self.result, WIDTH)
        elif self.store is None:
            for ant, (x, y, angle, site, cell, scent) in zip(ants, self.result[:count].tolist()):
                ant.x, ant.y = x, y
                ant.recoil_x *= .42
                ant.recoil_y *= .42
                if ant.worker:
                    ant.angle = angle
                    if ant.cargo:
                        cell = int(cell)
                        ant.scent_cell = None if cell < 0 else (cell%WIDTH, cell//WIDTH)
                        ant.scent_steps = int(scent)
                    else:
                        site = None if site < 0 else int(site)
                        if site != ant.site:
                            ant.site, ant.dig_ticks = site, 0
        if self.native_tick:
            strikes, self.victim_indices = bridge.collect_strikes(ants, self.hits, race.rng.randrange, race.tick)
            if strikes:
                # A lethal strike may compact the live list before mining.
                self.economy_refs = ants.copy()
            return strikes
        strikes = {}
        hitters = np.flatnonzero(self.hits[:count, 0] >= 0)
        for i in hitters:
            ant = ants[i]
            for j in self.hits[i]:
                if j < 0:
                    break
                victim = ants[j]
                self.victim_indices[victim] = j
                strikes.setdefault(victim, []).append(ant)
            ant.ready = race.tick + (race.rng.randrange(5, 8) if ant.is_hero else race.rng.randrange(10, 17))
        return strikes

    def update_fort_masks(self):
        count = self.moved_count
        if not count:
            self.fort_masks = None
            return
        self.dead[:count] = False
        for victim, i in self.victim_indices.items():
            if victim.hp <= 0:
                self.dead[i] = True
            else:
                self.result[i, SX] = victim.x
                self.result[i, SY] = victim.y
        self.fort_masks = _fort_masks(self.units, self.order, self.result, count, self.forts, self.radii, self.dead, self.fort_tiles)

    def resolve_combat(self, race, strikes):
        if not strikes:
            return
        if (self.indexed_combat
                and "_strike_damage" not in race.__dict__
                and "shove" not in race.map.__dict__ and "clear" not in race.map.__dict__
                and "open" not in race.map.__dict__):
            bridge.resolve_indexed_combat(self.store, race, strikes, self.tiles, self.forts,
                                          self.radii, *self.combat_types, hypot, cos, sin,
                                          LEFT, RIGHT, TOP, BOTTOM)
        else:
            from reel_war import Capture, Hit
            bridge.resolve_combat(race, strikes, Capture, Hit, hypot, cos, sin)

    def quiet_captures(self, race, knockback_hold, warning):
        return (self.native_tick and self.fort_masks is not None
                and (race.truce is None or race.truce_ended is not None)
                and "_siege_occupants" not in race.__dict__
                and bridge.quiet_sieges(race.forts, self.fort_masks, knockback_hold, warning))

    def settle_economy(self, race, mine_ticks):
        if (self.economy_tick != race.tick or race.living_bridge is not None
                or "_home" in race.__dict__ or len(race.food) != len(self.veins)):
            return False
        self.economy_tick = -1
        for i, vein in enumerate(race.food):
            self.ore[i] = vein["value"]
        dropoffs = self.forts
        if self.ore_forts is not None:
            dropoffs = self.ore_forts
            for i,owner in enumerate(race._ore_dropoff_owners()):
                dropoffs[i,2] = -1 if owner is None else owner
        count = _economy_actions(self.tiles, self.units, self.order, self.result, self.economy, self.moved_count,
                                 self.dead, dropoffs, self.veins, self.paths, self.depths, self.valid,
                                 self.queue, self.ore, mine_ticks, self.actions, self.fort_tiles)
        bridge.apply_economy(race, self.economy_refs, self.actions, count)
        return True
