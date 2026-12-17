# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
"""Optional native marshal layer, with no game decisions."""
from libc.stdint cimport int64_t
from libc.math cimport ceil, sqrt, fabs

import numpy as np

TICK_API = 1
STATE_API = 2
GARRISON_API = 1
HERO_FLAG_API = 1
LIFESTEAL_CUTOFF_API = 1

cdef enum Unit:
    X, Y, TEAM, WORKER, SPEED, ANGLE, RX, RY, CARGO, CELL, SCENT, CAMP, READY, HERO

def pack(list ants, double[:, ::1] units, int width, int64_t[:, ::1] economy=None, object posted=None):
    cdef int i
    cdef object a, cell, camp, site
    cdef bint worker
    if units.shape[0] < len(ants) or units.shape[1] != 14 or width <= 0:
        raise ValueError("Unexpected Ore Siege unit buffer")
    if economy is not None and (economy.shape[0] < len(ants) or economy.shape[1] != 2):
        raise ValueError("Unexpected Ore Siege economy buffer")
    for i in range(len(ants)):
        a = ants[i]
        worker = a.worker
        if economy is not None:
            if (a.garrison is not None and (posted is None or a not in posted)) or a.opening or a.rally_target is not None:
                return False
            if worker:
                site = a.site
                economy[i,0], economy[i,1] = (-1 if site is None else site), a.dig_ticks
        cell = a.scent_cell if worker else None
        camp = a.camp_target
        units[i,<int>X], units[i,<int>Y] = a.x, a.y
        units[i,<int>TEAM] = a.colony["id"]
        units[i,<int>WORKER] = worker
        units[i,<int>SPEED], units[i,<int>ANGLE] = a.speed, a.angle
        units[i,<int>RX], units[i,<int>RY] = a.recoil_x, a.recoil_y
        units[i,<int>CARGO] = a.cargo if worker else 0
        units[i,<int>CELL] = -1 if cell is None else <int>cell[1]*width + <int>cell[0]
        units[i,<int>SCENT] = a.scent_steps if worker else 0
        units[i,<int>CAMP] = -1 if camp is None else camp
        units[i,<int>READY], units[i,<int>HERO] = a.ready, a.is_hero
    return True

def draw_randoms(list ants, int64_t[::1] scouts, double[:, ::1] draws, object random):
    cdef int i
    cdef object a
    if scouts.shape[0] < len(ants) or draws.shape[0] < len(ants) or draws.shape[1] != 2:
        raise ValueError("Unexpected Ore Siege random draw buffer")
    for i in range(len(ants)):
        if scouts[i] < 0:
            a = ants[i]
            if a.worker and not a.cargo:
                draws[i,0] = <double>random() < .84
                draws[i,1] = -.23 + .46*<double>random()

def apply(list ants, double[:, ::1] units, double[:, ::1] result, int width):
    cdef int i, index
    cdef object a, site
    if (units.shape[0] < len(ants) or units.shape[1] != 14
            or result.shape[0] < len(ants) or result.shape[1] != 6 or width <= 0):
        raise ValueError("Unexpected Ore Siege result buffer")
    for i in range(len(ants)):
        a = ants[i]
        a.x, a.y = result[i,0], result[i,1]
        a.recoil_x, a.recoil_y = units[i,<int>RX]*.42, units[i,<int>RY]*.42
        if units[i,<int>WORKER]:
            a.angle = result[i,2]
            if units[i,<int>CARGO]:
                if result[i,4] != units[i,<int>CELL]:
                    index = <int>result[i,4]
                    a.scent_cell = (index % width, index // width)
                    a.scent_steps = <int>result[i,5]
            else:
                index = <int>result[i,3]
                site = None if index < 0 else index
                if site != a.site:
                    a.site, a.dig_ticks = site, 0


# Keep record ordering and Random calls in the same Python objects, while
# iterating the numeric target rows without boxing NumPy scalars.
def collect_strikes(list ants, int64_t[:, ::1] hits, object randrange, int tick):
    cdef int i, k, j, n = len(ants)
    cdef object attacker, victim
    cdef dict strikes = {}, indices = {}
    if hits.shape[0] < n or hits.shape[1] != 3:
        raise ValueError("Unexpected Ore Siege attack buffer")
    for i in range(n):
        if hits[i,0] < 0:
            continue
        attacker = ants[i]
        for k in range(3):
            j = <int>hits[i,k]
            if j < 0:
                break
            if j >= n:
                raise IndexError("Unexpected Ore Siege target index")
            victim = ants[j]
            strikes.setdefault(victim, []).append(attacker)
            indices[victim] = j
        attacker.ready = tick + (randrange(5, 8) if attacker.is_hero else randrange(10, 17))
    return strikes, indices


def apply_economy(object race, list refs, int64_t[:, ::1] actions, int count):
    cdef int i, index, command, target
    cdef object ant, food
    if actions.shape[1] != 3 or not 0 <= count <= actions.shape[0]:
        raise ValueError("Unexpected Ore Siege economy actions")
    for i in range(count):
        index = <int>actions[i,0]
        if not 0 <= index < len(refs):
            raise IndexError("Unexpected Ore Siege worker index")
        ant = refs[index]
        command = <int>actions[i,1]
        if command == 1:
            ant.dig_ticks = <int>actions[i,2]
        elif command == 2:
            target = <int>actions[i,2]
            if not 0 <= target < len(race.food):
                raise IndexError("Unexpected Ore Siege ore index")
            food = race.food[target]
            race._extract_ore(ant, food)
        elif command == 3:
            target = <int>actions[i,2]
            if not 0 <= target < len(race.forts):
                raise IndexError("Unexpected Ore Siege delivery site")
            race._deliver(ant, target)
        else:
            raise ValueError("Unexpected Ore Siege economy command")


def quiet_sieges(list forts, const unsigned char[::1] masks, int knockback_hold, int warning):
    """Advance siege progress only when no warning, save, or transfer needs processing."""
    cdef int n = len(forts)
    cdef int next_owner[16]
    cdef int next_ticks[16]
    cdef bint next_contested[16]
    cdef bint changed[16]
    cdef int i, mask, team, previous, old_ticks, hold
    cdef object fort, siege, current
    if n > 16 or len(masks) != n:
        return False
    # Preflight the entire list before writing: a fallback never replays a
    # partially advanced tick, and simultaneous captures stay on the oracle.
    for i in range(n):
        fort = forts[i]
        siege = fort.siege
        mask = masks[i]
        if mask > 15:
            return False
        current = siege.owner
        previous = -1 if current is None else current
        if previous > 3:
            return False
        old_ticks = siege.ticks
        hold = fort.hold
        if mask in (1, 2, 4, 8):
            team = 0 if mask == 1 else 1 if mask == 2 else 2 if mask == 4 else 3
            if team == fort.owner:
                team = -1
        else:
            team = -1
        next_owner[i] = team
        next_ticks[i] = 0 if team < 0 else (old_ticks + 1 if previous == team else 1)
        next_contested[i] = (mask & (mask-1)) != 0
        changed[i] = (next_ticks[i] != old_ticks or team != previous
                      or next_contested[i] != siege.contested)
        if (next_ticks[i] >= hold or
                (fort.owner is not None and (
                    next_ticks[i] == hold - warning or
                    (old_ticks >= knockback_hold and (previous < 0 or not (mask & (1 << previous)))) or
                    (old_ticks >= hold-warning and previous != team)
                ))):
            return False
    for i in range(n):
        if not changed[i]:
            continue
        siege = forts[i].siege
        siege.owner = None if next_owner[i] < 0 else next_owner[i]
        siege.ticks = next_ticks[i]
        siege.contested = bool(next_contested[i])
    return True


def resolve_combat(object race, dict strikes, object capture_type, object hit_type,
                   object hypot, object cos, object sin):
    """Apply already-selected strikes in the original victim/attacker order."""
    cdef dict damage = {}, positions = {}
    cdef set dead = set()
    cdef object victim, attackers, attacker
    cdef int tick = race.tick
    cdef int amount, team, other
    cdef double x, y, ax, ay, dx, dy, distance
    if not strikes:
        return
    if race.first_hit is None:
        race.first_hit = tick
    # All damage samples the unmodified contact positions.
    for victim, attackers in strikes.items():
        if not attackers:
            raise ValueError("Empty Ore Siege strike group")
        amount = 0
        for attacker in attackers:
            amount += race._strike_damage(attacker)
        damage[victim] = amount
        positions[victim] = (victim.x, victim.y)
    for attackers in strikes.values():
        attacker = attackers[len(attackers)-1]
        if attacker not in positions:
            positions[attacker] = (attacker.x, attacker.y)
    for victim, attackers in strikes.items():
        victim.hp -= damage[victim]
        victim.hit_at = tick
        x, y = positions[victim]
        attacker = attackers[len(attackers)-1]
        ax, ay = positions[attacker]
        team, other = attacker.colony["id"], victim.colony["id"]
        if victim.hp <= 0:
            dead.add(victim)
            race._record_defeat(attacker, victim)
            race.capture_marks.append(capture_type(tick, (ax, ay), (x, y), team, other))
            race.last_loss[other] = tick
        else:
            distance = hypot(x-ax, y-ay)
            if distance:
                dx, dy = (x-ax)/distance, (y-ay)/distance
            else:
                dx, dy = cos(victim.angle), sin(victim.angle)
            victim.x, victim.y = race.map.shove(x, y, .83*dx, .83*dy)
            victim.recoil_x, victim.recoil_y = .24*dx, .24*dy
            race.hit_marks.append(hit_type(tick, (x, y), (victim.x, victim.y), other, (dx, dy), damage[victim]))
    if race.lifesteal and not race.overtime:
        excluded = race._lifesteal_excluded_ant()
        for attackers in strikes.values():
            for attacker in attackers:
                if (0 < attacker.hp < attacker.max_hp and race.heal_rng.random() < race.lifesteal
                        and attacker is not excluded):
                    attacker.hp += 1
                    attacker.healed_at = tick
    if dead:
        race.ants[:] = [ant for ant in race.ants if ant not in dead]


cdef class NativeState
cdef object _STATE_TOKEN = object()

cdef class NativeAnt:
    """Python-facing events and art, with numeric state owned by a stable slot."""
    cdef NativeState store
    cdef Py_ssize_t slot
    cdef dict __dict__
    cdef tuple snapshot_keys
    cdef str legacy_type
    cdef object _colony
    cdef public int hp, max_hp, hit_at, healed_at, surge_until
    cdef public bint guard
    cdef public object garrison, rally_target, opening

    def __cinit__(self, NativeState store not None, Py_ssize_t slot, token):
        if token is not _STATE_TOKEN or not 0 <= slot < store.used:
            raise TypeError("Create Ore Siege actors through NativeState.add")
        self.store, self.slot = store, slot

    cdef object _read_real(self, int column, int bit):
        cdef double value = self.store.unit_view[self.slot,column]
        if self.store.flag_view[self.slot] & bit:
            return int(value)
        return value

    cdef void _write_real(self, int column, int bit, object value) except *:
        self.store.unit_view[self.slot,column] = value
        if type(value) is int:
            self.store.flag_view[self.slot] |= bit
        else:
            self.store.flag_view[self.slot] &= 255 ^ bit

    def reel_state_snapshot(self):
        """Preserve the reference record, including int-versus-float at birth."""
        state = {name: getattr(self, name) for name in self.snapshot_keys}
        for name,value in vars(self).items():
            if name not in state:
                state[name] = value
        return self.legacy_type, state

    property colony:
        def __get__(self):
            return self._colony
        def __set__(self, colony):
            self._colony = colony
            self.store.unit_view[self.slot,<int>TEAM] = colony["id"]

    property scent_cell:
        def __get__(self):
            cdef int cell = <int>self.store.unit_view[self.slot,<int>CELL]
            if cell < 0:
                return None
            return (cell % self.store.width, cell // self.store.width)
        def __set__(self, cell):
            self.store.unit_view[self.slot,<int>CELL] = -1 if cell is None else cell[1]*self.store.width+cell[0]

    property site:
        def __get__(self):
            cdef int site = <int>self.store.economy_view[self.slot,0]
            return None if site < 0 else site
        def __set__(self, site):
            self.store.economy_view[self.slot,0] = -1 if site is None else site

    property dig_ticks:
        def __get__(self):
            return self.store.economy_view[self.slot,1]
        def __set__(self, value):
            self.store.economy_view[self.slot,1] = value

    property x:
        def __get__(self):
            return self._read_real(<int>X, 1)
        def __set__(self, value):
            self._write_real(<int>X, 1, value)

    property y:
        def __get__(self):
            return self._read_real(<int>Y, 2)
        def __set__(self, value):
            self._write_real(<int>Y, 2, value)

    property angle:
        def __get__(self):
            return self._read_real(<int>ANGLE, 4)
        def __set__(self, value):
            self._write_real(<int>ANGLE, 4, value)

    property speed:
        def __get__(self):
            return self._read_real(<int>SPEED, 8)
        def __set__(self, value):
            self._write_real(<int>SPEED, 8, value)

    property recoil_x:
        def __get__(self):
            return self._read_real(<int>RX, 16)
        def __set__(self, value):
            self._write_real(<int>RX, 16, value)

    property recoil_y:
        def __get__(self):
            return self._read_real(<int>RY, 32)
        def __set__(self, value):
            self._write_real(<int>RY, 32, value)

    property ready:
        def __get__(self):
            return <int>self.store.unit_view[self.slot,<int>READY]
        def __set__(self, value):
            self.store.unit_view[self.slot,<int>READY] = value

    property is_hero:
        def __get__(self):
            return bool(self.store.unit_view[self.slot,<int>HERO])
        def __set__(self, value):
            self.store.unit_view[self.slot,<int>HERO] = bool(value)

    property camp_target:
        def __get__(self):
            cdef int value = <int>self.store.unit_view[self.slot,<int>CAMP]
            return None if value < 0 else value
        def __set__(self, value):
            self.store.unit_view[self.slot,<int>CAMP] = -1 if value is None else value

    property worker:
        def __get__(self):
            return bool(self.store.unit_view[self.slot,<int>WORKER])
        def __set__(self, value):
            self.store.unit_view[self.slot,<int>WORKER] = value

    property cargo:
        def __get__(self):
            return bool(self.store.unit_view[self.slot,<int>CARGO])
        def __set__(self, value):
            self.store.unit_view[self.slot,<int>CARGO] = value

    property scent_steps:
        def __get__(self):
            return <int>self.store.unit_view[self.slot,<int>SCENT]
        def __set__(self, value):
            self.store.unit_view[self.slot,<int>SCENT] = value

# The arrays never reuse a row while a render event can still hold the old
# actor (e.g. a defeated hero or a flood participant). Growth updates the
# shared storage object without changing any live actor's slot.
cdef class NativeState:
    cdef readonly object units, economy, flags, contacts
    cdef double[:, ::1] unit_view, contact_view
    cdef int64_t[:, ::1] economy_view
    cdef unsigned char[::1] flag_view
    cdef Py_ssize_t used
    cdef int width

    def __init__(self, int width):
        if width < 1:
            raise ValueError("Missing Ore Siege board width")
        self.width = width
        self._grow(256)

    cdef void _grow(self, Py_ssize_t capacity) except *:
        units = np.zeros((capacity, 14), dtype=np.float64)
        economy = np.zeros((capacity, 2), dtype=np.int64)
        flags = np.zeros(capacity, dtype=np.uint8)
        contacts = np.empty((capacity, 2), dtype=np.float64)
        if self.used:
            units[:self.used] = self.units[:self.used]
            economy[:self.used] = self.economy[:self.used]
            flags[:self.used] = self.flags[:self.used]
        self.units, self.economy, self.flags, self.contacts = units, economy, flags, contacts
        self.unit_view, self.economy_view, self.flag_view = units, economy, flags
        self.contact_view = contacts

    def add(self, legacy):
        cdef NativeAnt ant
        if self.used == self.unit_view.shape[0]:
            self._grow(2*self.used)
        new_slot = self.used
        self.used += 1
        ant = NativeAnt(self, new_slot, _STATE_TOKEN)
        ant.legacy_type = type(legacy).__name__
        ant.snapshot_keys = tuple(vars(legacy))
        ant.camp_target = None
        ant.scent_cell = None
        ant.site = None
        ant.worker = legacy.worker
        for name, value in vars(legacy).items():
            setattr(ant, name, value)
        return ant

    def warrior_population(self, list ants):
        cdef Py_ssize_t i
        cdef NativeAnt ant
        cdef int team
        cdef int counts[4]
        counts[0] = counts[1] = counts[2] = counts[3] = 0
        for i in range(len(ants)):
            if type(ants[i]) is not NativeAnt:
                return None
            ant = <NativeAnt>ants[i]
            if ant.store is not self:
                return None
            if not self.unit_view[ant.slot,<int>WORKER]:
                team = <int>self.unit_view[ant.slot,<int>TEAM]
                if not 0 <= team < 4:
                    return None
                counts[team] += 1
        return counts[0], counts[1], counts[2], counts[3]

    def order(self, list ants, int64_t[::1] indices, object posted=None):
        cdef Py_ssize_t i
        cdef NativeAnt ant
        if indices.shape[0] < len(ants):
            raise ValueError("Unexpected Ore Siege order buffer")
        for i in range(len(ants)):
            if type(ants[i]) is not NativeAnt:
                return False
            ant = <NativeAnt>ants[i]
            if (ant.store is not self or (ant.garrison is not None and (posted is None or ant not in posted))
                    or ant.opening or ant.rally_target is not None):
                return False
            indices[i] = ant.slot
        return True


def draw_indexed(int count, const int64_t[::1] order, const double[:, ::1] units,
                 const int64_t[::1] scouts, double[:, ::1] draws, random):
    cdef Py_ssize_t i, row
    if (count < 0 or order.shape[0] < count or units.shape[1] != 14
            or scouts.shape[0] < count or draws.shape[0] < count or draws.shape[1] != 2):
        raise ValueError("Unexpected Ore Siege random draw buffer")
    for i in range(count):
        row = order[i]
        if not 0 <= row < units.shape[0]:
            raise IndexError("Unexpected Ore Siege state slot")
        if scouts[i] < 0 and units[row,<int>WORKER] and not units[row,<int>CARGO]:
            draws[i,0] = <double>random() < .84
            draws[i,1] = -.23 + .46*<double>random()



cdef bint _shove_clear(const unsigned char[:, ::1] tiles, double x, double y,
                       double tx, double ty, object hypot,
                       int left, int right, int top, int bottom) except *:
    cdef double dx = tx-x, dy = ty-y
    cdef double trial = sqrt(dx*dx+dy*dy)*3.
    cdef int steps = <int>ceil(trial)
    cdef int i
    cdef double sx, sy
    # For game-sized deltas this margin encompasses both precise norm
    # rounding and the multiply rounding near sample-count boundaries.
    if steps-trial < 1e-10 or trial-(steps-1) < 1e-10:
        steps = <int>ceil(<double>hypot(dx,dy)*3.)
    steps = max(1,steps)
    dx, dy = dx/steps, dy/steps
    for i in range(1,steps+1):
        sx, sy = x+dx*i, y+dy*i
        if not (left <= sx < right+1 and top <= sy < bottom+1):
            return False
        if tiles[<int>sy,<int>sx] != 0:
            return False
    return True


def resolve_indexed_combat(NativeState store, object race, dict strikes,
                           const unsigned char[:, ::1] tiles,
                           const int64_t[:, ::1] forts, const double[::1] radii,
                           object capture_type, object hit_type, object hypot,
                           object cos, object sin, int left, int right, int top, int bottom):
    """Resolve the same strike groups against their frozen contact coordinates."""
    cdef dict damage = {}
    cdef set dead = set()
    cdef NativeAnt victim, attacker
    cdef object attackers
    cdef int i, j, team, other, amount, hit, tick = race.tick
    cdef Py_ssize_t v, a
    cdef double x,y,ax,ay,dx,dy,distance,tx,ty,scale
    cdef bint territory = race.territory_damage
    cdef double left_dist, right_dist
    cdef double[:, ::1] units = store.unit_view, contact = store.contact_view
    if (tiles.shape[0] <= bottom or tiles.shape[1] <= right or not 0 <= left <= right
            or not 0 <= top <= bottom or forts.shape[1] != 3 or forts.shape[0] != radii.shape[0]):
        raise ValueError("Invalid Ore Siege combat geometry")
    if not strikes:
        return
    if race.first_hit is None:
        race.first_hit = tick
    # Ordered per-victim damage evaluation matters for the territory cue.
    for victim, attackers in strikes.items():
        if victim.store is not store:
            raise ValueError("Ore Siege victim belongs to another store")
        if not attackers:
            raise ValueError("Empty Ore Siege strike group")
        amount = 0
        for attacker in attackers:
            if attacker.store is not store:
                raise ValueError("Ore Siege attacker belongs to another store")
            a = attacker.slot
            if units[a,<int>HERO]:
                amount += 4
                continue
            hit = 2 if 0 < attacker.surge_until and tick <= attacker.surge_until else 1
            if territory:
                team = <int>units[a,<int>TEAM]
                for j in range(forts.shape[0]):
                    if forts[j,2] != team:
                        continue
                    dx,dy = contact[a,0]-forts[j,0], contact[a,1]-forts[j,1]
                    left_dist, right_dist = dx*dx+dy*dy, radii[j]*radii[j]
                    if (left_dist < right_dist-1e-12 or
                            (left_dist <= right_dist+1e-12 and hypot(dx,dy) <= radii[j])):
                        hit *= 2
                        race.first_territory_hits.setdefault(hit,(tick,team))
                        break
            amount += hit
        damage[victim] = amount
    for victim, attackers in strikes.items():
        v = victim.slot
        attacker = attackers[len(attackers)-1]
        a = attacker.slot
        victim.hp -= damage[victim]
        victim.hit_at = tick
        x,y = contact[v,0],contact[v,1]
        ax,ay = contact[a,0],contact[a,1]
        team,other = <int>units[a,<int>TEAM],<int>units[v,<int>TEAM]
        if victim.hp <= 0:
            dead.add(victim)
            race._record_defeat(attacker,victim)
            race.capture_marks.append(capture_type(tick,(ax,ay),(x,y),team,other))
            race.last_loss[other] = tick
        else:
            distance = hypot(x-ax,y-ay)
            if distance:
                dx,dy = (x-ax)/distance,(y-ay)/distance
            else:
                dx,dy = cos(victim.angle),sin(victim.angle)
            tx,ty = x,y
            dx,dy = .83*dx,.83*dy
            for scale in (1.,.75,.5,.25):
                if _shove_clear(tiles,x,y,x+dx*scale,y+dy*scale,hypot,left,right,top,bottom):
                    tx,ty = x+dx*scale,y+dy*scale
                    break
            units[v,<int>X],units[v,<int>Y] = tx,ty
            # Scale recoil by the unscaled direction, not the attempted shove.
            if distance:
                dx,dy = (x-ax)/distance,(y-ay)/distance
            else:
                dx,dy = cos(victim.angle),sin(victim.angle)
            units[v,<int>RX],units[v,<int>RY] = .24*dx,.24*dy
            race.hit_marks.append(hit_type(tick,(x,y),(tx,ty),other,(dx,dy),damage[victim]))
    if race.lifesteal and not race.overtime:
        excluded = race._lifesteal_excluded_ant()
        for attackers in strikes.values():
            for attacker in attackers:
                if (0 < attacker.hp < attacker.max_hp and race.heal_rng.random() < race.lifesteal
                        and attacker is not excluded):
                    attacker.hp += 1
                    attacker.healed_at = tick
    if dead:
        race.ants[:] = [ant for ant in race.ants if ant not in dead]
