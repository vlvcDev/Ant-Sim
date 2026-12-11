# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
"""Optional native marshal layer, with no game decisions."""
from libc.stdint cimport int64_t

TICK_API = 1

cdef enum Unit:
    X, Y, TEAM, WORKER, SPEED, ANGLE, RX, RY, CARGO, CELL, SCENT, CAMP, READY, HERO

def pack(list ants, double[:, ::1] units, int width, int64_t[:, ::1] economy=None):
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
            if a.garrison is not None or a.opening or a.rally_target is not None:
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
        units[i,<int>READY], units[i,<int>HERO] = a.ready, a.hero_until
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
        attacker.ready = tick + (randrange(5, 8) if attacker.hero_until else randrange(10, 17))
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
            race.hit_marks.append(hit_type(tick, (x, y), (victim.x, victim.y), other))
    if race.lifesteal and not race.overtime:
        for attackers in strikes.values():
            for attacker in attackers:
                if 0 < attacker.hp < attacker.max_hp and race.heal_rng.random() < race.lifesteal:
                    attacker.hp += 1
                    attacker.healed_at = tick
    if dead:
        race.ants[:] = [ant for ant in race.ants if ant not in dead]
