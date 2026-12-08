"""Ant Arena's seeded, resource-free Last Nest Standing mode."""

from collections import deque
from dataclasses import dataclass, field
from math import cos, hypot, pi, sin
from random import Random

from reel_race import CAPTURE_FLASH, Capture, LOSS_FLASH
from reel_roster import make_roster
from reel_timing import FPS
from reel_war_map import CAMP_CENTERS, STARTS, WarMap

HOLD_TICKS = 3 * FPS
RING_RADIUS = 3.8
STARTING_ANTS = 14
GUARDS = 4
CAMP_RADIUS = 2.7
CAMP_HOLD = 45
REINFORCEMENTS = 4
MAX_HP = 4
HIT_FLASH = 8
HEALTH_VISIBLE = 34


@dataclass(eq=False)
class WarAnt:
    x: float
    y: float
    colony: dict
    guard: bool
    angle: float
    speed: float
    ready: int
    camp_target: int | None = None
    garrison: int | None = None
    hp: int = MAX_HP
    hit_at: int = -HEALTH_VISIBLE
    recoil_x: float = 0
    recoil_y: float = 0


@dataclass(frozen=True)
class Hit:
    tick: int
    contact: tuple[float, float]
    displaced: tuple[float, float]
    team: int


@dataclass
class Siege:
    owner: int | None = None
    ticks: int = 0
    contested: bool = False

    def update(self, occupants, defender=None, hold=HOLD_TICKS):
        self.contested = len(occupants) > 1
        attacker = next(iter(occupants)) if len(occupants) == 1 and defender not in occupants else None
        if attacker is None:
            self.owner, self.ticks = None, 0
        else:
            self.ticks = self.ticks + 1 if self.owner == attacker else 1
            self.owner = attacker
        return self.owner if self.ticks >= hold else None


@dataclass
class Camp:
    center: tuple[int, int]
    owner: int | None = None
    siege: Siege = field(default_factory=Siege)


class War:
    layout = "war"

    def __init__(self, seed):
        self.rng = Random(f"ant-arena/war/v1/{seed}")
        self.teams = make_roster(seed)
        self.food = ()
        self.maps = ()
        self.tick = 0
        self.scores = [0] * len(self.teams)
        self.capture_marks = deque()
        self.hit_marks = deque()
        self.first_hit = None
        self.knockback_breaks = []
        self.duel_at = None
        self.last_loss = [-LOSS_FLASH] * len(self.teams)
        self.sieges = [Siege() for _ in self.teams]
        self.fallen = set()
        self.taken = []
        self.ants = []
        self.map = WarMap(seed)
        self.cave = self.map.tiles
        self.camps = [Camp(center) for center in CAMP_CENTERS]
        self.recruited = []
        positions = list(STARTS)
        self.rng.shuffle(positions)
        self.centers = tuple(positions)
        self.nests = [{"id": i, "position": (x - 1, y - 1), "size": 2,
                       "color": team.color}
                      for i, ((x, y), team) in enumerate(zip(self.centers, self.teams))]
        for team, (x, y) in enumerate(self.centers):
            phase = self.rng.random() * 2 * pi
            nearby = sorted(range(len(self.camps)-1), key=lambda k: hypot(
                x-self.camps[k].center[0], y-self.camps[k].center[1]))[:2]
            self.rng.shuffle(nearby)
            for unit in range(STARTING_ANTS):
                guard = unit < GUARDS
                a = phase + 2 * pi * unit / (GUARDS if guard else STARTING_ANTS - GUARDS)
                r = 1.35 if guard else 2.9

                # Some raiders split off for the nearest camps; the rest
                # keep the main assault moving toward a rival nest.
                camp = (nearby[0] if unit < 8 else nearby[1] if unit < 10 else
                        len(self.camps)-1 if unit < 12 else None) if not guard else None
                self.ants.append(WarAnt(x + r*cos(a), y + r*sin(a), self.nests[team], guard,
                                        a, self.rng.uniform(.14, .215), self.rng.randrange(14), camp))
        self.targets = {}
        self._choose_targets()

    @property
    def finished(self):
        return len(self.leaders()) <= 1

    def leaders(self):
        return tuple(i for i in range(len(self.teams)) if i not in self.fallen)

    def population(self, team):
        return sum(ant.colony["id"] == team for ant in self.ants)

    def camp_count(self, team):
        return sum(camp.owner == team for camp in self.camps)

    def recent_loss(self, team):
        return self.tick - self.last_loss[team] < LOSS_FLASH

    def delivery_flash(self, team):
        return 0, 0

    def _choose_targets(self):
        alive = self.leaders()
        for team in alive:
            if self.targets.get(team) in alive:
                continue
            x, y = self.centers[team]
            # Teams commit to a target until it falls. Distance is only a
            # preference: sometimes two teams converge on the same nest.
            options = [other for other in alive if other != team]
            if options:
                self.targets[team] = min(options, key=lambda other: hypot(
                    x-self.centers[other][0], y-self.centers[other][1]) + self.rng.uniform(0, 17))

    def _movement(self, ant, positions, duel=False):
        x, y = positions[ant]
        team = ant.colony["id"]
        at_camp = ant.garrison is not None and self.camps[ant.garrison].owner == team
        defending = ant.guard or at_camp
        hx, hy = self.camps[ant.garrison].center if at_camp else self.centers[team]
        patrol = CAMP_RADIUS + .55 if at_camp else RING_RADIUS + .65
        enemies = [(hypot(x-ex, y-ey), enemy)
                   for enemy, (ex, ey) in positions.items()
                   if enemy.colony is not ant.colony
                   and (not defending or hypot(ex-hx, ey-hy) <= patrol)]
        pursuit = 4.4
        if duel and not defending:
            gx, gy = self.centers[self.targets[team]]
            # In a final duel, raiders don't peel off to chase stragglers.
            # They still fight at contact and clear defenders at the ring.
            pursuit = 3.3 if hypot(x-gx, y-gy) <= RING_RADIUS + 1 else 1.05
        visible = [(dist, enemy) for dist, enemy in enemies
                   if dist < pursuit and self.map.clear(x, y, *positions[enemy])]
        if visible:
            _, rival = min(visible, key=lambda e: e[0])
            tx, ty = positions[rival]
        elif defending:
            tx, ty = hx + 1.35*cos(ant.angle), hy + 1.35*sin(ant.angle)
        elif (not duel and ant.camp_target is not None
              and self.camps[ant.camp_target].owner != team):
            tx, ty = self.camps[ant.camp_target].center
            tx, ty = tx + 1.25*cos(ant.angle), ty + 1.25*sin(ant.angle)
        else:
            tx, ty = self.centers[self.targets[team]]
            tx, ty = tx + 1.65*cos(ant.angle), ty + 1.65*sin(ant.angle)
        tx, ty = self.map.waypoint(x, y, tx, ty)
        dx, dy = tx-x, ty-y
        distance = hypot(dx, dy)
        scale = 1 / max(distance, .55)
        vx, vy = dx * scale, dy * scale
        # Keep units readable as individuals instead of a single stacked dot.
        for ally, (ox, oy) in positions.items():
            if ally is ant or ally.colony is not ant.colony:
                continue
            d = hypot(x-ox, y-oy)
            if 0 < d < .95:
                vx += (x-ox) / d * (.95-d)
                vy += (y-oy) / d * (.95-d)
        pace = ant.speed * (1.16 if duel and not defending else 1) / max(1, hypot(vx, vy))
        position = self.map.slide(x, y, x + vx*pace + ant.recoil_x, y + vy*pace + ant.recoil_y)
        ant.recoil_x *= .42
        ant.recoil_y *= .42
        return position

    def _fight(self):
        strikes = {}
        for ant in self.ants:
            if self.tick < ant.ready:
                continue
            reach = [(hypot(ant.x-enemy.x, ant.y-enemy.y), enemy)
                     for enemy in self.ants if ant.colony is not enemy.colony]
            visible = [(dist, enemy) for dist, enemy in reach
                       if dist <= .9 and self.map.clear(ant.x, ant.y, enemy.x, enemy.y)]
            if visible:
                _, rival = min(visible, key=lambda hit: hit[0])
                strikes.setdefault(rival, []).append(ant)
                ant.ready = self.tick + self.rng.randrange(10, 17)
        if strikes and self.first_hit is None:
            self.first_hit = self.tick
        dead = set()
        # Resolve simultaneous hits from the contact positions, not from
        # iteratively displaced positions.
        positions = {ant: (ant.x, ant.y) for ant in self.ants}
        for victim, attackers in strikes.items():
            victim.hp -= len(attackers)
            victim.hit_at = self.tick
            x, y = positions[victim]
            attacker = attackers[-1]
            ax, ay = positions[attacker]
            i, j = attacker.colony["id"], victim.colony["id"]
            if victim.hp <= 0:
                dead.add(victim)
                self.capture_marks.append(Capture(self.tick, (ax, ay), (x, y), i, j))
                self.last_loss[j] = self.tick
            else:
                distance = hypot(x-ax, y-ay)
                dx, dy = ((x-ax)/distance, (y-ay)/distance) if distance else (cos(victim.angle), sin(victim.angle))
                victim.x, victim.y = self.map.shove(x, y, .83*dx, .83*dy)
                victim.recoil_x, victim.recoil_y = .24*dx, .24*dy
                self.hit_marks.append(Hit(self.tick, (x, y), (victim.x, victim.y), j))
        self.ants[:] = [ant for ant in self.ants if ant not in dead]

    def _sieges(self):
        completed = []
        for team in self.leaders():
            x, y = self.centers[team]
            occupants = {a.colony["id"] for a in self.ants
                         if hypot(a.x-x, a.y-y) <= RING_RADIUS}
            siege = self.sieges[team]
            previous_attacker, previous_hold = siege.owner, siege.ticks
            winner = siege.update(occupants, team)
            if previous_hold >= FPS and previous_attacker not in occupants and any(
                h.tick == self.tick and h.team == previous_attacker
                and hypot(h.contact[0]-x, h.contact[1]-y) <= RING_RADIUS
                and hypot(h.displaced[0]-x, h.displaced[1]-y) > RING_RADIUS
                for h in reversed(self.hit_marks)
            ):
                self.knockback_breaks.append((self.tick, team, previous_hold))
            if winner is not None:
                completed.append((team, winner))
        # Apply same-tick results together rather than favoring roster order.
        for defender, winner in completed:
            self.fallen.add(defender)
            self.scores[winner] += 1
            self.taken.append((self.tick, winner, defender))
        if completed:
            for camp in self.camps:
                if camp.owner in self.fallen:
                    camp.owner = None
                    camp.siege = Siege()
            self.ants[:] = [ant for ant in self.ants if ant.colony["id"] not in self.fallen]
            self._choose_targets()
            if len(self.leaders()) == 2 and self.duel_at is None:
                self.duel_at = self.tick

    def _camps(self):
        claims = []
        for index, camp in enumerate(self.camps):
            x, y = camp.center
            occupants = {ant.colony["id"] for ant in self.ants
                         if hypot(ant.x-x, ant.y-y) <= CAMP_RADIUS}
            owner = camp.siege.update(occupants, defender=camp.owner, hold=CAMP_HOLD)
            if owner is not None:
                claims.append((index, owner))
        for index, owner in claims:
            camp = self.camps[index]
            previous = camp.owner
            camp.owner = owner
            camp.siege = Siege()
            self.recruited.append((self.tick, owner, index, previous))
            x, y = camp.center
            phase = self.rng.random() * 2*pi
            for j in range(REINFORCEMENTS):
                angle = phase + j * 2*pi / REINFORCEMENTS
                self.ants.append(WarAnt(x + 1.2*cos(angle), y + 1.2*sin(angle),
                                        self.nests[owner], False, angle,
                                        self.rng.uniform(.14, .215), self.tick + 10,
                                        garrison=index if j < 2 else None))

    def step(self):
        self.tick += 1
        while self.capture_marks and self.tick - self.capture_marks[0].tick >= CAPTURE_FLASH:
            self.capture_marks.popleft()
        while self.hit_marks and self.tick - self.hit_marks[0].tick >= HIT_FLASH:
            self.hit_marks.popleft()
        if self.finished:
            return
        positions = {a: (a.x, a.y) for a in self.ants}
        duel = len(self.leaders()) == 2
        for ant in self.ants:
            ant.x, ant.y = self._movement(ant, positions, duel)
        self._fight()
        self._sieges()
        if not self.finished:
            self._camps()
