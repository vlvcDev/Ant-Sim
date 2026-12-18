"""Ant Arena's seeded, resource-free Last Colony Standing mode."""

from abc import ABCMeta
from collections import Counter, deque
from dataclasses import dataclass, field
from math import cos, hypot, pi, sin
from random import Random

from reel_race import CAPTURE_FLASH, Capture, LOSS_FLASH
from reel_roster import make_roster
from reel_timing import FPS
from reel_war_map import WarMap
from reel_war_tunnel import CRACK_TICKS, choose_tunnel, scheduled_breach
from reel_war_strategy import OPENING_TICKS, OpeningOrder, opening_pattern, opening_styles

HOLD_TICKS = 3 * FPS
SIEGE_WARNING = FPS // 2
SIEGE_SAVE_FLASH = 12
RING_RADIUS = 3.8
MIN_ROLLED_ANTS = 24
MIN_STARTING_ANTS = 14
MAX_STARTING_ANTS = 64
GUARDS = 4
CAMP_RADIUS = 2.7
CAMP_HOLD = 45
REINFORCEMENTS = 4
SPAWN_INTERVAL = 4 * FPS
SPAWN_FLASH = 13
LOW_POPULATION = 6
RECOVERED_POPULATION = 12
MAX_HP = 4
LIFESTEAL_CHANCE = .80
OVERTIME_TICK = 60 * FPS
HEAL_FLASH = 11
RALLY_HOLD = FPS // 2
RALLY_ANTS = 6
RALLY_FLASH = FPS
HIT_FLASH = 8
HEALTH_VISIBLE = 34


def starting_count(seed, fixed=None):
    """Pick one shared starting size without consuming the combat RNG."""
    if fixed is None:
        return Random(f"ant-arena/war/starting-ants/v1/{seed}").randint(
            MIN_ROLLED_ANTS, MAX_STARTING_ANTS)
    if not isinstance(fixed, int) or not MIN_STARTING_ANTS <= fixed <= MAX_STARTING_ANTS:
        raise ValueError(f"Starting ants per colony must be {MIN_STARTING_ANTS}–{MAX_STARTING_ANTS}.")
    return fixed


def _large_formation(raiders):
    # Give the longer outside rings more ants so angular spacing remains
    # roughly even even at 64 per colony. All ranks fit the cleared disk.
    inner, middle = round(.23*raiders), round(.34*raiders)
    return [(r, 2*pi*(slot + rank*.32)/count)
            for rank, (r, count) in enumerate(zip((2.34, 3.35, 4.34),
                                                  (inner, middle, raiders-inner-middle)))
            for slot in range(count)]


@dataclass(eq=False)
class WarAnt(metaclass=ABCMeta):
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
    healed_at: int = -HEALTH_VISIBLE
    recoil_x: float = 0
    recoil_y: float = 0
    rally_target: int | None = None
    opening: OpeningOrder | None = None
    worker: bool = False
    surge_until: int = 0
    is_hero: bool = False
    max_hp: int = MAX_HP


@dataclass(frozen=True)
class Hit:
    tick: int
    contact: tuple[float, float]
    displaced: tuple[float, float]
    team: int
    direction: tuple[float, float] | None = None
    damage: int = 1
    fatal: bool = False


@dataclass(frozen=True)
class SiegeCue:
    tick: int
    fort: int
    kind: str


@dataclass(frozen=True)
class Rally:
    tick: int
    team: int
    fort: int
    target: int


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
class Fortress:
    center: tuple[int, int]
    owner: int | None = None
    home: bool = False
    siege: Siege = field(default_factory=Siege)
    next_spawn: int = SPAWN_INTERVAL
    spawned_at: int = -SPAWN_FLASH
    spawned_count: int = 1
    saved_at: int = -SIEGE_SAVE_FLASH
    ruined: bool = False

    @property
    def radius(self):
        return RING_RADIUS if self.home else CAMP_RADIUS

    @property
    def hold(self):
        return HOLD_TICKS if self.home else CAMP_HOLD


class War:
    movement_scale = 1.0
    layout = "war"

    def __init__(self, seed, *, starting_ants=None, lifesteal=LIFESTEAL_CHANCE,
                 rally=True, strategies=True, adaptive_spawns=True, tunnels=True,
                 fortress_layout="auto", cave_layout="classic"):
        self.starting_ants = starting_ants = starting_count(seed, starting_ants)
        if not 0 <= lifesteal <= 1:
            raise ValueError("Lifesteal must be a probability from 0 to 1.")
        self.lifesteal = lifesteal
        self.rally_enabled = rally
        self.adaptive_spawns = adaptive_spawns
        self.rallies = []
        self.heal_rng = Random(f"ant-arena/war/lifesteal/v1/{seed}")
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
        self.siege_cues = []
        self.duel_at = None
        self.last_loss = [-LOSS_FLASH] * len(self.teams)
        self.fallen = set()
        self.taken = []
        self.ants = []
        self.map = WarMap(seed, fortress_layout=fortress_layout, cave_layout=cave_layout)
        self.cave = self.map.tiles
        self.recruited = []
        self.tunnel_at = scheduled_breach(seed) if tunnels else None
        self.tunnel = None
        positions = list(self.map.starts)
        self.rng.shuffle(positions)
        self.centers = tuple(positions)
        self.forts = ([Fortress(point, team, home=True) for team, point in enumerate(positions)]
                      + [Fortress(point) for point in self.map.camp_centers])
        first_camp = len(self.teams)
        self.nests = [{"id": i, "position": (x - 1, y - 1), "size": 2,
                       "color": team.color}
                      for i, ((x, y), team) in enumerate(zip(self.centers, self.teams))]
        raiders = starting_ants - GUARDS
        formation = _large_formation(raiders) if raiders > 28 else None
        for team, (x, y) in enumerate(self.centers):
            phase = self.rng.random() * 2 * pi
            nearby = sorted(range(first_camp, len(self.forts)-1), key=lambda k: hypot(
                x-self.forts[k].center[0], y-self.forts[k].center[1]))[:2]
            self.rng.shuffle(nearby)
            for unit in range(starting_ants):
                guard = unit < GUARDS
                if guard or raiders <= 12:
                    a = phase + 2 * pi * unit / (GUARDS if guard else raiders)
                    r = 1.35 if guard else 2.9
                elif formation is not None:
                    r, angle = formation[unit - GUARDS]
                    a = phase + angle
                else:
                    # Stagger two ranks so the larger swarm starts legibly
                    # inside the fortress instead of stacking on one ring.
                    lane = (unit - GUARDS) % 2
                    slot = (unit - GUARDS) // 2
                    slots = (raiders + 1 - lane) // 2
                    a = phase + 2 * pi * (slot + lane * .5) / slots
                    r = 2.37 if lane == 0 else 3.42

                # Some raiders split off for the nearest camps; the rest
                # keep the main assault moving toward a rival nest.
                camp = (nearby[0] if unit < 8 else nearby[1] if unit < 10 else
                        len(self.forts)-1 if unit < 12 else None) if not guard else None
                self.ants.append(WarAnt(x + r*cos(a), y + r*sin(a), self.nests[team], guard,
                                        a, self.rng.uniform(.14, .215), self.rng.randrange(14),
                                        camp, garrison=team if guard else None))
        self.targets = {}
        self._choose_targets()
        self.opening_styles = opening_styles(seed, len(self.teams)) if strategies else ()
        for team, style in enumerate(self.opening_styles):
            pattern = opening_pattern(style, self.map, self.forts, team, self.targets[team])
            raiders = (a for a in self.ants if a.colony["id"] == team and not a.guard)
            for slot, ant in enumerate(raiders):
                ant.opening = pattern[slot % len(pattern)]
                ant.camp_target = None

    @property
    def overtime(self):
        # Step increments the tick before resolving combat. The first full
        # minute includes tick 1800; tick 1801 opens overtime.
        return self.tick > OVERTIME_TICK

    @property
    def finished(self):
        return len(self.leaders()) <= 1

    def leaders(self):
        return tuple(sorted({fort.owner for fort in self.forts if fort.owner is not None}))

    def population(self, team):
        return sum(ant.colony["id"] == team for ant in self.ants)

    def fort_count(self, team):
        return sum(fort.owner == team for fort in self.forts)

    def recent_loss(self, team):
        return self.tick - self.last_loss[team] < LOSS_FLASH

    def delivery_flash(self, team):
        return 0, 0

    def _ally(self, team):
        return None

    def _choose_targets(self):
        for team in self.leaders():
            ally = self._ally(team)
            prior = self.targets.get(team)
            if prior is not None and self.forts[prior].owner not in (None, team, ally):
                continue
            held = [fort.center for fort in self.forts if fort.owner == team]
            candidates = [i for i, fort in enumerate(self.forts)
                          if fort.owner not in (None, team, ally)]
            if candidates:
                def cost(index):
                    x, y = self.forts[index].center
                    return min(hypot(x-hx, y-hy) for hx, hy in held) + self.rng.uniform(0, 14)
                self.targets[team] = min(candidates, key=cost)

    def _movement(self, ant, positions, duel=False):
        x, y = positions[ant]
        team = ant.colony["id"]
        ally = self._ally(team)
        home = self.forts[ant.garrison] if ant.garrison is not None else None
        order = ant.opening
        opening = (order is not None and self.tick < OPENING_TICKS
                   and self.forts[order.target].owner != team)
        if opening and self.tick < order.wait and self.forts[team].owner == team:
            home = self.forts[team]
        defending = home is not None and home.owner == team
        rally = (ant.rally_target is not None
                 and self.forts[ant.rally_target].owner not in (None, team))
        target = ant.rally_target if rally else order.target if opening else self.targets[team]
        goal = self.forts[target].center
        hx, hy = home.center if defending else goal
        patrol = home.radius + .55 if defending else 0
        pursuit = 4.4
        if (duel or rally or opening) and not defending:
            gx, gy = goal
            # Squads on an opening order or rally stay focused like duel raiders.
            # They still fight at contact and clear defenders at the ring.
            pursuit = 3.3 if hypot(x-gx, y-gy) <= RING_RADIUS + 1 else 1.05
        best, rival = pursuit, None
        for enemy, (ex, ey) in positions.items():
            dx, dy = x-ex, y-ey
            if abs(dx) >= best or abs(dy) >= best:
                continue
            if enemy.colony is ant.colony or enemy.colony["id"] == ally:
                continue
            dist = hypot(dx, dy)
            if (dist < best and (not defending or hypot(ex-hx, ey-hy) <= patrol)
                    and self.map.clear(x, y, ex, ey)):
                best, rival = dist, enemy
        if rival is not None:
            tx, ty = positions[rival]
        elif defending:
            tx, ty = hx + 1.35*cos(ant.angle), hy + 1.35*sin(ant.angle)
        elif (ally is None and not duel and not rally and not opening and ant.camp_target is not None
              and self.forts[ant.camp_target].owner != team):
            tx, ty = self.forts[ant.camp_target].center
            tx, ty = tx + 1.25*cos(ant.angle), ty + 1.25*sin(ant.angle)
        else:
            tx, ty = goal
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
            dx, dy = x-ox, y-oy
            if abs(dx) >= .95 or abs(dy) >= .95:
                continue
            d = hypot(dx, dy)
            if 0 < d < .95:
                vx += (x-ox) / d * (.95-d)
                vy += (y-oy) / d * (.95-d)
        pace = ant.speed * (1.16 if duel and not defending else 1) / max(1, hypot(vx, vy))
        position = self.map.slide(x, y, x + vx*pace + ant.recoil_x, y + vy*pace + ant.recoil_y)
        ant.recoil_x *= .42
        ant.recoil_y *= .42
        return position

    def _strike_damage(self, ant):
        return 1

    def _record_defeat(self, attacker, victim):
        pass

    def _select_strikes(self, *, excluded=()):
        strikes = {}
        for ant in self.ants:
            if ant.worker or self.tick < ant.ready or ant in excluded:
                continue
            ally = self._ally(ant.colony["id"])
            attack_radius = 1.4 if ant.is_hero else .9
            visible = []
            for enemy in self.ants:
                dx, dy = ant.x-enemy.x, ant.y-enemy.y
                if (abs(dx) > attack_radius or abs(dy) > attack_radius
                        or ant.colony is enemy.colony or enemy.colony["id"] == ally):
                    continue
                dist = hypot(dx, dy)
                if dist <= attack_radius and self.map.clear(ant.x, ant.y, enemy.x, enemy.y):
                    visible.append((dist, enemy))
            if visible:
                if ant.is_hero:
                    for _, rival in sorted(visible, key=lambda hit: hit[0])[:3]:
                        strikes.setdefault(rival, []).append(ant)
                    ant.ready = self.tick + self.rng.randrange(5, 8)
                else:
                    _, rival = min(visible, key=lambda hit: hit[0])
                    strikes.setdefault(rival, []).append(ant)
                    ant.ready = self.tick + self.rng.randrange(10, 17)
        return strikes

    def _fight(self):
        self._resolve_strikes(self._select_strikes())

    def _lifesteal_excluded_ant(self):
        return None

    def _resolve_strikes(self, strikes):
        if not strikes:
            return
        if self.first_hit is None:
            self.first_hit = self.tick
        dead = set()
        damage = {victim: sum(self._strike_damage(ant) for ant in attackers)
                  for victim, attackers in strikes.items()}
        # Resolve simultaneous hits from the contact positions, not from
        # iteratively displaced positions.
        positions = {ant: (ant.x, ant.y) for ant in strikes}
        for attackers in strikes.values():
            ant = attackers[-1]
            if ant not in positions:
                positions[ant] = ant.x, ant.y
        for victim, attackers in strikes.items():
            victim.hp -= damage[victim]
            victim.hit_at = self.tick
            x, y = positions[victim]
            attacker = attackers[-1]
            ax, ay = positions[attacker]
            i, j = attacker.colony["id"], victim.colony["id"]
            if victim.hp <= 0:
                dead.add(victim)
                self._record_defeat(attacker, victim)
                self.capture_marks.append(Capture(self.tick, (ax, ay), (x, y), i, j))
                self.last_loss[j] = self.tick
            else:
                distance = hypot(x-ax, y-ay)
                dx, dy = ((x-ax)/distance, (y-ay)/distance) if distance else (cos(victim.angle), sin(victim.angle))
                victim.x, victim.y = self.map.shove(x, y, .83*dx, .83*dy)
                victim.recoil_x, victim.recoil_y = .24*dx, .24*dy
                self.hit_marks.append(Hit(self.tick, (x, y), (victim.x, victim.y), j,
                                          (dx, dy), damage[victim]))
        # Resolve all damage before lifesteal. A surviving striker can heal
        # from a landed blow, including a killing blow; dead ants can't revive.
        if self.lifesteal and not self.overtime:
            excluded = self._lifesteal_excluded_ant()
            for attackers in strikes.values():
                for ant in attackers:
                    # Keep the roll in order even if its healing is blocked.
                    if (0 < ant.hp < ant.max_hp and self.heal_rng.random() < self.lifesteal
                            and ant is not excluded):
                        ant.hp += 1
                        ant.healed_at = self.tick
        if dead:
            self.ants[:] = [ant for ant in self.ants if ant not in dead]

    def _siege_occupants(self, fort):
        x, y = fort.center
        radius = fort.radius
        return {a.colony["id"] for a in self.ants
                if not a.worker and abs(a.x-x) <= radius and abs(a.y-y) <= radius
                and hypot(a.x-x, a.y-y) <= radius}

    def _capture_forts(self):
        transfers = []
        for index, fort in enumerate(self.forts):
            if fort.ruined:
                continue
            x, y = fort.center
            r = fort.radius
            occupants = self._siege_occupants(fort)
            siege = fort.siege
            previous_attacker, previous_hold = siege.owner, siege.ticks
            winner = siege.update(occupants, fort.owner, fort.hold)
            if fort.owner is not None and siege.ticks == fort.hold - SIEGE_WARNING:
                self.siege_cues.append(SiegeCue(self.tick, index, "warning"))
            knocked_out = (
                fort.owner is not None and previous_hold >= FPS and previous_attacker not in occupants
                and any(h.tick == self.tick and h.team == previous_attacker
                        and hypot(h.contact[0]-x, h.contact[1]-y) <= r
                        and hypot(h.displaced[0]-x, h.displaced[1]-y) > r
                        for h in reversed(self.hit_marks)))
            if knocked_out:
                self.knockback_breaks.append((self.tick, fort.owner, previous_hold))
            if (fort.owner is not None and previous_hold >= fort.hold - SIEGE_WARNING
                    and siege.owner != previous_attacker
                    and (knocked_out or fort.owner in occupants or any(
                        c.tick == self.tick and c.attacker_team == fort.owner
                        and c.victim_team == previous_attacker
                        and hypot(c.victim[0]-x, c.victim[1]-y) <= r
                        for c in reversed(self.capture_marks)))):
                fort.saved_at = self.tick
                self.siege_cues.append(SiegeCue(self.tick, index, "save"))
            if winner is not None:
                transfers.append((index, winner))
        if not transfers:
            return

        # Resolve all ownership changes before checking elimination. A team
        # losing its last fort and taking another on the same tick stays alive.
        before = set(self.leaders())
        captors = {}
        for index, winner in transfers:
            if self._replace_capture(index, winner):
                continue
            fort = self.forts[index]
            previous = fort.owner
            fort.owner, fort.siege = winner, Siege()
            fort.next_spawn = self.tick + SPAWN_INTERVAL
            fort.spawned_at = self.tick
            fort.spawned_count = 1
            if previous is not None:
                # Simultaneous captures are ordered by fort index: prefer
                # a home fort over a camp, then the lowest index.
                captors.setdefault(previous, winner)
                self.scores[winner] += 1
                self.taken.append((self.tick, winner, previous, index))
            if not fort.home:
                self.recruited.append((self.tick, winner, index, previous))
                self._camp_capture_reward(index)
        remaining = set(self.leaders())
        self.fallen.update(before - remaining)
        self._resolve_fallen_ants(remaining, captors)
        for ant in self.ants:
            if ant.garrison is not None and self.forts[ant.garrison].owner != ant.colony["id"]:
                ant.garrison, ant.guard = None, False
            if ant.rally_target is not None and self.forts[ant.rally_target].owner == ant.colony["id"]:
                ant.rally_target = None
            if ant.opening and self.forts[ant.opening.target].owner == ant.colony["id"]:
                ant.opening = None
        self._choose_targets()
        if len(remaining) == 2 and self.duel_at is None:
            self.duel_at = self.tick

    def _replace_capture(self, index, winner):
        """Optional match-specific outcome in place of a fort transfer."""
        return False

    def _resolve_fallen_ants(self, remaining, captors):
        self.ants[:] = [ant for ant in self.ants if ant.colony["id"] in remaining]

    def _camp_capture_reward(self, index):
        for j in range(REINFORCEMENTS):
            self._spawn(index, guard=j < 2)

    def _keep_ant(self, ant):
        self.ants.append(ant)

    def _spawn(self, index, *, guard, rally_target=None, angle=None):
        fort = self.forts[index]
        x, y = fort.center
        if angle is None:
            angle = self.rng.random() * 2*pi
        radius = 1.35 if guard else fort.radius * .72
        self._keep_ant(WarAnt(x + radius*cos(angle), y + radius*sin(angle),
                                self.nests[fort.owner], guard, angle,
                                self.rng.uniform(.14, .215) * self.movement_scale, self.tick + 10,
                                garrison=index if guard else None, rally_target=rally_target))

    def _last_stands(self):
        if not self.rally_enabled:
            return
        candidates = [(i, fort) for i, fort in enumerate(self.forts)
                      if fort.owner is not None and fort.siege.ticks >= RALLY_HOLD
                      and fort.siege.owner is not None]
        if not candidates:
            return
        spent = {event.team for event in self.rallies}
        alive = self.leaders()
        population = dict.fromkeys(alive, 0)
        for ant in self.ants:
            population[ant.colony["id"]] += 1
        # Use a snapshot so one rally cannot make a simultaneous rival eligible.
        for index, fort in candidates:
            team = fort.owner
            if team in spent or self.fort_count(team) != 1:
                continue
            lead = max(population[i] for i in alive if i != team)
            if lead < 2 * max(1, population[team]):
                continue
            rivals = [i for i, other in enumerate(self.forts)
                      if other.owner not in (None, team)]
            target = min(rivals, key=lambda i: self.map.path_length(fort.center, self.forts[i].center))
            self.rallies.append(Rally(self.tick, team, index, target))
            for j in range(RALLY_ANTS):
                self._spawn(index, guard=j < 2, rally_target=target if j >= 2 else None)

    def _spawn_reinforcements(self):
        due = [(i, fort) for i, fort in enumerate(self.forts)
               if fort.owner is not None and self.tick >= fort.next_spawn]
        if not due:
            return
        # All forts due this tick read the same pre-spawn population. The
        # fort iteration order must not change a team's reinforcement tier.
        population = Counter(ant.colony["id"] for ant in self.ants)
        garrisons = Counter(ant.garrison for ant in self.ants)
        for i, fort in due:
            batch = 1
            if self.adaptive_spawns:
                alive = population[fort.owner]
                batch += int(alive < RECOVERED_POPULATION) + int(alive < LOW_POPULATION)
            phase = self.rng.random() * 2*pi
            for j in range(batch):
                self._spawn(i, guard=garrisons[i] + j < 2, angle=phase+j*2*pi/batch)
            fort.spawned_at = self.tick
            fort.spawned_count = batch
            fort.next_spawn = self.tick + SPAWN_INTERVAL

    def _breach_step(self):
        if self.tick == self.tunnel_at:
            trips = []
            for ant in self.ants:
                if ant.guard:
                    continue
                team = ant.colony["id"]
                target = ant.rally_target if ant.rally_target is not None else self.targets[team]
                trips.append(((int(ant.x), int(ant.y)), self.forts[target].center))
            self.tunnel = choose_tunnel(self.map, trips, self.tick)
        tunnel = self.tunnel
        if tunnel and self.tick == tunnel.warned_at + CRACK_TICKS:
            self.map.open_tunnel(tunnel.rock)
            tunnel.opened_at = self.tick

    def step(self):
        self.tick += 1
        while self.capture_marks and self.tick - self.capture_marks[0].tick >= CAPTURE_FLASH:
            self.capture_marks.popleft()
        while self.hit_marks and self.tick - self.hit_marks[0].tick >= HIT_FLASH:
            self.hit_marks.popleft()
        if self.finished:
            return
        self._breach_step()
        self._advance_units(len(self.leaders()) == 2)
        self._capture_forts()
        if not self.finished:
            self._last_stands()
            self._spawn_reinforcements()

    def _advance_units(self, duel):
        positions = {a: (a.x, a.y) for a in self.ants}
        for ant in self.ants:
            ant.x, ant.y = self._movement(ant, positions, duel)
        self._fight()
