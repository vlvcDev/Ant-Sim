"""Ore Siege: each delivered shard creates exactly one attacking warrior."""

from collections import Counter, deque
from dataclasses import dataclass, field
from math import atan2, cos, hypot, pi, sin
from random import Random
from os import environ
from platform import machine
from sys import implementation, platform, version_info

import numpy as np

from reel_acid_volley import SLOW_FACTOR as ACID_VOLLEY_SLOW, advance_acid_volley, opening_tick as acid_volley_opening
from reel_fire_trio import advance_fire_trio, opening_tick as fire_trio_opening
from reel_species_rotation import species_rotation
from reel_bullet_ant import advance_bullet_ant, opening_tick as bullet_ant_opening
from reel_cave_shelves import add_shelf_chamber
from reel_war_map import BOTTOM, CAMP_CLEAR, FORTRESS_CLEAR, LEFT, RIGHT, TOP, _disk
from reel_cave_in import (BOULDER_MIN_TRAFFIC, CaveIn, LARGE_GRACE, LARGE_MIN_TRAFFIC, OPENING, POLL,
                          WARNING, boulder_sites, busy_span, junctions, large_roll, safe_to_close, spans)
from reel_layout import HEIGHT, WIDTH
from reel_flash_flood import flood_step, spillways
from reel_living_bridge import bridge_gaps, bridge_step, cell_at, center
from reel_roster import siege_names
from reel_timing import FPS
from reel_war import MAX_HP, MIN_STARTING_ANTS, RALLY_HOLD, REINFORCEMENTS, SIEGE_WARNING, SPAWN_FLASH, Hit, Siege, War, WarAnt
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP

MIN_ROLLED_WORKERS = 16
MAX_STARTING_WORKERS = 32
# Only qualifying matches can form a truce. This gate targets half of all matches.
TRUCE_ROLL_CHANCE = .77
TRUCE_TICKS = 12 * FPS
TRUCE_LEAD_TICKS = 2 * FPS
TRUCE_OPENING_DELAY = 15 * FPS
HERO_HP = 24
HERO_LIFESTEAL_TICKS = 16 * FPS
HERO_FEAR_TICKS = 3 * FPS
HERO_FEAR_SPEED = 1.65
HERO_FEAR_LANE = .48
HERO_OPENING_DELAY = 15 * FPS
HERO_RIVAL_MIN = 10
HERO_BURST_FRAMES = 27
HERO_IMPACT_FRAMES = 11
TRAPPED_NEST_CHANCE = .06
STAND_SECONDS = 8
STAND_TICKS = STAND_SECONDS * FPS
STAND_GUARDS = 10
STAND_GUARD_HP = 4 * MAX_HP
STAND_WAVE_FLASH = 18
STAND_WAVE_FRINGE = .9
WORKER_RESPAWN_TICKS = 4 * FPS
CAPTURE_ORE_COOLDOWN_TICKS = 8 * FPS
CAPTURE_GARRISON_TICKS = 10 * FPS
CAPTURE_GARRISON_LIMIT = 4
VEINS = 12
VEIN_SPACING = 5
MIN_FORT_ORE_DISTANCE = 10
LOCAL_VEIN_RADIUS = 14
ORE_PER_VEIN = 24
VEIN_REST = 5 * FPS
MINE_TICKS = FPS
DELIVERY_PULSE = 16
ORE_FLASH_SPACING = 5
SCENT_RANGE = 2.8
FOOD_SIGHT = 2.6
SENSOR_TURN = pi / 3.6
SCENT_FADE = .989
SCENT_DEPOSIT = 25
SCENT_MAX = 155
_TEAM_SETS = tuple(frozenset(i for i in range(4) if mask & (1 << i))
                   for mask in range(16))


@dataclass(frozen=True)
class FearWeave:
    lane: float
    phase: float
    rate: float
    amplitude: float

    def turn(self, age):
        # Blend in quickly rather than snapping to a new heading at spawn.
        return self.amplitude*sin(self.phase + age*self.rate)*min(1., age/5.)


def _acceleration_enabled(living_bridge):
    requested = environ.get("ANT_SIM_ACCEL")
    if (living_bridge or implementation.name != "cpython" or version_info[:2] != (3, 12)
            or np.__version__.split(".", 1)[0] != "2"):
        return False
    if requested is not None:
        # Preserve explicit opt-in on other platforms for validation runs.
        return requested == "1"
    return platform == "linux" and machine().lower() in ("x86_64", "amd64")


def starting_worker_count(seed, fixed=None):
    """Roll one count per match, without consuming the world or combat RNG."""
    if fixed is None:
        return Random(f"ant-arena/ore-siege/starting-workers/v1/{seed}").randint(
            MIN_ROLLED_WORKERS, MAX_STARTING_WORKERS)
    if type(fixed) is not int or not 1 <= fixed <= MAX_STARTING_WORKERS:
        raise ValueError(f"Starting workers per colony must be 1–{MAX_STARTING_WORKERS}.")
    return fixed


@dataclass(frozen=True)
class Truce:
    tick: int
    allies: tuple[int, int]
    leader: int
    armies: tuple[int, int, int]


@dataclass(frozen=True)
class TrappedNest:
    tick: int
    site: int
    attacker: int
    defender: int
    losses: int


@dataclass(eq=False)
class Forager(WarAnt):
    worker: bool = field(default=True, init=False)
    cargo: bool = False
    site: int | None = None
    dig_ticks: int = 0
    scent_steps: int = 0
    scent_cell: tuple[int, int] | None = None


class OreSiege(War):
    ore_siege = True
    movement_scale = 1.10

    def __init__(self, seed, *, fortress_layout="auto", fort_workers=False, convert_survivors=False,
                 last_stand=True, territory_damage=True, stand_shockwave=True,
                 starting_workers=None, hero_event=False, truce_event=None, cave_in_event=False,
                 shelf_chambers=False, living_bridge=False, invader_kind=None, trapped_nest=True,
                 cave_layout="classic", boulder_cave_in=False, home_muster=False, capture_ore_cooldown=False,
                 capture_garrison=False, bullet_ant=False, bullet_ant_force=False,
                 fire_trio=None, fire_trio_force=False, acid_volley=None, acid_volley_force=False):
        fire_trio,acid_volley=species_rotation(seed,fire_trio,acid_volley,
            other_species=bool(bullet_ant or bullet_ant_force or invader_kind),
            fire_force=fire_trio_force,acid_force=acid_volley_force)
        if sum((bool(bullet_ant or bullet_ant_force or invader_kind),fire_trio,acid_volley))>1:
            raise ValueError("Choose only one species showcase.")
        self.acid_volley = None
        self._acid_volley_force = acid_volley_force
        self._acid_volley_opening = acid_volley_opening(seed,acid_volley,acid_volley_force)
        self.fire_trio = None
        self._fire_trio_force = fire_trio_force
        self._fire_trio_opening = fire_trio_opening(seed,fire_trio,fire_trio_force)
        self.bullet_ant = None
        self._bullet_ant_force = bullet_ant_force
        self._bullet_ant_opening = bullet_ant_opening(seed,bullet_ant,bullet_ant_force)
        self.capture_garrison = capture_garrison
        self.capture_guards = {}  # warrior -> (fort index, final posted movement tick)
        self.garrison_assignments = []
        self.home_muster = home_muster
        self.capture_ore_cooldown = capture_ore_cooldown
        self._ore_open_at = {}
        self._ore_gate_cache = None
        self.trap_rng = Random(f"ant-arena/ore-siege/trapped-nest/v1/{seed}") if trapped_nest else None
        self.trapped_nests = []
        self.invader_kind = invader_kind
        self.invader = None
        self.invader_rules = None
        self.invader_contacts = []
        self.external_hits = []
        self.invader_slowed_ticks = 0
        if invader_kind is not None:
            from reel_invaders import species
            self.invader_rules = species(invader_kind)
        self._accelerate = _acceleration_enabled(living_bridge)
        self._native_tick_requested = environ.get("ANT_SIM_TICK", "1") == "1"
        self._native_state_requested = environ.get("ANT_SIM_STATE", "1") == "1"
        if self._accelerate:
            try:
                from reel_siege_accel import make_native_state, SetupRouteIndex
            except ImportError:
                self._accelerate = False
        self._kernels = None
        self._delivery_owner_key = None
        self._delivery_regions = ()
        self._delivery_sites = ()
        self.starting_workers = starting_worker_count(seed, starting_workers)
        # Separate from the world and combat RNG so skipped truces leave the match unchanged.
        self.truce_event = (Random(f"ant-arena/ore-siege/truce/v1/{seed}").random() < TRUCE_ROLL_CHANCE
                            if truce_event is None else truce_event)
        self.truce = None
        self.truce_ended = None
        self._truce_candidate = None
        self._truce_since = 0
        self.fort_workers = fort_workers
        self.convert_survivors = convert_survivors
        self.conversions = []
        self.last_stand_enabled = last_stand
        self.last_stands = []
        self.stand_shockwave = stand_shockwave
        self.stand_waves = []
        self.stand_guards = {}
        self.territory_damage = territory_damage
        self.hero_event = hero_event
        self.hero_arrival = None
        self.hero_unit = None
        self.hero_exit = None
        self.hero_fear_until = -1
        self.hero_fear_center = None
        self.hero_fear_revision = -1
        self.hero_fear_routes = {}
        self.hero_fear_weaves = {}
        self._hero_fear_seed = seed
        self.hero_defeats = []
        self.hero_impacts = deque(maxlen=72)
        self.first_territory_hits = {}
        super().__init__(seed, starting_ants=MIN_STARTING_ANTS, rally=False, strategies=False,
                         tunnels=False, lifesteal=.25, fortress_layout=fortress_layout, cave_layout=cave_layout)
        self.shelf_chamber = None
        if shelf_chambers:
            protected = {}
            for fort in self.forts:
                radius = FORTRESS_CLEAR if fort.home else CAMP_CLEAR
                for point in _disk(*fort.center, radius+.8):
                    protected.setdefault(point,set()).add(fort.center)
            self.shelf_chamber = add_shelf_chamber(self.map,seed,(LEFT,RIGHT,TOP,BOTTOM),protected)
        self.teams = siege_names(seed, self.teams)
        # Reuse the cave and neutral camps, but open with no free warriors.
        self.ants.clear()
        self._native_state = None
        if self._accelerate and self._native_tick_requested and self._native_state_requested:
            self._native_state = make_native_state()
            if self._native_state is not None:
                self.map.route_index = SetupRouteIndex(self.map)
        self.economy_rng = Random(f"ant-arena/ore-siege/v1/{seed}")
        self.food = self._place_veins()
        self.cave_in = None
        self.flash_flood = None
        self._spillways = ()
        self.living_bridge = None
        self.bridge_gaps = tuple(bridge_gaps(self.map,self.forts)) if living_bridge else ()
        self.boulder_cave_in = bool(cave_in_event and boulder_cave_in)
        self._cave_in_spans = spans(self.map, self.forts, self.food) if cave_in_event and not self.boulder_cave_in else ()
        self._cave_in_junctions = (junctions(self.map, self.forts, self.food)
                                   if cave_in_event and not self.boulder_cave_in and large_roll(seed) else ())
        self._boulder_sites = boulder_sites(self.map,self.forts,self.food) if self.boulder_cave_in else ()
        self.maps = [np.zeros((HEIGHT, WIDTH), dtype=np.float32) for _ in self.teams]
        self.ore_delivered = [0] * len(self.teams)
        self.last_ore = [-DELIVERY_PULSE] * len(self.teams)
        self.births = []
        self.ore_flashes = deque(maxlen=72)
        self.noncombat_defeats = deque()
        self._last_ore_flash = {}
        for team in self.leaders():
            phase = self.economy_rng.random() * 2*pi
            # Stagger the outside rank so workers are visible individually.
            remaining_workers = self.starting_workers
            for capacity, radius, offset in ((6, 1.2, 0), (10, 2.55, .5), (16, 3.7, .23)):
                count = min(capacity, remaining_workers)
                remaining_workers -= count
                for slot in range(count):
                    angle = phase + (slot + offset) * 2*pi / count
                    self._spawn_worker(team, team, phase=angle, radius=radius)

    def warriors(self, team):
        return sum(a.colony["id"] == team and not a.worker for a in self.ants)

    def _place_veins(self):
        cells = [p for p in sorted(self.map._routes_to(self.centers[0]))
                 if LEFT+3 <= p[0] <= RIGHT-3 and TOP+2 <= p[1] <= BOTTOM-3]
        coords = np.asarray(cells, dtype=np.int64)
        x, y = coords.T
        available = np.ones(len(cells), dtype=bool)

        # Squared distances are exact on this integer/half-integer grid.
        # Keep source order so equal-distance ties use the old ordering.
        for fx, fy in self.centers:
            available &= (x+.5-fx)**2 + (y+.5-fy)**2 >= MIN_FORT_ORE_DISTANCE**2
        for camp in self.forts[len(self.teams):]:
            cx, cy = camp.center
            available &= (x+.5-cx)**2 + (y+.5-cy)**2 >= (camp.radius+1)**2
        chosen = []
        nearest = np.full(len(cells), WIDTH**2+HEIGHT**2+1, dtype=np.int64)

        def take(options):
            pick = self.economy_rng.choice(options)
            px, py = cells[pick]
            chosen.append((px, py))
            np.minimum(nearest, (x-px)**2 + (y-py)**2, out=nearest)
            available[:] &= nearest >= VEIN_SPACING**2

        for home in self.centers:
            local = available & ((x+.5-home[0])**2 + (y+.5-home[1])**2 <= LOCAL_VEIN_RADIUS**2)
            options = np.flatnonzero(local if local.any() else available).tolist()
            options.sort(key=lambda i: self.map.path_length(cells[i], home))
            take(options[:8])

        cx, cy = WIDTH/2, (TOP+BOTTOM)/2
        options = np.flatnonzero(available)
        center_distances = (x[options]-cx)**2 + (y[options]-cy)**2
        take(options[np.argsort(center_distances, kind="stable")[:12]].tolist())
        while len(chosen) < VEINS:
            options = np.flatnonzero(available)
            take(options[np.argsort(-nearest[options], kind="stable")[:18]].tolist())
        return [{"position": p, "size": 1, "value": ORE_PER_VEIN, "initial": ORE_PER_VEIN,
                 "restocks_at": None} for p in chosen]

    @staticmethod
    def _ore_point(vein):
        x, y = vein["position"]
        return x+.5, y+.5

    def _keep_ant(self, ant):
        state = self._native_state
        self.ants.append(state.add(ant) if state is not None else ant)

    def _spawn_worker(self, team, fort, *, phase, radius=1.2):
        x, y = self.forts[fort].center
        self._keep_ant(Forager(x+radius*cos(phase), y+radius*sin(phase), self.nests[team],
                                False, phase, self.economy_rng.uniform(.135, .18) * self.movement_scale,
                                0,
                                hp=3))

    def _ore_dropoff_owners(self):
        owners = tuple(f.owner for f in self.forts)
        if not self.capture_ore_cooldown:
            return owners
        key = self.tick,owners
        if self._ore_gate_cache is None or key != self._ore_gate_cache[0]:
            holdings = Counter(owners)
            accepting = tuple(owner if owner is None or holdings[owner] == 1
                              or self.tick >= self._ore_open_at.get(i,0) else None
                              for i,owner in enumerate(owners))
            self._ore_gate_cache = key,accepting
        return self._ore_gate_cache[1]

    def _home(self, ant, forts=None):
        x, y = ant.x, ant.y
        team = ant.colony["id"]
        if forts is None:
            if self.capture_ore_cooldown:
                forts = [i for i, owner in enumerate(self._ore_dropoff_owners()) if owner == team]
            if not forts:
                # If all held sites are cooling, carry the ore toward a
                # friendly fort and wait for an actual drop-off to open.
                forts = [i for i, f in enumerate(self.forts) if f.owner == team]
        if len(forts) == 1:
            return forts[0]
        cell = int(x), int(y)
        path_length = self.map.path_length
        return min(forts, key=lambda i: path_length(cell, self.forts[i].center))

    def _visible_vein(self, x, y):
        """Workers can only detect ore within a short, unobstructed reach."""
        nearby = []
        for i, vein in enumerate(self.food):
            dx, dy = self._ore_point(vein)
            distance = hypot(dx-x, dy-y)
            if vein["value"] and distance <= FOOD_SIGHT and self.map.clear(x, y, dx, dy):
                nearby.append((distance, i))
        return min(nearby)[1] if nearby else None

    def _sense(self, ant, angle, x, y):
        grid = self.maps[ant.colony["id"]]
        dx, dy = cos(angle), sin(angle)
        strength = 0.
        for reach in (1.0, 1.8, SCENT_RANGE):
            tx, ty = x + reach*dx, y + reach*dy
            if self.map.open(tx, ty) and self.map.clear(x, y, tx, ty):
                strength += float(grid[int(ty), int(tx)])
        return strength

    def _explore(self, ant, x, y):
        # Left/forward/right sensors mimic Resource Battle. Sometimes a
        # scout ignores a trail, so an established route isn't permanent.
        angle = ant.angle
        if self.economy_rng.random() < .84:
            options = (0., -SENSOR_TURN, SENSOR_TURN)
            readings = [self._sense(ant, angle+offset, x, y) for offset in options]
            best = max(range(3), key=lambda i: readings[i] - abs(options[i])*2)
            if readings[best] >= 7:
                angle += options[best] * .51
        angle += self.economy_rng.uniform(-.23, .23)
        for offset in (0., .65, -.65, 1.3, -1.3, pi):
            heading = angle + offset
            dx, dy = cos(heading), sin(heading)
            # Probe past the step to turn before bumping into a wall.
            if not self.map.clear(x, y, x + .55*dx, y + .55*dy):
                continue
            ant.angle = heading
            return x + ant.speed*dx, y + ant.speed*dy
        ant.angle = angle + pi
        return x, y

    def _lay_scent(self, ant, x, y):
        cell = int(x), int(y)
        if cell == ant.scent_cell:
            return
        ant.scent_cell = cell
        gx, gy = cell
        grid = self.maps[ant.colony["id"]]
        amount = SCENT_DEPOSIT * (1.9 / (1 + ant.scent_steps*.10))
        grid[gy, gx] = min(SCENT_MAX, grid[gy, gx] + amount)
        ant.scent_steps += 1

    def _movement(self, ant, positions, duel=False):
        bridge = self.living_bridge
        x, y = positions[ant]
        if self.hero_fear_routes and ant in self.hero_fear_routes:
            return self._hero_retreat(ant, x, y)
        if bridge and bridge.closed_at is None and ant in bridge.crew:
            if bridge.active:
                # Builders lock in place and do not mine or deliver while linked.
                return x, y
            mx,my = center(bridge.gap.near)
            tx,ty = self.map.waypoint(x,y,mx,my)
            dx,dy = tx-x,ty-y
            if dx or dy:
                ant.angle = atan2(dy,dx)
            scale = min(1., ant.speed/max(.001,hypot(dx,dy)))
            return self.map.slide(x,y,x+dx*scale,y+dy*scale)
        point = self._ordinary_movement(ant,positions,duel)
        if bridge and bridge.active:
            bridge.track(ant,cell_at(x,y),cell_at(*point))
        return point

    def _ordinary_movement(self, ant, positions, duel=False):
        if not ant.worker:
            return super()._movement(ant, positions, duel)
        x, y = positions[ant]
        if ant.cargo:
            self._lay_scent(ant, x, y)
            target = self.forts[self._home(ant)].center
        else:
            site = self._visible_vein(x, y)
            if site != ant.site:
                ant.site, ant.dig_ticks = site, 0
            target = self._ore_point(self.food[site]) if site is not None else None
        if target is None:
            nx, ny = self._explore(ant, x, y)
        else:
            gx, gy = target
            tx, ty = self.map.waypoint(x, y, gx, gy)
            dx, dy = tx-x, ty-y
            pace = ant.speed / max(.35, hypot(dx, dy))
            if dx or dy:
                ant.angle = atan2(dy, dx)
            nx, ny = x + pace*dx, y + pace*dy
        point = self.map.slide(x, y, nx + ant.recoil_x, ny + ant.recoil_y)
        ant.recoil_x *= .42
        ant.recoil_y *= .42
        return point

    def _ore_spawn_site(self, delivery_site):
        if not self.home_muster:
            return delivery_site
        team = self.forts[delivery_site].owner
        if self.forts[team].owner == team:
            return team
        # Among forts still owned, prefer the longest-held current tenure.
        # A lost and later recaptured fort gets a new tenure, not its old date.
        held = {i for i, fort in enumerate(self.forts) if fort.owner == team}
        since = {}
        for tick, owner, _, index in reversed(self.taken):
            if index in held and owner == team:
                since[index] = max(since.get(index,-1),tick)
        for tick, owner, index, _ in reversed(self.recruited):
            if index in held and owner == team:
                since[index] = max(since.get(index,-1),tick)
        return min(held,key=lambda i: (since.get(i,-1),i))

    def _deliver(self, ant, fort_index):
        team = ant.colony["id"]
        fort = self.forts[fort_index]
        if (not ant.cargo or fort.owner != team or
                (self.capture_ore_cooldown and self._ore_dropoff_owners()[fort_index] != team)):
            return False
        ant.cargo, ant.site = False, None
        ant.angle += pi
        if self.living_bridge and ant in self.living_bridge.cargo_to_deliver:
            self.living_bridge.cargo_to_deliver.remove(ant)
            self.living_bridge.bridged_deliveries.append((self.tick,team))
        self.ore_delivered[team] += 1
        self.last_ore[team] = self.tick
        if self.tick - self._last_ore_flash.get(fort_index, -ORE_FLASH_SPACING) >= ORE_FLASH_SPACING:
            self.ore_flashes.append((self.tick, fort_index, team, (ant.x, ant.y)))
            self._last_ore_flash[fort_index] = self.tick
        muster = self._ore_spawn_site(fort_index)
        spawn_fort = self.forts[muster]
        self._spawn(muster, guard=False)
        # Send a few new warriors to secure smaller outposts, then fall back
        # to the usual siege behavior once the objective is held.
        if self.ore_delivered[team] % 3 == 1 and len(self.leaders()) > 2:
            camps = [i for i, camp in enumerate(self.forts)
                     if not camp.home and not camp.ruined and camp.owner != team]
            if camps:
                self.ants[-1].camp_target = min(camps, key=lambda i: (
                    self.forts[i].owner is not None,
                    self.map.path_length(spawn_fort.center, self.forts[i].center)))
        if spawn_fort.spawned_at != self.tick:
            spawn_fort.spawned_count = 0
        spawn_fort.spawned_at = self.tick
        spawn_fort.spawned_count += 1
        self.births.append((self.tick, team, muster))
        return True

    def _resolve_fallen_ants(self, remaining, captors):
        if self._kernels is not None:
            self._kernels.invalidate_economy()
        if self.capture_garrison and len(remaining) > 1:
            # Transfer is settled, but defectors and this tick's ore births
            # haven't been added to the winning army yet.
            recent = []
            for when, winner, _, site in reversed(self.taken):
                if when != self.tick:
                    break
                if self.forts[site].owner == winner:
                    recent.append(site)
            for site in reversed(recent):
                self._post_capture_guards(site)
        if not self.convert_survivors:
            return self._remove_fallen_ants(remaining, captors)
        counts = {}
        for ant in self.ants:
            old = ant.colony["id"]
            if old in remaining:
                continue
            victor = captors.get(old)
            if ant.is_hero or victor not in remaining:
                continue
            ant.colony = self.nests[victor]
            ant.guard, ant.garrison = False, None
            ant.surge_until = 0
            ant.camp_target = ant.rally_target = ant.opening = None
            if ant.worker:
                # Carried ore belongs to the worker, but its old route and
                # target do not. It can finish the trip at a newly held base.
                ant.site, ant.dig_ticks = None, 0
                ant.scent_cell, ant.scent_steps = None, 0
            workers, warriors = counts.get(old, (0, 0))
            counts[old] = workers + int(ant.worker), warriors + int(not ant.worker)
        for old, (workers, warriors) in sorted(counts.items()):
            self.conversions.append((self.tick, captors[old], old, workers, warriors))
        self._remove_fallen_ants(remaining, captors)

    def _remove_fallen_ants(self, remaining, captors):
        # Record actual removals only; a living defector does not leave a splat.
        self.noncombat_defeats.extend((self.tick, ant.x, ant.y, ant.colony["id"])
                                       for ant in self.ants if ant.colony["id"] not in remaining)
        super()._resolve_fallen_ants(remaining, captors)

    def _camp_capture_reward(self, index):
        camp = self.forts[index]
        phase = self.economy_rng.random() * 2*pi
        for slot in range(REINFORCEMENTS):
            self._spawn_worker(camp.owner, index, phase=phase + 2*pi*slot/REINFORCEMENTS)
        camp.spawned_count = REINFORCEMENTS

    def _spawn_reinforcements(self):
        """Process mining and periodic worker spawns; delivery funds every warrior."""
        if self._kernels is not None:
            self._kernels.grids *= SCENT_FADE
        else:
            for grid in self.maps:
                grid *= SCENT_FADE
        for vein in self.food:
            if vein["restocks_at"] is not None and self.tick >= vein["restocks_at"]:
                vein["value"], vein["restocks_at"] = vein["initial"], None
        if self._kernels is None or not self._kernels.settle_economy(self, MINE_TICKS):
            self._mine_workers()
        if self.tick % WORKER_RESPAWN_TICKS != 0:
            return
        if self.fort_workers:
            # Resolve captures before spawning. Each held fort pays its
            # worker to whoever owns it on this four-second tick.
            for i, fort in enumerate(self.forts):
                if fort.owner is not None:
                    self._spawn_worker(fort.owner, i, phase=self.economy_rng.random()*2*pi)
            return
        # One worker per surviving colony. Owning extra sites doesn't
        # multiply passive production; capture bonuses are separate.
        for team in self.leaders():
            fort = next(i for i, site in enumerate(self.forts) if site.owner == team)
            self._spawn_worker(team, fort, phase=self.economy_rng.random()*2*pi)

    def _extract_ore(self, ant, vein):
        vein["value"] -= 1
        ant.cargo, ant.dig_ticks = True, 0
        ant.scent_steps, ant.scent_cell = 0, None
        if not vein["value"]:
            vein["restocks_at"] = self.tick+VEIN_REST

    def _mine_workers(self):
        workers = [a for a in self.ants if a.worker and (a.cargo or a.site is not None)]
        homes = {}
        eligible = self._ore_dropoff_owners()
        owners = tuple((owner,fort.center) for owner,fort in zip(eligible,self.forts))
        if owners != self._delivery_owner_key:
            self._delivery_owner_key = owners
            held = [[] for _ in self.teams]
            for i, owner in enumerate(eligible):
                if owner is not None:
                    held[owner].append(i)
            self._delivery_sites = held
            self._delivery_regions = tuple(
                {(x, y) for i in sites for cx, cy in (self.forts[i].center,)
                 for x in range(cx-2, cx+2) for y in range(cy-2, cy+2)}
                for sites in held)
        for ant in workers:
            if ant in self.hero_fear_routes or (self.living_bridge
                    and self.living_bridge.closed_at is None and ant in self.living_bridge.crew):
                continue
            if ant.cargo:
                team = ant.colony["id"]
                cell = int(ant.x), int(ant.y)
                if cell not in self._delivery_regions[team]:
                    continue
                options = self._delivery_sites[team]
                if len(options) == 1:
                    index = options[0]
                else:
                    key = (team, *cell)
                    index = homes.get(key)
                    if index is None:
                        index = homes[key] = self._home(ant, options)
                hx, hy = self.forts[index].center
                if hypot(ant.x-hx, ant.y-hy) <= 1.25:
                    self._deliver(ant, index)
            elif ant.site is not None:
                vein = self.food[ant.site]
                x, y = self._ore_point(vein)
                if vein["value"] and hypot(ant.x-x, ant.y-y) <= .65:
                    ant.dig_ticks += 1
                    if ant.dig_ticks >= MINE_TICKS:
                        self._extract_ore(ant, vein)
                else:
                    ant.dig_ticks = 0

    def _lifesteal_excluded_ant(self):
        if (self.hero_arrival is not None
                and self.tick >= self.hero_arrival[0] + HERO_LIFESTEAL_TICKS):
            return self.hero_unit
        return None

    def _strike_damage(self, ant):
        if ant.is_hero:
            return 4
        damage = 2 if 0 < ant.surge_until and self.tick <= ant.surge_until else 1
        owner = ant.colony["id"]
        if self.territory_damage and any(
                fort.owner == owner and hypot(ant.x-fort.center[0], ant.y-fort.center[1]) <= fort.radius
                for fort in self.forts):
            damage *= 2
            self.first_territory_hits.setdefault(damage, (self.tick, owner))
        return damage

    def _record_defeat(self, attacker, victim):
        if attacker.is_hero:
            self.hero_defeats.append((self.tick, victim.colony["id"], not victim.worker))
            self.hero_impacts.append((self.tick, attacker.colony["id"], (victim.x, victim.y)))

    def _warrior_population(self):
        count = getattr(self._native_state, "warrior_population", None)
        if count is not None:
            result = count(self.ants)
            if result is not None:
                return result
        return Counter(a.colony["id"] for a in self.ants if not a.worker)

    def _hero_retreat_goal(self, ant):
        cx, cy = self.hero_fear_center
        self.map._routes_to((cx, cy))
        reachable = self.map.distances[cx, cy]
        here = int(ant.x), int(ant.y)
        if here not in reachable:
            # A cave-in can cut this ant off from the original nest.
            self.map._routes_to(here)
            reachable = self.map.distances[here]
        dx, dy = ant.x-cx, ant.y-cy
        length = hypot(dx, dy)
        lane = (atan2(dy, dx) if length else ant.angle) + self.hero_fear_weaves[ant].lane
        ux, uy = cos(lane), sin(lane)
        # Aim beyond the sprint's reach; prefer the ant's own sector so the
        # crowd fans out instead of queuing for one exit. Route around rock.
        reach = max(12., length + ant.speed*HERO_FEAR_SPEED*HERO_FEAR_TICKS + 3.)
        gx, gy = cx + ux*reach, cy + uy*reach
        # Nearest walkable destination to the desired point, within the
        # connected cave. Coordinate tie-breaks agree on both route engines.
        return min(reachable, key=lambda p: ((p[0]+.5-gx)**2+(p[1]+.5-gy)**2, p[1], p[0]))

    def _hero_retreat(self, ant, x, y):
        gx, gy = self.hero_fear_routes[ant]
        if not self.map.open(gx+.5, gy+.5) or hypot(gx+.5-x, gy+.5-y) < .4:
            gx, gy = self.hero_fear_routes[ant] = self._hero_retreat_goal(ant)
        tx, ty = self.map.waypoint(x, y, gx+.5, gy+.5)
        dx, dy = tx-x, ty-y
        length = hypot(dx, dy)
        speed = ant.speed * HERO_FEAR_SPEED
        stride = min(speed, length)
        heading = atan2(dy, dx) if length else ant.angle
        age = self.tick - (self.hero_fear_until-HERO_FEAR_TICKS)
        # Slightly wander across the escape lane. In a tight tunnel the
        # direct waypoint takes priority over the zigzag.
        turn = self.hero_fear_weaves[ant].turn(age) * min(1., length/.85)
        weave = heading+turn
        rx, ry = ant.recoil_x, ant.recoil_y
        wx, wy = x+cos(weave)*stride+rx, y+sin(weave)*stride+ry
        if turn and self.map.clear(x, y, wx, wy):
            point = wx, wy
        else:
            pace = stride/max(.001, length)
            point = self.map.slide(x, y, x+dx*pace+rx, y+dy*pace+ry)
        if point != (x, y):
            ant.angle = atan2(point[1]-y, point[0]-x)
        ant.recoil_x *= .42
        ant.recoil_y *= .42
        return point

    def _select_strikes(self):
        return super()._select_strikes(excluded=self.hero_fear_routes)

    def _maybe_spawn_hero(self):
        if not self.hero_event or self.hero_arrival is not None or self.tick < HERO_OPENING_DELAY:
            return
        contenders = [(i, f) for i, f in enumerate(self.forts)
                      if f.owner is not None and f.siege.owner is not None
                      and f.siege.ticks >= RALLY_HOLD and self.fort_count(f.owner) == 1]
        if not contenders:
            return
        counts = self._warrior_population()
        eligible = [(i, f) for i, f in contenders
                    if counts[f.siege.owner] >= max(HERO_RIVAL_MIN, 2*counts[f.owner])]
        if not eligible:
            return
        index, fort = max(eligible, key=lambda item:
                          counts[item[1].siege.owner] - counts[item[1].owner])
        team = fort.owner
        self.hero_arrival = (self.tick, team, index, counts[team], counts[fort.siege.owner])
        self._spawn(index, guard=False)
        hero = self.ants[-1]
        hero.x, hero.y = fort.center
        hero.max_hp = hero.hp = HERO_HP
        hero.speed = .27 * self.movement_scale
        hero.ready = self.tick + 2
        hero.is_hero = True
        self.hero_unit = hero
        self.hero_fear_until = self.tick + HERO_FEAR_TICKS
        self.hero_fear_center = fort.center
        self.hero_fear_revision = self.map.revision
        cx, cy = fort.center
        # This stream gives each ant a different lane and stride rhythm
        # without using the match's combat or resource random draws.
        rng = Random(f"ant-arena/hero-fear/v1/{self._hero_fear_seed}/{self.tick}")
        self.hero_fear_weaves = {
            ant: FearWeave(rng.uniform(-HERO_FEAR_LANE, HERO_FEAR_LANE),
                           rng.uniform(0., 2*pi), 2*pi/rng.uniform(21., 36.),
                           rng.uniform(.40, .68))
            for ant in self.ants if ant is not hero and hypot(ant.x-cx, ant.y-cy) <= fort.radius
        }
        self.hero_fear_routes = {ant: self._hero_retreat_goal(ant) for ant in self.hero_fear_weaves}

    def _ally(self, team):
        if self.truce is not None and self.truce_ended is None:
            a, b = self.truce.allies
            return b if team == a else a if team == b else None
        return None

    def _choose_targets(self):
        super()._choose_targets()
        if self.truce is None or self.truce_ended is not None:
            return
        sites = [i for i, f in enumerate(self.forts) if f.owner == self.truce.leader]
        if not sites:
            return
        for team in self.truce.allies:
            held = [f.center for f in self.forts if f.owner == team]
            if not held or self.targets.get(team) in sites:
                continue
            self.targets[team] = min(sites, key=lambda i: min(
                self.map.path_length(origin, self.forts[i].center) for origin in held))

    def _siege_occupants(self, fort):
        k = self._kernels
        if self.hero_fear_routes:
            x, y = fort.center
            occupants = {a.colony["id"] for a in self.ants if not a.worker
                         and a not in self.hero_fear_routes and hypot(a.x-x, a.y-y) <= fort.radius}
        elif k is not None and k.fort_masks is not None and id(fort) in k.fort_indices:
            mask = int(k.fort_masks[k.fort_indices[id(fort)]])
            occupants = _TEAM_SETS[mask]
        else:
            occupants = super()._siege_occupants(fort)
        if self.truce is None or self.truce_ended is not None:
            return occupants
        a, b = self.truce.allies
        if fort.owner in (a, b) and occupants.intersection((a, b)):
            # A partner can help hold an allied site, not capture it.
            return occupants.difference((a, b)) | {fort.owner}
        if a not in occupants or b not in occupants:
            return occupants
        if fort.siege.owner in (a, b):
            claimant = fort.siege.owner
        else:
            x, y = fort.center
            nearest = min((hypot(u.x-x, u.y-y), u.colony["id"]) for u in self.ants
                          if not u.worker and u not in self.hero_fear_routes and u.colony["id"] in (a, b) and
                          hypot(u.x-x, u.y-y) <= fort.radius)
            claimant = nearest[1]
        return occupants.difference((a, b)) | {claimant}

    def _end_truce(self):
        self.truce_ended = self.tick
        for team in self.truce.allies:
            self.targets.pop(team, None)
        self._choose_targets()

    def _maybe_start_truce(self):
        if not self.truce_event or self.truce is not None or self.tick < TRUCE_OPENING_DELAY:
            return
        live = self.leaders()
        if len(live) < 3:
            return
        counts = self._warrior_population()
        ranked = sorted(live, key=lambda team: (-counts[team], team))
        leader = ranked[0]
        smaller = [team for team in ranked[1:] if 3 <= counts[team] and 2*counts[team] <= counts[leader]]
        candidate = (leader, *sorted(smaller[:2])) if counts[leader] >= 16 and len(smaller) >= 2 else None
        if candidate != self._truce_candidate:
            self._truce_candidate, self._truce_since = candidate, self.tick
            return
        if candidate is None or self.tick-self._truce_since < TRUCE_LEAD_TICKS:
            return
        leader, a, b = candidate
        self.truce = Truce(self.tick, (a, b), leader, (counts[a], counts[b], counts[leader]))
        self._choose_targets()

    def configure_flood(self, ponds):
        self._spillways = tuple(spillways(self.map,ponds))

    def _breach_step(self):
        if self._bullet_ant_opening is not None:
            advance_bullet_ant(self)
        if self._fire_trio_opening is not None:
            advance_fire_trio(self)
        if self._acid_volley_opening is not None:
            advance_acid_volley(self)
        if self.invader_rules is not None:
            from reel_invaders import advance
            advance(self)
        if self._spillways:
            flood_step(self)
        if self.bridge_gaps:
            bridge_step(self)
        if not (self._cave_in_spans or self._cave_in_junctions or self._boulder_sites) or self.tick < OPENING:
            return
        event = self.cave_in
        if event is None:
            if self.tick % POLL == 0:
                cells = None
                if self._boulder_sites:
                    cells = busy_span(self.map,self._boulder_sites,self.ants,minimum=BOULDER_MIN_TRAFFIC)
                if self._cave_in_junctions:
                    cells = busy_span(self.map, self._cave_in_junctions, self.ants,
                                      minimum=LARGE_MIN_TRAFFIC)
                if (cells is None and
                        (not self._cave_in_junctions or self.tick >= OPENING + LARGE_GRACE)):
                    cells = busy_span(self.map, self._cave_in_spans, self.ants)
                bridge = self.living_bridge
                if (cells and (bridge is None or bridge.closed_at is not None
                               or bridge.gap.footprint.isdisjoint(cells))):
                    self.cave_in = CaveIn(cells, self.tick, boulder=self.boulder_cave_in)
            return
        if event.fell_at is not None or self.tick != event.warned_at+WARNING:
            return
        if event.boulder and not safe_to_close(self.map,event.cells):
            self.cave_in = None
            return
        blocked = set(event.cells)
        dead = {ant for ant in self.ants if (int(ant.x), int(ant.y)) in blocked}
        event.losses = tuple((ant.x, ant.y, ant.colony["id"], bool(ant.worker))
                             for ant in self.ants if ant in dead)
        event.fell_at = self.tick
        for _, _, team, _ in event.losses:
            self.last_loss[team] = self.tick
        self.ants[:] = [ant for ant in self.ants if ant not in dead]
        self.map.close_tunnel(event.cells)
        for x, y in event.cells:
            for grid in self.maps:
                grid[y, x] = 0
        # Fort selection uses path lengths, so reconsider existing orders.
        self.targets.clear()
        self._choose_targets()

    def _post_capture_guards(self, index):
        fort = self.forts[index]
        x, y = fort.center
        candidates = []
        for ant in self.ants:
            if (ant.worker or ant.is_hero or ant.garrison is not None or ant.opening
                    or ant.rally_target is not None or ant in self.hero_fear_routes
                    or ant.colony["id"] != fort.owner):
                continue
            distance = hypot(ant.x-x, ant.y-y)
            if distance <= fort.radius:
                candidates.append((distance, ant))
        # Leave at least half the unposted captors free to keep moving.
        count = min(CAPTURE_GARRISON_LIMIT, len(candidates)//2)
        if count:
            candidates.sort(key=lambda candidate: candidate[0])
            for _, ant in candidates[:count]:
                ant.garrison, ant.guard = index, True
                self.capture_guards[ant] = (index, self.tick+CAPTURE_GARRISON_TICKS)
            self.garrison_assignments.append((self.tick,index,fort.owner,count))

    def _release_capture_guards(self):
        if not self.capture_guards:
            return
        live = set(self.ants)
        for ant, (site, expiry) in tuple(self.capture_guards.items()):
            if (ant not in live or self.tick >= expiry or ant.garrison != site
                    or self.forts[site].owner != ant.colony["id"]):
                if ant in live and ant.garrison == site:
                    ant.garrison, ant.guard = None, False
                del self.capture_guards[ant]

    def note_external_damage(self, ant, damage, direction):
        """Rendering telemetry only: don't feed environmental hits into siege logic."""
        point = (ant.x, ant.y)
        self.external_hits.append(Hit(self.tick,point,point,ant.colony["id"],
                                      direction,damage,ant.hp <= 0))

    def step(self):
        self.external_hits.clear()
        # A spawn happens after that tick's movement. The next 90 movement
        # ticks are afraid, and normal orders resume on the following tick.
        if self.hero_fear_weaves and self.tick >= self.hero_fear_until:
            self.hero_fear_routes.clear()
            self.hero_fear_weaves.clear()
        if self.truce is not None and self.truce_ended is None and self.tick >= self.truce.tick+TRUCE_TICKS:
            self._end_truce()
        hero = self.hero_unit
        super().step()
        acid = self.acid_volley
        if (acid is not None and self._acid_volley_opening is not None
                and acid.fired_at is not None and self.tick == acid.impact_tick and self.finished):
            # The reel may keep showing an in-flight volley after the last
            # capture. Land it for art without updating units or combat.
            advance_acid_volley(self)
        # The final posted movement tick is inclusive. Release survivors
        # before the next step, and never retain dead or displaced posts.
        self._release_capture_guards()
        if self.stand_guards:
            # Keep only actual living garrisons. The base capture rule clears
            # a lost post without deleting a surviving warrior.
            self.stand_guards = {a:site for a in self.ants if a in self.stand_guards
                                 and (site := a.garrison) is not None}
        while self.noncombat_defeats and self.tick-self.noncombat_defeats[0][0] >= FPS:
            self.noncombat_defeats.popleft()
        if hero is not None and self.hero_exit is None and hero not in self.ants:
            self.hero_exit = (self.tick, hero.colony["id"], (hero.x, hero.y))
        if self.truce is not None and self.truce_ended is None:
            alive = self.leaders()
            if any(team not in alive for team in (*self.truce.allies, self.truce.leader)):
                self._end_truce()
        if not self.finished:
            self._maybe_start_truce()
            self._maybe_spawn_hero()

    def _with_slowed_units(self, duel, speed, factor):
        try:
            for ant, value in speed:
                ant.speed = value * factor
            return self._advance_siege_units(duel)
        finally:
            for ant, value in speed:
                ant.speed = value

    def _advance_units(self, duel):
        volley = self.acid_volley
        if (volley is not None and volley.fired_at is not None and
                volley.impact_tick <= self.tick < volley.slow_until and volley.slow_tiles):
            ally = self._ally(volley.team)
            speed = [(a, a.speed) for a in self.ants if a.colony["id"] not in (volley.team,ally)
                     and (int(a.x), int(a.y)) in volley.slow_tiles]
            for ant,_ in speed:
                volley.slow_attack_recovery(ant, self.tick)
            volley.slowed_ticks += len(speed)
            volley.slowed_units.update(a for a,_ in speed)
            return self._with_slowed_units(duel,speed,ACID_VOLLEY_SLOW)
        event = self.invader
        if (self.invader_kind == "acid" and event is not None
                and event.impact <= self.tick < event.end and event.slow_tiles):
            factor = self.invader_rules.SLOW_FACTOR
            from reel_invaders import hostile
            speed = [(a, a.speed) for a in self.ants
                     if (int(a.x), int(a.y)) in event.slow_tiles and hostile(self, event.team, a.colony["id"])]
            self.invader_slowed_ticks += len(speed)
            return self._with_slowed_units(duel,speed,factor)
        return self._advance_siege_units(duel)

    def _advance_siege_units(self, duel):
        if self.hero_fear_routes and self.map.revision != self.hero_fear_revision:
            self.hero_fear_revision = self.map.revision
            self.hero_fear_routes = {a: self._hero_retreat_goal(a) for a in self.ants
                                     if a in self.hero_fear_routes}
        if (not self._accelerate or self.living_bridge is not None or self.hero_fear_routes
                or "_movement" in self.__dict__ or "_fight" in self.__dict__):
            if self._kernels is not None:
                self._kernels.invalidate_economy()
                self._kernels.fort_masks = None
            return super()._advance_units(duel)
        if self._kernels is None:
            from reel_siege_accel import SiegeKernels
            self._kernels = SiegeKernels(self)
        if (not self._kernels.native_tick and any(
                (a.garrison is not None and a not in self.stand_guards
                 and a not in self.capture_guards) or a.opening or
                a.rally_target is not None for a in self.ants)):
            return super()._advance_units(duel)
        strikes = self._kernels.advance(self, duel)
        if strikes is None:
            return super()._advance_units(duel)
        if self._kernels.native_tick and "_resolve_strikes" not in self.__dict__:
            self._kernels.resolve_combat(self, strikes)
        else:
            self._resolve_strikes(strikes)
        self._kernels.update_fort_masks()

    def _capture_forts(self):
        previous = tuple(f.owner for f in self.forts) if self.capture_ore_cooldown else None
        try:
            if (self._kernels is None or self.trapped_nests
                    or not self._kernels.quiet_captures(self, FPS, SIEGE_WARNING)):
                super()._capture_forts()
        finally:
            if self._kernels is not None:
                self._kernels.fort_masks = None
        if previous is not None:
            for i,(old,fort) in enumerate(zip(previous,self.forts)):
                if old != fort.owner:
                    if fort.owner is None:
                        self._ore_open_at.pop(i,None)
                    else:
                        self._ore_open_at[i] = self.tick+CAPTURE_ORE_COOLDOWN_TICKS
                    self._ore_gate_cache = None

    def _replace_capture(self, index, winner):
        fort = self.forts[index]
        # A neutral camp isn't someone's nest. Never destroy the last
        # remaining site, even if two sieges resolve on the same tick.
        if (self.trap_rng is None or fort.owner is None
                or sum(other.owner is not None for other in self.forts) <= 1
                or self.trap_rng.random() >= TRAPPED_NEST_CHANCE):
            return False
        x, y = fort.center
        radius = fort.radius
        victims = [ant for ant in self.ants if not ant.worker and ant.colony["id"] == winner
                   and abs(ant.x-x) <= radius and abs(ant.y-y) <= radius
                   and hypot(ant.x-x, ant.y-y) <= radius]
        if not victims:
            return False
        self.trapped_nests.append(TrappedNest(self.tick, index, winner, fort.owner, len(victims)))
        fort.owner, fort.siege, fort.ruined = None, Siege(), True
        self.noncombat_defeats.extend((self.tick, ant.x, ant.y, winner) for ant in victims)
        dead = set(victims)
        self.ants[:] = [ant for ant in self.ants if ant not in dead]
        self.last_loss[winner] = self.tick
        for ant in self.ants:
            if ant.camp_target == index:
                ant.camp_target = None
            if ant.rally_target == index:
                ant.rally_target = None
            if ant.opening is not None and ant.opening.target == index:
                ant.opening = None
        # Mining must not read movement references to deleted units.
        if self._kernels is not None:
            self._kernels.fort_masks = None
            self._kernels.invalidate_economy()
        return True

    def _stand_shockwave(self, index):
        """Send nearby enemies outward along walkable ground, without damage."""
        if self._kernels is not None:
            self._kernels.invalidate_economy()
        fort = self.forts[index]
        x, y = fort.center
        pushed = cleared = 0
        for ant in self.ants:
            if ant.colony["id"] in (fort.owner, self._ally(fort.owner)):
                continue
            dx, dy = ant.x-x, ant.y-y
            distance = hypot(dx, dy)
            if distance > fort.radius + STAND_WAVE_FRINGE:
                continue
            ux, uy = (dx/distance, dy/distance) if distance else (cos(ant.angle), sin(ant.angle))
            length = max(2.2, fort.radius + .75 - distance)
            point = self.map.shove(ant.x, ant.y, length*ux, length*uy)
            if point == (ant.x, ant.y):
                continue
            ant.x, ant.y = point
            ant.recoil_x, ant.recoil_y = .26*ux, .26*uy
            pushed += 1
            cleared += int(distance <= fort.radius < hypot(ant.x-x, ant.y-y))
        self.stand_waves.append((self.tick, index, fort.owner, pushed, cleared))

    def _spawn_stand_guards(self,index):
        """Muster real garrison units at the defended fort, not free raiders."""
        fort = self.forts[index]
        cx,cy = fort.center
        # Rotate the ten posts to face the siege; no ordinary RNG draw needed.
        rival = self.forts[fort.siege.owner].center
        bearing = atan2(rival[1]-cy,rival[0]-cx)
        for i in range(STAND_GUARDS):
            angle = bearing+i*2*pi/STAND_GUARDS
            point = cx,cy
            for radius in (fort.radius*.73, fort.radius*.52, .6):
                x,y = cx+radius*cos(angle),cy+radius*sin(angle)
                if self.map.clear(cx,cy,x,y):
                    point = x,y
                    break
            self._keep_ant(WarAnt(*point,self.nests[fort.owner],True,angle,
                                  .18*self.movement_scale,self.tick+1,
                                  garrison=index,hp=STAND_GUARD_HP,max_hp=STAND_GUARD_HP))
            self.stand_guards[self.ants[-1]] = index
        if self._kernels is not None:
            self._kernels.fort_masks = None
            self._kernels.invalidate_economy()

    def _last_stands(self):
        if not self.last_stand_enabled:
            return
        threatened = [(i, fort) for i, fort in enumerate(self.forts)
                      if fort.owner is not None and fort.siege.owner is not None
                      and fort.siege.ticks >= RALLY_HOLD]
        if not threatened:
            return
        used = {team for _, team, _, _ in self.last_stands}
        warriors = [ant for ant in self.ants if not ant.worker]
        force = Counter(ant.colony["id"] for ant in warriors)
        for i, fort in threatened:
            team = fort.owner
            count = force[team]
            if (team in used or self.fort_count(team) != 1 or not count
                    or force[fort.siege.owner] < 2*count):
                continue
            self.last_stands.append((self.tick, team, i, count))
            used.add(team)
            if self.stand_shockwave:
                self._stand_shockwave(i)
            for ant in warriors:
                if ant.colony["id"] != team:
                    continue
                if ant.hp < ant.max_hp:
                    ant.hp = ant.max_hp
                    ant.healed_at = self.tick
                ant.surge_until = self.tick + STAND_TICKS
            self._spawn_stand_guards(i)
