"""Select a real ore pickup, return, and the warrior that delivery funds."""

from dataclasses import dataclass
from math import hypot

from reel_event_camera import follow_center, smoothstep
from reel_timing import FPS

APPROACH = 14
PAYOFF_HOLD = 25
RELEASE = 18
TRACK_UNTIL = 13*FPS
MIN_TRAVEL = 35
MAX_TRAVEL = 112


@dataclass(frozen=True)
class OreFollow:
    pickup: int
    payoff: int
    team: int
    fort: int
    route: tuple
    warrior: tuple
    camera: tuple
    kind = "ore-follow"

    @property
    def tick(self):
        return self.pickup-APPROACH

    @property
    def beat(self):
        return self.pickup

    @property
    def end(self):
        return self.payoff+PAYOFF_HOLD+RELEASE

    @property
    def duration(self):
        return self.end-self.tick

    def zoom_at(self,tick):
        if not self.tick <= tick < self.end:
            return None
        ramp = min(1.,(tick-self.tick)/APPROACH,(self.end-tick-1)/(RELEASE-1))
        return 1+1.65*smoothstep(max(0.,ramp))

    @staticmethod
    def _sample(points, index):
        t = max(0.,min(len(points)-1,index))
        left = int(t)
        x,y = points[left]
        if t == left:
            return x,y
        nx,ny = points[left+1]
        return x+(nx-x)*(t-left),y+(ny-y)*(t-left)

    def center_at(self,tick):
        return self._sample(self.camera,tick-self.pickup)

    def subject_at(self,tick):
        if tick < self.pickup:
            return None
        if tick < self.payoff:
            return self._sample(self.route,tick-self.pickup)
        if tick <= self.payoff+PAYOFF_HOLD:
            return self._sample(self.warrior,tick-self.payoff)
        return None


class OreFollowProbe:
    """Optional render-only recording; no change to simulation ordering or RNG."""

    def __init__(self, race):
        self.race = race
        self.pending = {}
        self.completed = []
        self._extract = race._extract_ore
        self._deliver = race._deliver
        race._extract_ore = self.extract
        race._deliver = self.deliver

    def close(self):
        del self.race._extract_ore, self.race._deliver

    def extract(self, ant, vein):
        out = self._extract(ant,vein)
        tick = self.race.tick
        if APPROACH < tick <= TRACK_UNTIL and not self.race.ore_delivered[ant.colony['id']]:
            self.pending[ant] = (tick, [])
        return out

    def deliver(self, ant, site):
        route = self.pending.pop(ant,None)
        team = ant.colony["id"]
        first = self.race.ore_delivered[team] == 0
        result = self._deliver(ant,site)
        if (result and route is not None and
                (not getattr(self.race,"home_muster",False) or self.race._ore_spawn_site(site)==site)):
            pickup, trace = route
            when = self.race.tick
            if first and MIN_TRAVEL <= when-pickup <= MAX_TRAVEL and len(trace)==when-pickup:
                trace.append((ant.x,ant.y))
                if hypot(ant.x-trace[0][0],ant.y-trace[0][1]) >= 4.5:
                    self.completed.append((pickup,when,team,site,trace,self.race.ants[-1],[]))
        return result

    def observe(self):
        tick = self.race.tick
        if tick > TRACK_UNTIL+MAX_TRAVEL+PAYOFF_HOLD or not (self.pending or self.completed):
            return
        live = set(self.race.ants)
        for ant,(pickup,points) in tuple(self.pending.items()):
            if ant not in live or tick-pickup > MAX_TRAVEL:
                del self.pending[ant]
            else:
                points.append((ant.x,ant.y))
        for _,when,_,_,_,warrior,steps in self.completed:
            if tick <= when+PAYOFF_HOLD and warrior in live:
                steps.append((warrior.x,warrior.y))

    def choose(self, shots, finish):
        for start,when,team,site,trace,_,warrior in self.completed:
            if len(warrior) != PAYOFF_HOLD+1 or when+PAYOFF_HOLD+RELEASE >= finish:
                continue
            # No extra scene competing with another in-match event zoom.
            if any(shot.tick < when+PAYOFF_HOLD+RELEASE+FPS and
                   start-APPROACH-FPS < shot.tick+shot.duration for shot in shots):
                continue
            center = trace[0]
            camera = [center]
            for x,y in trace[1:-1]+warrior:
                center = follow_center(center,(x,y))
                camera.append(center)
            return OreFollow(start,when,team,site,tuple(trace),tuple(warrior),tuple(camera))
        return None
