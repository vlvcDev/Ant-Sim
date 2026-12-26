"""Drawing-only in-betweens for the additional pictures in slow motion."""
from math import atan2, hypot, pi


def capture_positions(ants):
    return {ant: (ant.x, ant.y) for ant in ants}


def midpoint_positions(ants, previous, cave):
    """Interpolate survivors; don't interpolate spawns, teleports or across rock."""
    points = {}
    for ant in ants:
        old = previous.get(ant)
        if old is None or hypot(ant.x-old[0], ant.y-old[1]) > .8:
            continue
        x, y = (old[0]+ant.x)*.5, (old[1]+ant.y)*.5
        if 0 <= int(y) < len(cave) and 0 <= int(x) < len(cave[0]) and not cave[int(y)][int(x)]:
            points[ant] = (x, y)
    return points


def pose_at(track, age):
    """Sample a cached fragment trajectory at a fractional age."""
    left = min(int(age), len(track)-1)
    right = min(left+1, len(track)-1)
    a, b = track[left], track[right]
    if left == right or age == left:
        return a
    f = age-left
    return type(a)(a.x+(b.x-a.x)*f, a.y+(b.y-a.y)*f, a.lift+(b.lift-a.lift)*f)


def turn_toward(start, target, amount):
    """Interpolate over the short arc, including across the -pi seam."""
    return start + ((target-start+pi)%(2*pi)-pi)*amount


def facing_actors(match):
    """Include event reinforcements without adding fields to the simulation."""
    for ant in match.ants:
        yield ant, ant.x, ant.y, ant.angle, False
    event = getattr(match, "invader", None)
    if event is None:
        return
    if match.invader_kind == "bullet":
        yield event, *event.position, event.angle, True
    elif match.invader_kind == "fire":
        for unit in event.units:
            yield unit, unit.x, unit.y, unit.heading, True
    else:
        for unit in event.units:
            yield unit, unit.x, unit.y, unit.angle, True


class FacingHistory:
    """Use final, collision-resolved movement from the last simulation step.

    Samples are independent of render frequency, and are shared by both
    pictures of an interpolated tick. Actor references prevent identity reuse
    if a unit dies and a reinforcement spawns during the same step.
    """

    def __init__(self):
        self.poses = {}

    def clear(self):
        self.poses.clear()

    def update(self, before, actors):
        poses = {}
        for ant, x, y, angle, aim_while_still in actors:
            key = id(ant)
            previous = before.get(key)
            if previous is not None and previous[0] is ant:
                dx, dy = x-previous[1], y-previous[2]
                distance = hypot(dx,dy)
                if .004 < distance < 2.5:
                    poses[key] = (atan2(dy,dx), True)
                    continue
                if not aim_while_still and distance <= .004 and key in self.poses:
                    angle = self.poses[key][0]
            poses[key] = (angle, False)
        self.poses = poses
