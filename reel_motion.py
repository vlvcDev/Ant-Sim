"""Drawing-only in-betweens for the additional pictures in slow motion."""
from math import hypot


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
