"""Small staged crowds: curved travel, staggered reactions, clean depth."""
from dataclasses import dataclass
from math import atan2, hypot

import pygame as pg

from reel_cutscene_art import H, W, clamped, smoothstep, walker, walker_shadow
from reel_motion import turn_toward


@dataclass(frozen=True)
class Route:
    slot: int
    role: str
    size: float
    times: tuple
    approach: tuple
    escape: tuple
    lift: float = 0.


@dataclass(frozen=True)
class Pose:
    center: tuple
    bearing: float
    phase: float
    stopped: bool
    lift: float


def _bearing(dx,dy):
    return atan2(dy/.68,dx)


def _arc(path, u):
    a,b,c = path
    v = 1.-u
    x,y = (v*v*start+2*u*v*middle+u*u*end for start,middle,end in zip(a,b,c))
    dx,dy = (v*(middle-start)+u*(end-middle) for start,middle,end in zip(a,b,c))
    return (x,y),_bearing(dx,dy)


def crowd_pose(route, t, threat):
    start, brakes, reacts, clear = route.times
    if t < start:
        return None
    u = smoothstep(clamped((t-start)/(brakes-start)))
    end = route.approach[-1]
    direction = _bearing(threat[0]-end[0],threat[1]-end[1])
    phase = u*hypot(end[0]-route.approach[0][0],end[1]-route.approach[0][1])/5.
    if t < brakes:
        center, bearing = _arc(route.approach,u)
        scan = smoothstep(clamped((u-.83)/.17))
        bearing = turn_toward(bearing,direction,scan)
        return Pose(center,bearing,phase,False,route.lift*scan*.35)
    if t < reacts:
        lift = smoothstep(clamped((t-brakes)/.21))
        turn = smoothstep(clamped((t-max(brakes+.05,reacts-.21))/.21))
        _, away = _arc(route.escape,0.)
        return Pose(end,turn_toward(direction,away,turn),phase,True,route.lift*lift*(1.-turn))

    p = clamped((t-reacts)/(clear-reacts))
    # Speed builds through the exit. The route is only clamped once the
    # whole sprite has cleared the frame, never while it is still visible.
    v = p*(.64+.36*p)
    center,bearing = _arc(route.escape,v)
    if p < .13:
        _, off = _arc(route.escape,0.)
        dwell_turn = smoothstep(clamped((reacts-max(brakes+.05,reacts-.21))/.21))
        first = turn_toward(direction,off,dwell_turn)
        bearing = turn_toward(first,bearing,smoothstep(p/.13))
    distance = hypot(route.escape[2][0]-end[0],route.escape[2][1]-end[1])
    return Pose(center,bearing,phase+v*distance/4.,p>=1.,0.)


def crowd_in_frame(route, pose):
    if pose is None:
        return False
    margin = 24*route.size
    x,y = pose.center
    return -margin <= x <= W+margin and -margin <= y <= H+margin


def stage_crowd(surface, shadow_layer, routes, t, threat, colors, looks, *, centerpiece=None):
    if not colors:
        if centerpiece is not None:
            centerpiece()
        return
    cast = []
    for route in routes:
        pose = crowd_pose(route,t,threat)
        if crowd_in_frame(route,pose):
            cast.append((route,pose))
    cast.sort(key=lambda pair: pair[1].center[1])
    shadow_layer.fill((0,0,0,0))
    for route,pose in cast:
        walker_shadow(shadow_layer,pose.center,route.size,(10,16,21,104))
    surface.blit(shadow_layer,(0,0))
    if centerpiece is not None:
        centerpiece()
    for route,pose in cast:
        slot=route.slot%len(colors)
        walker(surface,pose.center,route.size,pose.bearing,pose.phase,colors[slot],
               planted=pose.stopped,look_up=pose.lift,shadow=False,
               look=looks[slot] if slot < len(looks) else None,role=route.role)
