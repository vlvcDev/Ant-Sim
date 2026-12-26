"""Flood-specific fatal impact and drowning records; art never keeps live actors."""
from dataclasses import dataclass
from math import ceil, hypot


@dataclass(frozen=True)
class WallCrush:
    tick: int
    x: float
    y: float
    team: int
    normal: tuple
    rock: tuple


@dataclass(frozen=True)
class SinkingAnt:
    tick: int
    x: float
    y: float
    team: int
    worker: bool
    hero: bool
    angle: float
    omega: float
    direction: tuple


def wall_contact(world,x,y,tx,ty,xx,yy):
    """Return an actual solid-bank collision, not a blocked or slow actor.

    Only a substantial lost normal displacement is lethal; an ant grazing
    along a bank can continue to be carried. Tests without rock geometry
    cannot accidentally produce a wall death.
    """
    vx,vy=tx-x,ty-y
    lostx,losty=tx-xx,ty-yy
    if hypot(vx,vy)<.44 or hypot(lostx,losty)<.24:
        return None
    steps=max(1,ceil(hypot(vx,vy)*20))
    px,py=x,y
    for i in range(1,steps+1):
        qx,qy=x+vx*i/steps,y+vy*i/steps
        if world.open(qx,qy):
            px,py=qx,qy
            continue
        rock=(int(qx),int(qy))
        crossx,crossy=rock[0]-int(px),rock[1]-int(py)
        if crossx and crossy:
            if abs(lostx)>=abs(losty):crossy=0
            else:crossx=0
        if crossx:
            normal=(1 if crossx>0 else -1,0)
        elif crossy:
            normal=(0,1 if crossy>0 else -1)
        else:
            return None
        if lostx*normal[0]+losty*normal[1]<.24:return None
        # A real cave rock, not an abstract movement limit or dry region.
        tiles=getattr(world,"tiles",None)
        if tiles is None or not (0<=rock[1]<len(tiles)
                                     and 0<=rock[0]<len(tiles[rock[1]])
                                     and tiles[rock[1]][rock[0]]):
            return None
        # Place the decal on the bank's true contact face, nudged into the
        # floor by a fraction of a pixel to avoid obscuring the live ant art.
        if normal[0]:
            contact=(rock[0] if normal[0]>0 else rock[0]+1,py)
        else:
            contact=(px,rock[1] if normal[1]>0 else rock[1]+1)
        return contact,normal,rock
    return None


def sinking_snapshot(ant,tumble,tick,direction):
    angle=tumble.angle if tumble is not None else ant.angle
    omega=tumble.omega if tumble is not None else .5
    return SinkingAnt(tick,ant.x,ant.y,ant.colony["id"],bool(ant.worker),
                      bool(getattr(ant,"is_hero",False)),float(angle),float(omega),direction)
