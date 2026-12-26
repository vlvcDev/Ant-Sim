"""Presentation-only angular momentum for ants swept off their feet."""
from dataclasses import dataclass
from math import cos, sin, pi, tau
from random import Random

RECOVERY_TICKS=5


@dataclass
class Tumble:
    angle: float
    previous: float
    omega: float
    sign: int
    phase: int
    started: int
    tick: int
    release: int | None = None

    @classmethod
    def catch(cls,ant,tick,turn):
        # Do not consume the gameplay RNG or use process-dependent object ids.
        rng=Random(f"flood-tumble/v1/{tick}/{ant.colony['id']}/{ant.x:.4f}/{ant.y:.4f}")
        sign=turn if rng.random()<.58 else -turn
        angle=float(ant.angle)
        return cls(angle,angle,sign*rng.uniform(.32,.52),sign,rng.randrange(8),tick,tick-1)

    def advance(self,tick,force,blocked):
        """Damped spin, with an extra roll when the current pins the ant."""
        self.previous=self.angle
        target=self.sign*(.39+.28*min(1.,max(0.,force)))
        self.omega=.72*self.omega+.28*target+self.sign*.19*blocked
        self.omega=self.sign*min(.85,abs(self.omega))
        self.angle+=self.omega
        self.tick=tick

    def release_at(self,tick):
        if self.release is None:self.release=tick

    def expired(self,tick):
        return self.release is not None and tick>=self.release+RECOVERY_TICKS

    def pose(self,tick,heading):
        # The display's extra slow-motion picture samples the same angular
        # trajectory as the position. Don't spin a newly caught ant early.
        if tick<self.started or self.expired(tick):return None
        f=max(0.,min(1.,tick-self.tick+1))
        angle=self.previous+(self.angle-self.previous)*f
        gain=1.
        if self.release is not None:
            gain=1.-max(0.,min(1.,(tick-self.release)/RECOVERY_TICKS))
            angle=heading+((angle-heading+pi)%tau-pi)*gain
        phase=int((tick-self.started)*.83+self.phase)%8
        return angle,phase,gain


def flailing_legs(phase,gain):
    """Six individually articulated legs: tuck, kick, and splay in water."""
    angle=phase*tau/8
    paths=[]
    for side in (-1,1):
        for i,root in enumerate((-1.9,0.,1.9)):
            kick=sin(angle+i*2.0+(side>0)*1.65)
            lift=cos(angle+i*1.7+(side>0)*pi)
            reach=(1.1+1.55*kick)*gain
            spread=(2.1+1.2*lift)*gain
            paths.append(((root,side*1.,2.25),
                          (root*1.5+.7*reach,side*(3.3+spread*.45),2.2+1.2*gain*(1+kick)),
                          (root*2.05+reach*1.75,side*(4.6+spread),1.7*gain*(1+lift))))
    return tuple(paths)


def paint_tumble(surface,x,y,ant,pose,*,segmented,look=None,cave_light=None):
    """Render only the affected unit, preserving its team model and hat."""
    import pygame as pg
    from reel_ant_sprites import (INK, HERO_GOLD, direction_frame, layered_sprite)
    angle,phase,gain=pose
    role="hero" if getattr(ant,"is_hero",False) else "worker" if ant.worker else "warrior"
    pigment=ant.colony["color"]
    if segmented:
        # Quantized subposes keep the sprite cache bounded, but preserve
        # a smooth turn (24 headings) and visibly frantic asymmetric legs.
        gain=round(gain*4)/4
        rocking=sin(phase*tau/8)
        pitch=1.-.16*gain*abs(rocking)
        tile=layered_sprite(pigment,role,direction_frame(angle),phase%4,
                            pitch=round(pitch,2),feelers=round(rocking*.8*gain,2),
                            look_up=round(.30*gain,2),jaw_open=.5*gain,
                            leg_pose=flailing_legs(phase,gain),cave_light=cave_light,look=look)
        radius=tile.get_width()//2
        # The actual actor coordinate stays anchored to the simulation.
        bob=round(1.5*gain*(.5+.5*rocking))
        surface.blit(tile,(x-radius,y-radius-bob))
        return
    # In the overhead view retain the simple colored silhouette, but
    # give its nose a slight length so angular motion is legible.
    co,si=cos(angle),sin(angle)
    size=1.5 if role=="hero" else 1. if role=="warrior" else .72
    def point(u,v):return (round(x+(co*u-si*v)*size),round(y+(si*u+co*v)*size))
    profile=((-6,0),(0,-5),(8,0),(0,5))
    pg.draw.polygon(surface,INK,[point(u*1.23,v*1.23) for u,v in profile])
    if role=="hero":
        pg.draw.polygon(surface,HERO_GOLD,[point(u*1.08,v*1.08) for u,v in profile])
    pg.draw.polygon(surface,pigment,[point(u,v) for u,v in profile])
