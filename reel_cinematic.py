"""Artist-directed lenses for the short, native-pixel Ore Siege cutaways."""
from dataclasses import dataclass
from functools import lru_cache
from math import sin

import numpy as np
import pygame as pg

FRAME_SIZE = (270,480)
LETTERBOX = 14
INK = (12,15,22)


@dataclass(frozen=True)
class LensSpec:
    focus: tuple
    falloff: float
    push: float
    moments: tuple
    lights: tuple
    tint: tuple


# Each beat is (time, seconds, horizontal kick, vertical kick). Not every
# scene needs a big jolt: the flag settles, the wave rolls, the stone kicks.
LENSES = {
    "cave-in": LensSpec((134,258),.35,3.,((2.57,.30,2.,1.1),(3.45,.29,3.2,2.6)),
                        ((14,395,20),(251,412,18),(26,440,11)),(232,181,125)),
    "boulder": LensSpec((133,260),.37,4.,((1.97,.22,1.5,.8),(3.53,.26,2.5,1.5)),
                        ((9,355,19),(263,418,22),(26,451,12)),(246,186,128)),
    "flood": LensSpec((137,282),.31,4.,((1.76,.38,1.7,1.0),(3.20,.36,2.1,1.5)),
                       ((15,360,22),(259,406,20),(241,445,13)),(163,226,227)),
    "hero": LensSpec((135,312),.46,5.,((1.93,.24,.7,2.5),(2.60,.26,1.3,3.4),
                                        (3.13,.27,1.5,3.8),(3.567,.17,1.5,1.2)),
                      ((13,376,18),(262,390,22),(21,430,13)),(169,218,196)),
    "last-stand": LensSpec((135,309),.39,3.,((3.23,.24,2.2,1.8),(3.62,.28,2.7,2.4)),
                            ((13,372,19),(263,346,21),(252,438,12)),(238,196,144)),
    "trapped-nest": LensSpec((135,270),.42,4.,((2.13,.21,1.,1.8),(3.58,.26,1.8,2.1)),
                             ((8,339,21),(263,387,23),(23,435,12)),(250,161,100)),
    "victory": LensSpec((135,250),.32,3.,((2.07,.24,.5,1.3),),
                         ((13,353,22),(262,383,22),(243,430,12)),(250,219,146)),
}


def ease(x):
    x = min(1.,max(0.,x))
    return x*x*(3.-2.*x)


def frame_rect(spec, t, *, push_t=None):
    """A bounded camera crop. Edge pixels never expose the stage perimeter."""
    width,height = FRAME_SIZE
    cue = 0. if push_t is None else push_t
    push = spec.push*ease((t-cue)/2.8)
    dx = dy = 0.
    for at,length,x,y in spec.moments:
        phase=(t-at)/length
        if 0. <= phase < 1.:
            fall=(1.-phase)**2
            # Starts at rest and returns there, with a short decaying recoil.
            dx += x*sin(phase*15)*fall
            dy += y*sin(phase*12)*fall
    inset=4.+push
    fx,fy=spec.focus
    x = min(width/2, max(0, round(inset*fx/(width/2)+dx)))
    y = min(height/2, max(0, round(inset*fy/(height/2)+dy)))
    return pg.Rect(x,y,width-2*round(inset),height-2*round(inset)).clamp(pg.Rect((0,0),FRAME_SIZE))


@lru_cache(maxsize=96)
def diffuse_stamp(width,height,color):
    """Cached soft ellipse with no rectangular or hard alpha edge."""
    s = pg.Surface((width,height),pg.SRCALPHA)
    s.fill((*color[:3],0))
    x,y = np.ogrid[-1.:1.:complex(0,width),-1.:1.:complex(0,height)]
    radial = np.maximum(0.,1.-x*x-y*y)
    alpha = pg.surfarray.pixels_alpha(s)
    alpha[:]=np.rint(color[3]*radial**1.8).astype(np.uint8)
    del alpha
    return s


def contact_shadow(surface, center, size, color=(9,13,20,187)):
    """Soft cast on the floor, with a tighter darker core at the feet."""
    x,y=center
    if len(color)==3:
        color=(*color,187)
    for w,h,ox,oy,power in ((28,13,-1.8,2.1,.61),(18,7,0.,1.4,1.)):
        stamp=diffuse_stamp(max(3,round(w*size)),max(3,round(h*size)),
                            (*color[:3],round(color[3]*power)))
        surface.blit(stamp,stamp.get_rect(center=(round(x+ox*size),round(y+oy*size))))


class ShotLens:
    def __init__(self, kind):
        self.spec=LENSES[kind]
        self.kind=kind
        self.frame=pg.Surface(FRAME_SIZE).convert()
        self.grade=pg.Surface(FRAME_SIZE).convert()
        self.composite=pg.Surface(FRAME_SIZE).convert()
        self.lamps=tuple((x,y,diffuse_stamp(r*2+1,r*2+1,(*self.spec.tint,38)))
                         for x,y,r in self.spec.lights)
        x,y=np.ogrid[:FRAME_SIZE[0],:FRAME_SIZE[1]]
        fx,fy=self.spec.focus
        radius=((x-fx)/142.)**2+((y-fy)/276.)**2
        weight=np.clip((radius-.40)/1.47,0.,1.)
        weight=weight*weight*(3.-2.*weight)
        gain=np.rint(255*(1.-self.spec.falloff*weight)).astype(np.uint8)
        pg.surfarray.blit_array(self.grade,np.repeat(gain[:,:,None],3,axis=2))

    def present(self, source, target, t, *, overlay=None, push_t=None):
        self.composite.blit(source,(0,0))
        self.composite.blit(self.grade,(0,0),special_flags=pg.BLEND_RGB_MULT)
        # Only edge highlights are soft; the action plane is never blurred.
        for i,(x,y,light) in enumerate(self.lamps):
            drift=round(sin(t*.92+i*.8)*3)
            self.composite.blit(light,light.get_rect(center=(x+drift,y-drift)))
        crop=frame_rect(self.spec,t,push_t=push_t)
        pg.transform.scale(self.composite.subsurface(crop),FRAME_SIZE,self.frame)
        if overlay is not None:
            overlay(self.frame)
        self.frame.fill(INK,(0,0,FRAME_SIZE[0],LETTERBOX))
        self.frame.fill(INK,(0,FRAME_SIZE[1]-LETTERBOX,FRAME_SIZE[0],LETTERBOX))
        pg.transform.scale(self.frame,target.get_size(),target)
