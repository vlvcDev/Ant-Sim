"""Original, deterministic Bullet Ant energy/foley cues for the game reel."""

import numpy as np


class _ChargeBus:
    def __init__(self,rate,seconds,seed):
        self.rate=rate
        self.bus=np.zeros(round(rate*seconds),dtype=np.float32)
        self.rng=np.random.default_rng(seed)

    def tone(self,start,span,amp,first,last,*,attack=.03,fall=.09,harmonics=(1.,)):
        part,t=self._part(start,span)
        phase=2*np.pi*(first*t+(last-first)*t*t/(2*span))
        signal=sum(a*np.sin((i+1)*phase) for i,a in enumerate(harmonics))
        part += amp*signal*self._edge(t,span,attack,fall)

    def grit(self,start,span,amp,*,attack=.013,fall=.07,color=660.):
        part,t=self._part(start,span)
        if not len(t):
            return
        cloud=self.rng.standard_normal(len(t),dtype=np.float32)
        size=max(1,round(self.rate/color))|1
        kernel=np.full(size,1/size,dtype=np.float32)
        textured=np.convolve(cloud,kernel,mode="full")[size//2:size//2+len(t)]
        rms=max(.001,float(np.sqrt(np.mean(textured*textured))))
        part += amp*(textured/rms)*self._edge(t,span,attack,fall)

    def _part(self,start,span):
        first=round(start*self.rate)
        part=self.bus[first:first+round(span*self.rate)]
        return part,np.arange(len(part),dtype=np.float32)/self.rate

    @staticmethod
    def _edge(t,span,attack,fall):
        return np.minimum(np.clip(t/attack,0.,1.),np.clip((span-t)/fall,0.,1.))

    def step(self,t,strength):
        self.tone(t,.19,strength*.52,113,47,attack=.006,fall=.16,harmonics=(1.,.44,.12))
        self.grit(t+.004,.089,strength*.35,attack=.005,fall=.071,color=1520.)

    def out(self):
        return (.83*np.tanh(self.bus/.83)).astype(np.float32)


def bullet_ant_build_up(rate,seconds):
    """Three cuts and a held vacuum; the live firing transient comes later."""
    s=_ChargeBus(rate,seconds,12034)
    s.tone(.05,3.71,.104,41,71,attack=.29,fall=.25,harmonics=(1.,.52,.22))
    s.step(.24,.34)
    s.step(.62,.29)
    # Near ear: a high dry scrape bridges into the first lens cut.
    s.grit(.77,.23,.118,attack=.08,fall=.15,color=1630.)
    s.tone(.83,.20,.155,303,129,attack=.006,fall=.159,harmonics=(1.,.52))
    s.grit(1.35,.22,.105,attack=.16,fall=.06,color=1060.)
    s.step(1.50,.55)
    s.step(1.78,.39)
    # Stacked voices ratchet up in pitch, in sync with the gathering sparks.
    for at,weight,f1,f2 in ((1.63,.103,93,185),(2.04,.088,163,360),(2.42,.060,305,619)):
        s.tone(at,3.77-at,weight,f1,f2,attack=.34,fall=.19,harmonics=(1.,.35,.13))
    s.tone(2.84,.25,.195,450,211,attack=.004,fall=.212,harmonics=(1.,.34,.15))
    s.grit(2.84,.19,.12,attack=.01,fall=.14,color=2512.)
    for i in range(6):
        at=3.15+i*.091
        s.tone(at,.056,.08,755+i*102,1050+i*125,attack=.006,fall=.037,harmonics=(1.,.29))
    return s.out()


def bullet_ant_cue(kind,rate):
    """Sound sprites for uncut charge, live fire, or retreat."""
    if kind == "bullet-ant-charge":
        s=_ChargeBus(rate,1.28,12059)
        s.step(.03,.28)
        s.tone(.26,.98,.22,71,281,attack=.22,fall=.19,harmonics=(1.,.42,.14))
        s.grit(.29,.88,.037,attack=.56,fall=.16,color=732.)
    elif kind == "bullet-ant-fire":
        s=_ChargeBus(rate,1.65,18759)
        s.tone(0.,.91,.58,145,37,attack=.006,fall=.86,harmonics=(1.,.39,.16))
        s.tone(.013,.67,.193,753,157,attack=.011,fall=.61,harmonics=(1.,.43,.17))
        s.grit(0.,.21,.49,attack=.004,fall=.18,color=1780.)
        s.grit(.11,1.27,.175,attack=.044,fall=1.11,color=285.)
        s.tone(.31,1.23,.066,57,37,attack=.07,fall=1.11,harmonics=(1.,.61))
        for f,at in enumerate((.39,.46,.54,.73,.87,1.01)):
            s.grit(at,.085,.075/(1+f*.22),attack=.004,fall=.079,color=1900.+f*470)
    elif kind == "bullet-ant-return":
        s=_ChargeBus(rate,.94,119)
        s.step(.13,.16)
        s.step(.34,.11)
        s.grit(.26,.53,.046,attack=.12,fall=.36,color=840.)
    else:
        raise ValueError(f"Unknown Bullet Ant cue: {kind}")
    return s.out()
