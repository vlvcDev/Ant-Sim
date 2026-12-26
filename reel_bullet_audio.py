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
    """Long tension, brief body hit, then a hard vacuum before live fire."""
    s=_ChargeBus(rate,seconds,12034)
    s.tone(.03,3.48,.153,45,69,attack=.25,fall=.10,harmonics=(1.,.55,.26,.18))
    s.step(.27,.50)
    s.step(.63,.35)
    # The close-up hits more like a lens snap than a separately scored beat.
    s.grit(.61,.26,.145,attack=.14,fall=.10,color=1660.)
    s.tone(.77,.19,.159,373,145,attack=.008,fall=.14,harmonics=(1.,.55,.24))
    s.tone(1.26,.18,.06,374,520,attack=.09,fall=.024)
    s.step(1.37,.75)
    s.step(1.66,.48)
    # Stacked dissonant layers, far stronger than the earlier gentle beep ramp.
    for at,weight,f1,f2 in ((1.52,.135,97,229),(1.78,.083,108,249),(2.04,.077,171,361),
                            (2.26,.069,284,645),(2.43,.065,399,773)):
        s.tone(at,3.51-at,weight,f1,f2,attack=.24,fall=.07,harmonics=(1.,.31,.11))
    s.grit(1.45,1.04,.074,attack=.59,fall=.16,color=892.)
    s.grit(2.49,.16,.25,attack=.037,fall=.11,color=1867.)
    s.tone(2.53,.27,.32,286,93,attack=.008,fall=.23,harmonics=(1.,.47,.21))
    for i,at in enumerate((2.69,2.94,3.12,3.27,3.39)):
        s.grit(at,.118,.080+i*.011,attack=.014,fall=.074,color=2340.+247*i)
        s.tone(at,.086,.064+i*.015,520+i*132,710+i*210,attack=.011,fall=.041,harmonics=(1.,.23))
    s.grit(3.14,.375,.19,attack=.27,fall=.044,color=3090.)
    # One final thuck when the whole image goes to ink, then dead air.
    s.tone(3.50,.079,.30,109,36,attack=.003,fall=.076,harmonics=(1.,.48))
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
