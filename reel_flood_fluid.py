"""Fast shallow-water surge using the shared conservative face-flux solver.

The match's preselected spillway and arrival ticks define its legal and
gameplay-visible inundation. Within that connected footprint, a finite
reservoir, downhill pressure, low viscosity and impermeable rock determine
depth and local current. A thin incoming film is admitted at each new front
cell; the thicker water is transported through shared faces, then drained.
"""
from math import hypot
from dataclasses import dataclass

import numpy as np

from reel_shallow_water import LiquidField


@dataclass(frozen=True)
class FloodFrame:
    depth: np.ndarray
    u: np.ndarray
    v: np.ndarray
    flux: np.ndarray
    wet: np.ndarray


class FloodFlow:
    def __init__(self,lane,arrivals,front_ticks,crest,hold,drain):
        self.lane=lane
        self.front_ticks=front_ticks
        self.crest,self.hold,self.drain=crest,hold,drain
        self.cells=tuple(sorted(set(arrivals)|{lane.source}))
        xs,ys=zip(*self.cells)
        self.left,self.top=min(xs),min(ys)
        self.width,self.height=max(xs)-self.left+1,max(ys)-self.top+1
        mask=np.zeros((self.height,self.width),bool)
        self.arrival=np.full(mask.shape,10**6,np.int32)
        self.local=tuple((x,y,y-self.top,x-self.left) for x,y in self.cells)
        for x,y,j,i in self.local:
            mask[j,i]=True
            self.arrival[j,i]=arrivals.get((x,y),-1)*front_ticks
        self.source=(lane.source[1]-self.top,lane.source[0]-self.left)
        self.legal=mask
        yy,xx=np.indices(mask.shape,dtype=np.float32)
        dx,dy=lane.flow
        along=(xx-self.source[1])*dx+(yy-self.source[0])*dy
        # A gentle gradient away from the spill plus irregular bed heights.
        bed=-.028*along+.07*np.sin(xx*.79+yy*.53)+.05*np.sin(xx*1.29-yy*.91)
        self.field=LiquidField(np.zeros(mask.shape,bool),bed,np.zeros(mask.shape,np.float32),
                               gravity=.32,drag=.91,max_transfer=.82)
        self.frames=[]
        self.supplied=0.
        self.drained=0.

    def frame(self,age,open_tile):
        i=max(0,min(self.crest+self.hold+self.drain-1,int(age)))
        if len(self.frames)<=i:
            floor_mask=np.zeros_like(self.legal)
            for x,y,j,k in self.local:floor_mask[j,k]=open_tile(x,y)
            for tick in range(len(self.frames),i+1):
                active=self.legal&floor_mask&(self.arrival<=tick)
                newly=active&~self.field.mask
                before=float(self.field.depth.sum())
                self.field.set_mask(active)
                self.drained+=max(0.,before-float(self.field.depth.sum()))
                # The first wet film matches the existing arrival clock.
                # Most volume enters through the actual pond outlet.
                self.field.depth[newly]+=.18
                self.supplied+=.18*int(newly.sum())
                sy,sx=self.source
                draining=tick>self.crest+self.hold
                if not draining and active[sy,sx]:
                    inflow=min(3.2,max(0.,4.6-float(self.field.depth[sy,sx])))
                    self.field.depth[sy,sx]+=inflow
                    self.supplied+=inflow
                before=float(self.field.depth.sum())
                for _ in range(2):
                    if draining:
                        self.field.depth[sy,sx]*=.72
                        self.field.step(.958)
                    else:self.field.step()
                self.drained+=max(0.,before-float(self.field.depth.sum()))
                u,v=self.field.velocity()
                self.frames.append(FloodFrame(self.field.depth.copy(),u,v,
                                              self.field.velocity_strength(),active.copy()))
        return self.frames[i]

    def sample(self,age,open_tile):
        lo=max(0,int(age));a=self.frame(lo,open_tile)
        # Rendering never advances physics into a future gameplay tick.
        # Interpolate only if that next tick has already been simulated.
        if age<=lo or lo+1>=len(self.frames):return a
        b=self.frames[lo+1];t=age-lo
        return FloodFrame(*(x+(y-x)*t for x,y in zip((a.depth,a.u,a.v,a.flux),
                                                      (b.depth,b.u,b.v,b.flux))),a.wet)

    def direction(self,point,frame,nominal):
        x,y=point
        i,j=x-self.left,y-self.top
        if not (0<=j<self.height and 0<=i<self.width and frame.wet[j,i]):return nominal
        u,v=float(frame.u[j,i]),float(frame.v[j,i])
        length=hypot(u,v)
        if length<.025:return nominal
        # Actual water momentum bends the carry direction. The existing
        # event's downstream impulse prevents back-and-forth jitter at a
        # stagnant edge; current speed, damage and exposure times stay bounded.
        dx,dy=nominal
        weight=.53 if u*dx+v*dy>=0 else .32
        x,y=dx*(1-weight)+weight*u/length,dy*(1-weight)+weight*v/length
        norm=hypot(x,y)
        return (x/norm,y/norm) if norm else nominal


def flow_for(event,age,open_tile):
    if event.fluid is None:
        event.fluid=FloodFlow(event.lane,event.arrivals,event.front_ticks,
                             event.crest,event.hold_ticks,event.drain_ticks)
    return event.fluid.sample(age,open_tile)
