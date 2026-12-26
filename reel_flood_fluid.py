"""Fast shallow-water surge using the shared conservative face-flux solver.

The preselected spillway defines only the legal footprint. A reservoir at
the real pond mouth supplies the entire wave. Face flux alone transports
water into initially dry tiles, and depth determines the advancing front.
No depth is injected into distant cells on a scripted timetable.
"""
from math import hypot
from dataclasses import dataclass

import numpy as np

from reel_shallow_water import LiquidField

WET_DEPTH=.18
DRY_DEPTH=.065
SOURCE_HEAD=11.5
SOURCE_RATE=7.2
SUBSTEPS=1


@dataclass(frozen=True)
class FloodFrame:
    depth: np.ndarray
    u: np.ndarray
    v: np.ndarray
    flux: np.ndarray
    wet: np.ndarray
    arrival: np.ndarray | None = None
    impacts: np.ndarray | None = None
    foam: np.ndarray | None = None
    last_wet: np.ndarray | None = None


class FloodFlow:
    def __init__(self,lane,arrivals,crest,hold,drain,elevation=None):
        self.lane=lane
        self.crest,self.hold,self.drain=crest,hold,drain
        self.source_end=max(10,crest)
        self.end=crest+hold+drain
        self.cells=tuple(sorted(set(arrivals)|{lane.source}))
        xs,ys=zip(*self.cells)
        self.left,self.top=min(xs),min(ys)
        self.width,self.height=max(xs)-self.left+1,max(ys)-self.top+1
        mask=np.zeros((self.height,self.width),bool)
        self.arrival=np.full(mask.shape,-1,np.int32)
        route=np.zeros(mask.shape,np.float32)
        self.local=tuple((x,y,y-self.top,x-self.left) for x,y in self.cells)
        for x,y,j,i in self.local:
            mask[j,i]=True
            route[j,i]=arrivals.get((x,y),-1)
        self.source=(lane.source[1]-self.top,lane.source[0]-self.left)
        self.legal=mask
        yy,xx=np.indices(mask.shape,dtype=np.float32)
        dx,dy=lane.flow
        along=(xx-self.source[1])*dx+(yy-self.source[0])*dy
        # Standalone fixtures have a gentle bed. Real maps supply their
        # shared, seeded terrain elevations; no renderer-only direction.
        if elevation is None:
            bed=-.024*along-.036*route+.07*np.sin(xx*.79+yy*.53)+.05*np.sin(xx*1.29-yy*.91)
        else:
            bed=np.array(elevation[self.top:self.top+self.height,self.left:self.left+self.width],dtype=np.float32,copy=True)
        # Gravity-driven recession: spaced sinks on genuinely lower
        # terrain within the legal footprint, not a uniform alpha fade.
        self.sinks=[]
        ranked=sorted(((float(bed[j,i]),j,i) for _,_,j,i in self.local
                       if (j,i)!=self.source),key=lambda row:row)
        count=max(1,min(7,len(self.cells)//31+1))
        for _,j,i in ranked:
            if all((j-y)**2+(i-x)**2>=3.5**2 for y,x in self.sinks):
                self.sinks.append((j,i))
                if len(self.sinks)>=count:break
        self.field=LiquidField(np.zeros(mask.shape,bool),bed,np.zeros(mask.shape,np.float32),
                               gravity=.32,drag=.91,max_transfer=.78,restitution=.75)
        self.frames=[]
        self.wet=np.zeros(mask.shape,bool)
        self.last_wet=np.full(mask.shape,-1,np.int32)
        self.foam_mass=np.zeros(mask.shape,np.float32)
        self.supplied=0.
        self.drained=0.

    def frame(self,age,open_tile):
        i=max(0,min(self.crest+self.hold+self.drain-1,int(age)))
        if len(self.frames)<=i:
            floor_mask=np.zeros_like(self.legal)
            solid=np.zeros((4,*self.legal.shape),bool)
            for x,y,j,k in self.local:
                floor_mask[j,k]=open_tile(x,y)
                for n,(dx,dy) in enumerate(((-1,0),(1,0),(0,-1),(0,1))):
                    solid[n,j,k]=not open_tile(x+dx,y+dy)
            for tick in range(len(self.frames),i+1):
                active=self.legal&floor_mask
                before=float(self.field.depth.sum(dtype=np.float64))
                self.field.set_mask(active)
                self.drained+=max(0.,before-float(self.field.depth.sum(dtype=np.float64)))
                sy,sx=self.source
                draining=tick>=self.source_end
                if not draining and active[sy,sx]:
                    release=min(1.,max(0.,(self.source_end-tick)/10.))
                    inflow=min(SOURCE_RATE*release,max(0.,SOURCE_HEAD-float(self.field.depth[sy,sx])))
                    before_source=float(self.field.depth[sy,sx])
                    self.field.depth[sy,sx]+=inflow
                    self.supplied+=float(self.field.depth[sy,sx])-before_source
                before=float(self.field.depth.sum(dtype=np.float64))
                for _ in range(SUBSTEPS):
                    old_depth=self.field.depth.copy()
                    if draining:
                        # Turn off the outlet and lower the head at local
                        # basin outlets. Nearby liquid is pulled into those
                        # sinks by the shared-face pressure solver.
                        for sink_y,sink_x in self.sinks:
                            self.field.depth[sink_y,sink_x]*=.18
                        remaining=self.end-tick
                        seep=.990 if remaining>35 else .955
                        self.field.step(seep,solid_faces=solid)
                    else:self.field.step(solid_faces=solid)
                    self._advect_foam(old_depth)
                if draining:
                    self.drained+=max(0.,before-float(self.field.depth.sum(dtype=np.float64)))
                # The wet/dry front is a depth contour with hysteresis, not
                # an activation clock. Track the first physical arrival for
                # synchronized damage, foam, and persistent wet-floor art.
                h=self.field.depth
                self.wet=active&((h>=WET_DEPTH)|(self.wet&(h>=DRY_DEPTH)))
                first=self.wet&(self.arrival<0)
                self.arrival[first]=tick
                self.last_wet[self.wet]=tick
                u,v=self.field.velocity()
                self.frames.append(FloodFrame(h.copy(),u,v,self.field.velocity_strength(),
                                              self.wet.copy(),self.arrival.copy(),self.field.impacts.copy(),
                                              np.clip(self.foam_mass/np.maximum(h,.18),0,1),
                                              self.last_wet.copy()))
        return self.frames[i]

    def _advect_foam(self,prior_depth):
        # The impact foam is a passive conserved tracer transported by
        # the exact same signed transfers as the rebounding water.
        mass=self.foam_mass
        mass*=self.field.mask
        concentration=np.clip(mass/np.maximum(prior_depth,.05),0,1)
        qx,qy=self.field.qx,self.field.qy
        x=qx*np.where(qx>=0,concentration[:,:-1],concentration[:,1:])
        y=qy*np.where(qy>=0,concentration[:-1,:],concentration[1:,:])
        mass[:,:-1]-=x;mass[:,1:]+=x
        mass[:-1,:]-=y;mass[1:,:]+=y
        mass*=.91
        mass+=self.field.impacts.sum(axis=0)*2.2
        np.clip(mass,0,self.field.depth*.86,out=mass)

    def sample(self,age,open_tile):
        lo=max(0,int(age));a=self.frame(lo,open_tile)
        # Rendering never advances physics into a future gameplay tick.
        # Interpolate only if that next tick has already been simulated.
        if age<=lo or lo+1>=len(self.frames):return a
        b=self.frames[lo+1];t=age-lo
        return FloodFrame(*(x+(y-x)*t for x,y in zip((a.depth,a.u,a.v,a.flux),
                                                      (b.depth,b.u,b.v,b.flux))),a.wet,a.arrival,a.impacts,a.foam,a.last_wet)

    def arrival_at(self,point,frame=None):
        x,y=point
        i,j=x-self.left,y-self.top
        if not (0<=j<self.height and 0<=i<self.width and self.legal[j,i]):
            return None
        times=self.arrival if frame is None or frame.arrival is None else frame.arrival
        t=int(times[j,i])
        return t if t>=0 else None

    def water_at(self,point,frame):
        x,y=point
        i,j=x-self.left,y-self.top
        return (0<=j<self.height and 0<=i<self.width and bool(frame.wet[j,i]))

    def direction(self,point,frame,nominal):
        x,y=point
        i,j=x-self.left,y-self.top
        if not (0<=j<self.height and 0<=i<self.width and frame.wet[j,i]):return nominal
        u,v=float(frame.u[j,i]),float(frame.v[j,i])
        length=hypot(u,v)
        if length<.025:return nominal
        # At strong flow, follow actual velocity including reflected
        # momentum. At stagnation retain a little downstream inertia.
        dx,dy=nominal
        weight=min(.92,.35+length*2.2)
        x,y=dx*(1-weight)+weight*u/length,dy*(1-weight)+weight*v/length
        norm=hypot(x,y)
        return (x/norm,y/norm) if norm else nominal

    def carry_strength(self,point,frame):
        x,y=point
        i,j=x-self.left,y-self.top
        h=float(frame.depth[j,i])
        speed=hypot(float(frame.u[j,i]),float(frame.v[j,i]))
        return 1.+min(.45,.16*h+.40*speed)


def flow_for(event,age,open_tile):
    if event.fluid is None:
        event.fluid=FloodFlow(event.lane,event.arrivals,
                             event.crest,event.hold_ticks,event.drain_ticks,event.elevation)
    return event.fluid.sample(age,open_tile)
