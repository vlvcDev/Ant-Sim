"""Art-directed, temporally coherent shading over the real flood field."""
import numpy as np
import pygame as pg


class FloodSurface:
    """Broad downstream swells; no instantaneous velocity/normal sparkling.

    The physical first-wetting time gives a continuous phase coordinate.
    It follows the spillway around bends rather than resetting a sine pattern
    with each changing velocity. Physics is read-only; the wet mask is exact.
    """
    def __init__(self,flow,cell,terrain=None):
        self.flow=flow
        self.cell=cell
        self.box=pg.Rect(flow.left*cell,flow.top*cell,flow.width*cell,flow.height*cell)
        self.res=max(1,cell//2)
        # Exactly the same local cave-floor tint as a decorative pond.
        # Render the pressure and foam as lighting on that tint, never an
        # arbitrarily teal overlay independent of the cave's palette.
        if terrain is not None:
            from reel_pool import tint_pool_floor
            base=terrain.subsurface(self.box).copy()
            tint_pool_floor(base)
            tiny=pg.transform.scale(base,(flow.width*self.res,flow.height*self.res))
            self.pigment=pg.surfarray.array3d(tiny).transpose(1,0,2).astype(np.float32)
        else:
            self.pigment=np.broadcast_to(np.array([32,86,101],np.float32),
                                         (flow.height*self.res,flow.width*self.res,3))
        yy,xx=np.indices((flow.height*self.res,flow.width*self.res),dtype=np.float32)
        gx=np.clip((xx+.5)/self.res-.5,0,flow.width-1)
        gy=np.clip((yy+.5)/self.res-.5,0,flow.height-1)
        ix,iy=np.floor(gx).astype(int),np.floor(gy).astype(int)
        jx,jy=np.minimum(ix+1,flow.width-1),np.minimum(iy+1,flow.height-1)
        fx,fy=gx-ix,gy-iy
        self.coords=((iy,ix),(iy,jx),(jy,ix),(jy,jx))
        self.weights=tuple(np.asarray(q,np.float32) for q in ((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy))
        # Invalid cells must not introduce bogus arrival times at banks.
        weights=tuple(w*flow.legal[p] for p,w in zip(self.coords,self.weights))
        total=sum(weights)
        self.weights=tuple(np.divide(w,total,out=np.zeros_like(w),where=total>0) for w in weights)


    def _sample(self,a):
        return sum(a[p]*w for p,w in zip(self.coords,self.weights))

    def filtered_fields(self,frame,age):
        """Finite causal filter of cached solver frames, independent of render order."""
        fields=np.stack((frame.depth,frame.u,frame.v))
        weight=frame.wet.astype(np.float32)
        result=fields*weight
        start=min(int(age)-1,len(self.flow.frames)-1)
        for tick in range(start,max(-1,start-7),-1):
            past=self.flow.frames[tick]
            w=past.wet.astype(np.float32)*(.75**(age-tick))
            result+=np.stack((past.depth,past.u,past.v))*w
            weight+=w
        return np.divide(result,weight,out=np.zeros_like(result),where=weight>0)

    def surface(self,frame,age,fade,filtered=None):
        depth,u,v=self.filtered_fields(frame,age) if filtered is None else filtered
        h=self._sample(depth)
        # Opaque pond-colored body, with only low-contrast broad swells
        # moving along the connected route (about five tiles per period).
        # Each crest leaves a broad trough, then fades out behind the surge.
        times=frame.arrival if frame.arrival is not None else self.flow.arrival
        arrival=self._sample(np.where(times>=0,times,age).astype(np.float32))
        lag=np.maximum(0.,age-arrival)
        phase=lag*(2*np.pi/22.)
        swell=(.5+.5*np.cos(phase-2.2))**2
        live=np.clip(1.-lag/64.,0.,1.)
        # Momentum influences amplitude, not phase. It cannot make the
        # entire texture jump when local velocities change sign.
        current=np.clip(self._sample(np.hypot(u,v))*1.8,0.,1.)
        wave=swell*live*(.72+.28*current)
        deep=np.clip(h*.24,0,1)
        # Impact foam is carried back along the solver's actual reflected
        # flow. A short temporal filter keeps it from becoming sparkly.
        foam=np.zeros_like(depth)
        if frame.foam is not None:
            foam=frame.foam.copy()
            total=1.
            for tick in range(min(int(age)-1,len(self.flow.frames)-1),max(-1,int(age)-4),-1):
                past=self.flow.frames[tick]
                if past.foam is not None:
                    w=.78**(age-tick)
                    foam+=past.foam*w;total+=w
            foam/=total
        rebound=np.clip(self._sample(foam)*2.6,0,1)
        tint=self.pigment
        shade=tint*(1-.04*deep[...,None])
        light=(.055*wave+.20*rebound)[...,None]
        rgb=shade+(255-shade)*light
        # Receding water becomes locally transparent as its depth falls.
        # At rest the color is the original pond-tinted floor, not a new hue.
        raw=self._sample(frame.depth)
        coverage=np.clip((raw-.065)/.38,0,1)
        opacity=(42+32*wave+60*rebound)*fade*coverage
        mask=np.repeat(np.repeat(frame.wet,self.res,axis=0),self.res,axis=1)
        rgba=np.concatenate((rgb,opacity[...,None]),axis=-1).clip(0,255).astype(np.uint8)
        rgba[~mask]=0
        tiny=pg.image.frombuffer(rgba.tobytes(),(rgba.shape[1],rgba.shape[0]),"RGBA")
        return pg.transform.scale(tiny,self.box.size)
