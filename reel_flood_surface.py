"""Pixel-art surface shading for the shared shallow-water field."""
import numpy as np
import pygame as pg


class FloodSurface:
    """Interpolate the field at native chunky pixels, not the video resolution."""
    def __init__(self,flow,cell):
        self.flow=flow
        self.cell=cell
        self.box=pg.Rect(flow.left*cell,flow.top*cell,flow.width*cell,flow.height*cell)
        self.res=max(1,cell//2)
        yy,xx=np.indices((flow.height*self.res,flow.width*self.res),dtype=np.float32)
        gx=np.clip((xx+.5)/self.res-.5,0,flow.width-1)
        gy=np.clip((yy+.5)/self.res-.5,0,flow.height-1)
        ix,iy=np.floor(gx).astype(int),np.floor(gy).astype(int)
        jx,jy=np.minimum(ix+1,flow.width-1),np.minimum(iy+1,flow.height-1)
        fx,fy=gx-ix,gy-iy
        self.coords=((iy,ix),(iy,jx),(jy,ix),(jy,jx))
        self.weights=tuple(np.asarray(q,np.float32) for q in ((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy))
        self.x,self.y=xx,yy

    def _sample(self,a):
        return sum(a[p]*w for p,w in zip(self.coords,self.weights))

    def surface(self,frame,age,fade):
        h=self._sample(frame.depth)
        u,v=self._sample(frame.u),self._sample(frame.v)
        speed=np.sqrt(u*u+v*v)
        q=self._sample(frame.flux)
        # Free-surface slopes refract the green-blue pond tint. The ripple
        # pattern travels with the actual current, rather than looping in
        # screen coordinates. It is very subdued away from the surge.
        gx=np.zeros_like(h);gy=np.zeros_like(h)
        gx[:,1:]=h[:,1:]-h[:,:-1]
        gy[1:,:]=h[1:,:]-h[:-1,:]
        wet=1-np.exp(-h*1.1)
        current=np.clip(speed*3.2,0,1)
        flow_x=self.x-u*age*.35
        flow_y=self.y-v*age*.35
        grain=.60*np.sin(flow_x*.39+flow_y*.52)+.40*np.sin(flow_x*.88-flow_y*.71)
        pressure=np.clip((abs(gx)+abs(gy))*1.90+q*.30,0,1)
        normals=np.clip(-gx*.64-gy*.48,-.30,.56)
        shine=np.clip(normals+pressure*.55+grain*.22*current,0,1)*wet
        deep=np.clip(h*.30,0,1)
        # No uniform white lines through the body; the pale foam belongs
        # to the separate advancing crest and actual wall collisions.
        # Raised liquid should read distinctly from the static pond,
        # especially in dark Ember caves. Keep the pond's cool hue and let
        # the stronger depth visibly change chroma and body opacity.
        r=26+82*shine+10*wet-5*deep
        g=78+105*shine+24*wet-12*deep
        b=92+114*shine+26*wet-9*deep
        opacity=(76+72*wet+42*shine+28*current)*wet*fade
        mask=np.repeat(np.repeat(frame.wet,self.res,axis=0),self.res,axis=1)
        rgba=np.stack((r,g,b,opacity),axis=-1).clip(0,255).astype(np.uint8)
        rgba[~mask]=0
        tiny=pg.image.frombuffer(rgba.tobytes(),(rgba.shape[1],rgba.shape[0]),"RGBA")
        return pg.transform.scale(tiny,self.box.size)
