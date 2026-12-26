"""Conservative, damped shallow-liquid height field for the Acid Spitter art.

One cell per cave tile. Signed face fluxes are pressure driven and limited
by donor volume; there are no open boundaries through rock or the gameplay
slow footprint. Inspired by the virtual-pipe shallow-water model of
Mei, Decaudin & Hu (2007). This is a visual surrogate, not a chemistry model.
"""
from math import floor, hypot
from random import Random
from dataclasses import dataclass

import numpy as np
import pygame as pg

from reel_acid_volley import SLOW_TICKS

SUBSTEPS=1
VOLUME_PER_SHOT=23.
GRAVITY=.11
DRAG=.88


class LiquidField:
    def __init__(self,mask,bed,depth,flow_x=None,flow_y=None):
        self.mask=np.asarray(mask,bool)
        self.bed=np.asarray(bed,np.float32)
        self.depth=np.maximum(0,np.asarray(depth,np.float32))*self.mask
        self.edge_x=self.mask[:,:-1]&self.mask[:,1:]
        self.edge_y=self.mask[:-1,:]&self.mask[1:,:]
        self.qx=np.zeros_like(self.edge_x,dtype=np.float32) if flow_x is None else np.asarray(flow_x,np.float32).copy()
        self.qy=np.zeros_like(self.edge_y,dtype=np.float32) if flow_y is None else np.asarray(flow_y,np.float32).copy()
        self.qx*=self.edge_x
        self.qy*=self.edge_y

    def step(self,retention=1.):
        # Accelerate downhill along each shared face and damp by viscosity.
        # The free surface, not just depth, balances in depressions.
        h=self.depth
        level=h+self.bed
        x=(DRAG*self.qx+GRAVITY*(level[:,:-1]-level[:,1:]))*self.edge_x
        y=(DRAG*self.qy+GRAVITY*(level[:-1,:]-level[1:,:]))*self.edge_y
        outgoing=np.zeros_like(h)
        outgoing[:,:-1]+=np.maximum(x,0)
        outgoing[:,1:]+=np.maximum(-x,0)
        outgoing[:-1,:]+=np.maximum(y,0)
        outgoing[1:,:]+=np.maximum(-y,0)
        # Each donor can transfer at most 78% of its volume per substep.
        # Both sides of each face use the exact same signed transfer.
        limit=np.minimum(1.,.78*h/np.maximum(outgoing,1e-8))
        self.qx=x*np.where(x>=0,limit[:,:-1],limit[:,1:])
        self.qy=y*np.where(y>=0,limit[:-1,:],limit[1:,:])
        h[:,:-1]-=self.qx
        h[:,1:]+=self.qx
        h[:-1,:]-=self.qy
        h[1:,:]+=self.qy
        np.maximum(h,0,out=h)
        h*=retention

    def velocity_strength(self):
        speed=np.zeros_like(self.depth)
        speed[:,:-1]+=abs(self.qx)
        speed[:,1:]+=abs(self.qx)
        speed[:-1,:]+=abs(self.qy)
        speed[1:,:]+=abs(self.qy)
        return speed


class AcidLiquid:
    """Tick-indexed field and tile-aligned chunky pixel shader, replay safe."""
    def __init__(self,tiles,lanes,seed,cell):
        self.tiles=frozenset(tiles)
        self.cell=cell
        xs,ys=zip(*tiles)
        left,top=min(xs),min(ys)
        self.box=pg.Rect(left*cell,top*cell,(max(xs)-left+1)*cell,(max(ys)-top+1)*cell)
        mask=np.zeros((self.box.height//cell,self.box.width//cell),bool)
        for x,y in tiles:mask[y-top,x-left]=True
        self.mask=mask
        yy,xx=np.indices(mask.shape,dtype=np.float32)
        rng=Random(seed)
        phase=rng.uniform(0,6.28)
        bed=.14*np.sin(xx*.81+yy*.44+phase)+.09*np.sin(xx*1.61-yy*.91+phase*2.)
        depth=np.zeros_like(bed)
        u=np.zeros_like(bed);v=np.zeros_like(bed)
        for source,land in lanes:
            ix,iy=floor(land[0])-left,floor(land[1])-top
            if not (0<=iy<mask.shape[0] and 0<=ix<mask.shape[1] and mask[iy,ix]):
                continue
            d=(xx+.5-(land[0]-left))**2+(yy+.5-(land[1]-top))**2
            parcel=np.exp(-d/1.05)*mask*(d<2.3)
            # Only seed cells joined directly to the impact (no diagonal
            # injection through solid corners).
            local=np.zeros_like(mask); local[iy,ix]=True
            for nx,ny in ((ix+1,iy),(ix-1,iy),(ix,iy+1),(ix,iy-1)):
                if 0<=ny<mask.shape[0] and 0<=nx<mask.shape[1] and mask[ny,nx]:local[ny,nx]=True
            parcel*=local
            parcel=parcel*(VOLUME_PER_SHOT/max(1e-8,float(parcel.sum())))
            depth+=parcel
            dx,dy=land[0]-source[0],land[1]-source[1]
            length=max(.01,hypot(dx,dy))
            u+=parcel*dx/length*.12
            v+=parcel*dy/length*.12
        self.field=LiquidField(mask,bed,depth,(u[:,:-1]+u[:,1:])*.5,(v[:-1,:]+v[1:,:])*.5)
        self.initial_volume=float(depth.sum())
        self.frames=[(self.field.depth.copy(),self.field.velocity_strength())]
        # Shade at 2 logical pixel increments (five pixels per cave tile).
        # The fluid grid itself is still just one scalar depth per tile.
        self.res=max(1,cell//2)
        hy,hx=np.indices((mask.shape[0]*self.res,mask.shape[1]*self.res),dtype=np.float32)
        gx=np.clip((hx+.5)/self.res-.5,0,mask.shape[1]-1)
        gy=np.clip((hy+.5)/self.res-.5,0,mask.shape[0]-1)
        ix,iy=np.floor(gx).astype(int),np.floor(gy).astype(int)
        jx,jy=np.minimum(ix+1,mask.shape[1]-1),np.minimum(iy+1,mask.shape[0]-1)
        fx,fy=gx-ix,gy-iy
        self.samples=((iy,ix),(iy,jx),(jy,ix),(jy,jx))
        self.weights=tuple(np.asarray(w,np.float32) for w in ((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy))
        self.inside=np.repeat(np.repeat(mask,self.res,axis=0),self.res,axis=1)
        # Sample one-cell padding outside the fluid footprint for rounded,
        # connected edges without bleeding to an adjacent dry or rock tile.
        mask_pad=np.pad(mask,1)
        px=(hx+.5)/self.res+.5;py=(hy+.5)/self.res+.5
        a,b=np.floor(px).astype(int),np.floor(py).astype(int)
        tx,ty=px-a,py-b
        cover=(mask_pad[b,a]*(1-tx)*(1-ty)+mask_pad[b,a+1]*tx*(1-ty)
               +mask_pad[b+1,a]*(1-tx)*ty+mask_pad[b+1,a+1]*tx*ty)
        grain=.07*np.sin(hx*.79+hy*.41+phase)+.05*np.sin(hx*1.33-hy*.93+phase)
        self.cover=np.clip((cover-.30+grain)/.55,0,1)*self.inside
        self.texture=np.sin(hx*.39+hy*.23+phase)*.6+np.sin(hx*.91-hy*.48+phase)*.4

    def frame(self,age):
        i=max(0,min(SLOW_TICKS-1,int(age)))
        while len(self.frames)<=i:
            t=len(self.frames)
            # Volume is conserved during the splash and most of the pool;
            # absorption/evaporation slowly takes over near the end.
            retention=1. if t<22*30 else .986
            for _ in range(SUBSTEPS):self.field.step(retention)
            self.frames.append((self.field.depth.copy(),self.field.velocity_strength()))
        return self.frames[i]

    def sample(self,age):
        """Interpolate cached simulation frames for sub-tick slow motion."""
        lo=max(0,min(SLOW_TICKS-1,int(age)))
        t=max(0.,min(1.,age-lo))
        a=self.frame(lo)
        if not t or lo==SLOW_TICKS-1:return a
        b=self.frame(lo+1)
        return tuple(x+(y-x)*t for x,y in zip(a,b))

    def _upsample(self,a):
        return sum(a[q]*w for q,w in zip(self.samples,self.weights))

    def rgba(self,age,walkers=()):
        h,flux=self.sample(age)
        depth=self._upsample(h)
        # Small volume-neutral surface displacements follow actual foot
        # positions. A compressed meniscus and trailing groove make a
        # viscous pool react to ants, without touching simulation state.
        for x,y,angle in walkers:
            gx=(x-self.box.x/self.cell)*self.res-.5
            gy=(y-self.box.y/self.cell)*self.res-.5
            radius=max(2,int(self.res*.7))
            l,r=max(0,int(gx)-radius),min(depth.shape[1],int(gx)+radius+2)
            t,b=max(0,int(gy)-radius),min(depth.shape[0],int(gy)+radius+2)
            if l>=r or t>=b:continue
            patch=depth[t:b,l:r]
            mask=self.inside[t:b,l:r]
            if not np.any(mask):continue
            yy,xx=np.indices(patch.shape,dtype=np.float32)
            dx=(xx+l-gx)/self.res;dy=(yy+t-gy)/self.res
            along=dx*np.cos(angle)+dy*np.sin(angle)
            side=-dx*np.sin(angle)+dy*np.cos(angle)
            dip=np.exp(-((along+.12)/.34)**2-(side/.24)**2)
            rim=np.exp(-((along-.28)/.20)**2-(side/.42)**2)
            delta=(rim-dip)*mask
            delta-=float(delta.sum())/int(mask.sum())*mask
            patch[:]=np.maximum(0.,patch+delta*min(.16,float(patch.max())*.28))

        motion=self._upsample(flux)
        # A thin acidic sheen marks the whole active slow footprint,
        # including tiles before the thicker liquid wave reaches them.
        wet=1-np.exp(-depth*2.2)
        thick=1-np.exp(-depth*.85)
        dx=np.zeros_like(depth);dy=np.zeros_like(depth)
        dx[:,1:]=depth[:,1:]-depth[:,:-1]
        dy[1:,:]=depth[1:,:]-depth[:-1,:]
        # Raised liquid normals catch a pale yellow-green cave-light glint.
        normal=np.clip((-dx-dy)*3.4,-.37,.60)
        crest=np.clip((abs(dx)+abs(dy))*2.5+motion*.40,0,1)
        rim=(1-self.cover)*wet*.68
        shine=np.clip(crest*.62+rim+normal+.10*self.texture,0,1)*wet
        # Dark mossy bulk, lime meniscus, small pale specular crest.
        r=40+64*wet-43*thick+116*shine+7*self.texture
        g=58+112*wet-49*thick+97*shine+9*self.texture
        b=21+40*wet-26*thick+47*shine
        opacity=(28+176*wet+25*shine)*self.cover
        end=np.clip((SLOW_TICKS-age)/25,0,1)
        opacity*=end
        out=np.stack((r,g,b,opacity),axis=-1).clip(0,255).astype(np.uint8)
        out[~self.inside]=0
        return out

    def surface(self,age,walkers=()):
        pixels=self.rgba(age,walkers)
        tiny=pg.image.frombuffer(pixels.tobytes(),(pixels.shape[1],pixels.shape[0]),"RGBA")
        return pg.transform.scale(tiny,self.box.size)


@dataclass(frozen=True)
class LiquidDrop:
    path: tuple
    radius: float
    delay: int

    def at(self,age):
        q=age-self.delay
        if not 0<=q<len(self.path):return None
        i=int(q); j=min(i+1,len(self.path)-1)
        return tuple(a+(b-a)*(q-i) for a,b in zip(self.path[i],self.path[j]))


def impact_drops(lanes,tiles,seed):
    """Ballistic liquid parcels, with floor drag and solid-face collisions."""
    rng=Random(seed)
    drops=[]
    for source,land in lanes:
        if (floor(land[0]),floor(land[1])) not in tiles:continue
        dx,dy=land[0]-source[0],land[1]-source[1]
        norm=max(.01,hypot(dx,dy))
        dx,dy=dx/norm,dy/norm
        for k in range(32):
            angle=rng.uniform(-3.14159,3.14159)
            ux,uy=np.cos(angle),np.sin(angle)
            power=rng.uniform(.075,.29)
            vx,vy=ux*power+dx*.075,uy*power+dy*.075
            x,y=land;z=.04;vz=rng.uniform(.09,.39)
            radius=rng.uniform(.067,.16) if k>2 else rng.uniform(.19,.26)
            delay=rng.randrange(0,4)
            path=[]
            for tick in range(27):
                path.append((x,y,z))
                steps=max(1,int(max(abs(vx),abs(vy))/.15)+1)
                for _ in range(steps):
                    qx=x+vx/steps
                    if (floor(qx),floor(y)) in tiles:x=qx
                    else:vx*=-.32
                    qy=y+vy/steps
                    if (floor(x),floor(qy)) in tiles:y=qy
                    else:vy*=-.32
                vz-=.034;z=max(0.,z+vz)
                if z==0 and tick>3:break
                vx*=.958;vy*=.958
            drops.append(LiquidDrop(tuple(path),radius,delay))
    return tuple(drops)
