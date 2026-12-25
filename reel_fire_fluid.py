"""Renderer-only 2-D Stable Fluids combustion surrogate.

Cell-space velocity, temperature and smoke. Semi-Lagrangian advection,
buoyant acceleration, curl confinement and a Jacobi pressure projection.
The existing wall-clipped footprint is an immutable obstacle mask. No game
state, damage, timing or RNG is read or written by the solver.
"""
import os
import sys
import numpy as np

STEPS = 2
DT = 1 / STEPS
PRESSURE_STEPS = 16
FIRE_FRAMES = 40

def source_fields(fans, box, mask, seed):
    """Create a fixed three-nozzle velocity field and short initial flash."""
    y, x = np.indices(mask.shape, dtype=np.float32)
    x += box.x + .5
    y += box.y + .5
    src = np.zeros((*mask.shape, 4), np.float32)
    for i, f in enumerate(fans):
        dx, dy = x-f.x, y-f.y
        a = dx*f.dx+dy*f.dy
        b = -dx*f.dy+dy*f.dx
        width = f.mouth+(f.tip-f.mouth)*np.clip(a/f.length, 0, 1)
        profile = np.exp(-1.65*(b/np.maximum(width,1))**2).astype(np.float32)
        along = np.clip(a/f.length, 0, 1)
        # A short initial incandescent front preserves the game event's
        # immediate readability. Subsequent heat is actually advected.
        turbulence = .76+.17*np.sin(a*.26+b*.18+i*2.4+seed%13)+.12*np.sin(a*.51-b*.39+i*3.1)
        initial = profile * np.clip((1.03-along)*4, 0, 1) * (a >= 0) * turbulence
        nozzle = profile * np.exp(-((a-f.length*.13)/(f.length*.19))**2) * (a >= 0)
        # Curled shear layers on the three jets, not prepainted flame shapes.
        w = np.maximum(src[...,2], nozzle)
        choose = nozzle > src[...,2]
        speed = 9.0 + 4.0*profile
        sideways = (b/np.maximum(width,1))*3.6
        src[...,0] = np.where(choose, f.dx*speed-f.dy*sideways, src[...,0])
        src[...,1] = np.where(choose, f.dy*speed+f.dx*sideways, src[...,1])
        src[...,2] = w
        src[...,3] = np.maximum(src[...,3],initial)
    src *= mask[...,None]
    return np.ascontiguousarray(src)


def _neighbor(a, dx, dy):
    """Zero outside the grid; no periodic wrap."""
    out=np.zeros_like(a)
    h,w=a.shape[:2]
    x0,x1=max(0,-dx),min(w,w-dx)
    y0,y1=max(0,-dy),min(h,h-dy)
    out[y0:y1,x0:x1]=a[y0+dy:y1+dy,x0+dx:x1+dx]
    return out


class CPUFluid:
    backend = "numpy"
    def __init__(self,mask,source,seed):
        self.mask=np.asarray(mask,dtype=bool)
        self.source=source
        self.phase=(seed % 1024)*.061
        self.state=np.zeros(source.shape,np.float32)
        self.y,self.x=np.indices(mask.shape,dtype=np.float32)
        self.edges=tuple(_neighbor(self.mask,dx,dy) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))
        self.degree=np.maximum(1,sum(m.astype(np.float32) for m in self.edges))
        self.width=mask.shape[1];self.height=mask.shape[0]
    def _sample(self,a,x,y):
        x=np.clip(x,0,self.width-1.001 if self.width>1 else 0)
        y=np.clip(y,0,self.height-1.001 if self.height>1 else 0)
        i=x.astype(np.int32);j=y.astype(np.int32)
        ii=np.minimum(i+1,self.width-1);jj=np.minimum(j+1,self.height-1)
        fx=(x-i)[...,None];fy=(y-j)[...,None]
        return ((a[j,i]*(1-fx)+a[j,ii]*fx)*(1-fy)+
                (a[jj,i]*(1-fx)+a[jj,ii]*fx)*fy).astype(np.float32)
    def _wall_velocity(self,v):
        r,l,d,u=self.edges
        v[...,0]=np.where(((v[...,0]>0)&~r)|((v[...,0]<0)&~l),0,v[...,0])
        v[...,1]=np.where(((v[...,1]>0)&~d)|((v[...,1]<0)&~u),0,v[...,1])
        return v
    def step(self,step):
        a=self.state
        age=step*DT
        # Density follows the old velocity field; temperature naturally
        # dissipates. A small thermal rise gives the plume its upward roll.
        b=self._sample(a,self.x-DT*a[...,0],self.y-DT*a[...,1])
        b[...,:2]*=.982
        b[...,2]*=.956
        b[...,3]=b[...,3]*.976+b[...,2]*.025
        u,v=a[...,0],a[...,1]
        curl=.5*(_neighbor(v,1,0)-_neighbor(v,-1,0)-_neighbor(u,0,1)+_neighbor(u,0,-1))
        ax,ay=.5*(_neighbor(abs(curl),1,0)-_neighbor(abs(curl),-1,0)),.5*(_neighbor(abs(curl),0,1)-_neighbor(abs(curl),0,-1))
        norm=np.sqrt(ax*ax+ay*ay)+1e-5
        b[...,0]+=DT*.82*ay/norm*curl
        b[...,1]-=DT*(.82*ax/norm*curl+.52*b[...,2])
        weight=self.source[...,2]*max(0.,min(1.,(17-age)/6))* .65
        wave=np.sin(self.x*.17+self.y*.24-age*.55+self.phase)
        cross=np.cos(self.x*.24-self.y*.16+age*.43+self.phase)
        # Low-frequency forcing stirs the shear layer before projection.
        b[...,0]+=DT*1.4*wave*b[...,2]
        b[...,1]+=DT*1.4*cross*b[...,2]
        b[...,0]=b[...,0]*(1-weight)+(self.source[...,0]+cross*2.5)*weight
        b[...,1]=b[...,1]*(1-weight)+(self.source[...,1]+wave*4.0)*weight
        b[...,2]=np.maximum(b[...,2],weight*(2.35+.75*wave))
        b[...,3]=np.maximum(b[...,3],weight*.42)
        if step==0:
            b[...,2]=np.maximum(b[...,2],self.source[...,3]*1.75)
        b*=self.mask[...,None]
        b=self._wall_velocity(b)
        u,v=b[...,0],b[...,1]
        div=.5*(_neighbor(u,1,0)-_neighbor(u,-1,0)+_neighbor(v,0,1)-_neighbor(v,0,-1))
        p=np.zeros_like(div)
        for _ in range(PRESSURE_STEPS):
            p=(_neighbor(p,1,0)+_neighbor(p,-1,0)+_neighbor(p,0,1)+_neighbor(p,0,-1)-div)/self.degree
            p*=self.mask
        r,l,d,u=self.edges
        b[...,0]-=.5*(np.where(r,_neighbor(p,1,0),p)-np.where(l,_neighbor(p,-1,0),p))
        b[...,1]-=.5*(np.where(d,_neighbor(p,0,1),p)-np.where(u,_neighbor(p,0,-1),p))
        b[...,:2]=np.clip(b[...,:2],-18,18)
        self.state=self._wall_velocity(b)*self.mask[...,None]
    def read(self):
        return self.state
    def close(self): pass


# GLSL backend: identical stages, all simulation fields stay on the device.
# Only the final state is read for pygame compositing; no graphics window.
_COMPUTE = r"""
#version 430
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D state_tex;
layout(binding=1) uniform sampler2D source_tex;
layout(binding=2) uniform sampler2D mask_tex;
layout(binding=3) uniform sampler2D aux_tex;
layout(rgba32f,binding=0) writeonly uniform image2D result;
uniform int mode; uniform int step_index;
uniform float phase; uniform float dt;
uniform ivec2 size;
bool inside(ivec2 p){return all(greaterThanEqual(p,ivec2(0)))&&all(lessThan(p,size));}
bool fluid(ivec2 p){return inside(p)&&texelFetch(mask_tex,p,0).r>.5;}
vec4 s(ivec2 p){return inside(p)?texelFetch(state_tex,p,0):vec4(0);}
vec4 aux(ivec2 p){return inside(p)?texelFetch(aux_tex,p,0):vec4(0);}
const ivec2 E=ivec2(1,0), N=ivec2(0,1);
float curl(ivec2 p){if(!inside(p))return 0.;return .5*(s(p+E).y-s(p-E).y-s(p+N).x+s(p-N).x);}
vec2 wall(ivec2 p,vec2 v){
 if((v.x>0&&!fluid(p+E))||(v.x<0&&!fluid(p-E)))v.x=0;
 if((v.y>0&&!fluid(p+N))||(v.y<0&&!fluid(p-N)))v.y=0;
 return v;
}
void main(){
 ivec2 p=ivec2(gl_GlobalInvocationID.xy); if(!inside(p))return;
 if(!fluid(p)){imageStore(result,p,vec4(0));return;}
 vec4 v=s(p), outv=vec4(0);
 if(mode==0){
  float age=float(step_index)*dt;
  vec2 q=clamp(vec2(p)-dt*v.xy,vec2(0),vec2(size)-1.001);
  vec4 b=texture(state_tex,(q+.5)/vec2(size));
  b.xy*=.982; b.z*=.956; b.w=b.w*.976+b.z*.025;
  vec2 grad=.5*vec2(abs(curl(p+E))-abs(curl(p-E)),abs(curl(p+N))-abs(curl(p-N)));
  grad/=length(grad)+.00001;
  b.xy+=dt*.82*vec2(grad.y,-grad.x)*curl(p);
  b.y-=dt*.52*b.z;
  vec4 jet=texelFetch(source_tex,p,0);
  float weight=jet.z*clamp((17.-age)/6.,0.,1.)*.65;
  float wave=sin(float(p.x)*.17+float(p.y)*.24-age*.55+phase);
  float across=cos(float(p.x)*.24-float(p.y)*.16+age*.43+phase);
  b.xy+=dt*1.4*vec2(wave,across)*b.z;
  b.xy=mix(b.xy,jet.xy+vec2(across*2.5,wave*4.0),weight);
  b.z=max(b.z,weight*(2.35+.75*wave));
  b.w=max(b.w,weight*.42);
  if(step_index==0)b.z=max(b.z,jet.w*1.75);
  b.xy=wall(p,b.xy);outv=b;
 }else if(mode==1){
  float d=.5*(s(p+E).x-s(p-E).x+s(p+N).y-s(p-N).y);
  outv=vec4(0,d,0,0);
 }else if(mode==2){
  vec4 a=aux(p);float n=0, sum=0;
  ivec2 dirs[4]=ivec2[4](E,-E,N,-N);
  for(int i=0;i<4;i++){ivec2 q=p+dirs[i];if(fluid(q)){sum+=aux(q).r;n+=1.;}}
  outv=vec4((sum-a.g)/max(n,1.),a.g,0,0);
 }else{
  float pp=aux(p).r;
  float r=fluid(p+E)?aux(p+E).r:pp,l=fluid(p-E)?aux(p-E).r:pp;
  float d=fluid(p+N)?aux(p+N).r:pp,u=fluid(p-N)?aux(p-N).r:pp;
  v.xy=wall(p,clamp(v.xy-.5*vec2(r-l,d-u),vec2(-18),vec2(18)));
  outv=v;
 }
 imageStore(result,p,outv);
}
"""


class GLFluid:
    def __init__(self,mask,source,seed,*,force=False):
        import moderngl
        self.ctx=None
        try:
            kwargs={"backend":"egl"} if sys.platform.startswith("linux") else {}
            self.ctx=moderngl.create_standalone_context(require=430,**kwargs)
            name=self.ctx.info.get("GL_RENDERER","unknown")
            if not force and any(v in name.lower() for v in ("llvmpipe","softpipe","swiftshader","software")):
                raise RuntimeError("software OpenGL renderer")
            self.backend=f"OpenGL compute ({name})"
            self.size=(mask.shape[1],mask.shape[0])
            self.shader=self.ctx.compute_shader(_COMPUTE)
            self.shader["size"].value=self.size
            self.shader["phase"].value=(seed%1024)*.061
            self.shader["dt"].value=DT
            self.source=self.ctx.texture(self.size,4,source.astype("f4").tobytes(),dtype="f4")
            self.mask=self.ctx.texture(self.size,1,mask.astype("f4").tobytes(),dtype="f4")
            self.a=self.ctx.texture(self.size,4,np.zeros_like(source).tobytes(),dtype="f4")
            self.b=self.ctx.texture(self.size,4,dtype="f4")
            self.p=self.ctx.texture(self.size,4,dtype="f4")
            self.q=self.ctx.texture(self.size,4,dtype="f4")
            for t in (self.a,self.b):
                t.filter=(moderngl.LINEAR,moderngl.LINEAR)
                t.repeat_x=t.repeat_y=False
            self.source.use(1); self.mask.use(2)
        except Exception:
            if self.ctx is not None:self.ctx.release()
            raise
    def _pass(self,mode,src,aux,out,step):
        self.shader["mode"].value=mode
        self.shader["step_index"].value=step
        src.use(0);aux.use(3)
        out.bind_to_image(0,read=False,write=True)
        self.shader.run(group_x=(self.size[0]+7)//8,group_y=(self.size[1]+7)//8)
        self.ctx.memory_barrier()
    def step(self,step):
        self._pass(0,self.a,self.p,self.b,step)
        self._pass(1,self.b,self.q,self.p,step)
        for _ in range(PRESSURE_STEPS):
            self._pass(2,self.b,self.p,self.q,step)
            self.p,self.q=self.q,self.p
        self._pass(3,self.b,self.p,self.a,step)
    def read(self):
        return np.frombuffer(self.a.read(),np.float32).reshape(self.size[1],self.size[0],4)
    def close(self):
        self.ctx.release()


def create_solver(mask,source,seed,backend=None):
    """Auto prefers a real OpenGL 4.3 GPU; no optional packages needed on Pi."""
    backend=backend or os.environ.get("ANT_FIRE_BACKEND","auto")
    if backend not in ("auto","gl","cpu"):
        raise ValueError("ANT_FIRE_BACKEND must be auto, gl or cpu")
    if backend!="cpu":
        try:return GLFluid(mask,source,seed,force=backend=="gl")
        except Exception:
            if backend=="gl":raise
    return CPUFluid(mask,source,seed)


def colorize(state,mask,age,edge=None):
    """Temperature-to-emission ramp, smoke extinction, pixel-art alpha."""
    heat=np.clip(state[...,2],0,1.8)
    smoke=np.clip(state[...,3],0,1)
    # Emissive colors are deliberately warm and quantized to stay readable
    # over the small arena. Soot is dark and translucent, not solid black.
    values=np.array([0,.09,.23,.46,.72,1.04,1.40,1.8],np.float32)
    palette=np.array([[38,23,27],[92,29,28],[167,35,19],[233,64,17],
                      [255,121,23],[255,191,51],[255,235,135],[255,255,220]],np.float32)
    rgb=np.stack([np.interp(heat,values,palette[:,k]) for k in range(3)],axis=-1)
    hot=np.clip((heat-.028)*3.4,0,1)
    soot=np.clip(smoke*.52,0,.42)*(1-hot)
    alpha=np.clip(hot+soot,0,1)*max(0.,min(1.,(FIRE_FRAMES-age)/7))
    out=np.empty((*heat.shape,4),np.uint8)
    out[...,:3]=np.round(rgb).astype(np.uint8)
    out[...,3]=np.round(alpha*mask*(1 if edge is None else edge)*255).astype(np.uint8)
    return out


class FluidBurst:
    """Replay-safe integer-tick cache; half-speed frames never double-step."""
    def __init__(self, fans, box, mask, seed, backend=None):
        self.mask=np.asarray(mask,dtype=bool)
        self.source=source_fields(fans,box,self.mask,seed)
        # Antialias only the inside boundary, without touching blocked cells.
        # The underlying grid still uses a hard obstacle mask.
        inner = self.mask.astype(np.float32)
        for _ in range(2):
            inner = .4*inner+.15*sum(_neighbor(inner,dx,dy) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))
        self.edge = .25+.75*inner
        self.solver=create_solver(self.mask,self.source,seed,backend)
        self.backend=self.solver.backend
        self.frames=[]
    def frame(self,age):
        index=max(0,min(FIRE_FRAMES-1,int(age)))
        while len(self.frames)<=index:
            f=len(self.frames)
            for step in range(STEPS):
                self.solver.step(f*STEPS+step)
            self.frames.append(colorize(self.solver.read(),self.mask,f,self.edge))
        return self.frames[index]
    def close(self):
        self.solver.close()
