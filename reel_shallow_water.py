"""Reusable conservative damped virtual-pipe shallow liquid solver.

Inspired by Mei, Decaudin & Hu (2007), Fast Hydraulic Erosion Simulation
and Visualization on GPU. Signed volume transfers conserve liquid across
each face; viscosity dampens momentum and a donor limiter prevents
negative depth. Explicit source, sink, and mask changes are external.
"""
import numpy as np


class LiquidField:
    def __init__(self,mask,bed,depth,flow_x=None,flow_y=None,*,gravity=.11,drag=.88,max_transfer=.78,restitution=0.):
        self.gravity,self.drag,self.max_transfer=gravity,drag,max_transfer
        self.restitution=float(restitution)
        self.impacts=None
        self.mask=np.asarray(mask,bool).copy()
        self.bed=np.asarray(bed,np.float32)
        self.depth=np.maximum(0,np.asarray(depth,np.float32))*self.mask
        self.edge_x=self.mask[:,:-1]&self.mask[:,1:]
        self.edge_y=self.mask[:-1,:]&self.mask[1:,:]
        self.qx=np.zeros_like(self.edge_x,dtype=np.float32) if flow_x is None else np.asarray(flow_x,np.float32).copy()
        self.qy=np.zeros_like(self.edge_y,dtype=np.float32) if flow_y is None else np.asarray(flow_y,np.float32).copy()
        self.qx*=self.edge_x
        self.qy*=self.edge_y

    def set_mask(self,mask):
        """Open new wet cells or stop flow through newly solid boundaries."""
        mask=np.asarray(mask,bool)
        if np.array_equal(mask,self.mask):return
        self.mask=mask.copy()
        self.depth*=self.mask
        self.edge_x=self.mask[:,:-1]&self.mask[:,1:]
        self.edge_y=self.mask[:-1,:]&self.mask[1:,:]
        self.qx*=self.edge_x
        self.qy*=self.edge_y

    def step(self,retention=1.,solid_faces=None):
        # Accelerate downhill along each shared face and damp by viscosity.
        # The free surface, not just depth, balances in depressions.
        h=self.depth
        level=h+self.bed
        x=(self.drag*self.qx+self.gravity*(level[:,:-1]-level[:,1:]))*self.edge_x
        y=(self.drag*self.qy+self.gravity*(level[:-1,:]-level[1:,:]))*self.edge_y
        if self.restitution and solid_faces is not None:
            # A face transfer arriving in a cell against a solid bank
            # reverses its normal momentum on that open face. Tangential
            # flux is unaffected. The usual donor limit remains in force.
            left,right,up,down=solid_faces
            incoming_r=np.maximum(self.qx,0)*right[:,1:]*self.edge_x
            incoming_l=np.maximum(-self.qx,0)*left[:,:-1]*self.edge_x
            incoming_d=np.maximum(self.qy,0)*down[1:,:]*self.edge_y
            incoming_u=np.maximum(-self.qy,0)*up[:-1,:]*self.edge_y
            correction=self.drag+self.restitution
            x+=correction*(incoming_l-incoming_r)
            y+=correction*(incoming_u-incoming_d)
            # Actual normal impacts, recorded at their wall-facing cell.
            self.impacts=np.zeros((4,*h.shape),np.float32)
            self.impacts[0,:,:-1]=incoming_l
            self.impacts[1,:,1:]=incoming_r
            self.impacts[2,:-1,:]=incoming_u
            self.impacts[3,1:,:]=incoming_d
        else:
            self.impacts=None
        outgoing=np.zeros_like(h)
        outgoing[:,:-1]+=np.maximum(x,0)
        outgoing[:,1:]+=np.maximum(-x,0)
        outgoing[:-1,:]+=np.maximum(y,0)
        outgoing[1:,:]+=np.maximum(-y,0)
        # Each donor can transfer at most 78% of its volume per substep.
        # Both sides of each face use the exact same signed transfer.
        limit=np.minimum(1.,self.max_transfer*h/np.maximum(outgoing,1e-8))
        self.qx=x*np.where(x>=0,limit[:,:-1],limit[:,1:])
        self.qy=y*np.where(y>=0,limit[:-1,:],limit[1:,:])
        h[:,:-1]-=self.qx
        h[:,1:]+=self.qx
        h[:-1,:]-=self.qy
        h[1:,:]+=self.qy
        np.maximum(h,0,out=h)
        h*=retention

    def velocity(self):
        """Signed local flow per wet volume, in tile units per substep."""
        u=np.zeros_like(self.depth);v=np.zeros_like(self.depth)
        u[:,:-1]+=self.qx;u[:,1:]+=self.qx
        v[:-1,:]+=self.qy;v[1:,:]+=self.qy
        denom=np.maximum(.10,2*self.depth)
        return u/denom,v/denom

    def velocity_strength(self):
        speed=np.zeros_like(self.depth)
        speed[:,:-1]+=abs(self.qx)
        speed[:,1:]+=abs(self.qx)
        speed[:-1,:]+=abs(self.qy)
        speed[1:,:]+=abs(self.qy)
        return speed
