"""Heat-driven bounced cave light, composited in world coordinates."""
import numpy as np
import pygame as pg

from reel_fire_fluid import _neighbor

RADIUS=8
TINT=np.array((164.,104.,45.),np.float32)
CARDINAL=((1,0),(-1,0),(0,1),(0,-1))
DIAGONAL=((1,1),(1,-1),(-1,1),(-1,-1))


def light_field(heat, floor, known=None, radius=RADIUS):
    """Propagate emissive heat through passages, paint only near rock faces.

    Each step loses energy; solid tiles receive light but cannot relay it to
    a floor tile on the far side. Diagonal steps cannot leak through corners.
    """
    floor=np.asarray(floor,dtype=bool)
    known=np.ones(floor.shape,bool) if known is None else np.asarray(known,dtype=bool)
    open_=floor & known
    power=np.clip(heat,0,1).astype(np.float32)*open_
    allowed=tuple(_neighbor(open_,dx,0)&_neighbor(open_,0,dy)
                  for dx,dy in DIAGONAL)
    for _ in range(radius):
        expanded=power.copy()
        for dx,dy in CARDINAL:
            np.maximum(expanded,_neighbor(power,dx,dy)*.79,out=expanded)
        for (dx,dy),permit in zip(DIAGONAL,allowed):
            np.maximum(expanded,_neighbor(power,dx,dy)*.72*permit,out=expanded)
        power=expanded*open_
    # Exposed rock and a much dimmer second step back into its surface.
    # No rock energy is included in the open-floor propagation above.
    rock=(~floor)&known
    lip=np.maximum.reduce([_neighbor(power,dx,dy)*.95 for dx,dy in CARDINAL])*rock
    depth=np.maximum.reduce([_neighbor(lip,dx,dy)*.32 for dx,dy in CARDINAL])*rock
    return np.maximum(power,np.maximum(lip,depth))*known


def draw_fire_light(surface,box,heat,cave,cell,clip,visible=None):
    if not np.any(heat>.015):return
    h,w=heat.shape
    left,top=box.x//cell,box.y//cell
    floor=np.asarray([row[left:left+w] for row in cave[top:top+h]])==0
    known=np.ones((h,w),bool)
    if visible is not None:
        known=np.array([[visible(left+x,top+y) for x in range(w)]
                        for y in range(h)],bool)
    irradiance=light_field(heat,floor,known)
    if not np.any(irradiance):return
    # Smooth light only, never the tile sprites or the fire itself.
    rgb=np.rint(irradiance[...,None]*TINT).astype(np.uint8)
    tiny=pg.surfarray.make_surface(np.transpose(rgb,(1,0,2)))
    layer=pg.transform.smoothscale(tiny,box.size)
    # Smooth interpolation must never reveal a hidden tile.
    if not known.all():
        mask=pg.surfarray.make_surface(np.repeat((known.T*255).astype(np.uint8)[...,None],3,axis=2))
        layer.blit(pg.transform.scale(mask,box.size),(0,0),special_flags=pg.BLEND_RGB_MULT)
    area=clip.clip(box)
    if area:surface.blit(layer,area.topleft,area.move(-box.x,-box.y),special_flags=pg.BLEND_RGB_ADD)
