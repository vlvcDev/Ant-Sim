"""A near rock plane built from actual wall pixels, for the ore-follow shot."""
from collections import deque

import pygame as pg

EDGE_FRACTION = .19
DEPTH_SCALE = 1.18


def pick_lip(tiles, view, cell):
    """Choose a connected wall cheek near either edge of the held camera."""
    if not len(tiles) or not len(tiles[0]):
        return None
    tw, th = len(tiles[0]), len(tiles)
    candidates = []
    for side in (-1, 1):
        edge = view.left if side < 0 else view.right
        ideal_x = edge/cell - side*.55
        ideal_y = (view.top+view.height*.66)/cell
        for y in range(max(1, int(ideal_y)-10), min(th-1, int(ideal_y)+10)):
            for x in range(max(1,int(ideal_x)-4), min(tw-1,int(ideal_x)+5)):
                if tiles[y][x] == 1 and tiles[y][x-side] == 0:
                    # Discard pillars too far inside the image or far outside the crop.
                    inset = ((x+.5)*cell-edge)*-side
                    if -cell*2.8 <= inset <= view.width*.14:
                        score = abs(x+.5-ideal_x)*1.3 + abs(y+.5-ideal_y)*.32
                        candidates.append((score,side,y,x))
    if not candidates:
        return None
    _, side, ay, ax = min(candidates)
    component = {(ax,ay)}
    queue = deque(component)
    while queue:
        x,y = queue.popleft()
        for dx,dy in ((0,1),(0,-1),(1,0),(-1,0)):
            tx,ty=x+dx,y+dy
            inward = -(tx-ax)*side
            if (0<=tx<tw and 0<=ty<th and abs(ty-ay)<7 and -6<=inward<=1
                    and (tx,ty) not in component and tiles[ty][tx]==1):
                component.add((tx,ty))
                queue.append((tx,ty))
    if len(component)<6:
        return None
    return side, frozenset(component)


def project_lip(box, view, reference, size):
    """Scale the near plane and let it move slightly faster than the floor."""
    sx,sy = size[0]/view.width, size[1]/view.height
    delta_x,delta_y=view.centerx-reference[0],view.centery-reference[1]
    return pg.Rect(round((box.x-view.x-(DEPTH_SCALE-1)*delta_x)*sx),
                   round((box.y-view.y-(DEPTH_SCALE-1)*delta_y)*sy),
                   max(1,round(box.width*sx)),max(1,round(box.height*sy)))


class ForegroundRock:
    def __init__(self, size, cell):
        self.size, self.cell = size, cell
        self.shot = None
        self.lip = None
        self.layer = pg.Surface(size, pg.SRCALPHA)
        self.ramps = {}
        # Alpha fades toward the lit center; center and heads-up display stay clear.
        for side in (-1,1):
            ramp = pg.Surface((round(size[0]*EDGE_FRACTION),1),pg.SRCALPHA)
            for x in range(ramp.get_width()):
                t=x/(ramp.get_width()-1)
                t=t if side < 0 else 1-t
                alpha=round(238*(1-min(1,max(0,(t-.37)/.63)))**1.45)
                ramp.set_at((x,0),(255,255,255,alpha))
            self.ramps[side] = pg.transform.scale(ramp,(ramp.get_width(),size[1]))

    def setup(self, cave, terrain, held):
        selection = pick_lip(cave, held, self.cell)
        self.lip = None
        if selection is None:
            return
        side, cells = selection
        cell=self.cell
        xs,ys=zip(*cells)
        box=pg.Rect(min(xs)*cell,min(ys)*cell,(max(xs)-min(xs)+1)*cell,
                    (max(ys)-min(ys)+1)*cell)
        rock=pg.Surface(box.size,pg.SRCALPHA)
        for x,y in sorted(cells):
            px,py=x*cell-box.x,y*cell-box.y
            rock.blit(terrain,(px,py),(x*cell,y*cell,cell,cell))
            # Keep the original pixel grain and bevel; near separation is tonal.
            rock.fill((145,155,150),(px,py,cell,cell),special_flags=pg.BLEND_RGB_MULT)
        box.x -= side*round(cell*.47)
        self.lip = side,box,rock,held.center

    def draw(self, frame, field, terrain, cave, shot, view, tick, subject):
        if shot is None or shot.kind!="ore-follow" or view is None:
            return
        if shot is not self.shot:
            self.shot=shot
            x,y=(round(v*self.cell) for v in shot.center_at(shot.pickup+12))
            w,h=(round(n/2.65) for n in self.size)
            held=pg.Rect(round(x-w*.50),round(y-h*.57),w,h).clamp(field)
            self.setup(cave,terrain,held)
        if self.lip is None:
            return
        side,box,rock,reference=self.lip
        projected=project_lip(box,view,reference,self.size)
        strength=min(1.,max(0.,((shot.zoom_at(tick) or 1.)-1.35)/.72))
        if subject is not None:
            x=(subject[0]*self.cell-view.x)/view.width
            edge=x if side < 0 else 1-x
            strength*=max(0.,min(1.,(edge-EDGE_FRACTION)/.08))
        if strength<=0:
            return
        ramp=self.ramps[side]
        x0=0 if side < 0 else self.size[0]-ramp.get_width()
        margin=pg.Rect(x0,0,ramp.get_width(),self.size[1])
        if not margin.colliderect(projected):
            return
        # Scale just the cheek, never the whole composited image. The edge band
        # clips the rock clear of the follow target; ordinary wide shots never call it.
        self.layer.fill((0,0,0,0), margin)
        self.layer.set_clip(margin)
        self.layer.blit(pg.transform.scale(rock,projected.size),projected)
        self.layer.blit(ramp,margin,special_flags=pg.BLEND_RGBA_MULT)
        self.layer.set_clip(None)
        self.layer.set_alpha(round(255*strength))
        frame.blit(self.layer,(field.x+x0,field.y),area=margin)
