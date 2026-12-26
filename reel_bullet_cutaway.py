"""A five-beat cutaway of Ore Siege's fictional Bullet Ant winding up.

The last frame is a *held charge*. The simulation, not this cutaway, decides
whether the beam fires, where it goes, and what gets hit.
"""

from dataclasses import replace
from math import cos, pi, sin, tau
from random import Random

import pygame as pg

from reel_ant_gen import JAW_PROFILES, ant_look
from reel_ant_sprites import DIRECTIONS, direction_frame, layered_sprite
from reel_cinematic import ShotLens, contact_shadow, diffuse_stamp
from reel_cutscene import FRAMES
from reel_cutscene_art import H, W, clamped, mix, poly, smoothstep, walker
from reel_cutscene_props import dress
from reel_timing import FPS

INK = (9, 11, 20)
WHITE = (255, 246, 217)
HOT = (255, 184, 103)
INSERT_AT = 23/FPS
REVEAL_AT = 41/FPS
HOLD_AT = 76/FPS
VACUUM_AT = 105/FPS


def _ease(t, at, duration):
    return smoothstep(clamped((t-at)/duration))


def _point(xy, angle, radius):
    return round(xy[0]+cos(angle)*radius), round(xy[1]+sin(angle)*radius)


def _star(s, at, along, across, color, turn=0.):
    points = []
    for i in range(8):
        radius = ((along, .19*min(along, across), across, .19*min(along, across))[i%4])
        points.append(_point(at, turn+i*pi/4, radius))
    poly(s,color,points)


def _rig(s, look, coat, at, units, angle, *, t, pitch=.64, moving=False, jaw=.0, light=0, action=0., look_up=0.):
    """Paint the shared 2.5D ant, returning a true projected jaw-center."""
    facing = direction_frame(angle)
    angle = facing*tau/DIRECTIONS
    density = 6
    jaw = round(jaw*12)/12
    action,look_up = round(action*12)/12,round(look_up*12)/12
    tile = layered_sprite(
        coat,"hero",facing,0 if moving else -1,density=density,pitch=pitch,look=look,
        gait_phase=round(t*9*8)/8 if moving else None,jaw_open=jaw,den_light=True,
        action=action,look_up=look_up,
        cave_light=(WHITE,light) if light else None,
    )
    span = round(tile.get_width()*units/density)
    left,top = round(at[0]-span/2),round(at[1]-span/2)
    # At macro scale, crop the transparent padded sprite before scaling it.
    # Work in the tile's original sample grid so the outline cannot jitter.
    if span > 720:
        scale = span/tile.get_width()
        x = max(0,int(-left/scale)-1)
        y = max(0,int(-top/scale)-1)
        right = min(tile.get_width(),int((W-left)/scale)+2)
        bottom = min(tile.get_height(),int((H-top)/scale)+2)
        clip = tile.subsurface((x,y,right-x,bottom-y))
        size = (round(right*scale)-round(x*scale), round(bottom*scale)-round(y*scale))
        s.blit(pg.transform.scale(clip,size),(left+round(x*scale),top+round(y*scale)))
    else:
        s.blit(pg.transform.scale(tile,(span,span)),(left,top))
    # Mandibles grow from u=7; use the selected colony's tips for this pose.
    tip = 7+(max(p[0] for p in JAW_PROFILES[look.jaw_style])-7)*look.mandible
    # Use the same head-tilt and planted upper-body projection as the rig
    # itself so a charge effect follows the mouth, not its neutral position.
    u = tip + 1.35*action - (tip-4.8)*.13*look_up
    z = 1.85 - action*.65 + (tip-4.8)*.56*look_up
    if action:
        load,reach = max(0.,-action),max(0.,action)
        supported = min(1.,z/1.6)
        u = u*(1.+supported*(.15*reach-.19*load))+3.1*action*supported
        z *= 1.-.30*load
    projection = 1.31*span/tile.get_width()*density
    return (round(at[0]+u*cos(angle)*projection),
            round(at[1]+(u*sin(angle)*pitch-z)*projection))


def _title_cells():
    # Reuse the cave's existing lettering style, with raised chiselled rims.
    from reel_ui import ATLAS
    return tuple((i*18+col*3+row//3, row*3, i)
                 for i,c in enumerate("BULLET ANT")
                 for row,bits in enumerate(ATLAS.get(c,()))
                 for col in range(5) if bits & (16>>col))


class BulletAntCutaway:
    def __init__(self, palette, coat, *, look=None, direction=(1.,0.)):
        self.look = ant_look("Bullet Ant") if look is None else look
        self.coat = coat
        self.sign = -1 if direction[0] < 0 else 1
        self.aura = mix(coat,HOT,.34)
        self.dark = mix(palette.shadow,INK,.46)
        self.stone = mix(palette.rock,INK,.30)
        self.floor = mix(palette.floor,self.stone,.30)
        self.edge = mix(palette.edge,WHITE,.12)
        self.canvas = pg.Surface((W,H)).convert()
        self.staging = pg.Surface((W,H)).convert()
        self.figure = pg.Surface((W,H),pg.SRCALPHA)
        self.lens = ShotLens("hero")
        self.lens.spec = replace(self.lens.spec,push=1.,
                                 moments=((.27,.24,2.4,4.2),(INSERT_AT,.17,3.8,3.2),
                                          (REVEAL_AT,.20,3.2,5.5),(HOLD_AT,.23,6.1,3.1)))
        self.fort,self.facade = self._fort_set()
        self.reveal_bg,self.plinth = self._reveal_set()
        self.overlay = pg.Surface((W,H),pg.SRCALPHA)
        seed = Random(318102)
        self.streaks = tuple((tau*(i+seed.uniform(-.37,.37))/48,seed.randrange(50,177),
                              seed.uniform(.35,.90),seed.randrange(2,9))
                             for i in range(48))
        self.grit = tuple((seed.uniform(-1,1),seed.uniform(.05,1.),seed.uniform(.35,1.),
                            seed.choice((1,1,1,2,3))) for _ in range(38))
        self.fragments=tuple((seed.uniform(24,238),seed.uniform(330,445),
                               seed.uniform(.13,.91),seed.uniform(.1,1.),seed.randrange(2,8))
                             for _ in range(31))
        self.title_cells = _title_cells()

    def _grain(self,s,seed,floor_y):
        rng=Random(seed)
        for _ in range(666):
            x,y=rng.randrange(W),rng.randrange(floor_y,H)
            old=s.get_at((x,y))[:3]
            shade=mix(old,self.edge if rng.random()<.21 else INK,rng.uniform(.05,.27))
            s.fill(shade,(x,y,rng.randrange(1,7),rng.randrange(1,3)))

    def _fort_set(self):
        s = pg.Surface((W,H)).convert()
        s.fill(self.dark)
        poly(s,mix(self.dark,self.coat,.20),
             ((78,154),(137,119),(178,145),(209,195),(216,255),(188,289),(53,283),(38,222)))
        poly(s,INK,((89,161),(116,144),(157,143),(182,158),(196,203),(179,251),(88,246),(74,216)))
        poly(s,self.floor,((0,270),(63,218),(193,226),(270,273),(270,480),(0,480)))
        poly(s,mix(self.floor,self.edge,.12),
             ((105,228),(166,229),(185,270),(234,333),(203,385),(104,358),(57,325),(67,271)))
        for i,p in enumerate((
            ((0,276),(76,268),(116,282),(183,270),(270,284)),
            ((0,333),(76,327),(119,346),(174,341),(270,368)),
            ((0,425),(50,396),(130,411),(184,420),(270,391)),
        )):
            pg.draw.lines(s,mix(self.floor,self.dark,.73-i*.07),False,p,3)
        self._grain(s,7256,220)
        dress(s,(("bones",24,280,1.),("scree",224,256,1.15),
                 ("caps",244,370,1.3),("fern",27,426,1.4)),self.stone,self.edge,self.dark,831)
        # Foreground blocks mask the giant's body until it crosses the mouth.
        front = pg.Surface((W,H),pg.SRCALPHA)
        poly(front,self.dark,((0,0),(270,0),(270,188),(208,172),(190,143),
                              (161,128),(117,125),(86,149),(63,173),(0,180)))
        blocks = (
            ((0,145),(55,130),(82,147),(71,173),(52,186),(32,212),(0,230)),
            ((0,83),(71,65),(113,76),(121,106),(85,141),(56,131),(0,149)),
            ((84,132),(115,105),(167,111),(199,146),(172,144),(142,126),(111,139),(95,153)),
            ((187,72),(239,63),(270,84),(270,149),(231,145),(197,151),(169,113)),
            ((190,148),(232,133),(270,147),(270,231),(243,223),(217,193),(197,173)),
        )
        for i,points in enumerate(blocks):
            poly(front,mix(self.stone,self.dark,.13*i),points)
            pg.draw.lines(front,mix(self.stone,self.edge,.21),False,points[:3],2)
            foot=[(x,y-2) for x,y in points[-3:]]
            pg.draw.lines(front,mix(self.stone,self.dark,.78),False,foot,4)
        pg.draw.line(front,mix(self.stone,self.coat,.58),(120,117),(153,117),3)
        return s,front

    def _reveal_set(self):
        s = pg.Surface((W,H)).convert()
        s.fill(self.dark)
        # Diagonal shape language carries the direction of the coming burst.
        for i,points in enumerate((
            ((0,0),(208,0),(157,109),(71,182),(0,208)),
            ((0,92),(119,0),(222,0),(122,83),(69,180),(0,248)),
            ((270,16),(270,92),(227,145),(251,220),(207,261),(204,154)),
            ((0,345),(53,321),(114,326),(156,305),(215,311),(270,288),(270,480),(0,480)),
            ((0,380),(73,346),(104,347),(167,327),(207,331),(270,303),(270,480),(0,480)),
        )):
            poly(s,mix(self.dark,self.floor,(.18,.50,.38,.72,1.)[i]),points)
        pg.draw.lines(s,mix(self.floor,self.edge,.16),False,
                      ((0,345),(53,321),(114,326),(156,305),(215,311),(270,288)),3)
        self._grain(s,481,75)
        dress(s,(("scree",29,349,1.12),("scree",236,349,1.),
                 ("bones",218,443,.9),("caps",22,410,1.15)),self.stone,self.edge,self.dark,12)
        plinth = pg.Surface((W,H),pg.SRCALPHA)
        poly(plinth,INK,((39,410),(37,375),(54,363),(108,365),(146,358),(206,359),
                         (230,373),(232,401),(221,416),(102,423)))
        top = ((40,402),(42,374),(54,365),(107,370),(146,362),(207,364),
               (228,377),(228,400),(215,408),(104,415))
        poly(plinth,mix(self.floor,self.stone,.64),top)
        pg.draw.lines(plinth,mix(self.stone,self.edge,.34),False,top[1:7],2)
        pg.draw.lines(plinth,mix(self.stone,INK,.68),False,top[6:]+top[:2],4)
        poly(plinth,mix(self.stone,self.dark,.39),((49,381),(57,373),(104,374),(75,388),(66,398),(53,401)))
        poly(plinth,mix(self.stone,self.dark,.33),((219,378),(215,370),(195,366),(206,382),(221,389)))
        return s,plinth

    def _particles(self,s,t,at,power):
        for drift,spread,phase,n in self.grit:
            age = (t*(.72+phase*.46)+phase)%1
            # Inhale: motes curve in from far outside the charge, not out in
            # the firing direction. The final shot still hasn't discharged.
            r = (16+spread*99)*(1-age)**.9
            a = drift*pi+age*.66+phase
            x,y = _point(at,a,r)
            flicker = min(1.,age*7,(1-age)*6)
            tone = mix(self.dark,(WHITE if n==3 else self.aura),(.32+power*.54)*flicker)
            s.fill(tone,(x,y,n,1 if n<3 else 2))

    def _focus_lines(self,s,t,at,power):
        # Long, tapered pencil strokes decelerate toward the lens focus.
        self.overlay.fill((0,0,0,0))
        for i,(a,base,cycle,w) in enumerate(self.streaks):
            f = (t*(.5+cycle*.37)+cycle)%1
            distance = (base+85)*(1.-.54*f)
            run = base*(.28+.52*power)
            fade = sin(pi*f)*power
            tip = _point(at,a,distance)
            root = _point(at,a,distance+run)
            side = _point(root,a+pi/2,w)
            shade = self.aura if i%6==0 else self.edge if i%3==0 else INK
            poly(self.overlay,(*shade,round(fade*(152 if i%6==0 else 135))),
                 (tip,root,side))
        s.blit(self.overlay,(0,0))

    def _spark(self,s,t,at,power):
        r = 7+round(22*power)
        stamp = diffuse_stamp(4*r+1,4*r+1,(*self.aura,round(137*power)))
        s.blit(stamp,stamp.get_rect(center=at))
        # Orbit fragments and a buried white core, outlined to hold up when
        # scaled down on a phone. Discontinuous arcs aren't a beam.
        for n in range(3):
            orbit = r*(1.02+.23*n)
            a = t*(4+n)*(-1 if n%2 else 1)+n*tau/3
            pts = [_point(at,a+j*.40,orbit*(.98 if j%2 else 1.07)) for j in range(4)]
            pg.draw.lines(s,mix(self.aura,WHITE,.13+.25*(n==0)),False,pts,1+n%2)
            s.fill(WHITE,(*pts[-1],1,2))
        # An anime focus cross grows past the jittery corona as charge
        # stabilizes. Keep a luminous gap between the external shards and the
        # white core; nothing extends down the actual shot lane yet.
        for j in range(5):
            a=j*tau/5+t*.35
            near=_point(at,a,r*1.25)
            far=_point(at,a,r*(1.5+.44*power))
            poly(s,mix(self.aura,WHITE,.48),(near,far,_point(near,a+.94,2+j%2)))
        _star(s,at,round(r*1.48),round(r*1.58),self.aura,.37)
        _star(s,at,round(r*.98),round(r*.79),HOT,.37)
        _star(s,at,max(3,round(r*.74)),max(2,round(r*.41)),WHITE,.37)
        self._particles(s,t,at,power)

    def _establish(self,s,t):
        s.blit(self.fort,(0,0))
        emerge = _ease(t,.08,.66)
        at = (117+10*emerge,182+57*emerge)
        contact_shadow(s,at,5.0,(9,11,19,219))
        _rig(s,self.look,mix(self.coat,INK,.56-.35*emerge),at,4.65,.88,
             pitch=.55,t=t,moving=True)
        s.blit(self.facade,(0,0))
        # Two small sentries bolt laterally; neither can be mistaken for the
        # single giant, whose silhouette and coat stay in the center.
        for j in range(2):
            retreat = _ease(t,.17+.10*j,.63)
            x = (83-110*retreat) if j==0 else (178+124*retreat)
            y = (281 if j==0 else 303)+retreat*29
            walker(s,(x,y),1.29,pi-.27 if j==0 else .19,t*27+2*j,
                   mix(self.coat,INK,.15),look=self.look,role="worker")
        for drift,spread,phase,n in self.grit[:22]:
            a=t-.24-phase*.27
            if 0.<a<.63:
                s.fill(mix(self.edge,self.floor,.22+.74*a/.63),
                       (round(132+drift*(17+a*56)),round(269-a*(24+32*spread)+7*a*a),n,1))

    def _macro(self,s,t):
        s.blit(self.reveal_bg,(0,0))
        q = _ease(t,INSERT_AT,.31)
        # Handheld graphic insert: scale up the near-side eye and antenna.
        # The shallow pitch keeps the pinched waist and stacked face intact.
        poly(s,mix(self.dark,INK,.80),((0,0),(270,0),(270,142),(0,291)))
        poly(s,mix(self.dark,INK,.88),((0,357),(270,259),(270,480),(0,480)))
        at=(1-32*q,277+21*q)
        units=16.0+6.5*q
        # Tiny color catch on the *existing* outline-black compound eye,
        # rather than changing the eye itself; a readable anime reaction cut.
        eye=(round(at[0]+6.14*1.31*units),
             round(at[1]+(2.9*.66*.65-3.15)*1.31*units))
        self._focus_lines(s,t,eye,.26+.43*q)
        _rig(s,self.look,mix(self.coat,INK,.22),at,units,.04,
             pitch=.65,t=t,jaw=.13*q,light=1+round(3*q))
        rim=_ease(t,.94,.11)*(1.-_ease(t,1.13,.18))
        if rim>0:
            _star(s,eye,round(22*rim+2),round(8*rim+1),mix(self.aura,WHITE,rim),-.49)
        # Graphic wedges stay on the edge of the scene, never draw over the
        # silhouette or turn into panels the viewer has to read.
        poly(s,mix(self.dark,INK,.80),((0,0),(270,0),(270,131),(0,187)))
        poly(s,mix(self.dark,INK,.82),((0,355),(270,291),(270,480),(0,480)))
        pg.draw.line(s,mix(self.edge,self.aura,.47),(0,187),(270,131),2)
        pg.draw.line(s,mix(self.edge,self.aura,.30),(0,356),(270,292),1)
        for i in range(3):
            x=round(236+18*sin(i+t*3))
            y=round(164+i*16+2*cos(2*t+i))
            pg.draw.line(s,mix(self.aura,WHITE,.36),(x,y),(x+6+i*2,y-3),1)

    def _warped_camera(self, source, angle, zoom, *, pan=(0,0)):
        """Dutch angle with conservative overscan, no uncovered corners."""
        spun=pg.transform.rotate(source,angle)
        co,si=abs(cos(angle*pi/180)),abs(sin(angle*pi/180))
        minimum=max(co+H/W*si,co+W/H*si)
        scale=zoom*minimum
        pw,ph=round(W/scale),round(H/scale)
        cx,cy=spun.get_rect().center
        nx,ny=round(pan[0]*(1-1/zoom)),round(pan[1]*(1-1/zoom))
        cut=pg.Rect(0,0,pw,ph)
        cut.center=(cx+nx,cy+ny)
        pg.transform.scale(spun.subsurface(cut), (W,H), self.staging)
        return self.staging

    def _ribbons(self,s,t,at,power,tilt):
        """Converging curved ribbons, broken at the front so they never
        read as the firing line. Ink backs give them a chunky hand-inked edge."""
        if power <= 0:
            return
        co,si=cos(tilt),sin(tilt)
        for i in range(6):
            phase=(t*(.52+i*.077)+i*.319)%1
            rx=(38+22*i)*(1.06-phase*.21)*(.70+.30*power)
            ry=rx*(.26+i*.041)
            root=t*(1.5+i*.25)*(1 if i%2 else -1)+i*1.39
            strength=power*sin(pi*phase)
            length=(.44+strength*1.81)*(1 if i%2 else -1)
            # The inner and outer contours taper to a point at either end.
            def arc(sign):
                for j in range(15):
                    f=j/14
                    a=root+length*f
                    thick=sign*sin(pi*f)*(1.2+i*.49)*strength
                    x,y=cos(a)*(rx+thick),sin(a)*(ry+thick)
                    yield (at[0]+co*x-si*y,at[1]+si*x+co*y)
            outside,inside=tuple(arc(1)),tuple(arc(-1))
            tone=mix(self.aura,WHITE,min(1.,strength*(1.05 if i>2 else .64)))
            if strength>.08:
                points=outside+inside[::-1]
                poly(s,mix(INK,self.coat,.16),[(x+1,y+2) for x,y in points])
                poly(s,tone,points)
                if strength>.40:
                    pg.draw.lines(s,mix(tone,WHITE,.55),False,[(round(x),round(y)) for x,y in outside[5:11]],1)

    def _levitate(self,s,t,power,mouth,*,front=False):
        """Cave pebbles briefly lift and tilt; none explode in the cutaway."""
        for i,(x0,y0,wait,w,sz) in enumerate(self.fragments):
            if front != (i%4==0):
                continue
            air=clamped((t-1.28-wait*.72)/(1.45+w*.62))
            if not air:
                continue
            pull=.56*air*air
            x=x0+(mouth[0]-x0)*pull+12*sin(wait*7+air*2)*air
            y=y0-(y0-mouth[1])*(.42+power*.54)*air**.71
            r=sz*(1.+.34*air)
            a=i+air*2.19
            pts=[_point((x,y),a+j*pi*.4,r*(.68+.28*((i+j)%3))) for j in range(5)]
            poly(s,mix(INK,self.stone,.29),[(u+2,v+3) for u,v in pts])
            poly(s,mix(self.stone,self.edge,(.14 if front else .03)+power*.14),pts)
            pg.draw.lines(s,mix(self.edge,self.aura,.65),False,pts[:2],1)
            if i%3==0 and front:
                p=(round(x+(x0-x)*.08),round(y+22*air))
                pg.draw.line(s,mix(self.stone,self.coat,.29),pts[-1],p,1)

    def _reveal(self,s,t):
        s.blit(self.reveal_bg,(0,0))
        q = _ease(t,REVEAL_AT,.49)
        charge = _ease(t,1.62,.89)
        recoil = _ease(t,1.57,.12)*(1.-_ease(t,1.76,.38))
        # Looking up from the cave floor: front legs pretty much bracket the
        # lens, while the head pitches up toward the future charge.
        at = (103+18*q-5*recoil,327-28*q+11*recoil)
        side = (191,235)
        lamp = diffuse_stamp(270,300,(*self.aura,round(44+128*charge)))
        s.blit(lamp,lamp.get_rect(center=side))
        self._focus_lines(s,t,side,.52+.44*charge)
        # A blade of contact shade under the raised ant fixes it to the set.
        poly(s,mix(self.dark,INK,.72),((26,380),(71,338),(155,311),(197,338),(103,384),(45,406)))
        contact_shadow(s,(at[0]-10,at[1]+20),7.5,(4,8,14,231))
        self._levitate(s,t,charge,side)
        mouth = _rig(s,self.look,mix(self.coat,INK,.22*(1-charge)),at,6.50+q*.64,-.53,
                     pitch=.69,t=t,moving=t<1.68,jaw=.80*charge,light=round(6*charge))
        self._ribbons(s,t,mouth,.57*charge,-.47)
        if charge>.04:
            self._spark(s,t,mouth,.76*charge)
        self._levitate(s,t,charge,side,front=True)

    def _hold(self,s,t):
        s.blit(self.reveal_bg,(0,0))
        q = _ease(t,HOLD_AT,.22)
        settle = _ease(t,HOLD_AT+.20,.57)
        power=.86+.14*settle
        approx=(165,211)
        stamp=diffuse_stamp(330,367,(*self.aura,round(213*power)))
        s.blit(stamp,stamp.get_rect(center=approx))
        self._focus_lines(s,t,approx,.88)
        self._levitate(s,t,power,approx)
        at = (47-21*q+5*settle,310-11*q)
        mouth=_rig(s,self.look,self.coat,at,9.9+1.28*q,-.26,pitch=.85,t=t,
                   jaw=.85+.15*q,light=7)
        self._ribbons(s,t,mouth,power,-.49)
        self._spark(s,t,mouth,power)
        # Air crawls onto the charge, then holds. No attack or light ray.
        for i,a in enumerate((-2.48,-1.86,-1.03,-.33,.24,.85)):
            f=_ease(t,HOLD_AT+.11*i,.17)
            if f:
                length=75.-22*f
                pg.draw.line(s,mix(self.aura,WHITE,f*.7),_point(mouth,a,length),
                             _point(mouth,a,length+7),1+int(i%3==1))
        self._levitate(s,t,power,approx,front=True)

    def _vacuum(self,s,t):
        """One clearly separate graphic pose, not a recurring impact flash."""
        s.fill(mix(INK,self.dark,.14))
        at=(66,286)
        self.figure.fill((0,0,0,0))
        mouth=_rig(self.figure,self.look,self.coat,at,8.40,-.48,
                   t=VACUUM_AT,pitch=.90,jaw=1.,light=7)
        lamp=diffuse_stamp(285,296,(*self.aura,87))
        s.blit(lamp,lamp.get_rect(center=mouth))
        # Broken ink strokes spiral inward rather than depict a discharge.
        # Each endpoint gaps out around the charge and away from the actor.
        for i,(a,base,cycle,w) in enumerate(self.streaks):
            if i%3==0:
                continue
            a+=.09*sin(i)
            root=_point(mouth,a,166+base*.5)
            root_side=_point(root,a+pi/2,w*1.5)
            near=_point(mouth,a+.17,37+base*.25)
            poly(s,mix(INK,self.aura,.32+cycle*.26 if i%5 else .77),(near,root_side,root))
        self._ribbons(s,VACUUM_AT,mouth,.95,-.7)
        mask=pg.mask.from_surface(self.figure)
        rim=mask.to_surface(setcolor=(*mix(self.aura,WHITE,.74),255),unsetcolor=(0,0,0,0))
        s.blit(rim,(2,-2))
        s.blit(self.figure,(0,0))
        silhouette=mask.to_surface(setcolor=(*INK,240),unsetcolor=(0,0,0,0))
        s.blit(silhouette,(-1,1))
        # Starburst ink portrait held around a tight aperture. The small white
        # frame center is not a full-screen light flash.
        pg.draw.circle(s,WHITE,(mouth[0],mouth[1]),13,2)
        pg.draw.circle(s,mix(self.aura,INK,.35),mouth,10)
        _star(s,mouth,31,20,mix(self.aura,WHITE,.56),-.55)
        _star(s,mouth,24,12,WHITE,-.55)
        for i in range(5):
            a=(-1.88,-1.11,-.40,.24,1.19)[i]
            pg.draw.line(s,mix(self.aura,WHITE,.52),_point(mouth,a,37),
                         _point(mouth,a,48+i%3*7),2)
        settle=_ease(t,VACUUM_AT,.20)
        if settle>0:
            # Ambient brightness shrinks while the sharp charge remains.
            self.overlay.fill((*INK,round(29*settle)))
            s.blit(self.overlay,(0,0))

    def _letter(self,s,t):
        # Separate from the mirrored stage: the physical basalt slab and
        # inscription have unchanged screen orientation whichever way he aims.
        amount = _ease(t,2.86,.21)
        if not amount:
            return
        self.plinth.set_alpha(round(amount*255))
        s.blit(self.plinth,(0,0))
        for dx,dy,i in self.title_cells:
            y,x = 379+dy,52+dx
            power=amount*(.72+.28*_ease(t,2.96+i*.031,.20))
            under=s.get_at((x,y))[:3]
            s.fill(mix(under,INK,power*.92),(x+1,y+2,4,3))
            s.fill(mix(under,mix(self.aura,WHITE,.69),power),(x,y,3,3))
            s.fill(mix(under,WHITE,power*.85),(x,y,2,1))

    def draw(self,target,frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        if t < INSERT_AT:
            self._establish(self.canvas,t)
            reset=0.
            push=_ease(t,.16,.49)
            camera=(-1.8*push,1.+.13*push,(6,-7))
        elif t < REVEAL_AT:
            self._macro(self.canvas,t)
            reset=INSERT_AT
            push=_ease(t,INSERT_AT,.17)
            camera=(9.-12*push,1.+.08*push,(-15,-23))
        elif t < HOLD_AT:
            self._reveal(self.canvas,t)
            reset=REVEAL_AT
            push=_ease(t,REVEAL_AT,.56)
            camera=(-9.+4.5*push,1.+.10*push,(-28,26))
        elif t < VACUUM_AT:
            self._hold(self.canvas,t)
            reset=HOLD_AT
            push=_ease(t,HOLD_AT,.16)-.44*_ease(t,HOLD_AT+.20,.69)
            camera=(7.-3.5*push,1.+.10*push,(-12,-30))
        else:
            self._vacuum(self.canvas,t)
            reset=VACUUM_AT
            camera=(0.,1.,(0,0))
        stage=self._warped_camera(self.canvas,camera[0],camera[1],pan=camera[2])
        if self.sign<0:
            stage=pg.transform.flip(stage,True,False)
        self._letter(stage,t)
        self.lens.present(stage,target,t,push_t=reset)
