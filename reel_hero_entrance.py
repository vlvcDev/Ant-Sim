"""The Last Guard: a four-second tease for the Ore Siege Hero arrival."""

from math import atan2, cos, floor, hypot, pi, sin
from random import Random

import pygame as pg

from reel_cutscene import FRAMES
from reel_cutscene_props import dress
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker
from reel_motion import turn_toward
from reel_timing import FPS

BLACK = (8, 12, 17)
IRON = (42, 44, 46)
COLD = (111, 150, 145)


STRIDE = 12.
STANCE = .60


def entrance_legs(cycle):
    """Thorax-local joints, with fixed world contacts during each stance."""
    for side in (-1, 1):
        for pair, root in enumerate((-5., 0., 5.)):
            group = .5 if (pair + (side > 0)) % 2 else 0.
            index = floor(cycle + group)
            phase = cycle + group - index
            step = clamped((phase - STANCE) / (1 - STANCE))
            planted = phase <= STANCE
            # Pose is body-relative, so subtract the body's accumulated travel.
            travel = STRIDE * (index - group + .30 + smoothstep(step) - cycle)
            lift = 0. if planted else 4.9 * sin(step*pi)
            knee_u = (-12., -1., 13.)[pair] + travel * .37
            foot_u = (-22., -2., 19.)[pair] + travel
            toe_v = (17., 23., 17.5)[pair]
            yield (side, pair, (root, side*4., 13.5),
                   (knee_u, side*(toe_v*.68), 11.+.65*lift),
                   (foot_u, side*toe_v, lift), planted, phase)


def mandible_flare(t):
    """Brief open, quick shut, then hold; no constant chomping."""
    return smoothstep(clamped((t-3.26)/.20)) * (1.-smoothstep(clamped((t-3.47)/.10)))


class HeroEntrance:
    def __init__(self, palette, coat, attacker):
        self.coat = coat
        self.attacker = attacker
        self.dark = mix(palette.shadow, INK, .58)
        self.rock = mix(palette.rock, (34, 45, 48), .52)
        self.floor = mix(palette.floor, (29, 50, 46), .46)
        self.edge = mix(palette.edge, (151, 155, 119), .55)
        self.canvas = pg.Surface((W, H)).convert()
        self.den = self._den(Random(7465))
        self.overhang = self._overhang()
        rng = Random(51901)
        self.dust = tuple((rng.uniform(-25, 25), rng.uniform(3, 30), rng.uniform(-5, 4), rng.randint(1, 3))
                          for _ in range(14))

    def _den(self, rng):
        s = pg.Surface((W, H)).convert()
        s.fill(self.dark)
        # A low, cool shaft from behind the tunnel leaves the front in silhouette.
        poly(s, mix(self.dark, COLD, .27),
             ((80, 74), (179, 66), (204, 108), (184, 285),
              (83, 285), (61, 120)))
        poly(s, mix(self.dark, COLD, .15),
             ((88, 85), (171, 80), (186, 116), (175, 258), (94, 264), (78, 122)))
        poly(s, self.floor, ((0, 326), (61, 284), (148, 274), (227, 295),
                             (270, 326), (270, 480), (0, 480)))
        poly(s, self.rock, ((226, 0), (261, 0), (255, 100), (244, 128),
                             (254, 212), (237, 302), (218, 315), (224, 222),
                             (213, 126)))
        poly(s, self.dark, ((0, 0), (72, 0), (49, 151), (64, 225), (57, 299),
                            (9, 337), (0, 315)))
        poly(s, mix(self.floor, self.edge, .16),
             ((130, 296), (164, 295), (201, 334), (235, 404), (193, 428),
              (73, 395), (104, 339)))
        glow(s, (133, 331), 78, COLD, .67)
        pg.draw.lines(s, mix(self.rock, self.edge, .38), False,
                      [(227, 75), (222, 129), (234, 210), (219, 288)], 3)
        seams = [((64,360),(109,373),(139,364),(183,378),(254,369)),
                 ((16,423),(79,410),(133,429),(205,424),(270,450)),
                 ((137,336),(134,362),(151,386),(148,427))]
        for seam in seams:
            pg.draw.lines(s,mix(self.floor,self.dark,.56),False,seam,2)
        for _ in range(110):
            x,y=rng.randrange(W),rng.randrange(95,H)
            if y < 290 and not 53 < x < 230:
                continue
            tone=mix(s.get_at((x,y))[:3],self.edge,rng.uniform(.05,.18))
            s.fill(tone,(x,y,rng.randrange(2,9),rng.randrange(1,3)))
        dress(s, (
            ('caps', 58, 307, 0.82), ('scree', 217, 320, 0.78),
            ('bones', 32, 385, 1.14), ('scree', 226, 375, 0.96),
            ('fern', 245, 445, 1.56), ('fern', 25, 458, 1.38),
            ('bones', 179, 448, 0.89),
        ), self.rock, self.edge, self.dark, 7466)
        return s

    def _overhang(self):
        """Opaque front edge of the nest mouth; this never moves with the ant."""
        layer = pg.Surface((W,H),pg.SRCALPHA)
        edge = ((0,168),(24,183),(40,210),(64,218),(78,242),(99,251),
                (111,263),(130,258),(148,266),(165,253),(186,253),(203,230),
                (225,221),(241,200),(270,185))
        top = ((0,0),(270,0))
        poly(layer,BLACK,(*top,*reversed(edge)))
        face = tuple((x,y-(4 if i%3 else 7)) for i,(x,y) in enumerate(edge))
        roof = mix(self.dark,self.rock,.52)
        poly(layer,roof,(*top,*reversed(face)))
        for shape, shade in (
            (((0,67),(48,51),(110,68),(126,107),(68,132),(23,126),(0,144)), .24),
            (((132,42),(207,56),(270,38),(270,105),(233,129),(164,111)), .17),
            (((22,163),(63,147),(96,168),(109,216),(96,244),(71,230),(58,212),(36,203)), .13),
            (((106,182),(148,158),(190,168),(207,198),(185,243),(146,255),(114,251)), .19),
            (((219,152),(270,131),(270,177),(236,194),(222,213),(207,215)), .16),
        ):
            poly(layer,mix(roof,self.edge,shade),shape)
        pg.draw.lines(layer,mix(roof,COLD,.26),False,face[4:12],2)
        pg.draw.lines(layer,mix(roof,BLACK,.55),False,
                      ((79,141),(95,168),(110,179),(117,223)),2)
        pg.draw.lines(layer,mix(roof,BLACK,.53),False,
                      ((212,120),(185,143),(190,166),(207,198)),2)
        rng = Random(371)
        for _ in range(72):
            x,y=rng.randrange(W),rng.randrange(30,246)
            pixel=layer.get_at((x,y))
            if pixel.a:
                layer.fill(mix(pixel[:3],self.edge,rng.uniform(.05,.15)),
                           (x,y,min(5,W-x),1))
        return layer

    def _attackers(self, s, t):
        # One continuous shot. The same ants approach, brace, and flee;
        # no pose or screen-position reset when the Hero enters the light.
        for n, (start, stop, flee, delay, size) in enumerate((
                ((35,444),(98,335),(43,397),.02,2.05),
                ((240,464),(175,348),(226,414),.13,1.88))):
            approach_t=clamped((t-delay)/1.03)
            retreat_t=clamped((t-1.65-delay)/.90)
            u=smoothstep(approach_t)
            back=smoothstep(retreat_t)
            x=start[0]+(stop[0]-start[0])*u+(flee[0]-stop[0])*back
            y=start[1]+(stop[1]-start[1])*u+(flee[1]-stop[1])*back
            approach=atan2((stop[1]-start[1])/.68,stop[0]-start[0])
            lookout = atan2((298-stop[1])/.68,135-stop[0])
            depart = atan2((flee[1]-stop[1])/.68, flee[0]-stop[0])
            if retreat_t > 0:
                bearing = depart
            elif approach_t < 1:
                bearing = approach
            elif t-delay < 1.32:
                bearing = turn_toward(approach, lookout, smoothstep(clamped((t-delay-1.03)/.29)))
            else:
                bearing = turn_toward(lookout, depart, smoothstep(clamped((t-delay-1.32)/.33)))
            # Tie leg phase to traveled distance, so the feet naturally stop.
            phase=25*u+18*back+n*pi
            walker(s,(x,y),size,bearing,phase,self.attacker,
                   gait=4*(approach_t*(1-approach_t)+retreat_t*(1-retreat_t)))

    def _segment(self, s, a, b, wa, wb, shade):
        dx,dy=b[0]-a[0],b[1]-a[1]
        length=max(1,hypot(dx,dy))
        nx,ny=-dy/length,dx/length
        outline=((a[0]+nx*wa,a[1]+ny*wa),(b[0]+nx*wb,b[1]+ny*wb),
                 (b[0]-nx*wb,b[1]-ny*wb),(a[0]-nx*wa,a[1]-ny*wa))
        poly(s, BLACK, outline)
        inner=tuple((x*.77+anchor[0]*.23,y*.77+anchor[1]*.23)
                    for (x,y),anchor in zip(outline,(a,b,b,a)))
        poly(s, shade, inner)
        # A very thin edge where the backlight catches the armor, no flash.
        pg.draw.line(s, mix(COLD, shade, .34), inner[0], inner[1], 2)

    def _loom(self,s,t):
        s.blit(self.den,(0,0))
        cycle=4.5*smoothstep(clamped((t-.80)/2.92))
        travel = cycle*STRIDE-36.
        scale = 2.40
        # Head-on, with enough downward pitch to keep the three body plates
        # in view. Keep the same lenses, geometry and planted-foot gait.
        bearing = pi/2
        c,q = cos(bearing),sin(bearing)
        settle = smoothstep(clamped((t-3.63)/.27))
        bob = .48*sin(cycle*4*pi)*(1.-settle)

        def project(u,v,h=0.):
            u += travel
            return (round(135+(c*u-q*v)*scale),
                    round(274+((q*u+c*v)*.82-h)*scale))

        sx, sy = project(-4., 0.)
        shadow=pg.Surface((W,H),pg.SRCALPHA)
        pg.draw.ellipse(shadow,(4,8,12,148),(sx-64,sy-24,128,49))
        s.blit(shadow,(0,0))

        legs=sorted(entrance_legs(cycle), key=lambda l: project(*l[4])[1])
        for side,pair,root,knee,foot,plant,phase in legs:
            a=project(root[0],root[1],root[2]+bob)
            b=project(*knee)
            f=project(*foot)
            ground = project(foot[0],foot[1])
            if plant:
                pg.draw.ellipse(s, mix(self.floor, BLACK, .56),
                               (ground[0]-5,ground[1]-2,11,5))
            shade=(mix(IRON,COLD,.16) if side<0 else mix(IRON,self.coat,.38))
            self._segment(s,a,b,5.8,4.3,shade)
            self._segment(s,b,f,4.4,2.2,shade)
            if plant:
                pg.draw.line(s,BLACK, f, (f[0]+(1 if side<0 else -1),f[1]+3),3)
            if plant and phase<.10 and cycle>.18:
                for dx,dy,drift,w in self.dust[:4]:
                    p=phase/.10
                    px=f[0]+dx*.28*(.3+p)
                    py=f[1]+dy*.2*p+drift*p
                    s.fill(mix(self.edge,self.floor,p),(round(px),round(py),w,1))

        def hull(points, low, high, coat, rim):
            floor_shadow=[project(u,v,low+bob*.5) for u,v in points]
            roof=[project(u,v,high+bob) for u,v in points]
            poly(s,BLACK,floor_shadow)
            sides=[(floor_shadow[j-1],floor_shadow[j],roof[j],roof[j-1])
                   for j in range(len(roof))]
            for face in sorted(sides,key=lambda plane:sum(k[1] for k in plane)):
                poly(s,mix(coat,BLACK,.50),face)
            poly(s,coat,roof)
            pg.draw.polygon(s,BLACK,roof,1)
            # Two edge fragments define mass without turning the body into neon.
            index=min(range(len(roof)),key=lambda j:roof[j][0]+roof[j][1]*.7)
            pg.draw.line(s,rim,roof[index-1],roof[index],2)
            pg.draw.line(s,mix(rim,coat,.40),roof[index],roof[(index+1)%len(roof)],2)

        link=([(u,v) for u,v in ((-19,-2.1),(-5,-2.1),(-5,2.1),(-19,2.1))], 6., 11.)
        hull(*link, mix(IRON,self.coat,.46),mix(COLD,self.coat,.62))
        # The far abdomen, pinched waist and raised thorax remain distinct.
        hull(((-31,0),(-27,-7.2),(-19,-8.3),(-12,-4.7),(-11,0),(-12,4.7),
              (-19,8.3),(-27,7.2)),7.,17.,mix(self.coat,BLACK,.42),mix(self.coat,COLD,.21))
        hull(((-9,0),(-6,-6.2),(4,-7.1),(11,-4.),(11,4.),(4,7.1),(-6,6.2)),
             7.,20.,mix(self.coat,BLACK,.28),mix(self.coat,COLD,.21))

        flare=mandible_flare(t)
        for side in (-1,1):
            sway=sin(t*2.7+side)*1.15
            coords=[project(20.,side*3.8,15.),project(27.,side*7.2,17.6),
                    project(31.,side*(11.3+sway),16.2)]
            pg.draw.lines(s,BLACK,False,coords,5)
            pg.draw.lines(s,mix(COLD,IRON,.25),False,coords,2)
            jaw=[project(u,side*v,h) for u,v,h in
                 ((22,3.2,12),(26,6.8+1.3*flare,10),(31,4.5+2.8*flare,6),
                  (28,2.7+2.4*flare,6),(26,4.2+.7*flare,9))]
            poly(s,BLACK,jaw)
            pg.draw.lines(s,mix(self.coat,IRON,.43),False,jaw[1:4],2)

        hull(((9,0),(13,-6.7),(22,-7.3),(26,-4.2),(26,4.2),(22,7.3),(13,6.7)),
             7.,15.6,mix(self.coat,BLACK,.19),mix(self.coat,COLD,.20))
        for side in (-1,1):
            # Outer edge sits higher than the inner edge; slit, not glowing dots.
            outside=project(23.8,side*5.6,14.9)
            inside=project(25.4,side*2.0,14.1)
            poly(s,BLACK,((outside[0],outside[1]-1),(inside[0],inside[1]-1),
                          (inside[0],inside[1]+3),(outside[0],outside[1]+2)))
            awake=smoothstep(clamped((t-2.47)/.30))
            if awake:
                pg.draw.line(s,mix(BLACK,mix(self.coat,(251,237,197),.65),awake*.94),outside,inside,2)

        # The nest mouth hides the Hero until he physically clears the lip.
        s.blit(self.overhang,(0,0))
        self._attackers(s,t)

    def draw(self,target,frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        s=self.canvas
        self._loom(s,t)
        s.fill(INK,(0,0,W,14))
        s.fill(INK,(0,H-14,W,14))
        pg.transform.scale(s,target.get_size(),target)
