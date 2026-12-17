"""Hold the Line: a low, continuous shot before the Ore Siege shockwave."""

from math import atan2, cos, sin, tau
from random import Random

import pygame as pg

from reel_cinematic import ShotLens

from reel_cutscene import FRAMES
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker, walker_shadow
from reel_cutscene_props import dress
from reel_motion import turn_toward
from reel_timing import FPS
from reel_scene_lettering import inscribe, reveal

PAPER = (247, 240, 210)

# Front rank gets the dangerous ground first. The remaining slots secure
# the two sides and door, so a short-handed colony still looks intentional.
# start x/y, post x/y, arrival delay, size
POSTS = (
    (132,234,135,341,.20,1.50), (119,237,113,324,.12,1.4),
    (150,238,156,324,.24,1.4), (100,240,72,309,.03,1.38),
    (169,242,199,310,.10,1.38), (112,223,65,286,.35,1.35),
    (161,224,204,287,.43,1.34), (101,217,99,287,.88,1.28),
    (158,219,171,287,.91,1.29), (132,214,135,269,.64,1.21),
)
GAP = (109,161)
CONTACTS = ((127,355),(148,359),(136,365))


def barricade_at(side,t):
    """The inner edge of each slab settles against the mouth of the gap."""
    u = smoothstep(clamped((t-(.90 if side < 0 else 1.04))/1.18))
    edge = GAP[0] if side < 0 else GAP[1]
    return edge+side*58*(1-u), u


def approach_route(points,t,start,stop):
    """Every visual waypoint is in the open; phase also drives the stride."""
    n = len(points)-1
    progress = clamped((t-start)/(stop-start))*n
    i = min(n-1,int(progress))
    u = smoothstep(progress-i)
    (ax,ay),(bx,by) = points[i:i+2]
    return (ax+(bx-ax)*u,ay+(by-ay)*u,atan2((by-ay)/.68,bx-ax),
            progress/n,progress in (0,n))


def path_phase(t, start, duration):
    phase = clamped((t-start)/duration)
    return smoothstep(phase), phase in (0.,1.)


class LastStandCutaway:
    """Frame the real sides at their last held site; the match owns the impact."""

    def __init__(self, palette, defender, attacker, *, defenders, main_fort, workers=0,
                 defender_look=None, attacker_look=None):
        self.defender = defender
        self.defender_look = defender_look
        self.attacker_look = attacker_look
        self.attacker = attacker
        self.dark = mix(palette.shadow, INK, .58)
        self.floor = mix(palette.floor, self.dark, .21)
        self.stone = mix(palette.rock, self.dark, .14)
        self.edge = mix(palette.edge, PAPER, .23)
        self.warriors = min(len(POSTS),defenders)
        self.defenders = min(len(POSTS),self.warriors+workers)
        self.lens = ShotLens("last-stand")
        self.canvas = pg.Surface((W,H)).convert()
        self.set = self._fort(main_fort)
        rng = Random(11301)
        self.grit = tuple((rng.randrange(24,247),rng.randrange(180,407),
                           rng.uniform(0.,6.28),rng.randrange(1,3)) for _ in range(33))

    def _fort(self, main_fort):
        s = pg.Surface((W,H)).convert()
        s.fill(self.dark)
        # Tunnel silhouette and stepped rock frame, not a separate backdrop decal.
        poly(s,mix(self.dark,self.stone,.44),
             ((6,254),(25,149),(75,105),(185,91),(240,133),(269,246),(269,360),(0,355)))
        poly(s,mix(self.dark,self.edge,.20),
             ((54,224),(57,167),(101,129),(170,119),(213,163),(225,254),(44,258)))
        poly(s,self.floor,((0,334),(52,289),(93,260),(164,258),(220,285),
                           (269,316),(269,480),(0,480)))
        glow(s,(134,252),101,self.edge,.26)
        walls = (
            ((0,14),(49,14),(78,68),(58,122),(55,163),(31,187),(42,222),(21,258),(0,278)),
            ((270,14),(215,14),(197,46),(224,99),(217,145),(243,171),(235,213),(254,254),(270,269)),
        )
        for points in walls:
            poly(s,self.stone,points)
            pg.draw.lines(s,mix(self.stone,self.edge,.44),False,points[2:-1],2)
        for points in (
            ((0,46),(32,41),(51,71),(28,100),(0,105)),
            ((0,139),(29,127),(42,160),(21,185),(0,176)),
            ((234,48),(270,50),(270,117),(250,108)),
            ((252,177),(270,157),(270,226),(252,214)),
        ):
            poly(s,mix(self.stone,self.edge,.16),points)

        lip_y = 0 if main_fort else 18
        opening = ((61,247),(60,183+lip_y),(73,153+lip_y),(110,140+lip_y),
                   (164,144+lip_y),(193,159+lip_y),(211,183+lip_y),(211,252),
                   (189,266),(81,267))
        poly(s,self.dark,((37,278),(53,249),(89,228),(171,221),(207,240),
                          (237,267),(214,294),(89,305)))
        poly(s,mix(self.floor,self.edge,.28),
             ((38,272),(66,244),(106,226),(173,226),(213,242),(227,266),
              (211,276),(87,291)))
        poly(s,mix(self.stone,self.edge,.35),opening)
        pg.draw.lines(s,mix(self.edge,self.stone,.35),False,opening[1:7],3)
        poly(s,INK,((92,249),(90,194+lip_y),(104,176+lip_y),(130,165+lip_y),
                     (162,172+lip_y),(178,191+lip_y),(180,240),(163,252),(112,254)))
        for a,b in (((67,205),(89,201)),((111,157+lip_y),(115,171+lip_y)),
                    ((189,193),(207,200)),((186,231),(212,224))):
            pg.draw.line(s,self.dark,a,b,2)
        pg.draw.lines(s,mix(self.defender,self.stone,.65),False,
                      ((103,185+lip_y),(130,168+lip_y),(159,174+lip_y)),2)
        for seam in (((8,357),(44,338),(69,341),(84,316)),
                     ((42,388),(70,382),(100,384),(128,363),(155,362)),
                     ((143,440),(179,406),(222,404),(267,378)),
                     ((224,292),(225,321),(251,362),(267,369))):
            pg.draw.lines(s,mix(self.floor,self.dark,.61),False,seam,2)
        rng = Random(11303)
        for _ in range(186):
            x,y=rng.randrange(270),rng.randrange(44,470)
            shade=mix(s.get_at((x,y))[:3],self.edge,rng.uniform(.06,.20))
            s.fill(shade,(x,y,rng.randrange(1,6),rng.randrange(1,3)))
        dress(s,(("caps",43,285,1.0),("scree",220,285,1.12),("fern",26,371,1.32),
                 ("scree",234,343,1.2),("bones",205,445,1.31),("fern",247,458,1.39),
                 ("scree",38,436,1.44)),self.stone,self.edge,self.dark,11307)
        return s

    def _brace_stones(self,s,t):
        """Two heavy interlocking slabs close the flanks, not the middle."""
        for side,required in ((-1,4),(1,5)):
            if self.defenders < required:
                continue
            edge,u = barricade_at(side,t)
            # Local coordinates point outward, away from the shared opening.
            def shape(points):
                return [(edge+side*x,y) for x,y in points]
            poly(s,self.dark,shape(((-4,351),(0,368),(58,371),(91,357),(74,336))))
            poly(s,mix(self.stone,self.dark,.40),
                 shape(((0,341),(21,331),(64,332),(88,343),(79,356),(43,361),(0,355))))
            poly(s,mix(self.stone,self.edge,.47),
                 shape(((0,338),(16,319),(44,316),(73,323),(87,337),(64,344),(9,347))))
            poly(s,mix(self.stone,self.edge,.66),
                 shape(((0,338),(16,319),(44,316),(73,323),(51,325),(18,328))))
            poly(s,mix(self.stone,self.dark,.22),
                 shape(((0,338),(9,347),(8,356),(0,355))))
            pg.draw.lines(s,mix(self.stone,self.dark,.52),False,
                          [(round(x),y) for x,y in shape(((32,319),(30,333),(40,341),(40,356)))],2)
            if 0 < u < 1:
                for j in range(7):
                    x,y = shape(((15+j*8,356+(j%3)*4),))[0]
                    s.fill(mix(self.floor,self.edge,.38*(1-u)),
                           (round(x+side*12*u),round(y+4*sin(t*17+j)),2+j%3,2))
            dust_age = t-(2.08 if side < 0 else 2.22)
            if 0 < dust_age < .42:
                for j in range(10):
                    x = edge+side*(j*7+35*dust_age)
                    y = 351+(j%4)*3-dust_age*(22+j)
                    s.fill(mix(self.floor,self.edge,.50*(1-dust_age/.42)),
                           (round(x),round(y),2+j%3,1))

    def _defenders(self,t):
        for i,(sx,sy,tx,ty,delay,size) in enumerate(POSTS[:self.defenders]):
            u,planted = path_phase(t,delay,1.18-i*.022)
            x = sx+(tx-sx)*u
            y = sy+(ty-sy)*u
            start_heading = atan2((ty-sy)/.68,tx-sx)
            end_heading = atan2(1.,(135-tx)*.008)
            bearing = turn_toward(start_heading,end_heading,
                                  smoothstep(clamped((t-delay-1.18)/.34)))
            if i in (3,4,5,6):
                side = -1 if i in (3,5) else 1
                lead = i in (3,4)
                start = .90 if side < 0 else 1.04
                edge,push = barricade_at(side,t)
                px = edge+side*(33 if lead else 60)
                py = 302 if lead else 312
                initial_x = GAP[0 if side < 0 else 1]+side*(58+(33 if lead else 60))
                if t < start:
                    # Meet the slab just as it starts moving.
                    walk_x=max(14,min(256,initial_x))
                    x,y,bearing,u,planted = approach_route(((sx,sy),(walk_x,py)),
                                                           t,delay,start)
                elif push < 1:
                    x,y = max(14,min(256,px)),py
                    bearing = atan2(.75,-side)
                    u,planted = 1+push,False
                else:
                    stop = start+1.18
                    x,y,bearing,retreat,planted = approach_route(((px,py),(tx,ty)),
                                                                 t,stop,stop+.39)
                    bearing = turn_toward(bearing,end_heading,
                                          smoothstep(clamped((t-stop-.39)/.25)))
                    u = 2+retreat
            if i < 3:
                meet,_ = path_phase(t,2.94+i*.065,.25)
                shove,_ = path_phase(t,3.58,.35)
                y += 7*meet+4*shove
                u += meet*.10+shove*.14
                planted = planted and shove in (0.,1.)
            if i >= self.warriors:
                size *= .86
            yield x,y,size,bearing,u*25+i,self.defender,planted,self.defender_look, "warrior" if i < self.warriors else "worker"

    def _attackers(self,t):
        for i,(sx,sy,tx,ty,size) in enumerate(
                ((25,480,56,382,1.66),(242,492,211,383,1.65),(81,526,95,408,1.76),
                 (190,539,178,407,1.77),(135,535,135,377,1.86),
                 (11,565,86,432,1.71),(260,569,186,433,1.70))):
            start=.08+i*.11
            x,y,bearing,u,planted = approach_route(((sx,sy),(tx,ty)),t,start,2.16+i*.06)
            # They aim straight up the flanks initially. After the blocks
            # settle, the leads turn inward and queue behind the gap instead.
            routes = (
                ((111,390),(125,369)), ((161,397),(147,379)),
                ((120,415),(127,397)), ((150,422),(148,413)),
                ((135,377),(135,368)), ((105,438),(116,427)), ((169,441),(158,431)),
            )
            flank_closed = self.defenders >= (4 if sx < 135 else 5)
            turn = 2.16+i*.06
            if t >= turn:
                if flank_closed or i==4:
                    points = ((tx,ty),*routes[i])
                else:
                    points = ((tx,ty),(tx,ty-17))
                x,y,bearing,reroute,planted = approach_route(points,t,turn,3.27+i*.10)
                u = 1+reroute*.46
            yield (x,y,size,bearing,u*33+i,mix(self.attacker,self.dark,.05+i*.027),planted,self.attacker_look,"warrior")

    def _scrape(self,s,t):
        for i,(x,y) in enumerate(CONTACTS[:self.warriors]):
            age=t-(3.23+i*.13)
            if not 0. < age < .56:
                continue
            for j in range(5):
                a=i*1.4+j*tau/5
                drift=66*age
                px,py=round(x+cos(a)*drift),round(y+sin(a)*drift*.40-age*10)
                shade=mix(self.floor,self.edge,.60*(1-age/.56))
                s.fill(shade,(px,py,max(1,3-j//2),1))

    def draw(self, target, frame):
        t = max(0,min(FRAMES-1,frame))/FPS
        s = self.canvas
        s.blit(self.set,(0,0))
        # A worn motto on the fort's lintel catches the light as the line forms.
        inscribe(s,"LAST STAND",(80,119),mix(self.edge,self.defender,.20),
                 .82*reveal(t,2.28,3.87),tilt=.15)
        self._brace_stones(s,t)
        actors = sorted((*self._defenders(t),*self._attackers(t)),key=lambda pose:pose[1])
        for x,y,size,*_ in actors:
            walker_shadow(s,(x,y),size)
        for x,y,size,heading,phase,color,planted,look,role in actors:
            walker(s,(x,y),size,heading,phase,color,planted=planted,look=look,role=role,shadow=False)
        self._scrape(s,t)
        for x,y,phase,width in self.grit:
            p = x+round(2*sin(t+phase)),y-round(t*3+2*sin(t+phase))
            s.fill(mix(s.get_at(p)[:3],self.edge,.16),(*p,width,1))
        self.lens.present(s,target,t)
