"""Segmented sprites for Ore Siege ants and the Hero. Purely renderer-side."""
from functools import lru_cache
from math import cos, pi, sin

import pygame as pg

from reel_ant_gen import JAW_PROFILES, SHELL_MARKS
from reel_ant_hats import draw_hat

INK = (11, 16, 31)
WHITE = (243, 246, 255)
RADIUS = 10


def blend(a, b, f):
    return tuple(round(x + (y-x)*f) for x, y in zip(a, b))


def thorax_legs(stride):
    """Three bent legs per side, all rooted in the middle body segment."""
    for side in (-1, 1):
        # Front + back on one side move with the middle on the other.
        for index, root in enumerate((-2, 0, 2)):
            swing = 1 if (index + (side > 0) + stride) % 2 else -1
            knee = root+(-1, 0, 1)[index]
            foot = (-5, 0, 5)[index] + swing
            yield ((root, side*2), (knee, side*4),
                   (foot, side*(6 if index == 1 else 5)))


def orient(facing, u, v):
    angle = facing*pi/4
    co, si = cos(angle), sin(angle)
    return round(RADIUS+u*co-v*si), round(RADIUS+u*si+v*co)


@lru_cache(maxsize=2048)
def segmented_sprite(color, warrior, facing, stride):
    tile = pg.Surface((2*RADIUS+1, 2*RADIUS+1), pg.SRCALPHA)
    c = (RADIUS, RADIUS)

    def rotate(u, v):
        return orient(facing, u, v)

    legs = [tuple(rotate(*point) for point in leg) for leg in thorax_legs(stride)]
    # Draw all outlines first so one leg can't paint over the next leg's toe.
    for leg in legs:
        pg.draw.lines(tile, INK, False, leg, 2)
    for leg in legs:
        pg.draw.lines(tile, blend(INK, color, .83), False, leg)

    # Three narrow body sections, with a visibly pinched waist before the abdomen.
    def poly(points, tint):
        pg.draw.polygon(tile, tint, [rotate(*point) for point in points])

    for side in (-1, 1):
        antenna = [(5, side), (8, side*3), (10, side*3)]
        pg.draw.lines(tile, INK, False, [rotate(*pt) for pt in antenna], 2)
        pg.draw.lines(tile, blend(INK, color, .83), False, [rotate(*pt) for pt in antenna])
    pg.draw.line(tile, INK, rotate(-7, 0), rotate(5, 0), 3)
    pg.draw.line(tile, blend(INK, color, .61), rotate(-6, 0), rotate(4, 0))
    poly(((-9, 0), (-7, -3), (-4, -3), (-2, 0), (-4, 3), (-7, 3)), INK)
    poly(((-8, 0), (-6, -2), (-4, -2), (-3, 0), (-4, 2), (-6, 2)), color)
    pg.draw.circle(tile, INK, rotate(0, 0), 3)
    pg.draw.circle(tile, color, rotate(0, 0), 2)
    if warrior:
        poly(((2, 0), (4, -3), (7, -3), (8, 0), (7, 3), (4, 3)), INK)
        poly(((3, 0), (5, -2), (7, -2), (7, 2), (5, 2)), blend(color, WHITE, .24))
    else:
        pg.draw.circle(tile, INK, rotate(5, 0), 3)
        pg.draw.circle(tile, color, rotate(5, 0), 2)
    return tile


def draw_segmented_ant(surface, x, y, ant, tick, *, motion=None, cave_light=None, look=None):
    if motion is not None:
        angle, moving = motion
        paint_layered(surface, x, y, ant.colony["color"], "worker" if ant.worker else "warrior",
                      angle, tick, moving=moving, offset=ant.ready & 3, cave_light=cave_light, look=look)
        return
    facing = round(4*ant.angle/pi) % 8
    stride = (tick//4 + (ant.ready & 1)) % 2
    surface.blit(segmented_sprite(ant.colony["color"], not ant.worker, facing, stride),
                 (x-RADIUS, y-RADIUS))

HERO_RADIUS = 15
HERO_GOLD = (255, 216, 132)
HERO_SHADE = (124, 66, 34)
HERO_GLINT = (255, 245, 200)


def hero_legs(stride):
    """Alternating tripods anchored to the armored thorax."""
    for side in (-1, 1):
        for index, root in enumerate((-3, 0, 3)):
            swing = 1 if (index + (side > 0) + stride) % 2 else -1
            yield ((root, side*2), ((-5, 0, 5)[index], side*6),
                   ((-8, 0, 8)[index]+swing, side*(9 if index == 1 else 8)))


def hero_orient(facing, u, v):
    x, y = orient(facing, u, v)
    return x + HERO_RADIUS-RADIUS, y + HERO_RADIUS-RADIUS


@lru_cache(maxsize=512)
def hero_sprite(color, facing, stride):
    """A broad-headed soldier with a gold carapace and colony-colored body."""
    tile = pg.Surface((2*HERO_RADIUS+1, 2*HERO_RADIUS+1), pg.SRCALPHA)

    def pt(u, v):
        return hero_orient(facing, u, v)

    def lines(points, tint, width=1):
        pg.draw.lines(tile, tint, False, [pt(*p) for p in points], width)

    def poly(points, tint):
        pg.draw.polygon(tile, tint, [pt(*p) for p in points])

    legs = tuple(hero_legs(stride))
    leg_tint = blend(color, HERO_GOLD, .32)
    for leg in legs:
        lines(leg, INK, 3)
    for leg in legs:
        lines(leg, leg_tint)

    # Antennae point forward; the short jaws are separate from the legs.
    for side in (-1, 1):
        antenna = ((7, 3*side), (10, 6*side), (13, 5*side))
        jaw = ((9, 2*side), (11, 2*side), (12, side))
        lines(antenna, INK, 2)
        lines(antenna, HERO_GOLD)
        lines(jaw, INK, 3)
        lines(jaw, HERO_GLINT)

    lines(((-9, 0), (8, 0)), INK, 5)
    lines(((-9, 0), (8, 0)), blend(INK, color, .70))
    # Leave a one-pixel waist between the abdomen and the armored thorax.
    poly(((-14, 0), (-11, -5), (-7, -5), (-4, -2), (-4, 2), (-7, 5), (-11, 5)), INK)
    poly(((-13, 0), (-10, -4), (-7, -4), (-5, -1), (-5, 1), (-7, 4), (-10, 4)), color)
    lines(((-11, -1), (-9, -3), (-7, -3)), blend(color, WHITE, .65))
    poly(((-4, -2), (-2, -4), (2, -4), (4, -2), (4, 2), (2, 4), (-2, 4), (-4, 2)), INK)
    poly(((-3, -2), (-1, -3), (2, -3), (3, -2), (3, 2), (1, 3), (-2, 3), (-3, 2)), HERO_SHADE)
    poly(((-3, -2), (-1, -3), (2, -3), (3, -2), (1, 1), (-2, 1)), HERO_GOLD)
    lines(((-1, -2), (1, -2)), HERO_GLINT)
    poly(((3, 0), (5, -4), (8, -4), (10, -2), (10, 2), (8, 4), (5, 4)), INK)
    poly(((4, 0), (6, -3), (8, -3), (9, -2), (9, 2), (8, 3), (6, 3)), blend(color, WHITE, .22))
    for side in (-1, 1):
        tile.set_at(pt(8, 2*side), INK)
    return tile


def hero_recoil(age):
    """A planted hit pose: a quick kick back, then settle without overshooting."""
    if not 0 <= age < 9:
        return 0.
    return 4.0*(1-age/9)**2


def draw_hero_ant(surface, x, y, ant, tick, *, pose_tick=None, strike=None, motion=None,
                  action=None, cave_light=None, look=None):
    if motion is not None:
        angle, moving = motion
        art_tick = tick if pose_tick is None else pose_tick
        if action:
            # Plant the stance around the unchanged gameplay position; the
            # pose has extra transparent margins so a full reach never clips.
            tile = layered_sprite(ant.colony["color"], "hero", direction_frame(angle),
                                  -1, action=round(action*8)/8, cave_light=cave_light, look=look)
            radius = tile.get_width()//2
            surface.blit(tile, (x-radius, y-radius))
            return
        recoil = hero_recoil(max(0,art_tick-strike)) if strike is not None and action is None else 0.
        paint_layered(surface, x-round(cos(angle)*recoil), y-round(sin(angle)*recoil),
                      ant.colony["color"], "hero", angle, art_tick,
                      moving=moving and not recoil, offset=ant.ready & 3, cave_light=cave_light, look=look)
        return
    facing = round(4*ant.angle/pi) % 8
    stride = (tick//4 + (ant.ready & 1)) % 2
    if strike is not None:
        age = max(0, (tick if pose_tick is None else pose_tick)-strike)
        recoil = hero_recoil(age)
        if recoil:
            stride = (strike//4 + (ant.ready & 1)) % 2
            x -= round(cos(facing*pi/4)*recoil)
            y -= round(sin(facing*pi/4)*recoil)
    surface.blit(hero_sprite(ant.colony["color"], facing, stride),
                 (x-HERO_RADIUS, y-HERO_RADIUS))


DIRECTIONS = 24
LAYER_RADIUS = 19


def direction_frame(angle):
    return round(angle*DIRECTIONS/(2*pi)) % DIRECTIONS


def paint_layered(surface, x, y, color, role, angle, tick, *, moving=True, offset=0,
                  cave_light=None, look=None):
    stride = (int(tick*.5)+offset)%4 if moving else -1
    tile = layered_sprite(color, role, direction_frame(angle), stride, cave_light=cave_light, look=look)
    radius = tile.get_width()//2
    surface.blit(tile, (x-radius, y-radius))


@lru_cache(maxsize=3072)
def layered_sprite(coat, role, facing, stride, *, density=1, pitch=1., feelers=0.,
                   action=0., cave_light=None, look=None,
                   gait_phase=None, look_up=0., jaw_open=0., leg_pose=None, den_light=False):
    """Pixel rig: yaw the feet and shell, then project height above the floor."""
    from math import tau

    radius = (LAYER_RADIUS + (3 if look is not None else 0) + (10 if action else 0))*density
    tile = pg.Surface((2*radius+1,)*2, pg.SRCALPHA)
    angle = facing*tau/DIRECTIONS
    co, si = cos(angle), sin(angle)
    hero = role == "hero"
    size = density*(1.31 if hero else 1.)
    dark = blend(INK, coat, .50)
    pale = blend(coat, WHITE, .42)
    foot_ink = blend(INK, coat, .70)
    gold = blend(dark,HERO_GOLD,.34) if den_light else HERO_GOLD
    phase = (stride+.35)*pi*.5 if gait_phase is None else gait_phase
    if look is not None:
        # Coat stays the team color; trim varies its value, never its hue.
        trim = (blend(coat,INK,.82), blend(coat,WHITE,.86), blend(coat,INK,.63))[look.trim]
    else:
        trim = pale

    def rear(u,v):
        if look is None:
            return u,v
        return -3.1 + (u+3.1)*look.abdomen_length, v*look.abdomen_width

    def proj(u, v, z=0., *, depth=False):
        # Isotropic XY: movement direction stays correct on the map. Y is
        # offset only by the height of the projected part, not its heading.
        if action:
            # Foot contact remains grounded, while the upper body coils
            # backward and down, then drives forwards. Coils shorten and
            # widen the shell; extension does the reverse.
            load = max(0., -action)
            reach = max(0., action)
            supported = min(1., z/1.6)
            u = u*(1.+supported*(.15*reach-.19*load)) + 3.1*action*supported
            v *= 1.+supported*(.15*load-.10*reach)
            z *= 1.-.30*load
        x = radius+(co*u-si*v)*size
        y = radius+((si*u+co*v)*pitch-z)*size
        if depth:
            # Orthogonal camera axis: close surfaces have higher depth.
            return x, y, ((si*u+co*v)+pitch*z)*size
        return round(x), round(y)

    def limb(points, tone, width=2):
        path = [proj(*p) for p in points]
        pg.draw.lines(tile, INK, False, path, width*density)
        pg.draw.lines(tile, tone, False, path, density)

    def head_point(u,v,z,*,depth=False):
        return proj(u+action*1.35-(u-4.8)*.13*look_up, v,
                    z-action*.65+(u-4.8)*.56*look_up,depth=depth)

    def shell(profile, high, color, marking=None, badge=False, is_head=False):
        project = head_point if is_head else proj
        bottom = [project(u,v,.75) for u,v in profile]
        top = [project(u,v,high) for u,v in profile]
        for i in range(len(profile)):
            pg.draw.polygon(tile, dark, (bottom[i-1],bottom[i],top[i],top[i-1]))
        if cave_light is not None:
            tint, level = cave_light
            # Screen-blend the overhead cave color on the upper shell only.
            power = .48*level/8
            color = tuple(round(v+(255-v)*power*t/255) for v,t in zip(color,tint))
        pg.draw.polygon(tile, color, top)
        pg.draw.polygon(tile, INK, top, density)
        if marking is not None:
            for points in marking:
                pg.draw.polygon(tile,trim,[proj(*rear(-7.35+(u+7.35)*1.07,v*1.15),high)
                                           for u,v in points])
        if badge and look is not None:
            # A pigment collar, a diamond plate or two stamped studs.
            decor = (
                (((-1.45,-1.55),(-.48,-1.55),(-.48,1.55),(-1.45,1.55)),),
                (((-1.25,0.),(.2,-1.35),(1.35,0.),(.2,1.35)),),
                (((-.83,-1.65),(.42,-1.65),(.42,-.4),(-.83,-.4)),
                 ((-.83,.4),(.42,.4),(.42,1.65),(-.83,1.65))),
            )[look.marking % 3]
            tint = blend(INK,coat,.47) if look.trim == 1 else blend(coat,WHITE,.71)
            for points in decor:
                pg.draw.polygon(tile,tint,[proj(u*1.08,v*1.13,high) for u,v in points])
        if is_head and look is not None:
            glint_color = blend(blend(INK,color,.19),color,.43)
            for side in (-1,1):
                if density == 1:
                    tile.set_at(head_point(6.33,side*wide*.63,high),INK)
                else:
                    points = ((4.92,.67),(5.32,.83),(6.04,.84),
                              (6.46,.61),(5.92,.41),(5.23,.47))
                    pg.draw.polygon(tile,INK,[head_point(u+.68,side*v*wide,high) for u,v in points])
                    glint = head_point(6.14,side*wide*.66,high)
                    pg.draw.circle(tile,glint_color,glint,max(1,density//5))
        # Pick the screen-lit rim, not a highlight that rotates with the ant.
        light = min(range(len(top)),key=lambda i: top[i][1]+.30*top[i][0])
        j = min(((light-1)%len(top),(light+1)%len(top)),
                key=lambda i: top[i][1]+.30*top[i][0])
        pg.draw.line(tile, blend(color,WHITE,.45), top[light],top[j], density)

    legs = []
    for side in (-1,1):
        for i,root in enumerate((-1.9,0.,1.9)):
            sign = 1 if (i+(side>0))%2 else -1
            swing = 0. if stride < 0 else sin(phase)*sign*1.65
            lift = 0. if stride < 0 else max(0.,cos(phase)*sign)*1.25
            reach = max(0.,action)*4.7 if i == 2 else 0.
            brace = max(0.,-action)*(2.4 if i == 2 else 1.2)
            legs.append(((root,side*1.0,2.25),
                         (root*1.52+swing*.40+reach*.55,side*(3.5+brace*.5),2.+lift*.5),
                         (root*2.13+swing+reach,side*((5.0 if i==1 else 4.45)+brace),lift)))
    if leg_pose is not None:
        legs = list(leg_pose)
    legs.sort(key=lambda path: proj(*path[-1])[1])
    for path in legs[:3]:
        limb(path, foot_ink)
    for path in legs[3:]:
        limb(path, blend(foot_ink,pale,.32))
    limb(((-6.2,0.,1.1),(-2.2,0.,1.6),(4.6,0.,1.6)), dark, 3)

    def head_limb(points, tint):
        path = [head_point(*p) for p in points]
        pg.draw.lines(tile,INK,False,path,2*density)
        pg.draw.lines(tile,tint,False,path,density)

    feelers += action*1.55
    for side in (-1,1):
        antenna = 1. if look is None else look.antenna_length
        flare = 1. if look is None else look.antenna_flare
        jaw = 1. if look is None else look.mandible
        head_limb(((6.,side*1.25,2.6),(6.+2.25*antenna,side*3.*flare+feelers*.40,2.7),
              (6.+4.5*antenna-side*feelers*.16,side*3.9*flare+feelers,2.2)),
             gold if hero else pale)
        if role != "worker":
            if look is None:
                head_limb(((6.1,side*.95,1.8),(7.8,side*1.8,1.5),
                           (8.9,side*.76,1.4)), pale)
            else:
                # Under the head shell, so the mouthparts look attached.
                # Pull together on the existing hero lunge without moving feet.
                profile = JAW_PROFILES[look.jaw_style]
                spread = 1.+.46*jaw_open-.27*max(0.,action)
                points = [head_point(7.+(u-7.)*jaw,side*v*spread,1.85)
                          for u,v in profile]
                tint = gold if hero else pale
                pg.draw.polygon(tile,blend(tint,coat,.38),points)
                pg.draw.lines(tile,dark,False,points[2:],max(1,density//2))
                pg.draw.line(tile,tint,points[1],points[2],density)

    abdomen = tuple(rear(u,v) for u,v in (
        (-10.4,0.),(-8.6,-2.9),(-5.5,-3.1),(-3.1,-1.2),(-3.1,1.2),
        (-5.5,3.1),(-8.6,2.9)))
    markings = None
    if look is not None:
        mark = SHELL_MARKS[look.marking]
        markings = (mark, tuple((u,-v) for u,v in mark)) if look.marking == 2 else (mark,)
    thorax = ((-3.,0.),(-1.6,-2.3),(1.7,-2.3),(3.,0.),(1.7,2.3),(-1.6,2.3))
    wide = 2.9 if role != "worker" else 2.4
    head = ((2.7,0.),(4.25,-wide),(6.5,-wide),(7.65,-1.),
            (7.65,1.),(6.5,wide),(4.25,wide))
    for profile,z,tint,center,mark in sorted((
            (abdomen,3.5,coat,-6.4,markings), (thorax,3.5,gold if hero else coat,0.,None),
            (head,3.15,coat if role == "worker" or den_light else pale,5.4+action*1.35,None)),
            key=lambda part: proj(part[3],0.)[1]):
        shell(profile,z,tint,mark,badge=(center == 0.),is_head=(center > 0.))
    # Headwear lies above the shell tops, regardless of the order in which
    # the underlying head and thorax were painted.
    if look is not None and look.hat:
        draw_hat(tile, lambda u,v,z: head_point(u,v,z,depth=True), look.hat, density, variant=look.hat_variant,
                 cache_key=(radius, facing, pitch, action, look_up, hero))
    return tile
