"""Pixel cave art, race HUD, and opening and result cards."""

import random
from math import cos, hypot, pi, sin
from functools import lru_cache
from pathlib import Path

import numpy as np
import pygame as pg

from ant import SoldierAnt, WorkerAnt
from reel_ant_gen import ant_look
from reel_hero_pose import hero_action
from reel_ant_sprites import (direction_frame, draw_hero_ant, draw_segmented_ant,
                              layered_sprite, paint_layered)
from reel_atmosphere import (WALL_LIGHT, active_glint, draw_dust, dust_sites,
                             glint_order, wall_light_strength)
from reel_cave_depth import paint_contacts, paint_depth_tile
from reel_event_camera import follow_center, smoothstep
from reel_flood_art import FloodPainter
from reel_fort_art import draw_carved_site
from reel_trapped_nest_art import BLAST_FRAMES, blast as trap_blast, ruin as trap_ruin
from reel_event_light import EventLight, fall_light
from reel_discovery_fog import DiscoveryFog
from reel_bullet_ant_art import BulletAntPainter
from reel_fire_trio_art import FireTrioPainter
from reel_acid_volley_art import AcidVolleyPainter
from reel_rubble import draw_rubble, make_rubble
from reel_stone_veins import stone_layers, mineral_tint, stone_look
from reel_pool import MineralPool
from reel_cave_in import DUST as CAVE_DUST, WARNING as CAVE_WARNING
from reel_ore import draw_site, site_styles
from reel_hybrid import HERO_BURST_FRAMES, HERO_IMPACT_FRAMES, STAND_WAVE_FLASH, STAND_WAVE_FRINGE
from reel_siege_fx import (DefeatHistory, SPLAT_FRAMES, ORE_FLASH_FRAMES, fort_ripple,
                            capture_lock, capture_sweep, ground_splats, handoff_floor, ore_flash,
                            recent_stolen_forts, recent_transfers,
                            truce_forts, truce_rim_pulse)
from reel_hit_spray import HitSpray
from reel_timing import FPS
from reel_palette import PALETTES
from reel_race import CAPTURE_FLASH, DELIVERY_FLASH, HEIGHT, WIDTH
from reel_war_tunnel import CRACK_TICKS, DUST_TICKS
from reel_war import (HEAL_FLASH, HIT_FLASH, RALLY_FLASH,
                      SIEGE_SAVE_FLASH, SIEGE_WARNING, SPAWN_FLASH, WarAnt)

SIZE = 540, 960
CELL = SIZE[0] // WIDTH
FIELD = pg.Rect(0, 0, WIDTH * CELL, HEIGHT * CELL)
MIDDLE = 248
INK = (11, 16, 31)
PANEL = (18, 26, 45)
RIM = (50, 67, 98)
WHITE = (243, 246, 255)
MUTED = (152, 174, 205)
ORE = (102, 247, 174)
ORE_LIGHT = (226, 255, 208)
SEGMENTED_MIN_ZOOM = 1.8


def mix(a, b, amount):
    return tuple(round(x + (y - x) * amount) for x, y in zip(a, b))



def trail_colors(maps, teams, *, bright=False):
    """Convert each colony's scent field to a colored terrain overlay."""
    trails = np.zeros((WIDTH, HEIGHT, 3), dtype=np.float32)
    if not maps:
        return trails.astype(np.uint8)
    if bright:
        # Strengthen thin trails on phone screens and keep overlapping trails
        # in a colony color rather than washing them into a gray-white mix.
        fields = np.stack(maps)
        owners = fields.argmax(axis=0).T
        strength = np.clip((fields.max(axis=0).T - 3) / 152, 0, 1)
        colors = np.array([team.color for team in teams], dtype=np.float32)
        trails = colors[owners] * (.79 * np.sqrt(strength))[..., None]
    else:
        for grid, team in zip(maps, teams):
            strength = np.minimum(grid.T / 155, 1) * .49
            trails += strength[..., None] * np.array(team.color, dtype=np.float32)
    return np.minimum(trails, 255).astype(np.uint8)

@lru_cache(maxsize=None)
def font(size, face):
    families = {
        "heavy": ("lato/Lato-Heavy.ttf", "dejavusans"),
        "normal": ("lato/Lato-Regular.ttf", "dejavusans"),
        "mono": ("dejavu/DejaVuSansMono-Bold.ttf", "dejavusansmono"),
    }
    file, fallback = families[face]
    path = Path("/usr/share/fonts/truetype", file)
    if path.is_file():
        return pg.font.Font(str(path), size)
    return pg.font.SysFont(fallback, size, bold=face != "normal")


@lru_cache(maxsize=512)
def label(value, size, color, face):
    return font(size, face).render(str(value), True, color)


def text(s, value, x, y, size, color=WHITE, face="heavy", align="left"):
    img = label(value, size, color, face)
    if align == "center":
        x -= img.get_width() // 2
    elif align == "right":
        x -= img.get_width()
    s.blit(img, (x, y))


def panel(s, rect, stroke=RIM, bg=PANEL, radius=12):
    pg.draw.rect(s, bg, rect, border_radius=radius)
    pg.draw.rect(s, stroke, rect, width=1, border_radius=radius)


def gem(s, x, y, scale=2, color=ORE):
    def points(coords):
        return [(x + a * scale, y + b * scale) for a, b in coords]

    pg.draw.polygon(s, mix(INK, color, .65),
                    points([(-3, 0), (-3, -3), (0, -6), (3, -3), (3, 0), (0, 3)]))
    pg.draw.polygon(s, color, points([(-3, -3), (0, -6), (1, -2), (0, 3), (-1, 0)]))
    pg.draw.polygon(s, mix(color, WHITE, .65),
                    points([(-3, -3), (0, -6), (1, -2), (-1, -1)]))


def nest_icon(s, x, y, color, k=3):
    for row, (offset, length) in enumerate([(2, 5), (1, 7), (1, 7), (0, 9), (0, 9)]):
        pg.draw.rect(s, mix(INK, color, 1 - row * .10),
                     (x + offset * k, y + row * k, length * k, k))
    pg.draw.rect(s, INK, (x + 3 * k, y + 3 * k, 3 * k, 2 * k))
    pg.draw.rect(s, WHITE, (x + 3 * k, y + k, 2 * k, k))


def capture_flash(surface, mark, age, teams, *, marker_frames=CAPTURE_FLASH,
                  show_impact=True):
    """A quick contact spark, then a longer marker in the defeated ant's color."""
    ax, ay = (int(n * CELL) for n in mark.striker)
    x, y = (int(n * CELL) for n in mark.victim)
    ax, x = ax + FIELD.x, x + FIELD.x
    ay, y = ay + FIELD.y, y + FIELD.y
    victim = teams[mark.victim_team].color
    attacker = teams[mark.attacker_team].color
    if show_impact and age < 8:
        pg.draw.line(surface, INK, (ax, ay), (x, y), 7)
        pg.draw.line(surface, mix(attacker, WHITE, .55), (ax, ay), (x, y), 3)
        r = 9 + age
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pg.draw.line(surface, WHITE, (x + dx * r, y + dy * r),
                         (x + dx * (r + 4), y + dy * (r + 4)), 3)
    if age >= marker_frames:
        return
    fade = min(1, (marker_frames - age) / 12)
    ink = mix(INK, victim, fade)
    for dx, dy in ((1, 1), (1, -1)):
        a, b = (x - dx * 5, y - dy * 5), (x + dx * 5, y + dy * 5)
        pg.draw.line(surface, INK, a, b, 6)
        pg.draw.line(surface, ink, a, b, 3)


def strike_flash(surface, mark, age, teams):
    x, y = (int(n*CELL) for n in mark.contact)
    nx, ny = (int(n*CELL) for n in mark.displaced)
    dx, dy = nx-x, ny-y
    shine = mix(teams[mark.team].color, WHITE, .85 * (1-age/HIT_FLASH))
    if age < 5:
        pg.draw.line(surface, INK, (x, y), (nx, ny), 5)
        pg.draw.line(surface, shine, (x, y), (nx, ny), 2)
    # A short impact stroke travels across the first-contact point.
    length = max(1, (dx*dx + dy*dy)**.5)
    sx, sy = round(-dy/length * (3+age//2)), round(dx/length * (3+age//2))
    pg.draw.line(surface, shine, (x-sx, y-sy), (x+sx, y+sy), 2)


def heal_spark(surface, ant, heal_age):
    """Keep the brief healing cue without a persistent HP readout."""
    cx, cy = int(ant.x*CELL) + 16, int(ant.y*CELL) - 12
    mint = mix(INK, (174, 255, 214), 1 - heal_age/(HEAL_FLASH + 4))
    pg.draw.line(surface, mint, (cx-2, cy), (cx+2, cy), 2)
    pg.draw.line(surface, mint, (cx, cy-2), (cx, cy+2), 2)


def fort_mark(surface, fort, teams, tick, *, lock_age=None, carved_palette=None):
    cx, cy = (int(n*CELL) for n in fort.center)
    radius = round(fort.radius*CELL)
    circle = pg.Rect(cx-radius, cy-radius, radius*2, radius*2)
    neutral = (158, 174, 192)
    color = teams[fort.owner].color if fort.owner is not None else neutral
    live_sweep = (carved_palette is not None and fort.owner is not None and not fort.siege.contested
                  and fort.siege.owner is not None and fort.siege.ticks > 0)
    floor_weight = handoff_floor(lock_age) if lock_age is not None else .21
    pg.draw.circle(surface, mix(INK, color, floor_weight), (cx, cy), radius-2)
    pg.draw.circle(surface, INK, (cx, cy), radius+2, 6)
    if lock_age is not None:
        capture_lock(surface, circle, color, RIM, lock_age)
    else:
        pg.draw.circle(surface, mix(RIM, color, .65), (cx, cy), radius, 2)
    if carved_palette is not None:
        claimant = fort.siege.owner if not fort.siege.contested else None
        progress = fort.siege.ticks / fort.hold if claimant is not None else 0
        band_color = color if fort.owner is not None else mix(carved_palette.rock, neutral, .55)
        draw_carved_site(surface, (cx, cy), fort.home, carved_palette, CELL, band_color,
                         attacker=teams[claimant].color if claimant is not None else None,
                         progress=progress)
        if fort.owner is None:
            text(surface, "+4", cx, cy-7, 14, neutral, "mono", "center")
    elif fort.owner is None:
        text(surface, "+4", cx, cy-9, 18, neutral, "mono", "center")
    elif fort.home:
        pg.draw.rect(surface, mix(INK, color, .34), (cx-12, cy-12, 24, 24))
        pg.draw.rect(surface, color, (cx-12, cy-12, 24, 24), 1)
        nest_icon(surface, cx-9, cy-4, color, 3)
    else:
        pg.draw.line(surface, color, (cx-6, cy+8), (cx-6,cy-9), 2)
        pg.draw.polygon(surface, color, ((cx-5,cy-9), (cx+9,cy-9),
                                        (cx+4,cy-4), (cx+9,cy+1), (cx-5,cy+1)))
    age = tick - fort.spawned_at
    if not live_sweep and lock_age is None and 0 <= age < SPAWN_FLASH:
        pg.draw.circle(surface, mix(INK, color, 1-age/SPAWN_FLASH),
                       (cx, cy), 14 + age, 3 if fort.spawned_count > 1 else 2)
    saved = tick - fort.saved_at
    if 0 <= saved < SIEGE_SAVE_FLASH and lock_age is None and not live_sweep:
        # Briefly erase the charged ring, then let the defender's four
        # small fragments fade. Nothing obscures the ants or moves the camera.
        pg.draw.circle(surface, INK, (cx, cy), radius + 3, 9)
        distance = radius + 4 + saved // 2
        tint = mix(INK, color, 1 - saved/SIEGE_SAVE_FLASH)
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            start = (cx + round(dx * distance*.71), cy + round(dy * distance*.71))
            pg.draw.line(surface, tint, start, (start[0] + 3*dx, start[1] + 3*dy), 2)
    if fort.siege.contested:
        for part in range(4):
            offset = part * np.pi / 2
            pg.draw.arc(surface, neutral, circle, offset + .19, offset + .9, 3)
    elif fort.siege.owner is not None:
        attacker = teams[fort.siege.owner].color
        progress = fort.siege.ticks / fort.hold
        if live_sweep:
            capture_sweep(surface, circle, color, attacker, RIM, progress)
            return
        sweep = 2 * np.pi * progress
        if fort.owner is not None and fort.hold - fort.siege.ticks <= SIEGE_WARNING:
            phase = (SIEGE_WARNING - (fort.hold - fort.siege.ticks)) / SIEGE_WARNING
            weight = .32 + .50 * np.sin(np.pi * phase)**2
            glow = mix(attacker, WHITE, weight)
            pg.draw.arc(surface, mix(INK, attacker, .45), circle.inflate(10, 10),
                        np.pi/2, np.pi/2+sweep, 3)
            pg.draw.arc(surface, glow, circle, np.pi/2, np.pi/2+sweep, 6)
        else:
            pg.draw.arc(surface, attacker, circle, np.pi/2, np.pi/2+sweep, 4)


def tunnel_mark(surface, tunnel, tick):
    (ax, ay), (bx, by) = tunnel.mouths
    dx, dy = int(bx != ax), int(by != ay)
    # Center the crack across the middle of the two lanes.
    cx, cy = ((ax+bx+1+dy) * CELL/2, (ay+by+1+dx) * CELL/2)
    length = (abs(ax-bx) + abs(ay-by) - 1) * CELL
    if tunnel.opened_at is None:
        phase = min(1, (tick - tunnel.warned_at + 1) / CRACK_TICKS)
        glow = mix((169, 137, 101), (255, 232, 183), phase)
        points = [(cx + dx*along*length*phase + dy*side*phase,
                   cy + dy*along*length*phase + dx*side*phase)
                  for along, side in ((-.53, 0), (-.28, -4), (-.13, 5), (.12, -3),
                                      (.25, 5), (.53, -2))]
        pg.draw.lines(surface, INK, False, points, 6)
        pg.draw.lines(surface, glow, False, points, 3)
        if phase > .45:
            pg.draw.line(surface, glow, points[2], (points[2][0]+dy*8-dx*5,
                                                     points[2][1]+dx*8-dy*5), 2)
    else:
        age = tick - tunnel.opened_at
        if 0 <= age < DUST_TICKS:
            for j in range(13):
                angle = j*2.4
                spread = 3 + (j % 4 + 1) * age / 4
                offset = (j % 5 - 2) * length / 6
                x = round(cx + dx*offset + np.cos(angle)*spread)
                y = round(cy + dy*offset + np.sin(angle)*spread)
                shade = mix(INK, (236, 206, 154) if j % 3 else (197, 169, 129),
                            .77 * (1-age/DUST_TICKS))
                size = 3 if j % 3 == 0 else 2
                pg.draw.rect(surface, shade, (x, y, size, size))



def cave_in_bounds(event):
    return pg.Rect(min(x for x, _ in event.cells)*CELL, min(y for _, y in event.cells)*CELL,
                   (max(x for x, _ in event.cells)-min(x for x, _ in event.cells)+1)*CELL,
                   (max(y for _, y in event.cells)-min(y for _, y in event.cells)+1)*CELL)


def cave_shake(payoff, tick):
    """A short, decaying impact shake; never shake during the warning."""
    age = tick-payoff
    if not 0 <= age < 9:
        return 0, 0
    step = int(age)
    f = age-step

    def shake(i, axis):
        return (9-i)*.45 * (1 if i % axis else -1)

    return tuple(shake(step, axis)*(1-f) + shake(step+1, axis)*f
                 for axis in (2, 3))


def stand_ring(surface, fort, cave, age, team_color, *, visible=None):
    """One expanding ground ring conformed to the cave floor, behind the ants."""
    if not 0 <= age < STAND_WAVE_FLASH:
        return
    cx, cy = (round(v*CELL) for v in fort.center)
    progress = age/STAND_WAVE_FLASH
    # Start at the fort's edge, coincident with the actual displacement.
    radius = round((fort.radius+(STAND_WAVE_FRINGE+2.2) *
                    (1-(1-progress)**2))*CELL)
    color = mix(ORE_LIGHT, team_color, .45)
    edge = pg.Surface((2*radius+1, 2*radius+1), pg.SRCALPHA)
    pg.draw.circle(edge, (*color, round(235*(1-smoothstep(progress)))),
                   (radius, radius), radius, max(1, round(4-3*progress)))
    x, y = cx-radius, cy-radius
    bounds = edge.get_rect(topleft=(x, y)).clip(FIELD)
    if not bounds:
        return
    for ty in range(bounds.top//CELL, (bounds.bottom-1)//CELL+1):
        for tx in range(bounds.left//CELL, (bounds.right-1)//CELL+1):
            if cave[ty][tx] or (visible is not None and not visible(tx, ty)):
                continue
            cell = pg.Rect(tx*CELL, ty*CELL, CELL, CELL).clip(bounds)
            surface.blit(edge, cell, cell.move(-x, -y))


def rock_chunk(surface, x, y, r, light, dark):
    corners = ((x-r, y-r//3), (x-r//2, y-r), (x+r//3, y-r),
               (x+r, y-r//4), (x+r//2, y+r), (x-r//2, y+r//2))
    pg.draw.polygon(surface, dark, corners)
    pg.draw.lines(surface, light, False, corners[:4], max(1, r//4))


def _boulder(surface, box, palette, lift=0, squash=0):
    """Draw one faceted stone, its resting silhouette inside the collision tiles."""
    def xy(x,y):
        return (round(box.left + x*box.w),
                round(box.top + (y+(1.-y)*squash)*box.h - lift))

    def facet(color, points):
        pg.draw.polygon(surface,color,[xy(x,y) for x,y in points])

    silhouette = ((.03,.23),(.21,.035),(.62,.045),(.78,.11),(.97,.29),
                  (.98,.74),(.76,.98),(.26,.98),(.045,.77))
    outline = mix(palette.shadow,INK,.56)
    stone = mix(palette.rock,palette.edge,.28)
    facet(outline,silhouette)
    facet(stone,((.075,.25),(.23,.088),(.64,.094),(.80,.155),(.92,.31),
                 (.935,.69),(.735,.93),(.28,.92),(.095,.73)))
    facet(mix(stone,palette.edge,.74),((.075,.25),(.23,.088),(.64,.094),
                  (.80,.155),(.53,.25),(.29,.23),(.16,.40)))
    facet(mix(stone,palette.shadow,.60),((.80,.155),(.92,.31),(.935,.69),(.735,.93),
                  (.28,.92),(.095,.73),(.34,.78),(.63,.59),(.69,.37)))
    facet(mix(stone,palette.edge,.26),((.16,.40),(.29,.23),(.53,.25),(.69,.37),
                  (.63,.59),(.34,.78),(.24,.61)))
    pg.draw.lines(surface,mix(stone,palette.shadow,.45),False,
                  [xy(a,b) for a,b in ((.53,.26),(.44,.39),(.49,.48),(.35,.58))],2)
    pg.draw.line(surface,mix(stone,palette.edge,.51),xy(.12,.44),xy(.23,.63),2)


def _landed_boulder(surface, box, palette, age, visible):
    hop = round(max(0.,4.-abs(age-3.)*2))
    squash = max(0.,.09*(1.-age/3.))
    if visible is None:
        _boulder(surface,box,palette,hop,squash)
        return
    # The rock now draws after floor stains, which are already fog-clipped.
    # Clip the sprite to revealed tiles too, rather than revealing its edges.
    bounds = box.move(0,-hop).clip(surface.get_clip())
    if not bounds:
        return
    sprite = pg.Surface(box.size,pg.SRCALPHA)
    _boulder(sprite,sprite.get_rect(),palette,squash=squash)
    for ty in range(bounds.top//CELL,(bounds.bottom-1)//CELL+1):
        for tx in range(bounds.left//CELL,(bounds.right-1)//CELL+1):
            if visible(tx,ty):
                dest = bounds.clip((tx*CELL,ty*CELL,CELL,CELL))
                surface.blit(sprite,dest,dest.move(-box.left,hop-box.top))


def _boulder_warning(surface, box, palette, age):
    amber = (255,199,101)
    progress = max(0.,min(1.,age/CAVE_WARNING))
    shadow = pg.Surface(box.size,pg.SRCALPHA)
    pg.draw.ellipse(shadow,(*INK,round(35+160*progress**2)),shadow.get_rect().inflate(-4,-7))
    surface.blit(shadow,box)
    pg.draw.rect(surface,INK,box.inflate(10,10),3)
    pg.draw.rect(surface,amber,box.inflate(6,6),2)
    if age >= 6:
        falling = min(1.,(age-6)/(CAVE_WARNING-6))
        _boulder(surface,box,palette,round(box.h*1.65*(1.-falling**2)))


def _boulder_dust(surface, box, palette, age, visible):
    if not 0 <= age < 37:
        return
    cx,cy = box.center
    travel = 1.-max(0.,1.-age/32.)**2
    for j in range(43):
        # A golden-angle scatter avoids rows and repeating dust streaks.
        angle = j*2.39996323
        radius = .26 + ((j*19)%43)/43 * (.15+.86*travel)
        x = round(cx+cos(angle)*box.w*radius)
        y = round(cy+sin(angle)*box.h*radius*.86)
        if visible is not None and not visible(x//CELL,y//CELL):
            continue
        fade = (1.-age/37.) * (.55+(j%7)/15)
        color = mix(palette.rock,(247,216,177),fade)
        size = max(1,round((2+j%4)*(1.-age/43.)))
        pg.draw.rect(surface,color,(x,y,size,size if j%5 else size+1))


def _boulder_splash(surface, box, event, age, teams, visible):
    """Short, low sprays in the colors of the ants actually hit."""
    if not 0 <= age < 21 or not event.losses:
        return
    counts = {}
    for _, _, team, _ in event.losses:
        counts[team] = counts.get(team, 0) + 1
    clip = surface.get_clip()
    for team,count in sorted(counts.items()):
        pigment = teams[team].color
        for i in range(min(16, 9+count*2)):
            t = (age - (i % 4)*.55)/21.
            if not 0 <= t < 1:
                continue
            angle = i*2.39996323 + team*.79 + event.fell_at*.04
            dx,dy = cos(angle),sin(angle)
            side = max(abs(dx), abs(dy))
            travel = 1.-(1.-t)**2
            reach = .40 + .87*travel + (i%5)*(.033+.11*travel)
            x = round(box.centerx + dx/side*box.w*reach)
            y = round(box.centery + dy/side*box.h*reach)
            size = max(1, round((3+i%4)*(1.-.73*t)))
            if not clip.collidepoint(x,y):
                continue
            if visible is not None and not visible(x//CELL,y//CELL):
                continue
            fade = (1.-t)**.8
            color = mix(surface.get_at((x,y))[:3],pigment,.95*fade)
            tail = round(size*(.8+1.3*(1.-t)))
            pg.draw.line(surface,color,(x-round(dx*tail),y-round(dy*tail)),
                         (x,y),max(1,size//2))
            pg.draw.rect(surface,color,(x-size//2,y-size//2,size,max(1,size-1)))
            if size >= 4:
                pg.draw.rect(surface,mix(color,WHITE,.24*fade),(x,y-1,2,1))


def cave_in_mark(surface, event, tick, palette, *, event_lighting=False, dust_visible=None, settling_rubble=False):
    box = cave_in_bounds(event)
    cx, cy = box.center
    amber = (255, 199, 101)
    chalk = (255, 231, 186)
    boulder = getattr(event,"boulder",False)
    if boulder:
        if dust_visible is not None and not dust_visible(cx//CELL,cy//CELL):
            return
        if event.fell_at is None:
            _boulder_warning(surface,box,palette,tick-event.warned_at)
            return
        impact_age = max(0,tick-event.fell_at)
        _boulder_dust(surface,box,palette,impact_age,dust_visible)
        return
    if event.fell_at is None:
        age = tick-event.warned_at
        progress = min(1, age/CAVE_WARNING)
        halo = pg.Surface((box.w+22, box.h+22), pg.SRCALPHA)
        pg.draw.rect(halo, (*amber, 50+round(75*progress)), (11, 11, box.w, box.h))
        surface.blit(halo, (box.x-11, box.y-11))
        glow = mix(amber, chalk, progress)
        outline = box.inflate(8, 8)
        pg.draw.rect(surface, INK, outline.inflate(4, 4), 3)
        pg.draw.rect(surface, glow, outline, 2)
        # A few angular chips break off the ceiling and accelerate downward.
        # Each has one staggered fall, rather than looping sparkle streaks.
        for i in range(min(6, len(event.cells)+2)):
            delay = 2 + i*2
            t = (age-delay) / max(1, CAVE_WARNING-delay)
            if not 0 <= t <= 1:
                continue
            x = round(box.left + box.w*(i+1)/(min(6, len(event.cells)+2)+1)
                      + (i%3-1)*4*t)
            y = round(box.top-12 + (box.h*.80+12)*t*t)
            rock_chunk(surface, x, y, 2+i%3, glow, palette.shadow)
        return

    age = max(0, tick-event.fell_at)
    if age >= CAVE_DUST+FPS//2:
        return
    fade = 1-age/(CAVE_DUST+FPS//2)
    if age < 9:
        radius = 9+age*3
        pg.draw.circle(surface, mix(palette.floor, chalk, .92-age*.075),
                       (cx, cy), radius, 3 if age < 5 else 2)
    extra = max(0, len(event.cells)-8)
    spread = 1 + .06*extra
    dust_light = fall_light(age) if event_lighting else 0.
    for j in range(28 + 3*extra):
        # Pixel clumps burst outward and settle; keep the initial impact localized.
        travel = min(1, age/24)
        dx, dy = (j*13) % 39-19, (j*19) % 31-15
        xx = cx+round(dx*(.48+1.75*travel)*spread)
        yy = cy+round(dy*(.42+1.35*travel)*spread)
        size = max(1, round((3+j % 5)*fade))
        dust = mix(palette.rock, chalk, .75*fade)
        if dust_light and (dust_visible is None or dust_visible(xx//CELL, yy//CELL)):
            near = max(0., 1-hypot(xx-cx, yy-cy)/(CELL*12))
            dust = mix(dust, (255, 209, 142), .82*near*dust_light)
        pg.draw.rect(surface, dust, (xx, yy, size, size))
    if settling_rubble:
        return
    for i, (x, y) in enumerate(event.cells):
        r = 5+i % 3
        px, py = x*CELL+CELL//2, y*CELL+CELL//2
        # Drop the larger chunks down into the blocked tiles, with a short bounce.
        lift = max(0, 26-age*6) + (max(0, 9-abs(age-7)*3) if age >= 5 else 0)
        if age < 15:
            rock_chunk(surface, px, py-lift, r, mix(palette.edge, chalk, fade*.78), palette.shadow)


HERO_GOLD = (255, 213, 114)


def hero_burst(surface, position, age, team_color, *, arrival=False):
    if not 0 <= age < HERO_BURST_FRAMES:
        return
    x, y = (round(n*CELL) for n in position)
    progress = age / HERO_BURST_FRAMES
    fade = 1-progress
    if arrival:
        radius = round(9+34*(1-fade*fade))
        pg.draw.circle(surface, mix(INK, HERO_GOLD, fade), (x, y), radius, max(1, 4-int(age)//7))
        if age < 10:
            pg.draw.line(surface, mix(INK, WHITE, 1-age/10), (x, y-38), (x, y+14), 3)
    # Rectangular, staggered pixel fragments pull apart at the hero's
    # exact position instead of fading the unit out invisibly.
    for i in range(16 if arrival else 24):
        angle = i*2.399963
        radius = 5 + (18+(i*13)%24)*(1-fade*fade)
        px = round(x + np.cos(angle)*radius)
        py = round(y + np.sin(angle)*radius + (0 if arrival else 11*progress**2))
        ink = mix(INK, (HERO_GOLD, team_color, WHITE)[i%3], fade)
        size = max(1, round((2+i%4)*fade))
        pg.draw.rect(surface, ink, (px, py, size, size))


def hero_impact(surface, position, age, team_color):
    if not 0 <= age < HERO_IMPACT_FRAMES:
        return
    x, y = (round(n*CELL) for n in position)
    span = 6+age
    color = mix(INK, mix(HERO_GOLD, team_color, .32), 1-age/HERO_IMPACT_FRAMES)
    for dx, dy in ((-1,-1), (1,-1), (-1,1), (1,1)):
        pg.draw.line(surface, color, (x+dx*span, y+dy*span),
                     (x+dx*(span+5), y+dy*(span+5)), 3)

class Art:
    def __init__(self, race, seed, palette=PALETTES["classic"], *, truce_presentation=None, event_lighting=False, settling_rubble=False, discovery_fog=False, pool_sites=(), stone_veins=True, cave_depth=False,
                 hero_strike_ticks=None, hero_foot_dust=False, animate_hero_strikes=True, flood_wet_floor=False, flood_spray=False, directional_wakes=False, pond_ant_reflections=False, ore_pickup_art=False, ant_cave_lighting=False, light_shafts=False, large_light_shafts=False, cave_skylight=False, ceiling_skylight=False, shaft_count=None, shaft_temperature=None, ant_hats=None):
        self.ant_looks = (tuple(ant_look(team.name, hats=ant_hats) for team in race.teams)
                          if getattr(race,"ore_siege",False) else ())

        self.palette = palette
        self.hero_strike_ticks = hero_strike_ticks if animate_hero_strikes else None
        self.pond_ant_reflections = pond_ant_reflections
        self.hero_foot_dust = None
        if hero_foot_dust and hero_strike_ticks is not None:
            from reel_hero_dust import HeroFootDust
            self.hero_foot_dust = HeroFootDust(hero_strike_ticks)
        self.truce_presentation = truce_presentation
        self.flood_painter = FloodPainter(spray=flood_spray)
        self.flood_wet_floor = None
        if flood_wet_floor:
            from reel_flood_wet_floor import WetFloor
            self.flood_wet_floor = WetFloor()
        self.defeat_history = DefeatHistory()
        self.hit_spray = HitSpray(seed, CELL) if getattr(race,"ore_siege",False) else None
        self.terrain = pg.Surface(FIELD.size).convert()
        rng = random.Random(seed)
        self.ore_styles = site_styles(seed, race.food)
        self.ore_pickups = None
        if ore_pickup_art and getattr(race, "ore_siege", False):
            from reel_ore_pickup import OrePickups
            self.ore_pickups = OrePickups(race, self.ore_styles, CELL)
        self.seed = seed
        self.camera_shot = None
        self.camera_center = None
        self.camera_tick = None
        self.previous_camera_center = None
        self.tunnel_painted = False
        self.cave_in_painted = False
        self.settling_rubble = settling_rubble and getattr(race, "ore_siege", False)
        self.rubble = ()
        self.atmosphere = getattr(race, "ore_siege", False)
        self.cave_depth = self.atmosphere and cave_depth
        self.ant_cave_lighting = self.atmosphere and ant_cave_lighting
        self.contact_mask = (pg.Surface(FIELD.size).convert()
                             if self.cave_depth or self.ant_cave_lighting else None)
        self.event_light = EventLight(CELL) if self.atmosphere and event_lighting else None
        self.wall_tint = WALL_LIGHT.get(palette.name, palette.edge)
        self.light_shafts = None
        if self.atmosphere and (light_shafts or large_light_shafts or cave_skylight or ceiling_skylight or shaft_count):
            from reel_light_shafts import LightShafts
            homes = tuple(fort.center for fort in race.forts if fort.home)
            self.light_shafts = LightShafts(race.cave, seed, CELL, self.wall_tint, homes,
                                            broad=large_light_shafts, skylight=cave_skylight, ceiling=ceiling_skylight, count=shaft_count,
                                            temperature=shaft_temperature)
        self.bullet_ant_painter = BulletAntPainter()
        self.fire_trio_painter = FireTrioPainter()
        self.acid_volley_painter = AcidVolleyPainter()
        self.discovery_fog = (DiscoveryFog(race.cave, palette.shadow, FIELD.size)
                              if self.atmosphere and discovery_fog else None)
        self.motes = dust_sites(race, seed) if self.atmosphere else ()
        self.glints = glint_order(seed, race.food) if self.atmosphere else ()
        self.stone_look = stone_look(seed, palette.name) if self.atmosphere and stone_veins else None
        self.stone = (stone_layers(WIDTH, HEIGHT, seed, self.stone_look) if self.stone_look else ())
        war = race.layout == "war"
        for y, row in enumerate(race.cave):
            for x in range(len(row)):
                self._paint_tile(race.cave, x, y, rng, war)
        self.pools = tuple(MineralPool(site, palette, CELL, terrain=self.terrain, cave=race.cave,
                                      directional_wakes=directional_wakes)
                           for site in pool_sites)
        feature = getattr(race,"shelf_chamber",None)
        if feature is not None:
            # Tint the existing floor grain rather than paving the shelf
            # with a flat stripe. The normal cave shading draws its banks.
            for x, y in feature.narrow - feature.broad:
                self.terrain.fill((206, 206, 206), (x*CELL, y*CELL, CELL, CELL),
                                  special_flags=pg.BLEND_RGB_MULT)
        self.trail_grid = pg.Surface((WIDTH, HEIGHT)).convert()
        self.trail_pixels = pg.Surface(FIELD.size).convert()

    def _paint_tile(self, tiles, x, y, rng, war):
        tile = tiles[y][x]
        xx, yy = x * CELL, y * CELL
        palette = self.palette
        color = mix(palette.shadow, palette.rock if tile == 1 else palette.floor,
                    rng.uniform(.67, 1))
        if self.stone:
            color = mineral_tint(color, self.stone_look.pigment, self.stone[y][x], tile == 1)
        self.terrain.fill(color, (xx, yy, CELL, CELL))
        if tile == 1 and war:
            # A shallow lip keeps tunnel mouths readable at phone size.
            for dx, dy, edge in ((0, -1, (xx, yy, CELL, 2)),
                                 (0, 1, (xx, yy + CELL - 2, CELL, 2)),
                                 (-1, 0, (xx, yy, 2, CELL)),
                                 (1, 0, (xx + CELL - 2, yy, 2, CELL))):
                nx, ny = x + dx, y + dy
                if 0 <= nx < WIDTH and 0 <= ny < HEIGHT and not tiles[ny][nx]:
                    rim = mix(color, palette.edge, .34 if dy == 1 else .18)
                    self.terrain.fill(rim, edge)
                    if self.atmosphere:
                        light = wall_light_strength(self.seed, x, y)
                        if light > .12:
                            self.terrain.fill(mix(color, self.wall_tint, .19*light),
                                              (edge[0]-dx*2, edge[1]-dy*2, edge[2], edge[3]))
                            self.terrain.fill(mix(rim, self.wall_tint, .47*light), edge)
        elif tile == 1 and y and tiles[y-1][x] != 1:
            self.terrain.fill(mix(color, palette.edge, .19), (xx, yy, CELL, 1))
        if rng.random() < (.22 if tile == 1 else .10):
            self.terrain.fill(mix(color, palette.edge, rng.uniform(.08, .22)),
                              (xx + rng.randrange(6), yy + rng.randrange(7), 2, 1))
        if self.cave_depth:
            paint_depth_tile(self.terrain, tiles, x, y, CELL, palette.edge)

    def _repaint_terrain(self, race, cells):
        # Only update the changed tiles and the neighboring wall lips.
        region = {(x+dx, y+dy) for x, y in cells
                  for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))}
        for x, y in region:
            rng = random.Random(f"ant-arena/breach-art/{self.seed}/{x}/{y}")
            self._paint_tile(race.cave, x, y, rng, True)

    def _closeup_center(self, race, shot, motion_tick=None):
        if shot.kind == "ore-follow":
            return shot.center_at(race.tick if motion_tick is None else motion_tick)
        if self.camera_shot != shot:
            self.camera_shot = shot
            self.camera_center = shot.center
            self.previous_camera_center = shot.center
            self.camera_tick = None
        arrival = shot.beat if shot.beat is not None else shot.tick
        if (shot.kind == "hero-rises" and race.tick-arrival >= FPS//3
                and race.tick != self.camera_tick):
            if race.hero_exit is not None:
                target = race.hero_exit[2]
            elif race.hero_unit is not None:
                target = race.hero_unit.x, race.hero_unit.y
            else:
                target = shot.center
            self.previous_camera_center = self.camera_center
            self.camera_center = follow_center(self.camera_center, target)
            self.camera_tick = race.tick
        if motion_tick is not None:
            f = motion_tick-race.tick+1
            return tuple(a+(b-a)*f for a,b in zip(self.previous_camera_center, self.camera_center))
        return self.camera_center

    def _camera_view(self, race, closeup, show_deliveries, motion_tick=None):
        if not show_deliveries or closeup is None:
            return None
        tick = race.tick if motion_tick is None else max(closeup.tick, motion_tick)
        zoom = closeup.zoom_at(tick)
        if zoom is None or zoom <= 1:
            return None
        x, y = (coord*CELL for coord in self._closeup_center(race, closeup, motion_tick))
        width, height = (round(n/zoom) for n in FIELD.size)
        dx, dy = (cave_shake(closeup.payoff, tick)
                  if closeup.kind == "cave-in" and closeup.payoff is not None else (0, 0))
        return pg.Rect(round(x-width*.50+dx), round(y-height*.57+dy),
                       width, height).clamp(FIELD)

    def _siege_effects(self, s, race, collapse, fog, handoffs, visible=None):
        deaths = [(mark.tick, *mark.victim, mark.victim_team) for mark in race.capture_marks]
        fire=getattr(race,"fire_trio",None)
        burned=({(fire.fired_at,x,y,team) for x,y,team,_ in fire.losses}
                if fire is not None and fire.fired_at is not None else set())
        deaths.extend(mark for mark in race.noncombat_defeats if mark not in burned)
        rubble = ()
        if collapse and collapse.fell_at is not None:
            # The victims were on floor just before these tiles became rubble.
            rubble = frozenset(collapse.cells)
            if race.tick-collapse.fell_at < SPLAT_FRAMES:
                deaths.extend((collapse.fell_at, x, y, owner)
                              for x, y, owner, _ in collapse.losses)

        def splat_floor(x,y):
            return ((not race.cave[y][x] or (x,y) in rubble)
                    and (visible is None or visible(x,y)))

        marks = self.defeat_history.update(deaths, race.tick)
        ground_splats(s, marks, race.tick, race.teams, CELL, visible=splat_floor)
        for index, (when, team) in recent_transfers(race.taken, race.recruited, race.tick).items():
            fort = race.forts[index]
            if index not in handoffs and (fog is None or fog.fort_visible(fort, race.tick)):
                fort_ripple(s, fort, race.tick-when, race.teams[team].color, CELL)
        for fort, ally in truce_forts(race.forts, race.truce, race.truce_ended, race.tick,
                                     presentation=self.truce_presentation):
            start = race.truce.tick if self.truce_presentation is None else self.truce_presentation.start
            if fog is None or fog.fort_visible(fort, race.tick):
                truce_rim_pulse(s, fort, race.tick-start, race.teams[ally].color, CELL)
        for when, index, team, position in reversed(race.ore_flashes):
            if race.tick-when >= ORE_FLASH_FRAMES:
                break
            fort = race.forts[index]
            if fog is None or fog.fort_visible(fort, race.tick):
                ore_flash(s, position, fort.center, race.tick-when, race.teams[team].color, CELL)

    def cave(self, s, race, *, show_deliveries=True, lead_focus=None, closeup=None,
             terrain_visible=None, ant_poses=None, motion_tick=None, ant_facings=None):
        tunnel = race.tunnel if race.layout == "war" else None
        if tunnel and tunnel.opened_at is not None and not self.tunnel_painted:
            self._repaint_terrain(race, tunnel.rock)
            self.tunnel_painted = True
        collapse = getattr(race, "cave_in", None)
        view = self._camera_view(race, closeup, show_deliveries, motion_tick)
        art_tick = race.tick if motion_tick is None else motion_tick
        siege = getattr(race, "ore_siege", False)
        segmented = (siege and view is not None
                     and FIELD.width >= SEGMENTED_MIN_ZOOM * view.width)
        facings = (ant_facings or {}) if segmented else {}
        ore_follow = closeup if view is not None and closeup.kind=="ore-follow" else None
        subject = ore_follow.subject_at(race.tick) if ore_follow is not None else None
        if collapse and collapse.fell_at is not None and not self.cave_in_painted:
            self._repaint_terrain(race, collapse.cells)
            for i, (x, y) in enumerate(() if collapse.boulder else collapse.cells):
                px, py = x*CELL+CELL//2, y*CELL+CELL//2
                rock_chunk(self.terrain, px, py, 4, mix(self.palette.edge, (225, 184, 133), .4),
                           self.palette.shadow)
                if i % 2 == 0:
                    pg.draw.rect(self.terrain, self.palette.edge, (px+2, py+3, 2, 1))
            if self.settling_rubble and not collapse.boulder:
                self.rubble = make_rubble(race.cave, collapse.cells, self.seed, CELL)
            self.cave_in_painted = True
        fog = self.discovery_fog if show_deliveries else None
        if fog is not None:
            fog.update(race)
            supplied_mask = terrain_visible
            terrain_visible = (fog.tile_visible if supplied_mask is None else
                               lambda x, y: supplied_mask(x, y) and fog.tile_visible(x, y))
        sky = self.light_shafts if self.light_shafts is not None and self.light_shafts.skylight else None
        s.blit(self.terrain, FIELD)
        flood = getattr(race, "flash_flood", None)
        if self.flood_wet_floor is not None and flood is not None and show_deliveries:
            self.flood_wet_floor.draw(s,flood,art_tick,CELL,self.terrain,race.cave,terrain_visible)
        reflections = []
        if self.pond_ant_reflections and segmented and self.pools:
            wet = {point for pool in self.pools for point in pool.cells}
            for ant in race.ants:
                x,y = (ant_poses.get(ant,(ant.x,ant.y)) if ant_poses is not None else (ant.x,ant.y))
                if (int(x),int(y)) not in wet or not view.collidepoint(round(x*CELL),round(y*CELL)):
                    continue
                angle,moving=facings.get(id(ant),(ant.angle,False))
                stride=(int(art_tick*.5)+(ant.ready & 3))%4 if moving else -1
                role="hero" if ant.is_hero else "worker" if ant.worker else "warrior"
                sprite=layered_sprite(ant.colony["color"],role,direction_frame(angle),stride,
                                      look=self.ant_looks[ant.colony["id"]])
                reflections.append((x*CELL,y*CELL,sprite))
        for pool in self.pools:
            pool.draw(s, race, art_tick, animate=show_deliveries,
                      event_lighting=self.event_light is not None, visible=terrain_visible,
                      reflections=reflections)
        if self.light_shafts is not None and sky is None:
            self.light_shafts.draw(s, race.cave, terrain_visible)
        if self.event_light and show_deliveries:
            source = (None if collapse is None else
                      tuple(n/CELL for n in cave_in_bounds(collapse).center))
            self.event_light.draw(s, race, collapse, source, visible=terrain_visible)
        if tunnel:
            tunnel_mark(s, tunnel, race.tick)
        trails = trail_colors(race.maps, race.teams, bright=getattr(race, "ore_siege", False))
        pg.surfarray.blit_array(self.trail_grid, trails)
        pg.transform.scale(self.trail_grid, FIELD.size, self.trail_pixels)
        s.blit(self.trail_pixels, FIELD, special_flags=pg.BLEND_RGB_ADD)

        # Water in the fissure is visible under the workers rather than
        # disappearing under a bright overlaid pheromone ribbon.
        bridge = getattr(race, "living_bridge", None)
        if bridge and (bridge.closed_at is None or bridge.opened_at is not None):
            horizontal = bridge.gap.near[0] != bridge.gap.far[0]
            for gx,gy in bridge.gap.cells:
                if terrain_visible is not None and not terrain_visible(gx,gy):
                    continue
                px,py = gx*CELL,gy*CELL
                shade = mix(self.palette.shadow, (18,80,94), .77)
                s.fill(shade, (px,py,CELL,CELL))
                lips = ((px,py,CELL,1), (px,py+CELL-1,CELL,1)) if horizontal else (
                        (px,py,1,CELL), (px+CELL-1,py,1,CELL))
                for edge in lips:
                    s.fill(mix(shade,(96,172,178),.62), edge)
        if self.rubble and show_deliveries:
            draw_rubble(s, self.rubble, max(0, art_tick-collapse.fell_at), self.palette, CELL,
                        lit=self.event_light is not None, visible=terrain_visible)
        if self.motes and show_deliveries:
            draw_dust(s, race, trails, self.motes, CELL, self.wall_tint)
        if fog is not None:
            fog.draw(s, FIELD.topleft, race)
        if show_deliveries and getattr(race, "bullet_ant", None) is not None:
            self.bullet_ant_painter.ground(s, race, art_tick, CELL, visible=terrain_visible,
                                          view=view, pools=self.pools)
        if show_deliveries and getattr(race, "fire_trio", None) is not None:
            self.fire_trio_painter.ground(s, race, art_tick, CELL, visible=terrain_visible,
                                          view=view, pools=self.pools)
        if show_deliveries and getattr(race, "acid_volley", None) is not None:
            self.acid_volley_painter.ground(s, race, art_tick, CELL, visible=terrain_visible,
                                            view=view, pools=self.pools)
        glint, age = active_glint(self.glints, race.tick) if show_deliveries else (None, 0)
        for index, deposit in enumerate(race.food):
            if fog is not None and index not in fog.discovered_ore:
                continue
            position = deposit["position"]
            x, y = position
            half_size = deposit["size"] * CELL // 2
            center = FIELD.x + x * CELL + half_size, FIELD.y + y * CELL + half_size
            draw_site(s, deposit, center, CELL, self.ore_styles[position],
                      glint_age=age if position == glint else None)
        if segmented and self.ore_pickups is not None:
            self.ore_pickups.draw(s, art_tick, view, terrain_visible)

        war = race.layout == "war"
        handoffs = (recent_stolen_forts(race.taken, race.tick)
                    if siege and show_deliveries else {})
        if war:
            for index, fort in enumerate(race.forts):
                if fog is None or fog.fort_visible(fort, race.tick):
                    if fort.ruined:
                        trap_ruin(s, tuple(round(v*CELL) for v in fort.center), fort.radius*CELL, self.palette)
                        continue
                    change = handoffs.get(index)
                    lock_age = (max(0, art_tick-change[0])
                                if change and change[1] == fort.owner else None)
                    fort_mark(s, fort, race.teams, race.tick,
                              lock_age=lock_age, carved_palette=self.palette if siege else None)
            for tick, index, team, _, _ in getattr(race, "stand_waves", ()):
                stand_ring(s, race.forts[index], race.cave, max(0, art_tick-tick),
                           race.teams[team].color, visible=terrain_visible)
            for rally in race.rallies:
                age = race.tick - rally.tick
                if 0 <= age < RALLY_FLASH:
                    fort = race.forts[rally.fort]
                    center = tuple(int(n*CELL) for n in fort.center)
                    radius = round(fort.radius*CELL) + 4 + age//2
                    color = mix(INK, race.teams[rally.team].color, 1-age/RALLY_FLASH)
                    pg.draw.circle(s, color, center, radius, 3)
        active = set(race.leaders()) if not war and any(race.scores) else set()
        for nest in (() if war else race.nests):
            i = nest["id"]
            x, y = nest["position"]
            x, y = FIELD.x + x * CELL, FIELD.y + y * CELL
            color = nest["color"]
            size = nest["size"] * CELL
            deliveries, age = race.delivery_flash(i) if show_deliveries else (0, 0)
            pg.draw.rect(s, mix(INK, color, .30), (x - 2, y - 2, size + 4, size + 4))
            pg.draw.rect(s, color, (x - 2, y - 2, size + 4, size + 4), 3 if i in active else 1)
            if race.population(i) > 0:
                nest_icon(s, x + 2, y + 7, color, 3)
            else:
                pg.draw.line(s, color, (x + 7, y + 7), (x + size - 7, y + size - 7), 3)
                pg.draw.line(s, color, (x + size - 7, y + 7), (x + 7, y + size - 7), 3)
            if lead_focus is not None and lead_focus[0] == i:
                fade = lead_focus[1]
                start, end = (x - 7, y - 7), (x + size + 7, y + size + 7)
                ink = mix(color, WHITE, fade)
                for ax, dx in ((start[0], 1), (end[0], -1)):
                    for ay, dy in ((start[1], 1), (end[1], -1)):
                        pg.draw.line(s, ink, (ax, ay), (ax + dx * 9, ay), 2)
                        pg.draw.line(s, ink, (ax, ay), (ax, ay + dy * 9), 2)
            if deliveries:
                span = 3 + age // 2
                strength = 1 - age / DELIVERY_FLASH
                pg.draw.rect(s, mix(RIM, color, strength),
                             (x - span, y - span, size + 2 * span, size + 2 * span), 2)

        old_clip = s.get_clip()
        s.set_clip(FIELD)
        # Ground effects belong beneath every living unit.
        if show_deliveries:
            if siege:
                self._siege_effects(s, race, collapse, fog, handoffs, terrain_visible)
                if self.hit_spray is not None:
                    self.hit_spray.observe(race)
                    self.hit_spray.draw(s, race.cave, art_tick, visible=terrain_visible, view=view)
            else:
                for mark in race.capture_marks:
                    capture_flash(s, mark, race.tick - mark.tick, race.teams)
        if collapse and collapse.boulder and collapse.fell_at is not None:
            box = cave_in_bounds(collapse)
            if terrain_visible is None or terrain_visible(box.centerx//CELL,box.centery//CELL):
                age = max(0,art_tick-collapse.fell_at)
                if show_deliveries:
                    _boulder_splash(s,box,collapse,age,race.teams,terrain_visible)
                # Ground stains and the new spray both sit behind the rock
                # during the bounce and after it settles.
                _landed_boulder(s,box,self.palette,age,terrain_visible)
        if getattr(race, "ore_siege", False):
            for tick, owner, position in reversed(race.hero_impacts):
                if race.tick-tick >= HERO_IMPACT_FRAMES:
                    break
                hero_impact(s, position, max(0, art_tick-tick), race.teams[owner].color)
        if show_deliveries:
            for event in reversed(getattr(race, "trapped_nests", ())):
                age = art_tick-event.tick
                if age >= BLAST_FRAMES:
                    break
                fort = race.forts[event.site]
                trap_blast(s, tuple(round(v*CELL) for v in fort.center), fort.radius*CELL,
                           age, event.site, event.tick, cell=CELL, visible=terrain_visible,
                           floor=lambda x,y: not race.cave[y][x])
        # The crest can visibly wash over a fort decal; ants still draw above it.
        if flood is not None and show_deliveries:
            self.flood_painter.draw(s,flood,art_tick,CELL,self.terrain,race.cave,terrain_visible)
        invader = getattr(race, "invader", None)
        show_invader = invader is not None and show_deliveries and invader.start <= art_tick < invader.end
        if show_invader and race.invader_kind == "acid":
            race.invader_rules.draw(s, race, invader, CELL, art_tick, layer="floor")
        if segmented and self.hero_foot_dust is not None:
            self.hero_foot_dust.draw(s,race,art_tick,CELL,self.palette,terrain_visible)
        if segmented and self.contact_mask is not None:
            def contact_positions():
                # The same interpolated poses as the ants, so the shadows don't skate.
                for ant in race.ants:
                    ax, ay = (ant_poses.get(ant, (ant.x, ant.y)) if ant_poses is not None
                              else (ant.x, ant.y))
                    if view.collidepoint(int(ax*CELL), int(ay*CELL)):
                        yield int(ax*CELL), int(ay*CELL), getattr(ant, "is_hero", False)

            paint_contacts(s, self.contact_mask, race.cave, contact_positions(), CELL,
                           visible=terrain_visible, subtle=not self.cave_depth)
        def ant_cave_light(x, y):
            if (not self.ant_cave_lighting or
                    (terrain_visible is not None and not terrain_visible(x//CELL, y//CELL))):
                return None
            # Follow the same broad seeded pockets that light the cave walls.
            level = min(8, round(10*max(0., wall_light_strength(self.seed, x/CELL-.5, y/CELL-.5)-.10)))
            return (self.wall_tint, level) if level else None

        # All units use simplified silhouettes in wide shots. Draw the Hero
        # above the crowd in both views so it stays recognizable.
        heroes = []
        crew = set()
        if bridge and bridge.active:
            crew = set(bridge.crew).intersection(race.ants)
            pigment = race.teams[bridge.team].color
            a,b = [tuple(round((v+.5)*CELL) for v in cell)
                   for cell in (bridge.gap.near,bridge.gap.far)]
            if fog is None or any(fog.tile_visible(*cell) for cell in bridge.gap.cells):
                pg.draw.line(s, INK, a,b,6)
                pg.draw.line(s, mix(pigment, self.palette.shadow,.30), a,b,3)
            for index, ant in enumerate(bridge.crew):
                if ant not in crew or (fog is not None and not fog.tile_visible(int(ant.x),int(ant.y))):
                    continue
                x,y = int(ant.x*CELL), int(ant.y*CELL)
                if segmented:
                    # Laid crosswise with alternating heads, so the stationary
                    # linked workers read differently from moving traffic.
                    heading = bridge.gap.direction+pi/2+pi*(index%2)
                    paint_layered(s,x,y,mix(pigment,(230,247,221),.28),"worker",
                                  heading,art_tick,moving=False,cave_light=ant_cave_light(x,y),
                                  look=self.ant_looks[ant.colony["id"]])
                else:
                    pg.draw.circle(s, pigment, (x,y), 3)
        for ant in race.ants:
            if ant in crew:
                continue
            ax, ay = (ant_poses.get(ant, (ant.x, ant.y)) if ant_poses is not None
                      else (ant.x, ant.y))
            x, y = FIELD.x + int(ax*CELL), FIELD.y + int(ay*CELL)
            color = ant.colony["color"]
            if isinstance(ant, WarAnt) and ant.is_hero:
                heroes.append((x, y, ant))
                continue
            if segmented:
                draw_segmented_ant(s, x, y, ant, art_tick,
                                   motion=facings.get(id(ant), (ant.angle, False)),
                                   cave_light=ant_cave_light(x,y), look=self.ant_looks[ant.colony["id"]])
                if not ant.worker and 0 < ant.surge_until and race.tick <= ant.surge_until:
                    pg.draw.circle(s, ORE_LIGHT, (x, y), 2)
            elif isinstance(ant, SoldierAnt) or (isinstance(ant, WarAnt) and not ant.worker and (siege or not ant.guard)):
                pg.draw.polygon(s, INK, ((x, y-7), (x+7, y), (x, y+7), (x-7, y)))
                pg.draw.polygon(s, color, ((x, y-5), (x+5, y), (x, y+5), (x-5, y)))
                if isinstance(ant, WarAnt) and 0 < ant.surge_until and race.tick <= ant.surge_until:
                    pg.draw.circle(s, ORE_LIGHT, (x, y), 2)
            else:
                pg.draw.circle(s, INK, (x, y), 5)
                pg.draw.circle(s, color, (x, y), 4)
            followed = (subject is not None and ant.colony["id"]==ore_follow.team
                        and ant.worker==(race.tick < ore_follow.payoff)
                        and (ant.x,ant.y)==subject)
            if isinstance(ant, WarAnt) and ant.worker and ant.cargo:
                custom_shard = (followed and self.ore_pickups is not None
                                and self.ore_pickups.draw_carried(
                                    s, ant, x, y, facings.get(id(ant),(ant.angle,False))[0],
                                    art_tick, terrain_visible))
                if followed and not custom_shard:
                    # A bright piece of ore carried in the mandibles, not a HUD badge.
                    angle = facings.get(id(ant),(ant.angle,False))[0]
                    ox,oy = x+round(8*cos(angle)),y+round(8*sin(angle))-2
                    pg.draw.polygon(s, INK,((ox-5,oy),(ox,oy-5),(ox+5,oy),(ox,oy+5)))
                    pg.draw.polygon(s, ORE_LIGHT,((ox-3,oy),(ox,oy-4),(ox+3,oy),(ox,oy+3)))
                    pg.draw.line(s, (255,255,233),(ox,oy-2),(ox+1,oy-1))
                elif not custom_shard:
                    pg.draw.circle(s, ORE_LIGHT, (x, y), 2)
            elif followed:
                # Brief ground-level footfall dust singles out the actual newborn.
                age = art_tick-ore_follow.payoff
                if 0 <= age < 13:
                    radius = 5+age*.48
                    for i in range(5):
                        a = i*2*pi/5+.30
                        px,py = x+round(radius*cos(a)),y+round(radius*sin(a)*.64)
                        pg.draw.rect(s, mix(color,ORE_LIGHT,.72*(1-age/13)),(px,py,2,2))
            if isinstance(ant, WorkerAnt) and ant.has_resource:
                if lead_focus is not None and lead_focus[0] == ant.colony["id"]:
                    pg.draw.circle(s, mix(color, ORE_LIGHT, lead_focus[1]), (x, y), 7, 1)
                pg.draw.circle(s, ORE_LIGHT, (x, y), 2)
        if show_invader:
            if race.invader_kind == "acid":
                race.invader_rules.draw(s, race, invader, CELL, art_tick, layer="actors", facings=facings if segmented else None)
            else:
                race.invader_rules.draw(s, race, invader, CELL, art_tick, facings=facings if segmented else None)
        def hero_health(x, y, hero):
            bar_y = y - (19 if segmented else 16)
            pg.draw.rect(s, INK, (x-11, bar_y, 22, 4))
            pg.draw.rect(s, ORE_LIGHT, (x-10, bar_y+1, round(20*hero.hp/hero.max_hp), 2))

        for x, y, hero in heroes:
            if segmented:
                impacts = getattr(race, "hero_impacts", ())
                strike = impacts[-1][0] if impacts else None
                action = (None if self.hero_strike_ticks is None
                          else hero_action(art_tick, self.hero_strike_ticks))
                draw_hero_ant(s, x, y, hero, race.tick, pose_tick=art_tick, strike=strike,
                              action=action,
                              motion=facings.get(id(hero), (hero.angle, False)),
                              cave_light=ant_cave_light(x,y), look=self.ant_looks[hero.colony["id"]])
            else:
                for radius, color in ((12, INK), (10, ORE_LIGHT), (7, hero.colony["color"])):
                    pg.draw.polygon(s, color, ((x, y-radius), (x+radius, y),
                                               (x, y+radius), (x-radius, y)))
            if sky is None:
                hero_health(x,y,hero)
        if getattr(race, "ore_siege", False):
            if race.hero_arrival:
                tick, owner, site, _, _ = race.hero_arrival
                hero_burst(s, race.forts[site].center, max(0, art_tick-tick),
                           race.teams[owner].color, arrival=True)
            if race.hero_exit:
                tick, owner, position = race.hero_exit
                hero_burst(s, position, max(0, art_tick-tick), race.teams[owner].color)
        if show_deliveries:
            if war:
                if not siege:
                    for mark in race.hit_marks:
                        strike_flash(s, mark, race.tick - mark.tick, race.teams)
                for ant in race.ants:
                    if ant.is_hero:
                        continue
                    heal_age = race.tick - ant.healed_at
                    if heal_age < HEAL_FLASH:
                        heal_spark(s, ant, heal_age)
        for nest in race.nests if show_deliveries and not war else ():
            deliveries, age = race.delivery_flash(nest["id"])
            if deliveries:
                x, y = nest["position"]
                x = min(476, max(33, x * CELL + 15))
                y = FIELD.y + max(4, y * CELL - 30 - age // 2)
                color = nest["color"]
                panel(s, (x - 24, y, 48, 29), color, INK, radius=6)
                text(s, f"+{deliveries}", x, y + 2, 20, WHITE, "mono", "center")
        if collapse:
            event_start = collapse.fell_at if collapse.fell_at is not None else collapse.warned_at
            cave_in_mark(s, collapse, max(event_start, art_tick), self.palette,
                         event_lighting=self.event_light is not None and show_deliveries,
                         dust_visible=terrain_visible, settling_rubble=self.settling_rubble)
        if show_deliveries and getattr(race, "bullet_ant", None) is not None:
            self.bullet_ant_painter.air(s, race, art_tick, CELL, visible=terrain_visible,
                                        view=view, looks=self.ant_looks)
        if show_deliveries and getattr(race, "fire_trio", None) is not None:
            self.fire_trio_painter.air(s, race, art_tick, CELL, visible=terrain_visible,
                                      view=view, looks=self.ant_looks)
        if show_deliveries and getattr(race, "acid_volley", None) is not None:
            self.acid_volley_painter.air(s, race, art_tick, CELL, visible=terrain_visible,
                                        view=view, looks=self.ant_looks)
        if sky is not None:
            # Light all world layers once, in cave coordinates, before the zoom.
            sky.draw(s, race.cave, terrain_visible, fog=fog,
                     tick=art_tick if show_deliveries else None)
            for x, y, hero in heroes:
                hero_health(x,y,hero)
        s.set_clip(old_clip)
        if view is not None:
            enlarged = pg.transform.scale(s.subsurface(view), FIELD.size)
            s.blit(enlarged, FIELD)
