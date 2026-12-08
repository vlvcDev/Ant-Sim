"""Arcade-style opening, score strip and result stamp for Ant Arena."""

import math
from functools import lru_cache
from pathlib import Path

import pygame as p

from reel_art import CELL, FIELD, ORE, nest_icon

INK = (7, 12, 24)
PAPER = (255, 243, 211)
LATO = Path("/usr/share/fonts/truetype/lato")


@lru_cache(maxsize=64)
def display_font(style, size):
    path = LATO / f"Lato-{style}.ttf"
    if path.is_file():
        return p.font.Font(str(path), size)
    return p.font.SysFont("dejavusans", size, bold=style != "Regular")


ATLAS={
 'A':(14,17,17,31,17,17,17),'C':(15,16,16,16,16,16,15),
 'E':(31,16,16,30,16,16,31),'I':(31,4,4,4,4,4,31),
 'K':(17,18,20,24,20,18,17),'L':(16,16,16,16,16,16,31),
 'O':(14,17,17,17,17,17,14),'P':(30,17,17,30,16,16,16),
 'R':(30,17,17,30,20,18,17),'T':(31,4,4,4,4,4,4),
 'V':(17,17,17,17,17,10,4),'Y':(17,17,10,4,4,4,4),
 'G':(15,16,16,19,17,17,15),'D':(30,17,17,17,17,17,30),
 'N':(17,25,25,21,19,19,17),'S':(15,16,16,14,1,1,30),
 'W':(17,17,17,21,21,27,17),'B':(30,17,17,30,17,17,30),
 'F':(31,16,16,30,16,16,16),'H':(17,17,17,31,17,17,17),
 'M':(17,27,21,17,17,17,17),'U':(17,17,17,17,17,17,14),
}

def rect(s,c,b):p.draw.rect(s,c,b)
def line(s,c,a,b,w=2):p.draw.line(s,c,a,b,w)
@lru_cache(maxsize=1024)
def glyph(string, size, color, style):
    return display_font(style, size).render(string, True, color)


def txt(s, string, x, y, size, c=PAPER, style='Heavy', align='left', max_width=None):
    a = glyph(string, size, c, style)
    while max_width is not None and a.get_width() > max_width and size > 12:
        size -= 1
        a = glyph(string, size, c, style)
    if align=='right':x-=a.get_width()
    elif align=='center':x-=a.get_width()//2
    s.blit(a,(x,y))

def bitmap(s,string,x,y,k,c=PAPER):
    for gx,char in enumerate(string):
        if char==' ':
            continue
        for gy,bits in enumerate(ATLAS[char]):
            for dx in range(5):
                if bits & (16>>dx):
                    rect(s,INK,(x+(gx*6+dx)*k+4,y+gy*k+5,k,k))
                    rect(s,c,(x+(gx*6+dx)*k,y+gy*k,k,k))

def shade(s,weights):
    a=p.Surface(s.get_size(),p.SRCALPHA)
    for y in range(s.get_height()):
        opacity=max(0,min(255,int(weights(y))))
        if opacity:
            a.fill((*INK,opacity),(0,y,s.get_width(),1))
    s.blit(a,(0,0))

def ticket(s,x,y,w,h,c,fill=INK):
    # Stepped ends from the cave's pixel grid, not a generic pill.
    poly=[(x+6,y),(x+w,y),(x+w,y+h-6),(x+w-6,y+h),(x,y+h),(x,y+6)]
    p.draw.polygon(s,fill,poly)
    p.draw.polygon(s,c,poly,2)

@lru_cache(maxsize=80)
def ant_portrait(index, c):
    spr = p.Surface((46, 48), p.SRCALPHA)
    mid = tuple(int(v*.7) for v in c)
    dark = tuple(int(v*.48) for v in c)
    lit = tuple(int(v+(255-v)*.55) for v in c)

    def mirror(path):
        return [(46-x, y) for x, y in path]

    def limb(path, width, ink):
        p.draw.lines(spr, INK, False, path, width + 2)
        p.draw.lines(spr, ink, False, path, width)
        if width > 1:
            p.draw.lines(spr, c, False, path, 1)

    # Antennae are narrow and point forward. Three leg pairs fan out
    # from the thorax, well behind the antennae and ahead of the waist.
    feeler = [(21,11),(19,6),(16,5),(16,2)]
    if index == 0:
        feeler = [(21,11),(19,4),(16,3),(15,0)]
    for path in (feeler, mirror(feeler)):
        limb(path, 1, lit)

    legs = (
        [(20,22),(14,18),(10,17),(6,13)],
        [(20,25),(12,24),(6,25),(2,24)],
        [(20,27),(13,30),(10,36),(5,40)],
    )
    for path in legs:
        limb(mirror(path), 2, dark)
        limb(path, 2, mid)

    # Abdomen profiles are deliberately narrower than the head.
    bellies = [
        [(22,33),(24,33),(27,37),(27,41),(24,46),(22,46),(19,42),(19,37)],
        [(22,33),(24,33),(28,37),(27,42),(24,45),(22,45),(19,42),(18,37)],
        [(21,33),(25,33),(28,36),(28,41),(25,45),(21,45),(18,41),(18,36)],
        [(22,33),(24,33),(25,35),(28,38),(25,40),(26,42),(23,46),(20,42),(21,40),(18,38),(21,35)],
    ]
    thorax = [(21,19),(25,19),(27,23),(26,27),(24,30),(22,30),(20,27),(19,23)]
    head = [(20,9),(26,9),(30,12),(30,16),(27,19),(19,19),(16,16),(16,12)]
    if index == 1:
        head = [(18,9),(28,9),(32,12),(31,16),(28,19),(18,19),(15,16),(14,12)]

    def segment(points, color):
        p.draw.polygon(spr, INK, points, 3)
        p.draw.polygon(spr, color, points)
        p.draw.polygon(spr, INK, points, 1)

    segment(bellies[index], mid)
    # The petiole is visibly pinched between separate thorax and abdomen.
    rect(spr, INK, (21,28,5,7))
    rect(spr, c, (22,30,3,2))
    rect(spr, mid, (23,32,1,2))
    segment(thorax, mid)
    segment(head, c)
    line(spr, lit, (21,11),(25,11),1)
    line(spr, c, (22,22),(24,22),1)
    for x in (18,27):
        rect(spr, INK, (x,14,2,2))

    if index == 0:
        line(spr, lit, (22,36),(22,41),1)
    elif index == 1:
        jaw = [(20,13),(16,10),(15,6),(17,4),(19,6),(17,7),(21,10)]
        for path in (jaw, mirror(jaw)):
            segment(path, c)
        line(spr, lit, (21,37),(25,36),1)
    elif index == 2:
        line(spr, lit, (20,36),(26,36),1)
        line(spr, c, (20,39),(26,39),2)
    else:
        p.draw.polygon(spr, lit, [(23,35),(25,38),(23,41),(21,38)])
    return p.transform.scale(spr, (168,175))


class ReelUI:
    def __init__(self):
        self.open_background = None
        self.top_scrim = p.Surface((FIELD.width, 230), p.SRCALPHA)
        for y in range(self.top_scrim.get_height()):
            self.top_scrim.fill((*INK, max(0, 230 - max(0, y - 175) * 4)),
                                (0, y, FIELD.width, 1))

    def opening(self, s, race, seconds):
        if self.open_background is None:
            self.open_background = p.transform.smoothscale(
                p.transform.smoothscale(s, (32, 57)), s.get_size())
            shade(self.open_background, lambda y: 38 + 58 * max(0, 1 - abs(y-203)/268))
        s.blit(self.open_background, (0, 0))
        line(s, PAPER, (36, 105), (91, 105), 4)
        mode = {"scatter": "Scatter Run", "pockets": "Rich Pockets", "motherlode": "Motherlode"}
        txt(s, f"Ant Arena / {mode[race.layout]}", 105, 89, 25, max_width=365)
        bitmap(s, "PICK A", 36, 140, 10)
        bitmap(s, "COLOR", 36, 219, 12)
        txt(s, "Most ore home wins.", 36, 315, 24)
        for i, team in enumerate(race.teams):
            cx = 144 + (i % 2) * 211
            top = 345 + (i // 2) * 211
            s.blit(ant_portrait(i, team.color), (cx-84, top))
            txt(s, team.name, cx, top+180, 23, team.color, align="center", max_width=206)
        ticket(s, 36, 804, 150, 46, PAPER)
        txt(s, f"Starts in {seconds}", 49, 810, 26, max_width=128)

    def hud(self, s, race, elapsed, seconds):
        s.blit(self.top_scrim, (0, 0))
        leaders = race.leaders() if any(race.scores) else ()
        if len(leaders) == 1:
            team = race.teams[leaders[0]]
            name, color = f"{team.callsign} leads by {race.lead_margin()}", team.color
        elif leaders:
            name, color = f"{len(leaders)}-way tie for first", ORE
        else:
            name, color = "Ant Arena", PAPER
        txt(s, name, 30, 64, 32, color, style="Black", max_width=365)
        txt(s, f"{math.ceil(max(0, seconds-elapsed))}s", 472, 67, 27, align="right")
        line(s, (71, 88, 114), (30, 109), (472, 109))
        for i, (team, score) in enumerate(zip(race.teams, race.scores)):
            x = 30+i*112
            nest_icon(s, x+1, 124, team.color, 2)
            txt(s, team.callsign, x+24, 119, 17, team.color, max_width=84)
            txt(s, str(score), x, 138, 42, style="Black")
            alive = race.population(i)
            if alive:
                tint = PAPER if race.recent_loss(i) else (160, 179, 202)
                txt(s, f"{alive} alive", x, 184, 18, tint, style="Heavy")
            else:
                txt(s, "OUT", x, 184, 18, team.color, style="Black")
            if i in leaders:
                line(s, team.color, (x, 214), (x+103, 214), 4)

    def result(self, s, race):
        leaders = race.leaders()
        winner = race.teams[leaders[0]] if len(leaders) == 1 else None
        color = winner.color if winner else ORE
        ranking = sorted(range(len(race.teams)), key=lambda i: (-race.scores[i], i))
        shade(s, lambda y: max(18, 180 - abs(y-384)*.28))
        line(s, color, (32, 188), (75, 188), 4)
        txt(s, "Race over", 86, 173, 24)
        if winner:
            bitmap(s, winner.callsign.upper(), 32, 219, 10, color)
            bitmap(s, "WINS", 32, 306, 12)
            txt(s, winner.name, 32, 396, 23, color, max_width=432)
            txt(s, str(race.scores[leaders[0]]), 28, 416, 72, color, style="Black")
            txt(s, "ore delivered", 174, 449, 28)
            txt(s, f"{race.lead_margin()} clear of {race.teams[ranking[1]].callsign}", 32, 509, 27)
            slots = ranking[1:]
        else:
            bitmap(s, "TIE GAME", 32, 219, 9, color)
            txt(s, " / ".join(race.teams[i].callsign for i in leaders),
                32, 304, 27, color, max_width=435)
            txt(s, f"{race.scores[leaders[0]]} ore delivered each", 32, 354, 31)
            slots = ranking
        line(s, (126, 142, 173), (32, 552), (465, 552))
        stride = 110 if len(slots) == 4 else 148
        for j, i in enumerate(slots):
            team = race.teams[i]
            start = 32+j*stride
            nest_icon(s, start, 576, team.color, 2)
            txt(s, team.callsign, start+25, 568, 21, team.color, max_width=stride-28)
            txt(s, str(race.scores[i]), start, 592, 34)
        for i in leaders:
            nx, ny = race.nests[i]["position"]
            nx, ny = nx*CELL+15, ny*CELL+15
            for ox, oy, dx, dy in [(-24, -24, 1, 1), (24, -24, -1, 1),
                                   (-24, 24, 1, -1), (24, 24, -1, -1)]:
                bx, by = nx+ox, ny+oy
                line(s, race.teams[i].color, (bx, by), (bx+10*dx, by), 3)
                line(s, race.teams[i].color, (bx, by), (bx, by+10*dy), 3)
