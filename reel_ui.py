"""Arcade-style opening, score strip and result stamp for Ant Arena."""

import math
from functools import lru_cache
from pathlib import Path

import pygame as p

from reel_art import CELL, FIELD, ORE, nest_icon
from reel_event_cues import TRUCE_LABEL_FRAMES
from reel_ant_gen import ant_look
from reel_portraits import FEELER_POSES, ant_portrait, layered_portrait
from reel_war import OVERTIME_TICK, RALLY_ANTS
from reel_timing import FPS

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
 'J':(7,2,2,2,2,18,12),'Q':(14,17,17,17,21,18,13),
 'X':(17,17,10,4,10,17,17),'Z':(31,1,2,4,8,16,31),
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

class ReelUI:
    def __init__(self, *, ant_looks=None):
        self.ant_looks = ant_looks
        self.open_background = None
        self.top_scrim = self._scrim(230, 175, 4)
        self.siege_scrim = self._scrim(174, 136, 6)

    @staticmethod
    def _scrim(height, fade_from, fade_step):
        scrim = p.Surface((FIELD.width, height), p.SRCALPHA)
        for y in range(height):
            scrim.fill((*INK, max(0, 230 - max(0, y-fade_from) * fade_step)),
                       (0, y, FIELD.width, 1))
        return scrim

    def opening(self, s, race, seconds, *, frame=0):
        if self.open_background is None:
            self.open_background = p.transform.smoothscale(
                p.transform.smoothscale(s, (32, 57)), s.get_size())
            shade(self.open_background, lambda y: 38 + 58 * max(0, 1 - abs(y-203)/268))
        s.blit(self.open_background, (0, 0))
        line(s, PAPER, (36, 105), (91, 105), 4)
        mode = {"scatter": "Scatter Run", "pockets": "Rich Pockets",
                "motherlode": "Motherlode", "war": "Ant War"}
        hybrid = getattr(race, "ore_siege", False)
        txt(s, f"Ant Arena / {'Ore Siege' if hybrid else mode[race.layout]}", 105, 89, 25, max_width=365)
        bitmap(s, "PICK A", 36, 140, 10)
        bitmap(s, "COLOR", 36, 219, 12)
        rule = "Every held fort spawns ants." if race.layout == "war" else "Most ore home wins."
        if hybrid:
            rule = "1 ore home = 1 warrior. Last colony wins."
        txt(s, rule, 36, 315, 24, max_width=464)
        for i, team in enumerate(race.teams):
            cx = 144 + (i % 2) * 211
            top = 345 + (i // 2) * 211
            if hybrid:
                pose = (frame//5+2*i)%len(FEELER_POSES)
                look = self.ant_looks[i] if self.ant_looks is not None else ant_look(team.name)
                portrait = layered_portrait(i,team.color,pose,look=look)
            else:
                portrait = ant_portrait(i,team.color)
            s.blit(portrait, (cx-84, top))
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

    def war_hud(self, s, war, elapsed, *, speed=1., truce_presentation=None):
        hybrid = getattr(war, "ore_siege", False)
        s.blit(self.siege_scrim if hybrid else self.top_scrim, (0, 0))
        offset = 38 if hybrid else 0
        title = "Final duel" if war.duel_at is not None else "Last colony standing"
        color = PAPER
        if hybrid and not war.taken and war.first_hit is None:
            title = "Ore funds your army"
        events = []
        if war.knockback_breaks:
            tick, defender, _ = war.knockback_breaks[-1]
            team = war.teams[defender]
            events.append((tick, f"{team.callsign} holds the fort", team.color))
        if war.recruited:
            tick, owner, _, previous = war.recruited[-1]
            team = war.teams[owner]
            label = "flips a camp +4" if previous is not None else "takes a camp +4"
            if hybrid:
                label += " workers"
            events.append((tick, f"{team.callsign} {label}", team.color))
        if war.taken:
            tick, attacker, defender, index = war.taken[-1]
            a, b = war.teams[attacker], war.teams[defender]
            if defender in war.fallen:
                events.append((tick, f"{b.callsign} lost their last fort", a.color))
            elif war.forts[index].home:
                found = war.fort_count(defender)
                label = f"{b.callsign} down to {found} fort{'s' if found != 1 else ''}"
                events.append((tick, label, b.color))
        if hybrid and war.conversions:
            tick, victor, _, workers, warriors = war.conversions[-1]
            team = war.teams[victor]
            events.append((tick, f"{workers+warriors} ants join {team.callsign}", team.color))
        if hybrid and war.last_stands:
            tick, owner, _, _ = war.last_stands[-1]
            team = war.teams[owner]
            events.append((tick, f"{team.callsign}: LAST STAND", team.color))
        if hybrid:
            for damage, (tick, owner) in war.first_territory_hits.items():
                team = war.teams[owner]
                label = f"{team.callsign}: {damage}× at home"
                events.append((tick, label, team.color))
        if hybrid and war.hero_arrival:
            tick, owner, _, _, _ = war.hero_arrival
            team = war.teams[owner]
            events.append((tick, f"HERO RISES: {team.callsign}", team.color))
        if hybrid and war.hero_exit:
            tick, owner, _ = war.hero_exit
            events.append((tick, f"HERO FALLS: {war.teams[owner].callsign}", war.teams[owner].color))
        bridge = getattr(war, "living_bridge", None)
        if bridge and bridge.opened_at is not None:
            events.append((bridge.opened_at, "LIVING BRIDGE", war.teams[bridge.team].color))
        truce_label = None
        if hybrid and war.truce is not None:
            truce = war.truce
            a, b = (war.teams[i].callsign for i in truce.allies)
            label = f"TRUCE: {a} + {b}"
            if truce_presentation is None:
                if war.truce_ended is None:
                    events.append((truce.tick, label, PAPER))
                else:
                    events.append((war.truce_ended, "TRUCE ENDS", PAPER))
            else:
                for when, caption in ((truce_presentation.start, label),
                                      (truce_presentation.end, "TRUCE ENDS")):
                    if when is not None and 0 <= war.tick-when < TRUCE_LABEL_FRAMES:
                        truce_label = caption
        if events:
            tick, label, tint = max(reversed(events), key=lambda event: event[0])
            if war.tick - tick < 60:
                title, color = label, tint
        flood = getattr(war, "flash_flood", None)
        if flood:
            drowned = flood.drowned
            if 0 <= war.tick-flood.warned_at < 78 or (drowned and war.tick-drowned[-1][0] < 45):
                if drowned:
                    title = f"FLASH FLOOD · {len(drowned)} DROWNED"
                else:
                    title = "FLASH FLOOD" if flood.burst_at is not None else "POND OVERFLOW"
                color = (149, 223, 230)
        if truce_label is not None:
            title, color = truce_label, PAPER
        if war.rallies and war.tick - war.rallies[-1].tick < 50:
            team = war.teams[war.rallies[-1].team]
            title, color = f"{team.callsign}: LAST STAND +{RALLY_ANTS}", team.color
        if war.overtime and war.tick <= OVERTIME_TICK + 2 * FPS:
            title, color = "OVERTIME: NO LIFESTEAL", ORE
        collapse = getattr(war, "cave_in", None)
        if collapse:
            if collapse.fell_at is None:
                title, color = ("BOULDER FALLING" if getattr(collapse,"boulder",False)
                                else "TUNNEL CRACKING"), (255, 201, 117)
            elif war.tick-collapse.fell_at < 5*FPS//2:
                lost = len(collapse.losses)
                name = "BOULDER" if getattr(collapse,"boulder",False) else "CAVE-IN"
                title = f"{name} · {lost} CRUSHED" if lost else f"{name} · ROUTE BLOCKED"
                color = (255, 201, 117)
        invader = getattr(war, "invader", None)
        if invader is not None and invader.start <= war.tick < invader.end:
            from reel_invaders import NAMES
            species, number = NAMES[war.invader_kind]
            owner = war.teams[invader.team]
            title, color = f"{owner.callsign}: {species} ×{number}", owner.color
        traps = getattr(war, "trapped_nests", ())
        if traps and 0 <= war.tick-traps[-1].tick < 80:
            lost = traps[-1].losses
            title, color = f"TRAPPED NEST · {lost} LOST", (255, 181, 83)
        fire_trio = getattr(war, "fire_trio", None)
        if fire_trio is not None and fire_trio.positions(war.tick):
            # The shot owns this headline. Don't label the visible flames
            # as a Hero entrance or Last Stand that happens at the same fort.
            owner = war.teams[fire_trio.team]
            title, color = f"{owner.callsign}: FIRE ANTS", owner.color
        acid = getattr(war, "acid_volley", None)
        # Reserve the headline for the volley, not the entire lingering hazard.
        if acid is not None and (acid.positions(war.tick) or
                                 (acid.fired_at is not None and war.tick < acid.impact_tick+4*FPS)):
            owner = war.teams[acid.team]
            title, color = f"{owner.callsign}: ACID SPITTERS", owner.color
        clock = f"OT {int(elapsed)}s" if war.overtime else f"{int(elapsed)}s"
        txt(s, title, 30, 64-offset, 30, color, style="Black", max_width=353)
        txt(s, clock, 472, 67-offset, 27, ORE if war.overtime else PAPER, align="right")
        rate = round(speed, 1)
        if rate != 1:
            label = f"{rate:g}×"
            txt(s, label, 472, 36-offset//2, 18, ORE, align="right", style="Bold")
        line(s, (71, 88, 114), (30, 109-offset), (472, 109-offset))
        for i, team in enumerate(war.teams):
            x = 30 + i * 112
            nest_icon(s, x+1, 123-offset, team.color, 2)
            txt(s, team.callsign, x+24, 119-offset, 19, team.color, max_width=84)
            if i in war.fallen:
                txt(s, "OUT", x, 145-offset, 27, team.color, style="Black")
            else:
                n = war.warriors(i) if hybrid else war.population(i)
                tint = team.color if war.recent_loss(i) else PAPER
                txt(s, str(n), x, 139-offset, 38, tint, style="Black", max_width=56)
                txt(s, "warriors" if hybrid else "ants left", x, 184-offset, 18, (160, 179, 202))
                forts = war.fort_count(i)
                txt(s, f"{forts} fort{'s' if forts != 1 else ''}", x+60, 161-offset, 15,
                    team.color, max_width=42)

    def war_result(self, s, war):
        shade(s, lambda y: max(18, 180 - abs(y-384)*.28))
        i, = war.leaders()
        winner = war.teams[i]
        line(s, winner.color, (32, 188), (75, 188), 4)
        txt(s, "Last colony standing", 86, 170, 27)
        bitmap(s, winner.callsign.upper(), 32, 219, 10, winner.color)
        bitmap(s, "WINS", 32, 306, 12)
        txt(s, winner.name, 32, 405, 30, winner.color, max_width=442)
        if not getattr(war, "ore_siege", False):
            txt(s, f"{war.population(i)} ants left", 32, 478, 26)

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
