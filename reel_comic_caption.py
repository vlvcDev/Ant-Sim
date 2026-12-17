"""Brief inked interjections drawn on the cutaway, never on the battle HUD."""

from functools import lru_cache

import pygame as pg

from reel_timing import FPS

# Let the actors set up each beat before the lettering lands.
# (words, start seconds, vertical frame position, accent, tilt)
CAPTIONS = {
    "trapped-nest": ("IT'S A TRAP!", 2.74, .78, (238, 118, 69), 4),
    "flash-flood": ("FLASH FLOOD!", 2.00, .78, (116, 193, 211), -4),
    "cave-in": ("CAVE-IN!", 2.48, .78, (233, 173, 83), 4),
    "hero-rises": ("HERO ARRIVES!", 2.39, .77, (221, 164, 229), -4),
    "last-stand": ("LAST STAND!", 2.67, .80, (226, 119, 98), 4),
}

INK = (20, 17, 25)
PAPER = (255, 239, 202)
HOLD = 1.08

# A few long points break the silhouette; short ones make room for the words.
BURST = ((.015,.28),(.107,.29),(.07,.08),(.228,.20),(.27,.028),
         (.37,.155),(.49,.02),(.568,.15),(.70,.037),(.70,.185),
         (.865,.10),(.83,.251),(.98,.22),(.916,.44),(.996,.565),
         (.904,.649),(.962,.863),(.837,.767),(.804,.946),(.69,.831),
         (.613,.975),(.541,.857),(.409,.967),(.357,.837),(.211,.937),
         (.247,.781),(.084,.867),(.137,.671),(.009,.629),(.088,.489))


@lru_cache(maxsize=5)
def _stamp(kind):
    phrase, _, _, accent, tilt = CAPTIONS[kind]
    font = pg.font.Font(None, 64)
    font.set_bold(True)
    font.set_italic(True)
    words = font.render(phrase, False, INK)
    if words.get_width() > 312:
        words = pg.transform.scale(words, (312, words.get_height()))
    w, h = words.get_width()+87, 104
    stamp = pg.Surface((w+11,h+12), pg.SRCALPHA)
    p = [(round(x*w),round(y*h)) for x,y in BURST]
    pg.draw.polygon(stamp, INK, [(x+8,y+9) for x,y in p])
    pg.draw.polygon(stamp, accent, [(x+4,y+5) for x,y in p])
    pg.draw.polygon(stamp, PAPER, p)
    pg.draw.polygon(stamp, INK, p, 3)
    # Halftone ink only along the bottom lip, leaving the words untextured.
    for row,y in enumerate((73,81,89)):
        for x in range(18+(row%2)*4, w-18, 8):
            if stamp.get_at((x,y))[:3] == PAPER:
                pg.draw.circle(stamp, accent, (x,y), 2 if row else 1)
    bounds = words.get_bounding_rect()
    stamp.blit(words, words.get_rect(center=(w//2,h//2-2)).move(
        0, words.get_height()//2-bounds.centery))
    return pg.transform.rotate(stamp, tilt)


def draw_interjection(target, kind, frame):
    """Punch in, hold long enough to read, then clear before gameplay."""
    _, start, height, _, _ = CAPTIONS[kind]
    age = frame/FPS-start
    if not 0 <= age < HOLD:
        return
    stamp = _stamp(kind)
    if age < .13:
        p = age/.13
        scale = .68 + .32*p + .12*(4*p*(1-p))
    else:
        scale = 1.
    if scale != 1.:
        stamp = pg.transform.scale_by(stamp, scale)
    if age > HOLD-.14:
        stamp = stamp.copy()
        stamp.set_alpha(round(255*(HOLD-age)/.14))
    # Screen-space placement is intentionally independent of camera shake.
    pos = (target.get_width()//2, round(target.get_height()*height))
    target.blit(stamp, stamp.get_rect(center=pos))
