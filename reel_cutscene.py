"""One authored edit beat per reel, independent of the simulation clock."""
from collections import Counter
from dataclasses import dataclass
from random import Random
import wave

import numpy as np

from reel_timing import FPS, INTRO

SECONDS = 4
FRAMES = SECONDS * FPS
BULLET_CUTAWAY_LEAD = 8
FIRE_CUTAWAY_LEAD = 12
ACID_CUTAWAY_LEAD = 10


@dataclass(frozen=True)
class Cutscene:
    kind: str
    frame: int          # Zero-based on the *uncut* video timeline.
    team: int | None
    home_team: int | None


@dataclass(frozen=True)
class StandBeat:
    tick: int
    defender: int
    attacker: int
    defenders: int
    main_fort: bool
    center: tuple[float,float]


def first_playback_frames(playback):
    """Map source ticks to their first one-based frame in the battle edit."""
    if playback is None:
        return None
    retime = {}
    for i, tick in enumerate(playback, 1):
        retime.setdefault(tick, i)
    return retime


def choose_cutscene(traps, closeups, retime, *, hero_arrival=None, collapse=None,
                    flood=None, stands=(), bullet=None, fire_trio=None, acid_volley=None,
                    preferred=None, seed=0):
    """Choose one seeded cutaway among the event types with a camera close-up."""
    def schedule(kind, tick, team, home_team):
        frame = tick if retime is None else retime.get(tick)
        if frame is None or frame < 2:
            return None
        return Cutscene(kind, INTRO * FPS + frame - 1, team, home_team)

    eligible = []
    if flood is not None and flood.burst_at is not None and any(
            shot.kind == "flash-flood" and shot.payoff == flood.burst_at for shot in closeups):
        teams = Counter(team for team, _ in flood.crossed.values()).most_common(2)
        first = teams[0][0] if teams else None
        second = teams[1][0] if len(teams) > 1 else first
        wave = schedule("flash-flood", flood.burst_at, first, second)
        if wave is not None:
            eligible.append(wave)

    if collapse is not None and collapse.fell_at is not None and any(
            shot.kind == "cave-in" and shot.payoff == collapse.fell_at for shot in closeups):
        teams = Counter(team for _, _, team, _ in collapse.losses).most_common(2)
        first = teams[0][0] if teams else None
        second = teams[1][0] if len(teams) > 1 else first
        # Show the reaction before any of the live fall plays. Ordinary
        # tunnel cutaways still end on the impact frame as before.
        splice_tick = collapse.warned_at if collapse.boulder else collapse.fell_at
        cave = schedule("cave-in", splice_tick, first, second)
        if cave is not None and (retime is None or collapse.fell_at in retime):
            eligible.append(cave)

    if hero_arrival is not None:
        tick, owner, attacker = hero_arrival
        if any(shot.kind == "hero-rises" and shot.beat == tick for shot in closeups):
            hero = schedule("hero-rises", tick, attacker, owner)
            if hero is not None:
                eligible.append(hero)

    for stand in stands:
        if any(s.kind == "last-stand" and s.center == stand.center
               and s.beat == stand.tick and s.payoff == stand.tick
               for s in closeups):
            cut = schedule("last-stand", stand.tick, stand.attacker, stand.defender)
            if cut is not None:
                eligible.append(cut)

    shot = next((s for s in closeups if s.kind == "trapped-nest"), None)
    if shot is not None:
        event = next((t for t in traps if t.tick == shot.payoff), None)
        if event is not None:
            trapped = schedule("trapped-nest", event.tick, event.attacker, event.defender)
            if trapped is not None:
                eligible.append(trapped)
    if bullet is not None and bullet.fired_at is not None:
        # Return to the full battlefield a breath before the beam.
        tick = max(bullet.tick, bullet.fired_at - BULLET_CUTAWAY_LEAD)
        reveal = schedule("bullet-ant", tick, None, bullet.team)
        if reveal is not None:
            eligible.append(reveal)
    if fire_trio is not None and fire_trio.fired_at is not None:
        tick = max(fire_trio.tick, fire_trio.fired_at - FIRE_CUTAWAY_LEAD)
        reveal = schedule("fire-trio", tick, None, fire_trio.team)
        if reveal is not None:
            eligible.append(reveal)
    if acid_volley is not None and acid_volley.fired_at is not None:
        tick = max(acid_volley.tick, acid_volley.fired_at - ACID_CUTAWAY_LEAD)
        reveal = schedule("acid-volley", tick, None, acid_volley.team)
        if reveal is not None:
            eligible.append(reveal)
    # One ticket per type: multiple Last Stands must not increase its odds.
    # Keep the first valid shot for that type and sort by type for stable draws.
    by_kind = {}
    for cut in eligible:
        by_kind.setdefault(cut.kind, cut)
    if preferred in by_kind:
        return by_kind[preferred]
    if "bullet-ant" in by_kind:
        return by_kind["bullet-ant"]
    if "fire-trio" in by_kind:
        return by_kind["fire-trio"]
    if "acid-volley" in by_kind:
        return by_kind["acid-volley"]
    if not by_kind:
        return None
    rng = Random(f"ore-siege/cutaway-choice/v1/{seed}")
    return by_kind[rng.choice(sorted(by_kind))]


class CutawayEvents:
    """Share the same source events and cutaway selection with the seed scout."""

    def __init__(self,enabled=True):
        self.traps = [] if enabled else None
        self.heroes = [] if enabled else None
        self.caves = [] if enabled else None
        self.floods = [] if enabled else None
        self.stands = [] if enabled else None
        self.bullets = [] if enabled else None
        self.fires = [] if enabled else None
        self.acids = [] if enabled else None

    def preplay(self):
        return dict(cutscene_events=self.traps, hero_cutscene_events=self.heroes,
                    cave_cutscene_events=self.caves, flood_cutscene_events=self.floods,
                    stand_cutscene_events=self.stands, bullet_cutscene_events=self.bullets,
                    fire_cutscene_events=self.fires, acid_cutscene_events=self.acids)

    def select(self, closeups, retime, *, preferred=None, seed=0):
        if self.traps is None:
            return None
        return choose_cutscene(self.traps,closeups,retime,
                               hero_arrival=next(iter(self.heroes),None),
                               collapse=next(iter(self.caves),None),
                               flood=next(iter(self.floods),None),
                               stands=self.stands, bullet=next(iter(self.bullets),None),
                               fire_trio=next(iter(self.fires),None),
                               acid_volley=next(iter(self.acids),None),
                               preferred=preferred,seed=seed)


def insert_soundtrack(path, cutscene):
    """Splice in an original stinger; preserve every sample of the battle bus."""
    with wave.open(str(path), "rb") as source:
        params = source.getparams()
        original = source.readframes(params.nframes)
    assert params.nchannels == 1 and params.sampwidth == 2
    rate = params.framerate
    at = cutscene.frame * rate // FPS * 2
    if cutscene.kind == "bullet-ant":
        from reel_bullet_audio import bullet_ant_build_up
        mix = bullet_ant_build_up(rate,SECONDS)
    elif cutscene.kind == "fire-trio":
        from reel_fire_audio import fire_trio_build_up
        mix = fire_trio_build_up(rate,SECONDS)
    elif cutscene.kind == "acid-volley":
        from reel_acid_audio import acid_build_up
        mix = acid_build_up(rate,SECONDS)
    elif cutscene.kind == "hero-rises":
        from reel_hero_audio import hero_entrance_audio
        mix = hero_entrance_audio(rate,SECONDS)
    elif cutscene.kind == "flash-flood":
        from reel_flood_audio import flood_build_up
        mix = flood_build_up(rate,SECONDS)
    elif cutscene.kind == "cave-in":
        from reel_cave_in_audio import cave_in_build_up
        mix = cave_in_build_up(rate,SECONDS)
    elif cutscene.kind == "last-stand":
        from reel_stand_audio import stand_build_up
        mix = stand_build_up(rate,SECONDS)
    else:
        from reel_trap_audio import trapped_nest_build_up
        mix = trapped_nest_build_up(rate,SECONDS)
    # Leave a beat of quiet before the unchanged in-match impact sound.
    mix[-round(.14*rate):] = 0
    payload = (np.clip(mix, -1., 1.) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as sink:
        sink.setparams(params)
        sink.writeframes(original[:at] + payload + original[at:])
