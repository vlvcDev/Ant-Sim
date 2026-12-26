"""Export a variable-length Ant Arena episode without a desktop window.

Example: python render_reel.py --seed 30 --output ant-arena-v1.mp4
"""

import argparse
from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame as pg

from reel_art import Art, CELL, FIELD, MIDDLE, ORE, SIZE, font, panel, text
from reel_acid_volley import POOL_RADIUS as ACID_POOL_RADIUS
from reel_event_camera import GAP as CLOSEUP_GAP, Closeup, active_closeup, event_closeups
from reel_event_cues import TRUCE_LABEL_FRAMES, schedule_truce
from reel_layout import LAYOUTS
from reel_invaders import KINDS as INVADER_KINDS
from reel_flash_flood import OPENING_TRAFFIC_SECONDS, flood_roll
from reel_hybrid import MAX_STARTING_WORKERS, MIN_ROLLED_WORKERS, STAND_GUARDS, OreSiege, starting_worker_count
from reel_palette import PALETTES, apply_colony_palette, select_palette
from reel_race import Race
from reel_cave_in_audio import CAVE_IN_CUES, cave_in_cue
from reel_flood_audio import FLOOD_CUES, flood_cue
from reel_trap_audio import TRAP_CUES, trapped_nest_cue
from reel_hero_audio import HERO_CUES, hero_cue
from reel_stand_audio import STAND_CUES, last_stand_cue
from reel_fort_audio import FORT_CUES, fort_cue
from reel_ore_siege_score import ore_siege_score
from reel_electro import MUSIC_CHOICES, choose_music
from reel_sound_events import CUE_VOICES, FEATURED_CUES, battle_sound_cues, ore_sound_cues
from reel_ui import ReelUI, display_font
from reel_timing import DEFAULT_DURATION, FPS, INTRO, REVEAL, match_seconds
from reel_war import MAX_STARTING_ANTS, MIN_ROLLED_ANTS, War, starting_count
from reel_cave_layouts import CAVE_LAYOUTS, select_cave_layout
from reel_war_map import FORTRESS_LAYOUTS
from collections import Counter
from reel_pool import MAX_POOL_TILES, choose_pool, choose_random_pools, roll_pool_sizes
from reel_hero_pose import landed_strike
from reel_motion import FacingHistory, capture_positions, facing_actors, midpoint_positions
from reel_ore_follow import OreFollowProbe
from reel_cutscene import (ACID_CUTAWAY_LEAD, BULLET_CUTAWAY_LEAD, FIRE_CUTAWAY_LEAD, FRAMES as CUTSCENE_FRAMES,
                           CutawayEvents, StandBeat,
                           first_playback_frames, insert_soundtrack)
from reel_bullet_audio import bullet_ant_cue
from reel_fire_audio import FIRE_TRIO_CUES, fire_trio_cue
from reel_species_rotation import species_rotation
from reel_acid_audio import ACID_CUES, acid_cue
from reel_war_pace import (ORE_SIEGE_OT_SPEED, PaceProbe, closeup_slow_windows,
                           full_match_frames, playback_ticks)

RATE = 44_100
ORE_SIEGE_CAPTURE_COOLDOWN = True
ORE_SIEGE_CAPTURE_GARRISON = True

PROCEDURAL_CUES = {
    **dict.fromkeys(FIRE_TRIO_CUES,fire_trio_cue),
    **dict.fromkeys(ACID_CUES,acid_cue),
    **dict.fromkeys(("bullet-ant-charge", "bullet-ant-fire", "bullet-ant-return"), bullet_ant_cue),
    **dict.fromkeys(CAVE_IN_CUES,cave_in_cue),
    **dict.fromkeys(FLOOD_CUES,flood_cue),
    **dict.fromkeys(TRAP_CUES,trapped_nest_cue),
    **dict.fromkeys(HERO_CUES,hero_cue),
    **dict.fromkeys(STAND_CUES,last_stand_cue),
    **dict.fromkeys(FORT_CUES,fort_cue),
}


def soundtrack(path, duration=DEFAULT_DURATION, *, siege_cues=(), tunnel_ticks=(),
               event_ticks=(), match_frames=None, ore_siege=False, music="auto", seed=0):
    """Mix original music and event cues on separate buses."""
    if match_frames is None:
        match_frames = (duration - INTRO - REVEAL) * FPS
    finish = INTRO + match_frames/FPS
    mix = np.zeros(((INTRO+REVEAL)*FPS+match_frames)*RATE//FPS, dtype=np.float32)

    def note(at, pitch, seconds, volume, harmonic=0.0, slide=0, *, bus=mix):
        start = round(at * RATE)
        count = min(int(RATE * seconds), len(bus) - start)
        if count <= 0:
            return
        t = np.arange(count, dtype=np.float32) / RATE
        phase = 2 * np.pi * (pitch * t + slide * t * t / 2)
        amp = np.minimum(t / .009, 1) * np.exp(-4.5 * t / seconds)
        bus[start:start + count] += volume * amp * (np.sin(phase) + harmonic * np.sin(2 * phase))

    if ore_siege:
        ore_siege_score(mix,RATE,INTRO,finish,track=choose_music(seed,music))
    else:
        for at, freq in [(0.12, 440), (1.04, 523.25), (2.04, 659.25)]:
            note(at, freq, .19, .13, .25)
        note(3, 880, .26, .19, .15)
        bass = [55, 55, 65.41, 55, 73.42, 65.41, 49, 49]
        arpeggio = [220, 329.63, 261.63, 392, 246.94, 293.66, 261.63, 329.63]
        for step in range((match_frames*4+FPS-1)//FPS):
            at = INTRO + step * .25
            note(at, bass[step // 4 % len(bass)], .21, .092 if step % 2 == 0 else .056, .32)
            if step % 8 in (1, 3, 6):
                note(at + .018, arpeggio[(step // 2) % len(arpeggio)], .16, .034, .38)
            if step % 4 == 0 or (at >= finish - 5 and step % 2 == 0):
                note(at, 122, .10, .107, slide=-650)
            if step % 4 == 2:
                note(at, 3200, .028, .025, .1, slide=-6500)
        for i, p in enumerate([440, 554.37, 659.25, 880]):
            note(finish + i * .12, p, .7, .115, .22)
            note(finish + .7 + i * .12, p, .47, .034, .13)
    # Tick 1 is the first frame after the opener. Keep music and impacts
    # separate so simultaneous events remain audible without hard clipping.
    cues = {(cue.tick, cue.kind) for cue in siege_cues} | set(tunnel_ticks) | set(event_ticks)
    if cues:
        effects = np.zeros_like(mix)
        duck = np.ones_like(mix)
        rendered_cues = {}
        species_onsets = []
        for tick, kind in sorted(cues):
            if not 1 <= tick <= match_frames:
                continue
            at = INTRO + (tick-1)/FPS
            lead = {"bullet-ant-fire": BULLET_CUTAWAY_LEAD, "fire-trio-fire": FIRE_CUTAWAY_LEAD,
                    "acid-volley-fire": ACID_CUTAWAY_LEAD}.get(kind)
            if lead is not None:
                species_onsets.append((round(at*RATE), lead))
            if kind in PROCEDURAL_CUES:
                if kind not in rendered_cues:
                    rendered_cues[kind] = PROCEDURAL_CUES[kind](kind,RATE)
                start = round(at*RATE)
                sample = rendered_cues[kind][:len(effects)-start]
                effects[start:start+len(sample)] += sample
            else:
                voices = CUE_VOICES.get(kind)
                if not voices:
                    continue
                for delay, pitch, seconds, volume, harmonic, slide in voices:
                    note(at+delay, pitch, seconds, volume, harmonic, slide, bus=effects)
            if kind in FEATURED_CUES:
                start = round(at*RATE)
                size = min(round(.48*RATE), len(mix)-start)
                t = np.arange(size, dtype=np.float32) / RATE
                dip = .36*np.minimum(t/.015, 1)*np.maximum(0, 1-t/.48)
                window = duck[start:start+size]
                np.minimum(window, 1-dip, out=window)
        # Keep the breath before the blast quiet even after the cut back
        # to gameplay. Leave the impact transient itself at full strength.
        for start, lead in species_onsets:
            size = min(round(lead*RATE/FPS), start)
            pre = slice(start-size, start)
            fade = .06 + .94 * np.maximum(0,1-np.arange(size)/(.29*size))**2
            np.minimum(duck[pre],fade,out=duck[pre])
            effects[pre] *= fade
            tail = duck[start:start+round(.18*RATE)]
            duck_recovery = .06 + .94*np.linspace(0.,1.,len(tail),endpoint=False)
            np.minimum(tail,duck_recovery,out=tail)
        mix *= duck
        mix += .78*np.tanh(effects/.78)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes((np.clip(mix, -1, 1) * 32767).astype("<i2").tobytes())


def war_match_length(seed, *, starting_ants=None, siege_cues=None,
                     tunnel_ticks=None, event_ticks=None, playback=None, closeups=None, truce_cues=None,
                     playback_rates=None, pool_sites=None, pool_tiles=None,
                     fortress_layout="auto", hybrid=False,
                     fort_workers=False, convert_survivors=False,
                     last_stand=True, territory_damage=True, starting_workers=None, hero_event=False, truce_event=None, cave_in_event=False, boulder_cave_in=False,
                     shelf_chambers=False, living_bridge=False, flash_flood=False, invader_kind=None, trapped_nest=True, cutscene_events=None, hero_cutscene_events=None,
                     cave_cutscene_events=None, flood_cutscene_events=None, stand_cutscene_events=None,
                     ore_follow_shots=None, exact_finish=False, cave_layout="classic", hero_strike_ticks=None,
                     home_muster=False, capture_ore_cooldown=False, capture_garrison=False,
                     bullet_ant=False, bullet_ant_force=False, bullet_cutscene_events=None,
                     fire_trio=None, fire_trio_force=False, fire_cutscene_events=None,
                     acid_volley=None, acid_volley_force=False, acid_cutscene_events=None):
    """Preplay until one colony wins, leaving a second to see the final capture."""
    trial = (OreSiege(seed, fortress_layout=fortress_layout, fort_workers=fort_workers,
                      convert_survivors=convert_survivors, last_stand=last_stand,
                      territory_damage=territory_damage, starting_workers=starting_workers, hero_event=hero_event, truce_event=truce_event, cave_in_event=cave_in_event, boulder_cave_in=boulder_cave_in,
                      shelf_chambers=shelf_chambers, living_bridge=living_bridge, invader_kind=invader_kind,
                      trapped_nest=trapped_nest, cave_layout=cave_layout, home_muster=home_muster,
                      capture_ore_cooldown=capture_ore_cooldown, capture_garrison=capture_garrison,
                      bullet_ant=bullet_ant, bullet_ant_force=bullet_ant_force,
                      fire_trio=fire_trio, fire_trio_force=fire_trio_force,
                      acid_volley=acid_volley, acid_volley_force=acid_volley_force) if hybrid else
             War(seed, starting_ants=starting_ants, fortress_layout=fortress_layout))
    probe = PaceProbe() if playback is not None else None
    ore_follow = OreFollowProbe(trial) if hybrid and ore_follow_shots is not None else None
    needs_pool_sites = pool_sites is not None and (pool_tiles is not None or roll_pool_sizes(seed))
    traffic = Counter() if needs_pool_sites else None
    opening_cave = tuple(map(tuple,trial.cave)) if traffic is not None else None
    traffic_end = OPENING_TRAFFIC_SECONDS * FPS

    def place_pools():
        if pool_tiles is None:
            pool_sites.extend(choose_random_pools(opening_cave,trial.forts,trial.food,traffic,seed))
        else:
            hero = trial.forts[trial.hero_arrival[2]].center if trial.hero_arrival else None
            site = choose_pool(opening_cave,trial.forts,trial.food,traffic,seed,hero,limit=pool_tiles)
            if site is not None:
                pool_sites.append(site)

    pools_placed = False
    stands_seen = 0
    while not trial.finished:
        if hybrid and trial.tick >= 150 * FPS:
            raise ValueError("Ore Siege did not finish in 150 simulation seconds; try another seed.")
        if hero_strike_ticks is not None:
            old_hero = getattr(trial, "hero_unit", None)
            old_ready = None if old_hero is None else old_hero.ready
        trial.step()
        if hybrid and hero_strike_ticks is not None:
            strike_tick = landed_strike(trial, old_hero, old_ready)
            if strike_tick is not None:
                hero_strike_ticks.append(strike_tick)
        if ore_follow is not None:
            ore_follow.observe()
        if hero_cutscene_events is not None and trial.hero_arrival:
            tick, owner, fort, *_ = trial.hero_arrival
            if tick == trial.tick:
                # Siege ownership can change by the end of preplay.
                hero_cutscene_events.append((tick, owner, trial.forts[fort].siege.owner))
        if stand_cutscene_events is not None and hybrid:
            for tick, defender, site, count in trial.last_stands[stands_seen:]:
                fort = trial.forts[site]
                attacker = fort.siege.owner  # Snapshot before the besieger changes.
                if attacker is not None:
                    stand_cutscene_events.append(
                        StandBeat(tick,defender,attacker,STAND_GUARDS,fort.home,fort.center))
            stands_seen = len(trial.last_stands)
        if traffic is not None and trial.tick <= traffic_end and trial.tick % 4 == 0:
            traffic.update((int(ant.x),int(ant.y)) for ant in trial.ants)
        if flash_flood and needs_pool_sites and trial.tick == traffic_end:
            place_pools()
            pools_placed = True
            trial.configure_flood(pool_sites)
        if probe is not None:
            probe.observe(trial)
    if siege_cues is not None:
        siege_cues.extend(trial.siege_cues)
    if tunnel_ticks is not None and trial.tunnel:
        tunnel_ticks.append((trial.tunnel.warned_at, "crack"))
        if trial.tunnel.opened_at is not None:
            tunnel_ticks.append((trial.tunnel.opened_at, "breach"))
    collapse = getattr(trial, "cave_in", None)
    if tunnel_ticks is not None and collapse:
        tunnel_ticks.append((collapse.warned_at, "ceiling-crack"))
        if collapse.fell_at is not None:
            tunnel_ticks.append((collapse.fell_at, "collapse"))
    if cave_cutscene_events is not None and collapse and collapse.fell_at is not None:
        cave_cutscene_events.append(collapse)
    flood = getattr(trial, "flash_flood", None)
    if flood_cutscene_events is not None and flood and flood.burst_at is not None:
        flood_cutscene_events.append(flood)
    if cutscene_events is not None:
        cutscene_events.extend(getattr(trial, "trapped_nests", ()))
    bullet = getattr(trial, "bullet_ant", None)
    fire = getattr(trial, "fire_trio", None)
    acid = getattr(trial, "acid_volley", None)
    # If the final capture lands during a fired shot, finish the exit on
    # the already-settled match state before playing the victory cutaway.
    # This does not extend a charge that never fired.
    fired_species = tuple(e for e in (bullet, fire, acid) if e is not None and e.fired_at is not None)
    finish_edit = max((trial.tick, *(e.hidden_tick for e in fired_species)))
    total_frames = finish_edit if exact_finish else full_match_frames(finish_edit)
    shots = event_closeups(trial) if closeups is not None or truce_cues is not None or ore_follow else ()
    if bullet is not None:
        end = min(finish_edit, bullet.hidden_tick)
        # Keep the full line and its return visible, even during an event close-up.
        shots = tuple(shot for shot in shots
                      if shot.tick+shot.duration <= bullet.tick or shot.tick > end)
        if bullet_cutscene_events is not None:
            bullet_cutscene_events.append(bullet)
        if probe is not None:
            probe.protected.update(range(bullet.tick, end+1))
    for event, catalog, kind, zoom in ((fire,fire_cutscene_events,"fire-trio",2.15),
                                      (acid,acid_cutscene_events,"acid-volley",2.15)):
        if event is None:
            continue
        if catalog is not None:
            catalog.append(event)
        if event.fired_at is None:
            continue
        # Local events keep the fort and the full attack footprint in one close-up.
        start = max(1, event.tick-FPS//2)
        stop = min(finish_edit+1, event.hidden_tick+FPS//2)
        points = (event.base, *(point for lane in event.lanes for point in lane))
        xs, ys = zip(*points)
        center = ((min(xs)+max(xs))/2, (min(ys)+max(ys))/2)
        if kind == "fire-trio":
            # Keep the longer jets, fort, and warm spill visible in the
            # same camera frame. Do not crop a horizontal 25-tile attack.
            pad=2*(event.half_width+3.)
            zoom=min(zoom,FIELD.width/CELL/(max(xs)-min(xs)+pad),
                     .85*FIELD.height/CELL/(max(ys)-min(ys)+pad))
        if kind == "acid-volley":
            # The pool field is wider than the projectile endpoints. Leave
            # room around it, including the camera's downward aim offset.
            pad = 2*(ACID_POOL_RADIUS+1)
            zoom = min(zoom, FIELD.width/CELL/(max(xs)-min(xs)+pad),
                       .85*FIELD.height/CELL/(max(ys)-min(ys)+pad))
        payoff = event.impact_tick if kind == "acid-volley" else event.fired_at
        shot = Closeup(kind, start, center, stop-start, zoom, 5, beat=event.tick, payoff=payoff)
        nonoverlapping = tuple(s for s in shots if s.tick+s.duration <= start or s.tick >= stop)
        shots = tuple(sorted((*nonoverlapping,shot), key=lambda s:s.tick))
        if probe is not None:
            probe.protected.update(range(start, stop))
    if ore_follow is not None:
        ore_follow.close()
        followed = ore_follow.choose(shots,trial.tick)
        if followed is not None and (
                bullet is None or followed.end < bullet.tick or followed.tick > end):
            ore_follow_shots.append(followed)
            if probe is not None:
                probe.protected.update(range(max(1,followed.tick-FPS),followed.end+FPS))
    if closeups is not None:
        closeups.extend(shots)
    presentation = schedule_truce(trial, shots) if truce_cues is not None else None
    if truce_cues is not None:
        truce_cues.append(presentation)
    if event_ticks is not None:
        event_ticks.extend(battle_sound_cues(trial, truce_presentation=presentation))
    if playback is not None:
        if presentation is not None:
            for tick in (presentation.start, presentation.end):
                if tick is not None:
                    probe.protected.update(range(tick, tick+TRUCE_LABEL_FRAMES))
        probe.protected.update(tick for tick, _ in event_ticks or ())
        for shot in closeups or ():
            probe.protected.update(range(shot.tick, shot.tick+shot.duration))
        # Keep the wide breather in the edit, not just in simulation time.
        for shot in (closeups or ())[:-1]:
            end = shot.tick+shot.duration
            probe.protected.update(range(end, end+CLOSEUP_GAP))
        slow = closeup_slow_windows(shots, collapse, trial.tick)
        sync = {tick for tick, _ in (*(event_ticks or ()), *(tunnel_ticks or ()))}
        sync.update(cue.tick for cue in siege_cues or ())
        sync.update(tick for shot in shots for tick in (shot.tick,shot.beat,shot.payoff)
                    if tick is not None)
        if collapse is not None:
            sync.add(collapse.warned_at)
        if bullet is not None and bullet.fired_at is not None:
            sync.update((bullet.tick, max(bullet.tick, bullet.fired_at-BULLET_CUTAWAY_LEAD),
                         bullet.fired_at, bullet.retreat_tick, end))
        if fire is not None and fire.fired_at is not None:
            sync.update((fire.tick, max(fire.tick, fire.fired_at-FIRE_CUTAWAY_LEAD),
                         fire.fired_at, fire.retreat_tick, fire.hidden_tick))
        if acid is not None and acid.fired_at is not None:
            sync.update((acid.tick, max(acid.tick, acid.fired_at-ACID_CUTAWAY_LEAD),
                         acid.fired_at, acid.impact_tick, acid.retreat_tick, acid.hidden_tick))
        playback.extend(playback_ticks(total_frames, trial.tick, probe.protected,
                                       slow_windows=slow, rates=playback_rates,
                                       pad_to_second=not exact_finish, sync_ticks=sync,
                                       overtime_speed=ORE_SIEGE_OT_SPEED if hybrid else 1.))
    if needs_pool_sites and not pools_placed:
        place_pools()
    return total_frames/FPS if exact_finish else total_frames//FPS


def reel_encoding_args(*, lossless=False, preview=False):
    """Choose a phone-compatible HQ master, or an explicit archival/preview mode."""
    if lossless:
        return (["-c:a", "alac"],
                ["-vf", "scale=1080:1920:flags=neighbor,format=rgb24",
                 "-c:v", "libx264rgb", "-threads", "3", "-preset", "fast",
                 "-crf", "0", "-pix_fmt", "rgb24"])
    if preview:
        return (["-c:a", "aac", "-b:a", "128k"],
                ["-vf", "scale=1080:1920:flags=neighbor", "-c:v", "libx264",
                 "-threads", "3", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p"])
    # RGB H.264 (including lossless) may decode as YUV on mobile hardware.
    # Convert directly from the original pixels to ordinary limited-range
    # BT.709 4:2:0 once, with explicit matching metadata and a high quality
    # target. Capped VBR prevents excessive bitrates in very busy scenes.
    return (["-c:a", "aac", "-ar", "48000", "-b:a", "128k"],
            ["-vf", "scale=1080:1920:flags=neighbor+accurate_rnd+full_chroma_int:"
             "in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p",
             "-c:v", "libx264", "-threads", "3", "-preset", "medium",
             "-crf", "8", "-maxrate", "20M", "-bufsize", "30M",
             "-profile:v", "high", "-level:v", "4.1", "-pix_fmt", "yuv420p",
             "-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", "-color_range", "tv",
             "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:"
             "matrix_coefficients=1:video_full_range_flag=0"])


def render(output, seed, *, silent=False, layout="auto", duration=DEFAULT_DURATION,
           mode="ore", starting_ants=None, realtime=False, fortress_layout=None, theme="auto",
           fort_workers=False, convert_survivors=False,
           last_stand=True, territory_damage=True, starting_workers=None, hero_event=None, truce_event=None, cave_in_event=None, boulder_cave_in=False,
           event_lighting=None, settling_rubble=False, discovery_fog=None, shallow_pool=None, pool_tiles=None,
           shelf_chambers=False, stone_veins=None, living_bridge=False, flash_flood=None, cave_depth=False,
           invader_kind=None, trapped_nest=None, event_cutscene=None, hero_cutscene=False, cave_in_cutscene=False,
           flood_cutscene=False, stand_cutscene=False, ore_follow=None, cave_layout="auto",
           hero_strike_animation=None, hero_foot_dust=None, flood_wet_floor=None, flood_spray=None, directional_wakes=None, pond_ant_reflections=None,
           ore_pickup_art=None, ant_cave_lighting=None, light_shafts=False, large_light_shafts=False, cave_skylight=False, ceiling_skylight=False,
           two_small_shafts=False, no_light_shafts=False, shaft_temperature=None, home_muster=False, capture_ore_cooldown=None, capture_garrison=None,
           bullet_ant=False, bullet_ant_force=False, fire_trio=None, fire_trio_force=False,
           acid_volley=None, acid_volley_force=False, music="auto", ant_hats=None, lossless=False, preview_encode=False):
    cave = select_palette(seed, theme)
    if mode not in ("ore", "war", "ore-siege"):
        raise ValueError(f"Unknown mode: {mode!r}")
    hybrid = mode == "ore-siege"
    if lossless and preview_encode:
        raise ValueError("Choose either lossless or preview encoding, not both.")
    if ant_hats and not hybrid:
        raise ValueError("--ant-hats only applies to Ore Siege.")
    if music != "auto" and not hybrid:
        raise ValueError("--music only applies to Ore Siege.")
    if hybrid:
        music = choose_music(seed,music)
    if capture_ore_cooldown is None:
        capture_ore_cooldown = hybrid and ORE_SIEGE_CAPTURE_COOLDOWN
    if capture_garrison is None:
        capture_garrison = hybrid and ORE_SIEGE_CAPTURE_GARRISON
    if ore_pickup_art is None:
        ore_pickup_art = hybrid
    if ant_cave_lighting is None:
        ant_cave_lighting = hybrid
    shaft_overrides = (light_shafts,large_light_shafts,cave_skylight,ceiling_skylight,
                       two_small_shafts,no_light_shafts)
    if shaft_temperature is not None:
        from reel_light_shafts import SKYLIGHT_TEMPERATURES
        if shaft_temperature not in SKYLIGHT_TEMPERATURES:
            raise ValueError("Choose a warm, neutral, or cool skylight temperature.")
        if not hybrid or any((light_shafts,large_light_shafts,cave_skylight,no_light_shafts)):
            raise ValueError("Skylight temperature requires an Ore Siege ceiling shaft.")
    if any(shaft_overrides) and not hybrid:
        raise ValueError("Light shafts only apply to Ore Siege.")
    if sum(map(bool,shaft_overrides)) > 1:
        raise ValueError("Choose only one cave light-shaft profile.")
    shaft_count = 2 if two_small_shafts else 1 if ceiling_skylight else 0 if no_light_shafts else None
    if hybrid and not any(shaft_overrides):
        from reel_light_shafts import skylight_count
        shaft_count = skylight_count(seed)
        if shaft_temperature is not None and not shaft_count:
            shaft_count = 1
    if not hybrid and (ore_pickup_art or ant_cave_lighting):
        raise ValueError("Ore pickup art and ant cave lighting require Ore Siege.")
    cave_layout = select_cave_layout(seed, cave_layout, ore_siege=hybrid,
                                     fortress_layout=fortress_layout)
    war = mode != "ore"
    if hero_event is None:
        hero_event = hybrid
    if cave_in_event is None:
        cave_in_event = hybrid
    if boulder_cave_in and not (hybrid and cave_in_event):
        raise ValueError("--boulder-cave-in requires Ore Siege cave-ins.")
    boulder_cave_in = bool(hybrid and cave_in_event)
    if ore_follow is None:
        ore_follow = hybrid
    if hero_strike_animation is None:
        hero_strike_animation = hybrid and hero_event
    if hero_foot_dust is None:
        hero_foot_dust = hero_strike_animation
    if hero_foot_dust and not (hybrid and hero_event):
        raise ValueError("--hero-foot-dust requires Ore Siege Hero events.")
    if hero_strike_animation and not (hybrid and hero_event):
        raise ValueError("--hero-strike-animation requires Ore Siege Hero events.")
    if ore_follow and not hybrid:
        raise ValueError("--ore-follow only applies to Ore Siege.")
    if truce_event is not None and not hybrid:
        raise ValueError("--truce-event and --no-truce only apply to Ore Siege.")
    if invader_kind is not None and (not hybrid or invader_kind not in INVADER_KINDS):
        raise ValueError("--invader selects one Ore Siege species: fire, bullet, or acid.")
    if invader_kind == "bullet":
        # The old showcase name now plays the redesigned one-shot event.
        invader_kind = None
        bullet_ant_force = True
    if invader_kind == "fire":
        invader_kind = None
        fire_trio_force = True
    if invader_kind == "acid":
        invader_kind = None
        acid_volley_force = True
    bullet_ant = bullet_ant or bullet_ant_force
    fire_trio,acid_volley=species_rotation(seed,fire_trio,acid_volley,hybrid=hybrid,
                                          other_species=bullet_ant or invader_kind is not None,
                                          fire_force=fire_trio_force,acid_force=acid_volley_force)
    if (bullet_ant or fire_trio or acid_volley) and not hybrid:
        raise ValueError("Species events only apply to Ore Siege.")
    if sum((bullet_ant, fire_trio, acid_volley, invader_kind is not None)) > 1:
        raise ValueError("Choose only one species showcase.")
    if trapped_nest is None:
        trapped_nest = hybrid
    if event_cutscene is None:
        event_cutscene = hybrid
    if hero_cutscene and not (hybrid and hero_event and event_cutscene):
        raise ValueError("--hero-cutscene requires Ore Siege, --hero-event, and cutaways enabled.")
    if cave_in_cutscene and not (hybrid and cave_in_event and event_cutscene):
        raise ValueError("--cave-in-cutscene requires Ore Siege, --cave-in-event, and cutaways enabled.")
    if stand_cutscene and not (hybrid and last_stand and event_cutscene):
        raise ValueError("--last-stand-cutscene requires Ore Siege, Last Stand, and cutaways enabled.")
    if event_cutscene and not hybrid:
        raise ValueError("--event-cutscene only applies to Ore Siege.")
    if trapped_nest and not hybrid:
        raise ValueError("--trapped-nest only applies to Ore Siege.")
    if cave_depth and not hybrid:
        raise ValueError("--cave-depth only applies to Ore Siege.")
    if stone_veins is None:
        stone_veins = hybrid
    if stone_veins and not hybrid:
        raise ValueError("--stone-veins only applies to Ore Siege.")
    if flash_flood is None:
        flash_flood = hybrid and flood_roll(seed)
    if flood_wet_floor is None:
        flood_wet_floor = hybrid and flash_flood
    if flood_spray is None:
        flood_spray = hybrid and flash_flood
    if flood_spray and not (hybrid and flash_flood):
        raise ValueError("--flood-spray requires an Ore Siege flash flood.")
    if flood_wet_floor and not (hybrid and flash_flood):
        raise ValueError("--flood-wet-floor requires an Ore Siege flash flood.")
    if flash_flood and not hybrid:
        raise ValueError("--flash-flood only applies to Ore Siege.")
    if living_bridge and not hybrid:
        raise ValueError("--living-bridge only applies to Ore Siege.")
    if shelf_chambers and not hybrid:
        raise ValueError("--shelf-chambers only applies to Ore Siege.")
    if settling_rubble and not hybrid:
        raise ValueError("--settling-rubble only applies to Ore Siege.")
    if pool_tiles is not None and not 1 <= pool_tiles <= MAX_POOL_TILES:
        raise ValueError(f"--pool-tiles must be between 1 and {MAX_POOL_TILES}.")
    if shallow_pool is None:
        shallow_pool = hybrid
    shallow_pool = shallow_pool or pool_tiles is not None
    if directional_wakes is None:
        directional_wakes = hybrid and shallow_pool
    if pond_ant_reflections is None:
        pond_ant_reflections = hybrid and shallow_pool
    if pond_ant_reflections and not (hybrid and shallow_pool):
        raise ValueError("--pond-ant-reflections requires Ore Siege ponds.")
    if directional_wakes and not (hybrid and shallow_pool):
        raise ValueError("--directional-pond-wakes requires Ore Siege ponds.")
    if flood_cutscene and not (hybrid and event_cutscene and flash_flood and shallow_pool):
        raise ValueError("--flood-cutscene requires Ore Siege, a flood-enabled match, ponds, and cutaways.")
    if shallow_pool and not hybrid:
        raise ValueError("--shallow-pool only applies to Ore Siege.")
    if discovery_fog is None:
        discovery_fog = hybrid
    if discovery_fog and not hybrid:
        raise ValueError("--fog only applies to Ore Siege.")
    if event_lighting is None:
        event_lighting = hybrid
    if event_lighting and not hybrid:
        raise ValueError("--event-lighting only applies to Ore Siege.")
    if cave_in_event and not hybrid:
        raise ValueError("--cave-in-event only applies to Ore Siege.")
    if hero_event and not hybrid:
        raise ValueError("--hero-event only applies to Ore Siege.")
    if starting_workers is not None and not hybrid:
        raise ValueError("--starting-workers only applies to Ore Siege.")
    if hybrid:
        starting_workers = starting_worker_count(seed, starting_workers)
    if not territory_damage and not hybrid:
        raise ValueError("--no-territory-bonus only applies to Ore Siege.")
    if not last_stand and not hybrid:
        raise ValueError("--no-last-stand only applies to Ore Siege.")
    if convert_survivors and not hybrid:
        raise ValueError("--convert-survivors only applies to Ore Siege.")
    if capture_ore_cooldown and not hybrid:
        raise ValueError("--capture-ore-cooldown only applies to Ore Siege.")
    if capture_garrison and not hybrid:
        raise ValueError("--capture-garrison only applies to Ore Siege.")
    if home_muster and not hybrid:
        raise ValueError("--home-muster only applies to Ore Siege.")
    if fort_workers and not hybrid:
        raise ValueError("--fort-workers only applies to Ore Siege.")
    if war and layout != "auto":
        raise ValueError("Siege modes use their own arena; omit --layout.")
    if mode != "war" and starting_ants is not None:
        raise ValueError("--starting-ants only applies to Ant War.")
    if not war and realtime:
        raise ValueError("--real-time only applies to Ant War or Ore Siege.")
    if not war and fortress_layout is not None:
        raise ValueError("--fortresses only applies to Ant War or Ore Siege.")
    if fortress_layout is None:
        fortress_layout = "auto"
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg must be installed and on PATH.")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an output filename ending in .mp4.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    siege_cues, tunnel_ticks, event_ticks, closeups = [], [], [], []
    playback = [] if war and not realtime else None
    playback_rates = [] if playback is not None else None
    pool_sites = [] if shallow_pool else None
    truce_cues = [] if hybrid else None
    cutaways = CutawayEvents(event_cutscene)
    preference = ("flash-flood" if flood_cutscene else "cave-in" if cave_in_cutscene
                  else "hero-rises" if hero_cutscene else "last-stand" if stand_cutscene else None)
    ore_follow_shots = [] if ore_follow else None
    retime = None
    hero_strike_ticks = [] if hybrid and (hero_strike_animation or hero_foot_dust) else None
    if war:
        match = war_match_length(seed, starting_ants=starting_ants, siege_cues=siege_cues,
                                 tunnel_ticks=tunnel_ticks, event_ticks=event_ticks,
                                 playback=playback, closeups=closeups, truce_cues=truce_cues,
                                 playback_rates=playback_rates, pool_sites=pool_sites,
                                 pool_tiles=pool_tiles,
                                 fortress_layout=fortress_layout,
                                 hybrid=hybrid, fort_workers=fort_workers,
                                 convert_survivors=convert_survivors, last_stand=last_stand, territory_damage=territory_damage,
                                 starting_workers=starting_workers, hero_event=hero_event, truce_event=truce_event, cave_in_event=cave_in_event, boulder_cave_in=boulder_cave_in,
                                 shelf_chambers=shelf_chambers, living_bridge=living_bridge, flash_flood=flash_flood,
                                 invader_kind=invader_kind, trapped_nest=trapped_nest,
                                 ore_follow_shots=ore_follow_shots, exact_finish=hybrid, cave_layout=cave_layout,
                                 hero_strike_ticks=hero_strike_ticks, home_muster=home_muster,
                                 capture_ore_cooldown=capture_ore_cooldown, capture_garrison=capture_garrison,
                                 bullet_ant=bullet_ant, bullet_ant_force=bullet_ant_force,
                                 fire_trio=fire_trio, fire_trio_force=fire_trio_force,
                                 acid_volley=acid_volley, acid_volley_force=acid_volley_force,
                                 **cutaways.preplay())
        if playback is not None:
            # Protected cues are present exactly once in the edit. Translate
            # their source ticks to the equivalent one-based playback frames.
            retime = first_playback_frames(playback)
            siege_cues = [replace(cue, tick=retime[cue.tick]) for cue in siege_cues]
            tunnel_ticks = [(retime[tick], kind) for tick, kind in tunnel_ticks]
            event_ticks = [(retime[tick], kind) for tick, kind in event_ticks]
            match = len(playback) / FPS
        duration = INTRO + match + REVEAL
    else:
        match = match_seconds(duration)
        if not silent:
            event_ticks = ore_sound_cues(Race(seed, layout), match*FPS)
    match_frames = round(match*FPS)
    reel_frames = (INTRO+REVEAL)*FPS + match_frames
    cutscene = cutaways.select(closeups,retime,preferred=preference,seed=seed)
    # Camera only: don't give the ore beat a cutaway slot or event caption.
    camera_shots = sorted([*closeups,*(ore_follow_shots or ())],key=lambda s:s.tick)
    for shot in ore_follow_shots or ():
        at = shot.payoff if retime is None else retime[shot.payoff]
        print(f"Follow colony {shot.team+1} to fort {shot.fort}; new warrior at "
              f"{(INTRO*FPS+at-1)/FPS:.2f}s.")
    pg.init()
    pg.display.set_mode((1, 1))
    try:
        if hybrid:
            race = OreSiege(seed, fortress_layout=fortress_layout, fort_workers=fort_workers,
                            convert_survivors=convert_survivors, last_stand=last_stand, territory_damage=territory_damage,
                            starting_workers=starting_workers, hero_event=hero_event, truce_event=truce_event, cave_in_event=cave_in_event, boulder_cave_in=boulder_cave_in,
                            shelf_chambers=shelf_chambers, living_bridge=living_bridge, invader_kind=invader_kind,
                            trapped_nest=trapped_nest, cave_layout=cave_layout, home_muster=home_muster,
                            capture_ore_cooldown=capture_ore_cooldown, capture_garrison=capture_garrison,
                            bullet_ant=bullet_ant, bullet_ant_force=bullet_ant_force,
                            fire_trio=fire_trio, fire_trio_force=fire_trio_force,
                            acid_volley=acid_volley, acid_volley_force=acid_volley_force)
        elif war:
            race = War(seed, starting_ants=starting_ants, fortress_layout=fortress_layout)
        else:
            race = Race(seed, layout)
        apply_colony_palette(race, seed, cave)
        truce_presentation = truce_cues[0] if truce_cues else None
        art = Art(race, seed, cave, truce_presentation=truce_presentation,
                  event_lighting=event_lighting, settling_rubble=settling_rubble,
                  discovery_fog=discovery_fog, pool_sites=pool_sites or (), stone_veins=stone_veins,
                  cave_depth=cave_depth,
                  hero_strike_ticks=hero_strike_ticks if hero_strike_animation or hero_foot_dust else None,
                  hero_foot_dust=hero_foot_dust, animate_hero_strikes=hero_strike_animation,
                  flood_wet_floor=flood_wet_floor, flood_spray=flood_spray,
                  directional_wakes=directional_wakes, pond_ant_reflections=pond_ant_reflections,
                  ore_pickup_art=ore_pickup_art, ant_cave_lighting=ant_cave_lighting,
                  light_shafts=light_shafts, large_light_shafts=large_light_shafts,
                  cave_skylight=cave_skylight, ceiling_skylight=ceiling_skylight, shaft_count=shaft_count,
                  shaft_temperature=shaft_temperature, ant_hats=ant_hats)
        canvas = pg.Surface(SIZE).convert()
        ui = ReelUI(ant_looks=art.ant_looks if hybrid else None)
        if cutscene is not None:
            looks = art.ant_looks
            if cutscene.kind == "bullet-ant":
                from reel_bullet_cutaway import BulletAntCutaway
                bullet = cutaways.bullets[0]
                team = bullet.team
                direction = tuple(a-b for a,b in zip(bullet.end, bullet.origin))
                cutaway = BulletAntCutaway(cave, race.teams[team].color,
                                          look=looks[team], direction=direction)
            elif cutscene.kind == "fire-trio":
                from reel_fire_cutaway import FireTrioCutaway
                fire = cutaways.fires[0]
                origin, end = fire.lanes[1]
                direction = tuple(a-b for a,b in zip(end,origin))
                cutaway = FireTrioCutaway(cave, race.teams[fire.team].color,
                                          look=looks[fire.team], direction=direction)
            elif cutscene.kind == "acid-volley":
                from reel_acid_cutaway import AcidVolleyCutaway
                acid = cutaways.acids[0]
                origin, end = acid.lanes[len(acid.lanes)//2]
                direction = tuple(a-b for a,b in zip(end,origin))
                cutaway = AcidVolleyCutaway(cave, race.teams[acid.team].color,
                                             look=looks[acid.team], direction=direction)
            elif cutscene.kind == "last-stand":
                from reel_stand_cutaway import LastStandCutaway
                stand = next(s for s in cutaways.stands if s.defender == cutscene.home_team
                             and (s.tick if retime is None else retime.get(s.tick)) ==
                             cutscene.frame-INTRO*FPS+1)
                cutaway = LastStandCutaway(cave, race.teams[stand.defender].color,
                                           race.teams[stand.attacker].color,
                                           defenders=stand.defenders,
                                           main_fort=stand.main_fort,
                                           defender_look=looks[stand.defender],
                                           attacker_look=looks[stand.attacker])
            elif cutscene.kind == "hero-rises":
                from reel_hero_entrance import HeroEntrance
                cutaway = HeroEntrance(cave, race.teams[cutscene.home_team].color,
                                       race.teams[cutscene.team].color,
                                       hero_look=looks[cutscene.home_team], attacker_look=looks[cutscene.team])
            elif cutscene.kind == "flash-flood":
                from reel_flood_cutaway import FloodCutaway
                owners = tuple(i for i in (cutscene.team, cutscene.home_team) if i is not None)
                colors = tuple(race.teams[i].color for i in owners)
                cutaway = FloodCutaway(cave, colors, looks=tuple(looks[i] for i in owners))
            elif cutscene.kind == "cave-in":
                from reel_cave_cutaway import CaveInCutaway
                owners = tuple(i for i in (cutscene.team, cutscene.home_team) if i is not None)
                colors = tuple(race.teams[i].color for i in owners)
                cutaway = CaveInCutaway(cave, colors,
                                  looks=tuple(looks[i] for i in owners))
            else:
                from reel_cutscene_art import TrappedNestCutaway
                cutaway = TrappedNestCutaway(cave, race.teams[cutscene.team].color,
                                           race.teams[cutscene.home_team].color,
                                           attacker_look=looks[cutscene.team])
        # Same-filesystem temp output avoids leaving a partial MP4 on failure.
        with tempfile.TemporaryDirectory(prefix=".ant-render-", dir=output.parent) as scratch:
            temp_video = Path(scratch, "reel.mp4")
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
                   f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "pipe:0"]
            audio_args, video_args = reel_encoding_args(lossless=lossless, preview=preview_encode or not hybrid)
            if not silent:
                audio = Path(scratch, "score.wav")
                soundtrack(audio, duration, siege_cues=siege_cues, tunnel_ticks=tunnel_ticks,
                           event_ticks=event_ticks, match_frames=match_frames, ore_siege=hybrid,
                           music=music, seed=seed)
                if cutscene is not None:
                    insert_soundtrack(audio, cutscene)
                cmd += ["-i", str(audio), *audio_args]
            cmd += [*video_args, "-movflags", "+faststart+write_colr" if hybrid and not lossless and not preview_encode else "+faststart", str(temp_video)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ffmpeg:
                assert ffmpeg.stdin is not None
                try:
                    focus_team, focus_frame = None, -FPS
                    victory = None
                    facing = FacingHistory()
                    for frame in range(reel_frames):
                        if cutscene is not None and frame == cutscene.frame:
                            label, beat_name = {
                                "hero-rises": ("The Last Guard", "Hero reveal"),
                                "cave-in": ("The Ceiling Gives", "Cave-in impact"),
                                "flash-flood": ("The Spillway", "Flood breakthrough"),
                                "last-stand": ("Hold the Line", "Last Stand shockwave"),
                                "bullet-ant": ("Bullet Ant cutaway", "Beam fires"),
                                "fire-trio": ("Fire Ant Trio cutaway", "Flame burst"),
                                "acid-volley": ("Acid Spitters cutaway", "Acid lands"),
                                "trapped-nest": ("Trapped Nest cutaway", "impact"),
                            }[cutscene.kind]
                            impact_frame = frame
                            if cutscene.kind == "bullet-ant":
                                hit_tick = cutaways.bullets[0].fired_at
                                impact_frame = INTRO*FPS + (hit_tick if retime is None else retime[hit_tick])-1
                            if cutscene.kind == "fire-trio":
                                hit_tick = cutaways.fires[0].fired_at
                                impact_frame = INTRO*FPS + (hit_tick if retime is None else retime[hit_tick])-1
                            if cutscene.kind == "acid-volley":
                                hit_tick = cutaways.acids[0].impact_tick
                                impact_frame = INTRO*FPS + (hit_tick if retime is None else retime[hit_tick])-1
                            if cutscene.kind == "cave-in":
                                hit_tick = cutaways.caves[0].fell_at
                                impact_frame = INTRO*FPS + (hit_tick if retime is None else retime[hit_tick])-1
                                label, beat_name = "Boulder cutaway", "Boulder impact"
                            print(f"{label} at {frame/FPS:.2f}s; {beat_name} at {(impact_frame+CUTSCENE_FRAMES)/FPS:.2f}s.")
                            for beat in range(CUTSCENE_FRAMES):
                                cutaway.draw(canvas, beat)
                                ffmpeg.stdin.write(pg.image.tobytes(canvas, "RGB"))
                        elapsed = (frame - INTRO * FPS) / FPS
                        if hybrid and frame >= INTRO*FPS+match_frames:
                            if victory is None:
                                from reel_victory import FortVictory, final_victory_site
                                owner, site = final_victory_site(race)
                                winner = race.teams[owner]
                                victory = FortVictory(cave, winner.name, winner.color,
                                                      main_fort=race.forts[site].home, look=art.ant_looks[owner])
                                at = (frame+(CUTSCENE_FRAMES if cutscene else 0))/FPS
                                print(f"Victory flag at {at:.2f}s (fort {site}).")
                            victory.draw(canvas, frame-INTRO*FPS-match_frames)
                            ffmpeg.stdin.write(pg.image.tobytes(canvas, "RGB"))
                            continue
                        live = 0 <= frame-INTRO*FPS < match_frames
                        battle_elapsed, speed = elapsed, 1.
                        ant_poses, motion_tick, shot = None, None, None
                        if live and war:
                            index = frame - INTRO*FPS
                            tick = index + 1 if playback is None else playback[index]
                            if playback_rates is not None:
                                speed = playback_rates[index]
                            extra_picture = (
                                playback is not None and speed < 1 and
                                index+1 < len(playback) and playback[index+1] == tick and
                                race.tick == tick-1)
                            previous = capture_positions(race.ants) if extra_picture else None
                            shot = active_closeup(camera_shots, tick)
                            if shot is None or not hybrid:
                                facing.clear()
                            while race.tick < tick:
                                before_facing = ({id(ant): (ant, x, y)
                                                  for ant,x,y,_,_ in facing_actors(race)}
                                                 if hybrid and shot is not None
                                                 and race.tick+1 == tick else None)
                                race.step()
                                if art.hit_spray is not None:
                                    art.hit_spray.observe(race)
                                if before_facing is not None:
                                    facing.update(before_facing, facing_actors(race))
                                if hybrid and flash_flood and race.tick == OPENING_TRAFFIC_SECONDS*FPS:
                                    race.configure_flood(pool_sites or ())
                                for pool in art.pools:
                                    pool.observe(race)
                                if art.discovery_fog is not None:
                                    art.discovery_fog.update(race)
                            if previous is not None:
                                ant_poses = midpoint_positions(race.ants, previous, race.cave)
                                motion_tick = tick-.5
                            battle_elapsed = (race.tick-1) / FPS
                        elif live:
                            old_lead = race.lead_changes
                            race.step()
                            if elapsed >= 5 and race.lead_changes > old_lead:
                                focus_team, focus_frame = race.previous_leader, frame
                        focus_age = frame - focus_frame
                        focus = ((focus_team, 1 - focus_age / FPS)
                                 if live and focus_team is not None and focus_age < FPS else None)
                        art.cave(canvas, race, show_deliveries=live, lead_focus=focus, closeup=shot,
                                 ant_poses=ant_poses, motion_tick=motion_tick, ant_facings=facing.poses)
                        if elapsed < 0:
                            ui.opening(canvas, race, INTRO - frame // FPS, frame=frame)
                        elif elapsed >= match:
                            if war:
                                ui.war_result(canvas, race)
                            else:
                                ui.result(canvas, race)
                        else:
                            if war:
                                ui.war_hud(canvas, race, battle_elapsed, speed=speed,
                                           truce_presentation=truce_presentation)
                            else:
                                ui.hud(canvas, race, elapsed, match)
                            if elapsed < .56:
                                panel(canvas, (MIDDLE - 66, 430, 132, 70), ORE, radius=4)
                                text(canvas, "GO!", MIDDLE, 438, 43, ORE, align="center")
                        ffmpeg.stdin.write(pg.image.tobytes(canvas, "RGB"))
                finally:
                    ffmpeg.stdin.close()
                if ffmpeg.wait():
                    raise RuntimeError("FFmpeg could not encode the race.")
            # Atomic no-clobber publish. An output that appeared while rendering wins.
            os.link(temp_video, output)
        return tuple(zip(race.teams, race.scores))
    finally:
        # Font handles cannot outlive SDL_ttf; batch renders reinitialize it.
        font.cache_clear()
        display_font.cache_clear()
        pg.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=30, help="seed for the cave and simulation")
    parser.add_argument("--output", type=Path, default=Path("ant-arena.mp4"))
    parser.add_argument("--layout", choices=("auto", *LAYOUTS), default="auto",
                        help="choose an arena layout or let the seed decide")
    parser.add_argument("--mode", choices=("ore", "war", "ore-siege"), default="ore",
                        help="play an ore race, Ant War, or Ore Siege")
    parser.add_argument("--starting-ants", type=int,
                        help=f"fix the War starting size; default rolls {MIN_ROLLED_ANTS}–{MAX_STARTING_ANTS} per colony")
    parser.add_argument("--duration", type=int, default=DEFAULT_DURATION,
                        help="total seconds for an ore race, including opener and reveal; War plays to a winner")
    parser.add_argument("--fortresses", choices=("auto", *FORTRESS_LAYOUTS),
                        help="choose the Ant War fortress spread or let the seed decide")
    parser.add_argument("--real-time", action="store_true", help="disable speed ramps and slow-motion close-ups in siege modes")
    parser.add_argument("--theme", choices=("auto", *PALETTES), default="auto",
                        help="seeded cave and colony colors; classic keeps the original look")
    cooldown = parser.add_mutually_exclusive_group()
    cooldown.add_argument("--capture-ore-cooldown", dest="capture_ore_cooldown", action="store_true",
                          help="Ore Siege: new captures wait eight seconds before accepting ore (default)")
    cooldown.add_argument("--no-capture-ore-cooldown", dest="capture_ore_cooldown", action="store_false",
                          help="Ore Siege: use immediate ore drop-offs for comparison")
    parser.set_defaults(capture_ore_cooldown=None)
    garrison = parser.add_mutually_exclusive_group()
    garrison.add_argument("--capture-garrison", dest="capture_garrison", action="store_true",
                          help="Ore Siege: reserve up to four existing warriors at captured enemy forts (default)")
    garrison.add_argument("--no-capture-garrison", dest="capture_garrison", action="store_false",
                          help="Ore Siege: leave all captors free for comparison")
    parser.set_defaults(capture_garrison=None)
    parser.add_argument("--home-muster", action="store_true",
                        help="experimental Ore Siege: ore creates warriors at home or the oldest held fort")
    parser.add_argument("--fort-workers", action="store_true",
                        help="Ore Siege experiment: every held fort spawns a worker every four seconds")
    parser.add_argument("--convert-survivors", action="store_true",
                        help="Ore Siege experiment: surviving ants switch sides after a final fort capture")
    parser.add_argument("--no-last-stand", action="store_true",
                        help="disable Ore Siege Last Stand for a comparison render")
    parser.add_argument("--no-territory-bonus", action="store_true",
                        help="disable Ore Siege territory damage for a comparison render")
    parser.add_argument("--starting-workers", type=int,
                        help=f"fix Ore Siege workers per colony (1–{MAX_STARTING_WORKERS}); default rolls " +
                             f"{MIN_ROLLED_WORKERS}–{MAX_STARTING_WORKERS} from the seed")
    hero_group = parser.add_mutually_exclusive_group()
    hero_group.add_argument("--hero-event",action="store_true",help="Ore Siege: enable Hero arrivals (default)")
    hero_group.add_argument("--no-hero-event",dest="hero_event",action="store_false",
                            help="Ore Siege: disable Hero arrivals")
    cave_group = parser.add_mutually_exclusive_group()
    cave_group.add_argument("--cave-in-event",action="store_true",help="Ore Siege: enable cave-ins (default)")
    cave_group.add_argument("--no-cave-in-event",dest="cave_in_event",action="store_false",
                            help="Ore Siege: disable cave-ins")
    parser.set_defaults(hero_event=None,cave_in_event=None)
    parser.add_argument("--boulder-cave-in", action="store_true",
                        help="legacy alias: cave-ins always drop a large boulder")
    truce = parser.add_mutually_exclusive_group()
    truce.add_argument("--truce-event", dest="truce_event", action="store_true",
                       help="Ore Siege: always allow a truce if the armies qualify")
    truce.add_argument("--no-truce", dest="truce_event", action="store_false",
                       help="Ore Siege: disable truces (default: around half of matches get one)")
    parser.set_defaults(truce_event=None)
    lighting = parser.add_mutually_exclusive_group()
    lighting.add_argument("--event-lighting", dest="event_lighting", action="store_true",
                          help="Ore Siege: enable wide event lighting (on by default)")
    lighting.add_argument("--no-event-lighting", dest="event_lighting", action="store_false",
                          help="Ore Siege: disable wide event lighting")
    parser.set_defaults(event_lighting=None)
    fog = parser.add_mutually_exclusive_group()
    fog.add_argument("--fog", dest="discovery_fog", action="store_true",
                     help="Ore Siege: reveal the cave as ants explore (on by default)")
    fog.add_argument("--no-fog", dest="discovery_fog", action="store_false",
                     help="Ore Siege: show the entire cave from the start")
    parser.set_defaults(discovery_fog=None)
    parser.add_argument("--settling-rubble", action="store_true",
                        help="Ore Siege: legacy alias: boulder debris physics is always enabled")
    pools = parser.add_mutually_exclusive_group()
    pools.add_argument("--shallow-pool", dest="shallow_pool", action="store_true",
                       help="Ore Siege: roll zero to four decorative pools (default)")
    pools.add_argument("--no-shallow-pool", dest="shallow_pool", action="store_false",
                       help="Ore Siege: disable the random pool roll")
    parser.set_defaults(shallow_pool=None)
    parser.add_argument("--pool-tiles", type=int,
                        help="Ore Siege: override the roll with one pond, up to 264 tiles where the cave fits")
    parser.add_argument("--shelf-chambers", action="store_true",
                        help="Ore Siege: try a short shelf and broad route to a camp")
    stone = parser.add_mutually_exclusive_group()
    stone.add_argument("--stone-veins", dest="stone_veins", action="store_true",
                       help="Ore Siege: add layered stone to cave walls and floors (default)")
    stone.add_argument("--no-stone-veins", dest="stone_veins", action="store_false",
                       help="Ore Siege: use the plain cave texture")
    parser.set_defaults(stone_veins=None)
    parser.add_argument("--cave-depth", action="store_true",
                        help="Ore Siege preview: wall bevels and close-up contact shadows")
    parser.add_argument("--living-bridge", action="store_true",
                        help="Ore Siege experiment: workers may form one temporary shortcut")
    floods = parser.add_mutually_exclusive_group()
    floods.add_argument("--flash-flood", dest="flash_flood", action="store_true",
                        help="Ore Siege: bypass the seed roll; still requires a pond and a fight")
    floods.add_argument("--no-flash-flood", dest="flash_flood", action="store_false",
                        help="Ore Siege: turn off flash floods")
    parser.set_defaults(flash_flood=None)
    wet_floor = parser.add_mutually_exclusive_group()
    wet_floor.add_argument("--flood-wet-floor", action="store_true",
                           help="darken swept rock after a flash flood (default)")
    wet_floor.add_argument("--no-flood-wet-floor", dest="flood_wet_floor", action="store_false")
    spray = parser.add_mutually_exclusive_group()
    spray.add_argument("--flood-spray", action="store_true", help="white droplets on the moving flood front (default)")
    spray.add_argument("--no-flood-spray", dest="flood_spray", action="store_false")
    parser.set_defaults(flood_wet_floor=None, flood_spray=None)
    traps = parser.add_mutually_exclusive_group()
    traps.add_argument("--trapped-nest", action="store_true",
                       help="Ore Siege: enable the Trapped Nest roll (default)")
    traps.add_argument("--no-trapped-nest", dest="trapped_nest", action="store_false",
                       help="Ore Siege: turn off Trapped Nest")
    parser.set_defaults(trapped_nest=None)
    cutaways = parser.add_mutually_exclusive_group()
    cutaways.add_argument("--event-cutscene", action="store_true",
                          help="Ore Siege: one eligible event cutaway per reel (default)")
    cutaways.add_argument("--no-event-cutscene", dest="event_cutscene", action="store_false",
                          help="Ore Siege: skip cutaways without disabling the events")
    parser.set_defaults(event_cutscene=None)
    parser.add_argument("--flood-cutscene", action="store_true",
                        help="Ore Siege preview: give the one cutaway slot to a selected flood")
    parser.add_argument("--cave-in-cutscene", action="store_true",
                        help="Ore Siege preview: give the one cutaway slot to a selected cave-in")
    ore_camera = parser.add_mutually_exclusive_group()
    ore_camera.add_argument("--ore-follow", dest="ore_follow", action="store_true",
                            help="Ore Siege: follow one early ore delivery if a clear shot is available (default)")
    ore_camera.add_argument("--no-ore-follow", dest="ore_follow", action="store_false",
                            help="Ore Siege: keep the opening battle wide until event shots")
    parser.set_defaults(ore_follow=None)
    parser.add_argument("--last-stand-cutscene", action="store_true",
                        help="Ore Siege preview: give the one cutaway slot to a selected Last Stand")
    parser.add_argument("--hero-cutscene", action="store_true",
                        help="Ore Siege preview: give the one cutaway slot to a selected Hero arrival close-up")
    bullet = parser.add_mutually_exclusive_group()
    bullet.add_argument("--bullet-ant", action="store_true",
                        help="Ore Siege: enable the seeded one-shot Bullet Ant event")
    bullet.add_argument("--bullet-ant-preview", action="store_true",
                        help="Ore Siege: bypass the Bullet Ant seed roll for a showcase")
    fire = parser.add_mutually_exclusive_group()
    fire.add_argument("--fire-ant", action="store_true",
                      help="Ore Siege: enable only the seeded Fire Ant Trio event (in default rotation)")
    fire.add_argument("--no-fire-ant", action="store_false", dest="fire_ant",
                      help="Ore Siege: disable the Fire Ant Trio roll")
    parser.set_defaults(fire_ant=None)
    fire.add_argument("--fire-ant-preview", action="store_true",
                      help="Ore Siege: bypass the Fire Ant Trio seed roll for a showcase")
    acid = parser.add_mutually_exclusive_group()
    acid.add_argument("--acid-spitters", action="store_true",
                      help="Ore Siege: enable only the seeded Acid Spitters fort volley (in default rotation)")
    acid.add_argument("--no-acid-spitters", action="store_false", dest="acid_spitters",
                      help="Ore Siege: disable the Acid Spitters roll")
    parser.set_defaults(acid_spitters=None)
    acid.add_argument("--acid-spitters-preview", action="store_true",
                      help="Ore Siege: bypass the Acid Spitters seed roll for a showcase")
    parser.add_argument("--invader", choices=INVADER_KINDS,
                        help="showcase one experimental Ore Siege species")
    hats = parser.add_mutually_exclusive_group()
    hats.add_argument("--ant-hats", action="store_true", dest="ant_hats",
                      help="Ore Siege: force hats for every colony")
    hats.add_argument("--no-ant-hats", action="store_false", dest="ant_hats",
                      help="Ore Siege: disable cosmetic headwear")
    parser.set_defaults(ant_hats=None)  # default: name-seeded hats or bare heads
    parser.add_argument("--music", choices=MUSIC_CHOICES, default="auto",
                        help="Ore Siege battle score; auto rotates approved tracks, variety includes previews")
    encoding = parser.add_mutually_exclusive_group()
    encoding.add_argument("--lossless", action="store_true", dest="lossless",
                          help="RGB/ALAC archival master (may not play on phones)")
    encoding.add_argument("--preview-encode", action="store_true", dest="preview_encode",
                          help="explicit lossy H.264/AAC preview, not a posting master")
    parser.add_argument("--silent", action="store_true", help="omit the original synth soundtrack")
    parser.add_argument("--cave-layout", choices=("auto", *CAVE_LAYOUTS), default="auto",
                        help="Ore Siege cave geometry; auto rotates the approved layouts")
    hero_motion = parser.add_mutually_exclusive_group()
    hero_motion.add_argument("--hero-strike-animation", action="store_true",
                             help="enable the Hero brace and lunge in Ore Siege close-ups (default)")
    hero_motion.add_argument("--no-hero-strike-animation", dest="hero_strike_animation",
                             action="store_false", help="use the original Hero pose")
    parser.set_defaults(hero_strike_animation=None)
    dust = parser.add_mutually_exclusive_group()
    dust.add_argument("--hero-foot-dust", action="store_true",
                      help="small dust bursts on Hero strikes in close-ups (default)")
    dust.add_argument("--no-hero-foot-dust", dest="hero_foot_dust", action="store_false")
    parser.set_defaults(hero_foot_dust=None)
    wakes = parser.add_mutually_exclusive_group()
    wakes.add_argument("--directional-pond-wakes", dest="directional_pond_wakes",
                       action="store_true", help="continuous circular footstep ripples in Ore Siege ponds (default)")
    wakes.add_argument("--no-directional-pond-wakes", dest="directional_pond_wakes",
                       action="store_false", help="use entry-only circular ripples")
    reflections = parser.add_mutually_exclusive_group()
    reflections.add_argument("--pond-ant-reflections", dest="pond_ant_reflections",
                             action="store_true", help="faint ant reflections in Ore Siege pond close-ups (default)")
    reflections.add_argument("--no-pond-ant-reflections", dest="pond_ant_reflections",
                             action="store_false", help="disable ant reflections")
    parser.set_defaults(directional_pond_wakes=None, pond_ant_reflections=None)
    pickup_art = parser.add_mutually_exclusive_group()
    pickup_art.add_argument("--ore-pickup-art", dest="ore_pickup_art", action="store_true",
                            help="mineral chips and a colored carried shard in Ore Siege (default)")
    pickup_art.add_argument("--no-ore-pickup-art", dest="ore_pickup_art", action="store_false")
    ant_light = parser.add_mutually_exclusive_group()
    ant_light.add_argument("--ant-cave-lighting", dest="ant_cave_lighting", action="store_true",
                           help="shell highlights and contact shadows in Ore Siege close-ups (default)")
    ant_light.add_argument("--no-ant-cave-lighting", dest="ant_cave_lighting", action="store_false")
    parser.set_defaults(ore_pickup_art=None, ant_cave_lighting=None)
    shafts = parser.add_mutually_exclusive_group()
    shafts.add_argument("--light-shafts", action="store_true",
                        help="preview seeded shafts of cave light in Ore Siege")
    shafts.add_argument("--large-light-shafts", action="store_true",
                        help="preview larger light shafts covering roughly 50 floor tiles")
    shafts.add_argument("--cave-skylight", action="store_true",
                        help="preview one chamber-scale skylight on suitable Ore Siege maps")
    shafts.add_argument("--ceiling-skylight", action="store_true",
                        help="force one ceiling shaft instead of the default seeded rotation")
    shafts.add_argument("--two-small-shafts", action="store_true",
                        help="force two small ceiling shafts instead of the default seeded rotation")
    shafts.add_argument("--no-light-shafts", action="store_true",
                        help="disable light shafts without changing other cave lighting")
    from reel_light_shafts import SKYLIGHT_TEMPERATURES
    parser.add_argument("--skylight-temperature", choices=SKYLIGHT_TEMPERATURES,
                        help="override the seeded ceiling shaft color (forces a shaft if none was rolled)")
    options = parser.parse_args()
    try:
        scores = render(options.output, options.seed, silent=options.silent, music=options.music, ant_hats=options.ant_hats, lossless=options.lossless, preview_encode=options.preview_encode, layout=options.layout,
                        duration=options.duration, mode=options.mode, home_muster=options.home_muster,
                        capture_ore_cooldown=options.capture_ore_cooldown, capture_garrison=options.capture_garrison,
                        starting_ants=options.starting_ants,
                        realtime=options.real_time, fortress_layout=options.fortresses, theme=options.theme,
                        fort_workers=options.fort_workers, convert_survivors=options.convert_survivors,
                        last_stand=not options.no_last_stand, territory_damage=not options.no_territory_bonus,
                        starting_workers=options.starting_workers, hero_event=options.hero_event, truce_event=options.truce_event,
                        cave_in_event=options.cave_in_event, boulder_cave_in=options.boulder_cave_in,
                        event_lighting=options.event_lighting,
                        settling_rubble=options.settling_rubble, discovery_fog=options.discovery_fog,
                        shallow_pool=options.shallow_pool, pool_tiles=options.pool_tiles,
                        shelf_chambers=options.shelf_chambers, stone_veins=options.stone_veins,
                        living_bridge=options.living_bridge, flash_flood=options.flash_flood,
                        cave_depth=options.cave_depth, invader_kind=options.invader,
                        bullet_ant=options.bullet_ant, bullet_ant_force=options.bullet_ant_preview,
                        fire_trio=options.fire_ant, fire_trio_force=options.fire_ant_preview,
                        acid_volley=options.acid_spitters, acid_volley_force=options.acid_spitters_preview,
                        trapped_nest=options.trapped_nest, event_cutscene=options.event_cutscene,
                        hero_cutscene=options.hero_cutscene, cave_in_cutscene=options.cave_in_cutscene,
                        flood_cutscene=options.flood_cutscene, stand_cutscene=options.last_stand_cutscene,
                        ore_follow=options.ore_follow, cave_layout=options.cave_layout,
                        hero_strike_animation=options.hero_strike_animation, hero_foot_dust=options.hero_foot_dust,
                        flood_wet_floor=options.flood_wet_floor, flood_spray=options.flood_spray,
                        directional_wakes=options.directional_pond_wakes,
                        pond_ant_reflections=options.pond_ant_reflections,
                        ore_pickup_art=options.ore_pickup_art, ant_cave_lighting=options.ant_cave_lighting,
                        light_shafts=options.light_shafts, large_light_shafts=options.large_light_shafts,
                        cave_skylight=options.cave_skylight, ceiling_skylight=options.ceiling_skylight,
                        two_small_shafts=options.two_small_shafts, no_light_shafts=options.no_light_shafts,
                        shaft_temperature=options.skylight_temperature)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Render failed: {exc}\n")
    label = (f"{starting_count(options.seed, options.starting_ants)} ants per colony, forts captured"
             if options.mode == "war" else f"{options.duration}s")
    if options.mode == "ore-siege":
        count = starting_worker_count(options.seed, options.starting_workers)
        label = f"Ore Siege, {count} starting workers per colony, forts captured"
    print(f"{options.output} (seed {options.seed}, {select_palette(options.seed, options.theme).name}, {label}): " +
          ", ".join(f"{team.name} {score}" for team, score in scores))


if __name__ == "__main__":
    main()
