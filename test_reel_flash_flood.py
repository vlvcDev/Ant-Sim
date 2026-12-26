from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

from reel_flash_flood import (MAX_FOOTPRINT, MIN_FOOTPRINT, FlashFlood, Spillway,
                              WARNING, flood_roll, flood_step, spillways)
from reel_hybrid import OreSiege
from reel_pool import PoolSite
from reel_war import WarAnt
from reel_war_map import WarMap
from render_reel import render


class FlashFloodTests(unittest.TestCase):
    def test_independent_seed_roll_is_stable_and_near_thirty_percent(self):
        sample = [flood_roll(seed) for seed in range(1000)]
        self.assertEqual(sample,[flood_roll(seed) for seed in range(1000)])
        self.assertTrue(.25 < sum(sample)/len(sample) < .35)

    def test_default_and_overrides_reach_the_actual_preplay(self):
        cases = (
            ("ore-siege", 902, {}, True),
            ("ore-siege", 901, {}, False),
            ("ore-siege", 901, {"flash_flood": True}, True),
            ("ore-siege", 902, {"flash_flood": False}, False),
            ("war", 902, {}, False),
        )
        for mode, seed, options, expected in cases:
            with self.subTest(mode=mode,seed=seed,options=options), TemporaryDirectory() as temp:
                with (patch.dict("os.environ",{"SDL_VIDEODRIVER":"dummy","SDL_AUDIODRIVER":"dummy"}),
                      patch("render_reel.shutil.which",return_value="/ffmpeg"),
                      patch("render_reel.war_match_length",return_value=1) as preplay,
                      patch("render_reel.Art",side_effect=RuntimeError("art reached"))):
                    with self.assertRaisesRegex(RuntimeError,"art reached"):
                        render(Path(temp)/"test.mp4",seed,mode=mode,silent=True,**options)
                    self.assertIs(preplay.call_args.kwargs["flash_flood"],expected)

    def test_buffer_scout_uses_same_flash_flood_roll_as_renderer(self):
        from buffer_publish import choose_seed

        def preplay(seed, *, flash_flood, pool_sites, playback, event_ticks, **kwargs):
            self.assertIs(flash_flood, seed == 902)
            self.assertEqual(pool_sites, [] if seed == 902 else None)
            playback.extend([0]*1590)
            if flash_flood:
                event_ticks.append((600,"flash-flood"))
        with patch("render_reel.war_match_length", side_effect=preplay):
            self.assertEqual(choose_seed(((901,"moss"),(902,"moss"))),(902,"moss",60))

    def test_pond_water_only_uses_connected_floor(self):
        cave = [[0]*60 for _ in range(100)]
        for y in range(100):
            cave[y][28] = 1
        world = SimpleNamespace(open=lambda x,y: not cave[int(y)][int(x)])
        pond = PoolSite(21,38,2,2)
        lanes = tuple(spillways(world,(pond,)))
        self.assertTrue(lanes)
        for lane in lanes:
            self.assertIn(lane.source,pond.cells)
            prior = (lane.source,)
            for row in lane.layers:
                for x,y in row:
                    self.assertLess(x,28)
                    self.assertNotIn((x,y),pond.cells)
                    self.assertTrue(any(abs(x-a)+abs(y-b)==1 for a,b in prior))
                self.assertTrue(set(row).isdisjoint(prior))
                prior = row

    def test_open_chamber_gets_a_wide_connected_surge(self):
        world = SimpleNamespace(open=lambda x,y: 2 < x < 57 and 16 < y < 94)
        pond = PoolSite(25,50,3,3)
        lanes = tuple(spillways(world,(pond,)))
        self.assertTrue(lanes)
        lane = max(lanes,key=lambda option:len(option.cells))
        self.assertTrue(MIN_FOOTPRINT <= len(lane.cells) <= MAX_FOOTPRINT)
        self.assertGreaterEqual(len(lane.cells),100)
        self.assertGreater(len({x for x,y in lane.cells}), 9)
        self.assertGreater(len({y for x,y in lane.cells}), 9)
        self.assertEqual(len(lane.cells),sum(map(len,lane.layers)))
        self.assertTrue(lane.cells.isdisjoint(pond.cells))

    def test_crest_pushes_both_sides_without_crossing_walls(self):
        cave = [[0]*60 for _ in range(100)]
        for y in range(100):
            cave[y][28] = 1
        world = WarMap.__new__(WarMap)
        world.tiles = cave
        r = SimpleNamespace(map=world)
        a = WarAnt(24.5,40.3,{"id":0},False,0.,.1,0)
        b = WarAnt(24.5,40.7,{"id":1},False,0.,.1,0)
        r.ants=[a,b]
        hp = [a.hp,b.hp]
        lane = Spillway((23,40),(1,0),tuple(((x,40),) for x in range(24,28)))
        r.flash_flood = FlashFlood(lane,100)
        for r.tick in range(100,100+WARNING):
            flood_step(r)
        self.assertAlmostEqual(a.x,24.5)
        self.assertFalse(r.flash_flood.crossed)
        # Isolate the movement/geometry rule from the newer physical
        # submersion and impact lethality. Those have their own tests.
        with patch("reel_flash_flood.dangerous_water",return_value=False), patch("reel_flash_flood.wall_contact",return_value=None):
            for r.tick in range(100+WARNING,100+r.flash_flood.duration):
                flood_step(r)
        self.assertEqual({team for team,_ in r.flash_flood.crossed.values()},{0,1})
        self.assertGreater(a.x,26)
        self.assertLess(max(a.x,b.x),28)
        self.assertEqual([a.hp,b.hp],hp)
        self.assertEqual(len(r.ants),2)
        self.assertEqual(cave[40][28],1)

    def test_exposure_drowns_pinned_ants_but_leaving_the_current_stops_damage(self):
        # Hold the three actors against an obstruction to exercise the timed
        # submersion rule, without the rest of the match moving them.
        world = SimpleNamespace(open=lambda x, y: True, slide=lambda x,y,tx,ty: (x,y))
        worker = WarAnt(24.5,40.5,{"id":0},False,0.,.1,0,worker=True,hp=3)
        warrior = WarAnt(24.5,40.5,{"id":1},False,0.,.1,0,hp=6)
        escapee = WarAnt(24.5,40.5,{"id":2},False,0.,.1,0,hp=6)
        shallow = WarAnt(26.5,42.5,{"id":3},False,0.,.1,0)
        lane = Spillway((23,40),(1,0),tuple(tuple((x,y) for y in range(38,43))
                                           for x in range(24,27)))
        match = SimpleNamespace(map=world, ants=[worker,warrior,escapee,shallow],
                                flash_flood=FlashFlood(lane,100), noncombat_defeats=[],
                                last_loss={}, external_hits=[])
        match.note_external_damage = MethodType(OreSiege.note_external_damage, match)
        start = 100+WARNING
        for match.tick in range(start, start+36):
            if match.tick == start+1:
                self.assertEqual(escapee.hp, 2)
                escapee.x = 23.5  # Dry side of the spillway.
            flood_step(match)

        self.assertEqual(match.ants, [escapee])
        self.assertEqual(escapee.hp,2)
        self.assertLessEqual(shallow.hp,0)
        self.assertEqual([row[3] for row in match.flash_flood.drowned], [0,1,3])
        self.assertEqual(match.noncombat_defeats, match.flash_flood.drowned)
        self.assertEqual(match.last_loss[0],start)
        self.assertEqual(match.last_loss[1],start+1)
        self.assertGreater(match.last_loss[3],start)
        self.assertFalse(match.flash_flood.carried)
        self.assertFalse(match.flash_flood.submerged)
        self.assertEqual([hit.team for hit in match.external_hits if hit.fatal], [0,1,3])
        self.assertTrue(all(hit.damage > 0 for hit in match.external_hits))
        self.assertIn(3, {hit.team for hit in match.external_hits})

    def test_actual_depth_and_velocity_determine_submersion_risk(self):
        from reel_flash_flood import dangerous_water
        self.assertFalse(dangerous_water(.12,.5))
        self.assertFalse(dangerous_water(.25,.02))
        self.assertTrue(dangerous_water(.25,.18))
        self.assertTrue(dangerous_water(.4,0.))

    def test_strong_flood_wall_contact_is_fatal_but_not_drowning(self):
        cave=[[0]*60 for _ in range(100)]
        for y in range(100):cave[y][28]=1
        world=WarMap.__new__(WarMap);world.tiles=cave
        a=WarAnt(27.8,40.5,{"id":0},False,0.,.1,0,hp=8)
        event=FlashFlood(Spillway((26,40),(1,0),(((27,40),),)),100)
        match=SimpleNamespace(map=world,ants=[a],flash_flood=event,
                              tick=100+WARNING,noncombat_defeats=[],last_loss={},external_hits=[])
        match.note_external_damage=MethodType(OreSiege.note_external_damage,match)
        flood_step(match)
        self.assertFalse(match.ants)
        self.assertEqual(len(event.crushed),1)
        self.assertFalse(event.drowned)
        self.assertFalse(event.sinking)
        self.assertEqual(event.crushed[0].rock,(28,40))
        self.assertTrue(match.external_hits[-1].fatal)
        self.assertFalse(event.carried)
        self.assertFalse(event.tumbles)

    def test_external_removal_prunes_only_live_flood_motion(self):
        a=WarAnt(24.5,40.5,{"id":0},False,0.,.1,0)
        b=WarAnt(24.5,40.5,{"id":1},False,0.,.1,0)
        event=FlashFlood(Spillway((23,40),(1,0),(((24,40),),)),100)
        event.carried={a:(20,1,1,0),b:(20,1,1,0)}
        event.submerged={a:3,b:2}
        event.crossed={a:(0,True),b:(1,True)}
        from reel_flood_tumble import Tumble
        event.tumbles={a:Tumble.catch(a,100,1),b:Tumble.catch(b,100,-1)}
        event.prune_carried([b])
        self.assertNotIn(a,event.tumbles)
        self.assertIn(b,event.tumbles)
        self.assertEqual(event.carried,{b:(20,1,1,0)})
        self.assertEqual(event.submerged,{b:2})
        self.assertIn(a,event.crossed)  # Flood statistics still count casualties.

    def test_dry_map_never_triggers(self):
        match = OreSiege(900)
        match.configure_flood(())
        self.assertEqual(match._spillways,())
        self.assertIsNone(match.flash_flood)


class FloodArtTests(unittest.TestCase):
    def test_foam_traces_only_the_leading_edge(self):
        from reel_flood_art import foam_edges
        arrivals = {(4,5): 0,(5,5): 1,(5,6): 2,(6,5): 2}
        self.assertEqual(set(foam_edges({(4,5),(5,5)},arrivals)),{(5,5,0,1),(5,5,1,0)})
        self.assertEqual(set(foam_edges(set(arrivals),arrivals)),set())

    def test_crest_widens_only_where_it_turns_against_a_wall(self):
        import pygame as pg

        from reel_flood_art import FOAM, bend_side, draw_crest

        cave = [[0]*6 for _ in range(6)]
        cave[3][4] = 1
        edge = (3,3,0,1)
        self.assertEqual(bend_side(edge,(1,0),cave),1)
        self.assertEqual(bend_side(edge,(0,1),cave),0)
        self.assertEqual(bend_side(edge,(-1,0),cave),0)
        cave[3][4] = 0
        self.assertEqual(bend_side(edge,(1,0),cave),0)

        base = pg.Surface((60,60))
        draw_crest(base,edge,10,0,.5)
        early = pg.Surface((60,60))
        draw_crest(early,edge,10,1,0)
        turn = pg.Surface((60,60))
        draw_crest(turn,edge,10,1,.5)
        self.assertEqual(base.get_at((39,38))[:3], (0,0,0))
        self.assertEqual(turn.get_at((39,38))[:3], FOAM)
        self.assertEqual(early.get_at((39,35))[:3], (0,0,0))
        self.assertEqual(turn.get_at((39,35))[:3], FOAM)
        self.assertEqual(turn.get_at((40,38))[:3], (0,0,0))
        self.assertEqual(turn.get_at((39,40))[:3], (0,0,0))
        # Rotate the same turn through the other orientations.
        for side, wall, pushed_north in (
                ((3,3,0,-1), (4,3), (1,0)),
                ((3,3,1,0), (3,2), (0,-1)),
                ((3,3,-1,0), (3,4), (0,1))):
            wx,wy = wall
            cave[wy][wx] = 1
            self.assertEqual(bend_side(side, pushed_north, cave), sum(pushed_north))
            cave[wy][wx] = 0

    def test_bend_foam_disappears_after_arrival_and_stays_in_discovered_floor(self):
        import pygame as pg

        from reel_flash_flood import FRONT_TICKS
        from reel_flood_art import FOAM, FloodPainter

        start = 100 + WARNING
        event = FlashFlood(Spillway((2,3),(1,0),(((3,3),),((3,4),))),100)
        cave = [[0]*6 for _ in range(6)]
        cave[3][4] = 1
        terrain = pg.Surface((60,60))
        terrain.fill((42,69,53))
        painter = FloodPainter()
        point = (39,39)
        before = terrain.copy()
        painter.draw(before,event,start,10,terrain,cave)
        self.assertEqual(before.get_at(point)[:3], FOAM)
        for tick,visible in ((start+FRONT_TICKS,None),
                             (start,lambda x,y: (x,y)!=(3,4))):
            out = terrain.copy()
            painter.draw(out,event,tick,10,terrain,cave,visible=visible)
            self.assertNotEqual(out.get_at(point)[:3], FOAM)

    def test_sinking_body_and_bubbles_are_brief_and_fog_gated(self):
        import pygame as pg
        from reel_flood_deaths import SinkingAnt
        from reel_flood_death_art import draw_flood_deaths,SINK_TICKS
        from reel_flood_fluid import flow_for
        start=100+WARNING
        event=FlashFlood(Spillway((2,3),(1,0),tuple(((x,3),) for x in range(3,15))),100)
        terrain=pg.Surface((180,80));terrain.fill((42,69,53))
        cave=[[0]*18 for _ in range(8)]
        flow_for(event,30,lambda x,y:True)
        event.sinking.append(SinkingAnt(start,3.5,3.5,0,True,False,0.,.5,(1.,0.)))
        teams=[SimpleNamespace(color=(180,210,90))]
        def sample(age,visible=None):
            s=terrain.copy()
            draw_flood_deaths(s,event,start+age,10,cave,visible,teams,[None],True)
            return pg.image.tobytes(s,"RGB")
        clean=pg.image.tobytes(terrain,"RGB")
        self.assertTrue(sample(4)!=clean)
        self.assertTrue(sample(4)!=sample(17))
        self.assertTrue(sample(24)!=clean)
        self.assertTrue(sample(SINK_TICKS)==clean)
        self.assertTrue(sample(4,lambda x,y:False)==clean)

    def test_flood_ripples_emit_only_for_living_ants_at_render_pose(self):
        import pygame as pg
        from reel_flood_art import FloodPainter
        start=100+WARNING
        event=FlashFlood(Spillway((2,3),(1,0),(((3,3),),((4,3),))),100)
        cave=[[0]*8 for _ in range(8)]
        terrain=pg.Surface((80,80));terrain.fill((42,69,53))
        a=WarAnt(4.5,3.5,{"id":0},False,0.,.1,0)
        event.carried[a]=(20,1,1,0)
        painter=FloodPainter()
        tick=start+8
        absent=terrain.copy()
        painter.draw(absent,event,tick,10,terrain,cave,ants=[])
        self.assertFalse(painter.ripples)
        # Source must be at the same interpolated pose as the live sprite.
        live=terrain.copy()
        painter.draw(live,event,tick,10,terrain,cave,ants=[a],ant_poses={a:(3.5,3.5)})
        self.assertNotEqual(pg.image.tobytes(absent,"RGB"),pg.image.tobytes(live,"RGB"))
        self.assertEqual(list(painter.ripples),[(8,35.,35.)])
        # Repeated fractional frames don't emit duplicates or move existing rings.
        painter.draw(terrain.copy(),event,tick+.5,10,terrain,cave,ants=[a],ant_poses={a:(3.7,3.5)})
        self.assertEqual(list(painter.ripples),[(8,35.,35.)])
        painter.draw(terrain.copy(),event,tick+1,10,terrain,cave,ants=[])
        self.assertEqual(list(painter.ripples),[(8,35.,35.)])
        self.assertNotIn(a,painter.ripple_last)
        painter.draw(terrain.copy(),event,tick+2,10,terrain,cave,ants=[a],ant_poses={a:(2.5,3.5)})
        self.assertEqual(list(painter.ripples),[(8,35.,35.)])

    def test_flood_tiles_use_the_same_tint_as_the_pond(self):
        import pygame as pg

        from reel_flood_art import FloodPainter
        from reel_palette import PALETTES
        from reel_pool import MineralPool

        terrain = pg.Surface((60,60))
        terrain.fill((42,69,53))
        terrain.set_at((34,34),(65,79,68))
        floor = [[0]*6 for _ in range(6)]
        pond = MineralPool(PoolSite(2,2,3,3),PALETTES["moss"],10,terrain=terrain,cave=floor)
        event = FlashFlood(Spillway((2,3),(1,0),(((3,3),),)),100)
        painter = FloodPainter()
        painter.draw(terrain.copy(),event,100+WARNING,10,terrain,floor)
        water = painter.tiles[3,3]
        for x,y in ((4,4),(5,5),(3,7)):
            self.assertEqual(water.get_at((x,y))[:3],pond.base.get_at((10+x,10+y))[:3])
