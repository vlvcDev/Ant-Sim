from types import SimpleNamespace as NS
from unittest import TestCase

import pygame as pg

from reel_flash_flood import FlashFlood, Spillway, WARNING,HOLD
from reel_flood_wet_floor import WetFloor,wet_floor_alpha
from reel_hero_dust import HeroFootDust,spaced_strikes


class DramaticFxTests(TestCase):
    def test_dust_stays_sparse_and_honors_visibility(self):
        self.assertEqual(spaced_strikes([5,10,15,23,28,41]),{5,23,41})
        hero=NS(x=3,y=3,angle=0)
        race=NS(hero_unit=hero,tick=21,cave=[[0]*8 for _ in range(8)])
        dust=HeroFootDust([21])
        palette=NS(edge=(145,151,115))
        blocked=pg.Surface((80,80))
        clean=pg.image.tobytes(blocked,"RGB")
        dust.draw(blocked,race,23,10,palette,lambda x,y:False)
        self.assertEqual(pg.image.tobytes(blocked,"RGB"),clean)
        dust.draw(blocked,race,23,10,palette)
        self.assertNotEqual(pg.image.tobytes(blocked,"RGB"),clean)
        self.assertEqual((hero.x,hero.y,hero.angle,race.tick),(3,3,0,21))
        future=pg.Surface((80,80))
        dust.draw(future,race,36,10,palette)
        self.assertEqual(pg.image.tobytes(future,"RGB"),clean)

    def test_wet_floor_only_paints_swept_floor_and_drains(self):
        e=FlashFlood(Spillway((0,1),(1,0),(((1,1),),((2,1),(2,2)))),10)
        t=e.warned_at+WARNING+HOLD+e.crest+19
        self.assertEqual(wet_floor_alpha(e,(1,1),t),0)
        e.burst_at=e.warned_at+WARNING
        self.assertEqual(wet_floor_alpha(e,(1,1),e.burst_at),0)
        from reel_flood_fluid import flow_for
        flow_for(e,e.crest+HOLD+19,lambda x,y:(x,y)!=(2,2))
        self.assertGreater(wet_floor_alpha(e,(1,1),t),0)
        self.assertEqual(wet_floor_alpha(e,(1,1),t+220),0)
        self.assertEqual(wet_floor_alpha(e,(4,4),t),0)
        cave=[[0]*5 for _ in range(5)]
        cave[2][2]=1
        terrain=pg.Surface((50,50));terrain.fill((80,102,85))
        frame=terrain.copy()
        wet=WetFloor()
        wet.draw(frame,e,t,10,terrain,cave,lambda x,y:False)
        self.assertEqual(pg.image.tobytes(frame,"RGB"),pg.image.tobytes(terrain,"RGB"))
        wet.draw(frame,e,t,10,terrain,cave)
        self.assertNotEqual(frame.get_at((15,15)),terrain.get_at((15,15)))
        self.assertEqual(frame.get_at((25,25)),terrain.get_at((25,25)))
        self.assertEqual(frame.get_at((45,45)),terrain.get_at((45,45)))

    def test_spray_is_deterministic_and_limited_to_the_advancing_crest(self):
        from reel_flood_art import draw_spray, spray_packets, SPRAY_LIFE

        event=FlashFlood(Spillway((0,1),(1,0),(((1,1),),((2,1),(2,2)))),10)
        from reel_flood_fluid import flow_for
        frame=flow_for(event,0,lambda x,y:True)
        packets=spray_packets(event,10,frame,0)
        self.assertEqual(packets,spray_packets(event,10,frame,0))
        self.assertTrue(packets)
        self.assertTrue(all((p[1],p[2])==(1,1) and (p[3],p[4])==(1,0) for p in packets))
        def snap(t, visible):
            frame=pg.Surface((50,50))
            draw_spray(frame,packets,t,10,visible)
            return pg.image.tobytes(frame,"RGB")
        blank=snap(-1,lambda x,y:True)
        self.assertEqual(snap(0,lambda x,y:False),blank)
        live=packets[0][0]+1
        self.assertEqual(snap(live,lambda x,y:x!=2),blank)
        self.assertNotEqual(snap(live,lambda x,y:True),blank)
        self.assertEqual(snap(packets[-1][0]+SPRAY_LIFE,lambda x,y:True),blank)
