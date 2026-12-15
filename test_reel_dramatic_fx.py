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
