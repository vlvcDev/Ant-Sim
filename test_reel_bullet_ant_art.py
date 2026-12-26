"""Battlefield art uses the authoritative one-shot geometry and layering."""
import unittest
from types import SimpleNamespace

import pygame as pg

from reel_ant_gen import ant_look
from reel_bullet_ant import BEAM_FLASH_TICKS, BulletAntEvent
from reel_bullet_ant_art import BulletAntPainter


class BulletAntArtTests(unittest.TestCase):
    BG = (117,95,78)
    CELL = 10

    def setUp(self):
        self.event = BulletAntEvent(30,0,0,(4.,6.5),(6.2,6.5),(7.2,6.5),(23.,6.5))
        self.cave = [[False]*24 for _ in range(14)]
        self.race = SimpleNamespace(bullet_ant=self.event,cave=self.cave,
                                    teams=[SimpleNamespace(color=(68,230,143))])
        self.painter = BulletAntPainter()

    def paint(self, tick, *, air=True, ground=True, visible=None, pools=(), view=None):
        surface = pg.Surface((240,140))
        surface.fill(self.BG)
        if ground:
            self.painter.ground(surface,self.race,tick,self.CELL,visible=visible,view=view,pools=pools)
        if air:
            self.painter.air(surface,self.race,tick,self.CELL,visible=visible,view=view,
                             looks=(ant_look("Bike"),))
        return surface

    def test_reveal_charge_and_retreat_are_visible_without_a_second_shot(self):
        blank = pg.image.tobytes(self.paint(0,ground=False),"RGB")
        self.assertEqual(pg.image.tobytes(self.paint(self.event.tick,ground=False),"RGB"),blank)
        t=self.event.fire_tick
        emerged = pg.image.tobytes(self.paint(t-28,ground=False),"RGB")
        charged = pg.image.tobytes(self.paint(t-7,ground=False),"RGB")
        self.assertNotEqual(emerged,blank)
        self.assertNotEqual(charged,emerged)
        self.event.fired_at=t
        backing = pg.image.tobytes(self.paint(self.event.retreat_tick+7,ground=False),"RGB")
        self.assertNotEqual(backing,blank)
        for time in (self.event.hidden_tick, self.event.hidden_tick+100):
            self.assertEqual(pg.image.tobytes(self.paint(time,ground=False),"RGB"),blank)

    def test_air_discharge_matches_immediate_width_and_draws_in_front_of_fog(self):
        t=self.event.fired_at=self.event.fire_tick
        only_base = lambda x,y: x<=4
        surface = self.paint(t,ground=False,visible=only_base)
        start_x = round(self.event.origin[0]*self.CELL)
        end_x = round(self.event.end[0]*self.CELL)
        center = round(self.event.origin[1]*self.CELL)
        r = round(self.event.half_width*self.CELL)
        for x in (start_x+38,(start_x+end_x)//2,end_x-1):
            self.assertNotEqual(surface.get_at((x,center))[:3],self.BG)
            for y in (center+r-1,center-r+1):
                self.assertNotEqual(surface.get_at((x,y))[:3],self.BG)
            for y in (center+r+22,center-r-22):
                self.assertEqual(surface.get_at((x,y))[:3],self.BG)
        self.assertEqual(surface.get_at((end_x+4,center))[:3],self.BG)
        none_visible = self.paint(t,ground=False,visible=lambda x,y: x>4)
        self.assertEqual(none_visible.get_at((150,center))[:3],self.BG)

    def test_core_stays_broad_and_luminous_through_the_middle_of_the_discharge(self):
        t = self.event.fired_at = self.event.fire_tick
        x,y = 169,65
        held = self.paint(t+BEAM_FLASH_TICKS//2,ground=False)
        # Sample the center and both interior edges, away from muzzle flare.
        for point in ((x,y),(x,y-10),(x,y+10),(109,y)):
            r,g,b,_ = held.get_at(point)
            self.assertGreaterEqual(r,220)
            self.assertGreaterEqual(g,175)
        resolved = self.paint(t+BEAM_FLASH_TICKS+7,ground=False)
        self.assertEqual(resolved.get_at((x,y))[:3],self.BG)

    def test_impact_crown_and_afterimage_obey_the_field_clip(self):
        t = self.event.fired_at = self.event.fire_tick
        surface = pg.Surface((240,140))
        surface.fill(self.BG)
        field = pg.Rect(16,50,200,30)
        surface.set_clip(field)
        for when in (t,t+10,t+20):
            self.painter.air(surface,self.race,when,self.CELL)
            self.assertEqual(surface.get_clip(),field)
        for point in ((80,49),(80,80),(15,65),(216,65)):
            self.assertEqual(surface.get_at(point)[:3],self.BG)

    def test_scar_stays_where_landed_but_not_over_walls_water_or_hidden_floor(self):
        self.event.fired_at=self.event.fire_tick
        t=self.event.hidden_tick+150
        self.cave[6][15]=True
        pools=[SimpleNamespace(cells=((17,6),))]
        allowed = lambda x,y: x<20
        surface = self.paint(t,air=False,visible=allowed,pools=pools)
        for x in (125,145,185,195):
            self.assertNotEqual(surface.get_at((x,65))[:3],self.BG)
        for point in ((125,38),(155,65),(175,65),(215,65),(237,65)):
            self.assertEqual(surface.get_at(point)[:3],self.BG)
        self.assertEqual(pg.image.tobytes(surface,"RGB"),
                         pg.image.tobytes(self.paint(t+40,air=False,visible=allowed,pools=pools),"RGB"))

    def test_canceled_event_never_reaches_air_or_ground_for_fire_or_retreat(self):
        t=self.event.fire_tick
        self.event.cancelled_at=t-19
        for when in (t-1,t,t+10,t+40,t+100):
            self.assertEqual(pg.image.tobytes(self.paint(when),"RGB"),
                             pg.image.tobytes(self.paint(0),"RGB"))

    def test_decaling_is_deterministic_and_live_mask_is_not_cached(self):
        t = self.event.fired_at = self.event.fire_tick
        base=pg.image.tobytes(self.paint(t+4),"RGB")
        self.painter=BulletAntPainter()
        self.assertEqual(pg.image.tobytes(self.paint(t+4),"RGB"),base)
        # A shifted camera crop does not shift the world-coordinate scar.
        view=pg.Rect(129,40,65,55)
        cut = self.paint(t+150,view=view)
        full = self.paint(t+150)
        self.assertEqual(pg.image.tobytes(cut.subsurface(view),"RGB"),
                         pg.image.tobytes(full.subsurface(view),"RGB"))
        self.cave[6][16]=True
        self.assertNotEqual(self.paint(t+150).get_at((163,65)),full.get_at((163,65)))


if __name__ == "__main__":
    unittest.main()
