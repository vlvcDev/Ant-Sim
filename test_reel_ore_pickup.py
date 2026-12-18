from math import pi
from types import SimpleNamespace
import unittest

import pygame as pg

from reel_art import Art, CELL, FIELD, SIZE
from reel_hybrid import OreSiege
from reel_ore import chip_origin, site_styles
from reel_ore_pickup import CHIP_LIFE, OreChip, OrePickups


class OrePickupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pg.init()
        pg.display.set_mode((1,1))

    def test_real_extractions_leave_match_state_unchanged(self):
        seed = 47
        reference = OreSiege(seed,cave_layout="grand-caverns")
        observed = OreSiege(seed,cave_layout="grand-caverns")
        effects = OrePickups(observed,site_styles(seed,observed.food),CELL)
        for _ in range(128):
            reference.step()
            observed.step()
        self.assertTrue(effects.bursts)
        self.assertTrue(effects.carriers)
        self.assertEqual(reference.food,observed.food)
        self.assertEqual(reference.ore_delivered,observed.ore_delivered)
        self.assertEqual(reference.economy_rng.getstate(),observed.economy_rng.getstate())
        def actors(race):
            return [(a.x,a.y,a.hp,getattr(a,'cargo',False),getattr(a,'dig_ticks',0),a.colony["id"]) for a in race.ants]
        self.assertEqual(actors(reference),actors(observed))

    def test_disappearing_cluster_has_variant_aware_chip_origin(self):
        vein = {"position": (5,7), "size": 2, "initial": 24, "value": 20}
        position = chip_origin(vein,21,10,(0,0))
        flipped = chip_origin(vein,21,10,(0,1))
        self.assertNotEqual(position[0],flipped[0])
        self.assertAlmostEqual(position[1],flipped[1],delta=1)
        self.assertTrue(44 <= position[0] < 76)

    def test_spray_is_timed_and_clipped_and_carried_shard_is_directional(self):
        race = OreSiege(47)
        painter = OrePickups(race,site_styles(47,race.food),CELL)
        race.cave = [[0]*20 for _ in range(20)]
        center = 8*CELL,8*CELL
        painter.bursts.append(OreChip(100,1,center))
        canvas = pg.Surface((20*CELL,20*CELL))
        view = canvas.get_rect()
        def frame(tick,visible=None):
            canvas.fill((12,18,24))
            painter.draw(canvas,tick,view,visible)
            return pg.image.tobytes(canvas,"RGB")
        neutral = frame(99)
        self.assertEqual(frame(100+CHIP_LIFE),neutral)
        self.assertEqual(frame(105,lambda x,y:False),neutral)
        self.assertNotEqual(frame(105),neutral)
        race.cave[8][8] = 1
        self.assertEqual(frame(105),neutral)
        race.cave[8][8] = 0
        ant = next(a for a in race.ants if a.worker)
        ant.cargo = True
        painter.carriers[ant] = (100,1)
        self.assertTrue(painter.draw_carried(canvas,ant,*center,0.,108))
        east = pg.image.tobytes(canvas,"RGB")
        frame(99)
        self.assertTrue(painter.draw_carried(canvas,ant,*center,pi,108))
        self.assertNotEqual(pg.image.tobytes(canvas,"RGB"),east)
        ant.cargo = False
        self.assertFalse(painter.draw_carried(canvas,ant,*center,pi,108))

    def test_pickup_fx_stay_out_of_the_wide_view(self):
        race = OreSiege(47)
        before = Art(race,47)
        after = Art(race,47,ore_pickup_art=True)
        # Pick visible floor away from forts/ants so later art can't hide the chip.
        from math import hypot
        cx,cy = next((x,y) for y in range(25,len(race.cave)-3)
                     for x in range(3,len(race.cave[y])-3)
                     if not any(race.cave[j][i] for j in range(y-2,y+3)
                                for i in range(x-2,x+3))
                     and all(hypot(x-f.center[0],y-f.center[1]) > 6 for f in race.forts))
        race.tick = 55
        x,y = cx*CELL+CELL//2,cy*CELL+CELL//2
        after.ore_pickups.bursts.append(OreChip(50,0,(x,y)))
        surface = pg.Surface(SIZE)
        def frame(art, shot=None):
            surface.fill((0,0,0))
            art.cave(surface,race,closeup=shot)
            return pg.image.tobytes(surface.subsurface(FIELD),"RGB")
        self.assertEqual(frame(after),frame(before))
        shot = SimpleNamespace(kind="test",center=(cx,cy),tick=0,beat=None,
                               zoom_at=lambda tick:2.4)
        self.assertTrue(frame(after,shot)!=frame(before,shot))
