import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pygame as pg

from reel_art import Art, CELL, SIZE, _boulder_splash, _landed_boulder, cave_in_bounds
from reel_cave_in import CaveIn
from reel_hybrid import OreSiege
from reel_race import Capture
from reel_timing import FPS
from reel_war import Hit


class DefeatLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if pg.display.get_surface() is None:
            with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
                pg.display.init()
                pg.display.set_mode((1, 1))
            cls.addClassCleanup(pg.display.quit)

    def setUp(self):
        self.match = OreSiege(42)
        self.ant = self.match.ants[0]
        self.ant.x, self.ant.y = (24.5, 50.5)
        self.match.cave[50][24] = 0
        self.match.tick = 100
        self.match.ants.clear()
        self.match.forts.clear()
        self.art = Art(self.match, 42)
        self.canvas = pg.Surface(SIZE)
        self.point = tuple(int(v*CELL) for v in (self.ant.x, self.ant.y))

    def render_pixel(self):
        self.art.cave(self.canvas, self.match)
        return self.canvas.get_at(self.point)[:3]

    def assert_mark_under_survivor(self):
        self.assertNotEqual(self.render_pixel(), self.ant.colony["color"])
        self.match.ants.append(self.ant)
        self.assertEqual(self.render_pixel(), self.ant.colony["color"])

    def test_combat_splat_remains_visible_until_an_ant_covers_it(self):
        no_mark = self.render_pixel()
        self.match.capture_marks.append(
            Capture(90, (22, 50), (self.ant.x, self.ant.y), 0, 1))
        self.assertNotEqual(no_mark, self.render_pixel())
        self.assert_mark_under_survivor()

    def test_siege_draws_neither_hit_flashes_nor_death_xs(self):
        self.match.hit_marks.append(Hit(self.match.tick, (22, 50), (23, 50), 0))
        self.match.capture_marks.append(
            Capture(self.match.tick, (22, 50), (self.ant.x, self.ant.y), 0, 1))
        with patch("reel_art.strike_flash") as hit, patch("reel_art.capture_flash") as defeat:
            self.render_pixel()
        hit.assert_not_called()
        defeat.assert_not_called()

    def test_cave_in_splat_is_also_below_a_survivor(self):
        # Isolate the death marker from the separately drawn flying rubble.
        with (patch("reel_art.cave_in_mark"),patch("reel_art._landed_boulder"),
              patch("reel_art.draw_rubble"),patch("reel_art._boulder_dust")):
            no_mark = self.render_pixel()
            self.match.cave_in = CaveIn(((24, 50),), 60, fell_at=80)
            self.match.cave[50][24] = 1
            rubble_without_defeat = self.render_pixel()
            self.assertNotEqual(no_mark, rubble_without_defeat)
            self.match.cave_in.losses = ((self.ant.x, self.ant.y, 1, True),)
            self.assertNotEqual(rubble_without_defeat, self.render_pixel())
            self.assert_mark_under_survivor()


    def test_boulder_covers_splat_on_impact_and_after_settling(self):
        cells = tuple((x,y) for x in range(22,27) for y in range(48,53))
        self.match.cave_in = CaveIn(cells,80,fell_at=100,boulder=True)
        loss = (self.ant.x,self.ant.y,1,True)
        with patch("reel_art._boulder_dust"):
            for tick in (103,122):
                with self.subTest(tick=tick):
                    self.match.tick = tick
                    self.match.cave_in.losses = ()
                    bare_rock = self.render_pixel()
                    self.match.cave_in.losses = (loss,)
                    self.assertEqual(self.render_pixel(),bare_rock)

    def test_landed_boulder_keeps_its_edges_inside_revealed_tiles(self):
        box = pg.Rect(10*CELL,10*CELL,5*CELL,5*CELL)
        s = pg.Surface(SIZE)
        _landed_boulder(s,box,self.art.palette,12,lambda x,y: x >= 12)
        self.assertEqual(s.get_at((11*CELL+CELL//2,box.centery))[:3],(0,0,0))
        self.assertNotEqual(s.get_at(box.center)[:3],(0,0,0))

    def test_landed_boulder_preserves_diagonal_corners_without_changing_collision(self):
        from reel_art import _boulder
        s=pg.Surface(SIZE)
        expected=pg.Surface(SIZE)
        box=pg.Rect(10*CELL,10*CELL,5*CELL,5*CELL)
        cave=[[0]*54 for _ in range(100)]
        cells=tuple((x,y) for x in range(10,15) for y in range(10,15)
                    if not (x in (10,14) and y in (10,14)))
        for x,y in cells:cave[y][x]=1
        before=tuple(map(tuple,cave))
        # At rest, the identical angular sprite is drawn, not a clipped
        # block silhouette, even if the corner cell is still walkable.
        _landed_boulder(s,box,self.art.palette,12,None,cave=cave,cells=cells)
        _boulder(expected,box,self.art.palette,fracture=1.)
        self.assertEqual(pg.image.tobytes(s,"RGB"),pg.image.tobytes(expected,"RGB"))
        self.assertEqual(tuple(map(tuple,cave)),before)
        self.assertEqual(s.get_at(box.topleft)[:3],(0,0,0))
        self.assertNotEqual(s.get_at(box.center)[:3],(0,0,0))

    def test_boulder_spray_uses_victim_colors_and_expires(self):
        cells = tuple((x,y) for x in range(22,27) for y in range(48,53))
        event = CaveIn(cells,80,100,((24.5,50.5,0,True),(24.6,50.6,1,False)),True)
        box = cave_in_bounds(event)
        teams = (SimpleNamespace(color=(255,0,0)),SimpleNamespace(color=(0,0,255)),
                 SimpleNamespace(color=(0,255,0)))
        s = pg.Surface(SIZE)
        region = box.inflate(2*box.width,2*box.height)
        def spray(age, visible=None):
            s.fill((0,0,0))
            _boulder_splash(s,box,event,age,teams,visible)
            return [s.get_at((x,y)) for x in range(region.left,region.right)
                    for y in range(region.top,region.bottom) if not box.collidepoint(x,y)]
        colors = spray(8)
        self.assertGreater(sum(c.r > 140 and c.b < 100 for c in colors),20)
        self.assertGreater(sum(c.b > 140 and c.r < 100 for c in colors),20)
        self.assertFalse(any(c.g > 100 for c in colors))
        self.assertFalse(any(c.r or c.b for c in spray(8,lambda x,y: False)))
        self.assertFalse(any(c.r or c.b for c in spray(21)))

    def test_stain_outlives_the_simulation_marker_and_then_fades_out(self):
        at_rest = self.render_pixel()
        self.match.capture_marks.append(
            Capture(100, (22, 50), (self.ant.x, self.ant.y), 0, 1))
        self.assertNotEqual(self.render_pixel(), at_rest)
        self.match.capture_marks.clear()
        self.match.tick = 134
        self.assertNotEqual(self.render_pixel(), at_rest)
        self.match.tick = 100+20*FPS
        self.assertNotEqual(self.render_pixel(), at_rest)
        self.match.tick = 100+25*FPS
        self.assertEqual(self.render_pixel(), at_rest)
