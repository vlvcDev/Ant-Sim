from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pygame as pg

from reel_foreground import EDGE_FRACTION, ForegroundRock, pick_lip, project_lip


class ForegroundTests(TestCase):
    def test_lip_uses_connected_wall_tiles(self):
        cave = [[int(x<=29) for x in range(80)] for y in range(80)]
        view = pg.Rect(292,240,180,320)
        side, cells = pick_lip(cave, view, 10)
        self.assertEqual(side, -1)
        self.assertGreater(len(cells), 6)
        self.assertTrue(all(cave[y][x] for x,y in cells))
        self.assertIsNone(pick_lip([[0]*80 for _ in range(80)], view, 10))

    def test_near_layer_moves_more_than_the_floor(self):
        view = pg.Rect(300,240,200,320)
        box = pg.Rect(300,400,30,50)
        a = project_lip(box, view, view.center, (400,640))
        b = project_lip(box, view.move(10,0), view.center, (400,640))
        self.assertLess(b.x-a.x, -20)

    def test_paint_only_the_edge_and_protect_subject(self):
        world = pg.Surface((800,800))
        world.fill((88,101,92))
        field = world.get_rect()
        canvas = world.copy()
        rock = ForegroundRock(field.size, 10)
        cave = [[int(x<=30) for x in range(80)] for y in range(80)]
        shot = SimpleNamespace(kind="ore-follow", pickup=15, center_at=lambda t: (45,44), zoom_at=lambda t: 2.65)
        view = pg.Rect(299,268,302,302)
        rock.draw(canvas,field,world,cave,shot,view,25,(44,44))
        a,b = pg.surfarray.array3d(canvas),pg.surfarray.array3d(world)
        self.assertTrue((a!=b).any())
        w=round(EDGE_FRACTION*field.width)
        self.assertTrue(np.array_equal(a[w:-w],b[w:-w]))
        protected = world.copy()
        rock.draw(protected,field,world,cave,shot,view,25,(30,44))
        self.assertTrue(np.array_equal(pg.surfarray.array3d(protected),b))
        wide = world.copy()
        rock.draw(wide,field,world,cave,None,None,25,None)
        self.assertTrue(np.array_equal(pg.surfarray.array3d(wide),b))
