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

    def test_unseen_source_or_destination_cannot_change_frame(self):
        from reel_discovery_fog import HIDDEN_ALPHA

        size = (200,200)
        field = pg.Rect((0,0),size)
        world = pg.Surface(size)
        world.fill((88,101,92))
        rock = ForegroundRock(size,10)
        shot = SimpleNamespace(kind="ore-follow", zoom_at=lambda t: 2.65)
        rock.shot = shot
        # Use disjoint source and landing tiles to isolate each mask.
        view = pg.Rect(30,40,100,100)
        box = pg.Rect(32,50,20,20)
        source = pg.Rect(150,150,20,20)
        cheek = pg.Surface(box.size,pg.SRCALPHA)
        cheek.fill((170,135,80,255))
        rock.lip = (-1,box,cheek,view.center,source)
        fog = pg.Surface(size,pg.SRCALPHA)
        original = pg.image.tobytes(world,"RGB")
        def paint():
            frame = world.copy()
            rock.draw(frame,field,world,None,shot,view,25,(9,8),fog_mask=fog)
            return pg.image.tobytes(frame,"RGB")
        fog.fill((0,0,0,0))
        self.assertNotEqual(paint(),original)
        for hidden_rect in (source,box):
            fog.fill((0,0,0,0))
            fog.fill((0,0,0,HIDDEN_ALPHA),hidden_rect)
            self.assertEqual(paint(),original)
