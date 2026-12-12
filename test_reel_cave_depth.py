import unittest

import pygame as pg

from reel_cave_depth import paint_contacts, paint_depth_tile


class CaveDepthTests(unittest.TestCase):
    def setUp(self):
        self.s = pg.Surface((50,50))
        self.floor = (66,103,120)
        self.s.fill(self.floor)
        self.cave = [[0]*5 for _ in range(5)]

    def test_ledge_darkens_only_the_floor_next_to_its_shadow_facing_side(self):
        self.cave[1][2] = 1
        paint_depth_tile(self.s,self.cave,2,2,10,(200,220,230))
        shades = [self.s.get_at((25,20+i)).r for i in range(5)]
        self.assertEqual(shades, sorted(set(shades)))
        self.assertEqual(shades[-1], self.floor[0])
        self.assertEqual(self.s.get_at((25,18))[:3], self.floor)

    def test_inside_corner_uses_deeper_shadow_instead_of_darkening_twice(self):
        self.cave[1][2] = 1
        paint_depth_tile(self.s,self.cave,2,2,10,(200,220,230))
        near = self.s.get_at((20,20))
        self.s.fill(self.floor)
        self.cave[2][1] = 1
        paint_depth_tile(self.s,self.cave,2,2,10,(200,220,230))
        self.assertEqual(self.s.get_at((20,20)), near)

    def test_rock_catches_light_on_the_other_side(self):
        self.cave[2][2] = 1
        paint_depth_tile(self.s,self.cave,2,2,10,(200,220,230))
        self.assertGreater(self.s.get_at((25,20)).r, self.floor[0])
        self.assertGreater(self.s.get_at((20,25)).r, self.floor[0])
        self.assertEqual(self.s.get_at((25,29))[:3], self.floor)

    def test_closeup_contacts_clip_walls_and_fog_without_stack_darkening(self):
        self.cave[2][3] = 1
        mask = pg.Surface(self.s.get_size())
        visible = lambda x,y: (x,y)!=(2,3)
        pose = (27,26,False)
        paint_contacts(self.s,mask,self.cave,[pose],10,visible=visible)
        self.assertLess(self.s.get_at((28,28)).r, self.floor[0])
        self.assertEqual(self.s.get_at((31,28))[:3], self.floor)
        self.assertEqual(self.s.get_at((28,30))[:3], self.floor)
        single = pg.image.tobytes(self.s,"RGB")
        self.s.fill(self.floor)
        paint_contacts(self.s,mask,self.cave,[pose]*20,10,visible=visible)
        self.assertEqual(pg.image.tobytes(self.s,"RGB"),single)
