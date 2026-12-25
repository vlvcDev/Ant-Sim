"""Fire light must follow the thermal field and respect rock and fog."""
import unittest
import numpy as np
import pygame as pg
from reel_fire_light import light_field, draw_fire_light

class FireLightTests(unittest.TestCase):
    def test_spreads_but_never_crosses_solid_wall(self):
        floor=np.ones((15,23),bool)
        floor[:,12:14]=False
        heat=np.zeros(floor.shape,np.float32);heat[7,8]=1
        glow=light_field(heat,floor)
        self.assertEqual(glow[7,8],1)
        self.assertGreater(glow[7,3],.2)
        self.assertGreater(glow[7,12],0)
        self.assertLess(glow[7,13],glow[7,12])
        self.assertEqual(np.count_nonzero(glow[:,14:]),0)
        self.assertLess(glow[7,0],glow[7,3])
    def test_fog_is_not_revealed(self):
        floor=np.ones((8,12),bool)
        heat=np.zeros(floor.shape,np.float32);heat[3,3]=1
        known=np.ones(floor.shape,bool);known[:,6:]=False
        glow=light_field(heat,floor,known)
        self.assertFalse(np.any(glow[:,6:]))
        s=pg.Surface((120,80));s.fill((20,20,20))
        draw_fire_light(s,s.get_rect(),heat,np.zeros_like(floor,dtype=int),10,s.get_rect(),lambda x,y: x<6)
        self.assertGreater(s.get_at((35,35)).r,120)
        self.assertEqual(s.get_at((60,35)),(20,20,20,255))
        self.assertEqual(s.get_at((115,35)),(20,20,20,255))
    def test_no_heat_no_light(self):
        mask=np.ones((6,6),bool)
        self.assertFalse(np.any(light_field(np.zeros((6,6)),mask)))

if __name__=="__main__":unittest.main()
