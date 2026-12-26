"""Only actual fire casualties receive the dedicated ash and silhouette."""
import unittest
from types import SimpleNamespace as NS
import pygame as pg
from reel_fire_trio import BurnImpact
from reel_fire_victims import FireVictims, ASH_TICKS, BODY_TICKS, BODY_OPACITY, ASH_OPACITY, AshGrain, burn_body, ash_grains
from reel_hit_spray import HitSpray

class FireVictimTests(unittest.TestCase):
    def setUp(self):
        pg.init();pg.display.set_mode((1,1))
        self.cave=[[0]*16 for _ in range(12)]
        self.teams=(NS(color=(255,95,120)),NS(color=(91,220,255)))
        self.target=pg.Surface((160,120))
        self.target.fill((45,32,22))
        self.dead=BurnImpact(4.,5.,0,False,False,0.,(1.,0.),True)
        self.alive=BurnImpact(11.,5.,1,False,False,0.,(1.,0.),False)
        self.event=NS(tick=100,fired_at=169,burns=(self.dead,self.alive))
    def tearDown(self):pg.quit()
    def test_ash_is_fatal_only_and_fades(self):
        p=FireVictims(self.event,self.cave,10)
        baseline=self.target.copy()
        p.ground(self.target,self.cave,50,self.target.get_rect())
        self.assertNotEqual(pg.image.tobytes(self.target.subsurface((28,38,24,24)),"RGB"),
                            pg.image.tobytes(baseline.subsurface((28,38,24,24)),"RGB"))
        self.assertEqual(pg.image.tobytes(self.target.subsurface((98,38,24,24)),"RGB"),
                         pg.image.tobytes(baseline.subsurface((98,38,24,24)),"RGB"))
        self.target.blit(baseline,(0,0));p.ground(self.target,self.cave,ASH_TICKS,self.target.get_rect())
        self.assertEqual(pg.image.tobytes(self.target,"RGB"),pg.image.tobytes(baseline,"RGB"))
    def test_visual_is_deterministic_and_hidden_tiles_stay_dark(self):
        p=FireVictims(self.event,self.cave,10)
        other=self.target.copy()
        baseline=pg.image.tobytes(self.target,"RGB")
        for surface in (self.target,other):
            p.before_plume(surface,self.cave,self.teams,5,surface.get_rect(),lambda x,y:x<8)
            p.after_plume(surface,self.cave,5,surface.get_rect(),lambda x,y:x<8)
        self.assertEqual(pg.image.tobytes(self.target,"RGB"),pg.image.tobytes(other,"RGB"))
        self.assertNotEqual(pg.image.tobytes(self.target,"RGB"),baseline)
        self.assertTrue(all(self.target.get_at((x,y))==(45,32,22,255) for x in range(80,160) for y in range(120)))
    def test_corpse_uses_live_ant_pixel_footprint(self):
        for v,limit in ((self.dead,13),(BurnImpact(4.,5.,0,True,False,0.,(1.,0.),True),11)):
            initial=burn_body(v,self.teams[0].color,10,0)
            cooled=burn_body(v,self.teams[0].color,10,12)
            self.assertEqual(initial.get_alpha(),155)
            self.assertLess(burn_body(v,self.teams[0].color,10,17).get_alpha(),BODY_OPACITY)
            self.assertLessEqual(max(initial.get_size()),limit)
            self.assertLess(cooled.get_width(),initial.get_width())
            self.assertLess(cooled.get_height(),initial.get_height())

    def test_ash_drifts_downwind_and_stops_at_rock(self):
        from dataclasses import replace
        a=ash_grains(self.cave,10,100,0,self.dead)
        b=ash_grains(self.cave,10,100,0,replace(self.dead,direction=(-1.,0.)))
        self.assertEqual(a,ash_grains(self.cave,10,100,0,self.dead))
        self.assertGreater(sum(g.positions[-1][0]-40 for g in a)/len(a),12)
        self.assertGreater(sum(40-g.positions[-1][0] for g in b)/len(b),12)
        self.assertTrue(all(g.positions[-1][2]==0 for g in a))
        wall=[row.copy() for row in self.cave]
        for row in wall:row[5]=1
        blocked=ash_grains(wall,10,100,0,self.dead)
        self.assertTrue(all(0<=x<50 for g in blocked for x,y,z in g.positions))
        self.assertEqual(ash_grains(self.cave,10,100,0,self.alive),())

    def test_ash_is_entrained_by_gas_without_crossing_walls(self):
        wind=lambda age,x,y:(2.,1.5)
        plain=ash_grains(self.cave,10,100,0,self.dead)
        carried=ash_grains(self.cave,10,100,0,self.dead,wind)
        self.assertEqual(carried,ash_grains(self.cave,10,100,0,self.dead,wind))
        self.assertGreater(sum(g.positions[-1][1] for g in carried)/len(carried),
                           sum(g.positions[-1][1] for g in plain)/len(plain)+8.)
        wall=[row.copy() for row in self.cave]
        for row in wall:row[5]=1
        blocked=ash_grains(wall,10,100,0,self.dead,wind)
        self.assertTrue(all(x<50 for g in blocked for x,y,z in g.positions))

    def test_hot_plume_occludes_non_emissive_debris(self):
        from unittest.mock import patch
        import numpy as np
        from reel_fire_trio_art import FireTrioPainter
        painter=FireTrioPainter()
        box=pg.Rect(0,0,20,10)
        pixels=np.array([[[255,160,40,255],[120,120,130,128]]],dtype=np.uint8)
        painter._fluid_box=box
        painter._fluid=NS(frame=lambda age:pixels,illumination=lambda age:np.zeros((1,2)))
        painter._victims=NS(before_plume=lambda surface,*a:surface.fill((70,30,30),box),
                            after_plume=lambda surface,*a:None)
        painter._fans=()
        e=NS(base=(0.,0.),fired_at=100,team=0,retreat_tick=200,tick=30,
             charge=lambda tick:0.,positions=lambda tick:())
        race=NS(fire_trio=e,cave=[[0,0]],teams=self.teams)
        # Exercise the real painter's compositing, not a separate mock blend.
        with patch.object(painter,"_prepare"),patch.object(painter,"_prepare_fluid"), \
             patch("reel_fire_trio_art.HOT_FRAMES",0):
            painter.air(self.target,race,105,10)
        self.assertEqual(self.target.get_at((5,5))[:3],(255,160,40))
        self.assertNotEqual(self.target.get_at((15,5))[:3],(70,30,30))
        self.assertLess(self.target.get_at((15,5)).r,120)

    def test_ash_pixel_opacity_is_capped_at_quarter(self):
        p=FireVictims(self.event,self.cave,10)
        grain=AshGrain(0,((40.,50.,0.),),1,1.)
        self.assertEqual(ASH_OPACITY,64)
        self.target.fill((0,0,0))
        p._ash_pixel(self.target,self.cave,self.target.get_rect(),None,grain,40,50,(255,255,255),1.)
        self.assertEqual(tuple(self.target.get_at((40,50)))[:3],(64,64,64))
        self.target.fill((0,0,0))
        p._ash_pixel(self.target,self.cave,self.target.get_rect(),None,grain,40,50,(255,255,255),.5)
        self.assertEqual(tuple(self.target.get_at((40,50)))[:3],(32,32,32))

    def test_generic_blood_spray_is_not_added_for_fire_contacts(self):
        hit=NS(tick=169,contact=(4.,5.),displaced=(4.,5.),team=0,direction=(1.,0.),damage=6,fatal=True)
        normal=NS(tick=169,contact=(12.,8.),displaced=(12.,8.),team=1,direction=(1.,0.),damage=1,fatal=False)
        race=NS(tick=169,fire_trio=self.event,external_hits=[hit,normal],hit_marks=[], capture_marks=[],
                cave=self.cave,teams=self.teams)
        spray=HitSpray(42,10);spray.observe(race)
        self.assertEqual(len(spray.active),1)
        self.assertEqual(spray.active[0][1],normal.contact)

if __name__=="__main__":unittest.main()
