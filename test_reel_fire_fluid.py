"""Visual-only fluid grid does not depend on the simulation or its RNG."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pygame import Rect
from reel_fire_fluid import (CPUFluid, GLFluid, FluidBurst, FIRE_FRAMES, HOT_FRAMES, create_solver, source_fields)
from reel_fire_trio_art import _Fan, _bake_scar, fire_domain
from reel_war_pace import closeup_slow_windows
from reel_event_camera import Closeup

CELL=10

class FireFluidTests(unittest.TestCase):
    def fixture(self):
        box=Rect(0,0,240,160)
        mask=np.ones((16,24),bool)
        mask[:,0]=mask[:,-1]=mask[0,:]=mask[-1,:]=False
        mask[5:10,13:15]=False
        fans=tuple(_Fan(32,50+i*18,1,0,150,4.5,24.5) for i in range(3))
        return fans,box,mask
    def test_cpu_is_deterministic_wall_clipped_and_replayable(self):
        f,b,m=self.fixture()
        a=FluidBurst(f,b,m,42,"cpu",cell=CELL)
        c=FluidBurst(f,b,m,42,"cpu",cell=CELL)
        self.assertTrue(np.array_equal(a.frame(10),c.frame(10)))
        self.assertIs(a.frame(10),a.frame(10.5))
        self.assertTrue(np.all(a.frame(10)[~m,3]==0))
        self.assertGreater(np.count_nonzero(a.frame(10)[...,3]),25)
        self.assertFalse(np.array_equal(a.frame(10),a.frame(11)))
        smoke=a.frame(90)
        self.assertGreater(np.count_nonzero(smoke[...,3]>=25),10)
        self.assertLess(np.max(abs(smoke[...,0].astype(float)-smoke[...,1])),5)
        self.assertLess(a.frame(FIRE_FRAMES-1)[...,3].sum(),a.frame(10)[...,3].sum()*.1)
        self.assertTrue(np.array_equal(a.frame(10),c.frame(10)))
        self.assertTrue(np.isfinite(a.solver.read()).all())
        a.close();c.close()
    def test_velocity_sampling_uses_cached_flow_and_world_coordinates(self):
        f,b,m=self.fixture()
        a=FluidBurst(f,b,m,42,"cpu",cell=CELL)
        a.frame(10)
        u,v=a.velocity(10,55.,55.)
        np.testing.assert_allclose((u,v),a.velocity_frames[10][5,5]*CELL,atol=1e-5)
        self.assertGreater(abs(u)+abs(v),.01)
        a.frame(30)
        self.assertEqual(a.velocity(10,55.,55.),(u,v))
        self.assertEqual(a.velocity(10,-100.,-100.),(0.,0.))
        a.close()
    def test_actual_tile_domain_has_cave_not_fan_boundaries(self):
        cave=[[0]*32 for _ in range(24)]
        cave[8][11]=1
        race=SimpleNamespace(cave=cave,map=SimpleNamespace(clear=lambda *a: True))
        fan=_Fan(83,75,1,0,150,4.5,24.5)
        box,mask,sight=fire_domain(race,(fan,),Rect(72,52,126,56),CELL)
        self.assertEqual(box.width,mask.shape[1]*CELL)
        self.assertEqual(box.height,mask.shape[0]*CELL)
        self.assertEqual(box.x%CELL,0)
        self.assertEqual(box.y%CELL,0)
        self.assertFalse(mask[8-box.y//CELL,11-box.x//CELL])
        self.assertTrue(mask[1,1])
        self.assertFalse(sight[0,1,1])
    def test_smoke_does_not_cross_a_solid_barrier(self):
        f,b,m=self.fixture()
        m[:,14]=False
        sight=np.zeros((3,*m.shape),bool)
        sight[:,:,:14]=True
        a=FluidBurst(f,b,m,42,"cpu",cell=CELL,lane_visibility=sight)
        for age in (10,40,90):
            p=a.frame(age)
            self.assertFalse(np.any(p[:,14:,3]))
        a.close()
    def test_fire_cutaway_keeps_normal_speed(self):
        shot=Closeup("fire-trio",100,(1,1),135,2.4,5,beat=110,payoff=130)
        self.assertEqual(closeup_slow_windows([shot],None,400),())
    def test_long_jet_visibly_reaches_just_inside_the_new_range(self):
        box=Rect(0,0,360,100)
        mask=np.ones((10,36),bool)
        longer=_Fan(35,55,1,0,250,4.5,24.5)
        shorter=_Fan(35,55,1,0,150,4.5,24.5)
        extra=FluidBurst((longer,),box,mask,42,"cpu",cell=CELL)
        old=FluidBurst((shorter,),box,mask,42,"cpu",cell=CELL)
        # A 21-tile distant sample is visibly hot in the extended jet.
        self.assertGreater(extra.frame(0)[5,24,3],100)
        self.assertEqual(old.frame(0)[5,24,3],0)
        self.assertTrue(np.all(extra.frame(0)[:,30:,3]==0))
        extra.close();old.close()

    def test_scorch_mark_tapers_and_fades_at_tip(self):
        import pygame as pg
        box=Rect(0,0,320,100)
        fan=_Fan(30,50,1,0,250,4.5,24.5)
        char,heat=_bake_scar((fan,),box,CELL,42)
        a=pg.surfarray.array_alpha(char)
        h=pg.surfarray.array_alpha(heat)
        # A substantial core, decreasing alpha/width in the final tiles,
        # and no abrupt, nontransparent end line beyond the jet.
        self.assertGreater(a[175,50],180)
        self.assertGreater(a[220,50],a[250,50])
        self.assertGreater(a[250,50],a[270,50])
        self.assertLess(a[275:280].max(),12)
        self.assertFalse(a[280:].any())
        self.assertFalse(h[280:].any())
        self.assertLess(np.count_nonzero(a[270]),np.count_nonzero(a[220]))
        self.assertFalse(a[:30].any())
        self.assertTrue(np.array_equal(a,pg.surfarray.array_alpha(_bake_scar((fan,),box,CELL,42)[0])))

    def test_auto_falls_back_without_gl(self):
        f,b,m=self.fixture()
        with patch("reel_fire_fluid.GLFluid",side_effect=RuntimeError("not available")):
            self.assertIsInstance(create_solver(m,source_fields(f,b,m,12,cell=CELL),12,"auto",cell=CELL),CPUFluid)
    def test_compute_shader_matches_cpu_heat_and_smoke(self):
        f,b,m=self.fixture()
        source=source_fields(f,b,m,24,cell=CELL)
        try: gpu=GLFluid(m,source,24,force=True,cell=CELL)
        except Exception as e:
            self.skipTest(f"OpenGL compute unavailable: {e}")
        cpu=CPUFluid(m,source,24,cell=CELL)
        try:
            for t in range(40):
                cpu.step(t);gpu.step(t)
                if t==1:
                    np.testing.assert_allclose(cpu.read(),gpu.read(),atol=1e-4,rtol=1e-4)
            a,c=cpu.read(),gpu.read()
            self.assertTrue(np.isfinite(c).all())
            self.assertEqual(np.count_nonzero(c[~m]),0)
            self.assertLess(np.mean(np.abs(a[...,2:]-c[...,2:])),.03)
            self.assertLess(np.mean(np.abs(a[...,:2]-c[...,:2])),.15)
            self.assertGreater(c[...,2].max(),.1)
        finally:gpu.close()

if __name__=="__main__":unittest.main()
