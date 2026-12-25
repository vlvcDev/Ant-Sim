"""Visual-only fluid grid does not depend on the simulation or its RNG."""
import unittest
from unittest.mock import patch
import numpy as np
from pygame import Rect
from reel_fire_fluid import (CPUFluid, GLFluid, FluidBurst, FIRE_FRAMES, create_solver, source_fields)
from reel_fire_trio_art import _Fan

class FireFluidTests(unittest.TestCase):
    def fixture(self):
        box=Rect(0,0,96,64)
        y,x=np.indices((64,96))
        fans=tuple(_Fan(8,14+i*16,1,0,75,4,17) for i in range(3))
        mask=np.zeros((64,96),bool)
        for f in fans:
            mask|=(x>=f.x)&(x<=f.x+f.length)&(abs(y-f.y)<f.mouth+(f.tip-f.mouth)*(x-f.x)/f.length)
        mask[35:55,64:72]=False
        return fans,box,mask
    def test_cpu_is_deterministic_wall_clipped_and_replayable(self):
        f,b,m=self.fixture()
        a=FluidBurst(f,b,m,42,"cpu")
        c=FluidBurst(f,b,m,42,"cpu")
        self.assertTrue(np.array_equal(a.frame(10),c.frame(10)))
        self.assertIs(a.frame(10),a.frame(10.5))
        self.assertTrue(np.all(a.frame(10)[~m,3]==0))
        self.assertGreater(np.count_nonzero(a.frame(10)[...,3]),100)
        self.assertFalse(np.array_equal(a.frame(10),a.frame(11)))
        self.assertLess(a.frame(39)[...,3].sum(),a.frame(10)[...,3].sum()*.1)
        self.assertTrue(np.array_equal(a.frame(10),c.frame(10)))
        self.assertTrue(np.isfinite(a.solver.read()).all())
        a.close();c.close()
    def test_auto_falls_back_without_gl(self):
        f,b,m=self.fixture()
        with patch("reel_fire_fluid.GLFluid",side_effect=RuntimeError("not available")):
            self.assertIsInstance(create_solver(m,source_fields(f,b,m,12),12,"auto"),CPUFluid)
    def test_compute_shader_matches_cpu_heat_and_smoke(self):
        f,b,m=self.fixture()
        source=source_fields(f,b,m,24)
        try: gpu=GLFluid(m,source,24,force=True)
        except Exception as e:
            self.skipTest(f"OpenGL compute unavailable: {e}")
        cpu=CPUFluid(m,source,24)
        try:
            for t in range(40):
                cpu.step(t);gpu.step(t)
                if t==1:
                    np.testing.assert_allclose(cpu.read(),gpu.read(),atol=1e-4,rtol=1e-4)
            a,c=cpu.read(),gpu.read()
            self.assertTrue(np.isfinite(c).all())
            self.assertEqual(np.count_nonzero(c[~m]),0)
            # Long chaotic trajectories may diverge at individual cells;
            # compare the scalar fields that drive the visible flame.
            self.assertLess(np.mean(np.abs(a[...,2:]-c[...,2:])),.015)
            self.assertLess(np.mean(np.abs(a[...,:2]-c[...,:2])),.15)
            self.assertGreater(c[...,2].max(),.1)
        finally:gpu.close()

if __name__=="__main__":unittest.main()
