"""Liquid art retains the exact slow footprint and deterministic wall physics."""
import unittest
import numpy as np
from reel_acid_fluid import AcidLiquid, LiquidField, impact_drops
from reel_acid_volley import SLOW_TICKS

class AcidFluidTests(unittest.TestCase):
    def fixture(self):
        tiles={(x,y) for x in range(12) for y in range(9)}
        tiles-={(6,y) for y in range(2,7)}
        lanes=(((0.5,4.5),(3.5,4.5)),((1.,1.),(8.5,2.5)))
        return tiles,lanes
    def test_flux_conserves_mass_and_does_not_cross_rock(self):
        mask=np.ones((9,12),bool);mask[:,6]=False
        depth=np.zeros(mask.shape,np.float32);depth[4,3]=23.
        solver=LiquidField(mask,np.zeros_like(depth),depth)
        for _ in range(150):solver.step()
        self.assertAlmostEqual(float(solver.depth.sum()),23.,places=4)
        self.assertGreater(solver.depth[4,2],0.)
        self.assertFalse(solver.depth[:,6:].any())
        self.assertTrue(np.all(solver.depth>=0))
        self.assertTrue(np.isfinite(solver.depth).all())
    def test_volley_spreads_and_settles_then_evaporates(self):
        tiles,lanes=self.fixture()
        pool=AcidLiquid(tiles,lanes,19,10)
        first,velocity=pool.frame(0)
        later,flow=pool.frame(35)
        self.assertGreater(np.count_nonzero(later>.08),np.count_nonzero(first>.08)*3)
        self.assertTrue(np.all(later[~pool.mask]==0))
        self.assertAlmostEqual(float(later.sum()),pool.initial_volume,places=3)
        np.testing.assert_array_equal(pool.frame(0)[0],first)
        np.testing.assert_allclose(pool.sample(.5)[0],(first+pool.frame(1)[0])*.5,atol=1e-6)
        last,_=pool.frame(SLOW_TICKS-1)
        self.assertLess(float(last.sum()),pool.initial_volume*.08)
        rgba=pool.rgba(35)
        self.assertFalse(rgba[~pool.inside].any())
        self.assertGreater(rgba[...,3].max(),130)
        self.assertFalse(pool.rgba(SLOW_TICKS)[...,3].any())
        other=AcidLiquid(tiles,lanes,19,10)
        np.testing.assert_array_equal(other.rgba(35),rgba)
    def test_foot_pressure_changes_only_visible_pool_surface(self):
        tiles,lanes=self.fixture()
        p=AcidLiquid(tiles,lanes,42,10)
        plain=p.rgba(20)
        disturbed=p.rgba(20,((3.5,4.5,0.),))
        self.assertFalse(np.array_equal(plain,disturbed))
        self.assertFalse(disturbed[~p.inside].any())
        np.testing.assert_array_equal(plain,p.rgba(20))

    def test_drops_are_deterministic_and_respect_cave_tiles(self):
        tiles,lanes=self.fixture()
        drops=impact_drops(lanes,tiles,42)
        self.assertEqual(drops,impact_drops(lanes,tiles,42))
        self.assertEqual(len(drops),64)
        self.assertTrue(all((int(x),int(y)) in tiles and z>=0 for p in drops for x,y,z in p.path))
        self.assertGreater(max(z for p in drops for x,y,z in p.path),1.5)
        self.assertGreater(max(len(p.path) for p in drops),15)
if __name__=="__main__":unittest.main()
