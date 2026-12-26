"""Flood physics: shared face fluxes, local momentum, rock and replay safety."""
from math import hypot
from types import SimpleNamespace
import unittest

import numpy as np
import pygame as pg

from reel_flash_flood import FlashFlood,Spillway,FRONT_TICKS
from reel_flood_fluid import flow_for
from reel_flood_surface import FloodSurface
from reel_shallow_water import LiquidField


class FloodFluidTests(unittest.TestCase):
    def fixture(self):
        # Terrain branches around a one-tile pillar, leaving both sides open.
        layers=(((3,4),),((4,4),(3,3),(3,5)),
                ((4,3),(4,5),(3,2),(3,6)),((5,3),(5,5),(4,2),(4,6)),
                ((6,3),(6,5),(5,2),(5,6)),((6,4),(7,3),(7,5),(6,2),(6,6)),
                ((7,4),(8,3),(8,5),(7,2),(7,6)))
        event=FlashFlood(Spillway((2,4),(1,0),layers),100)
        cave=[[0]*12 for _ in range(10)]
        cave[4][5]=1
        return event,cave

    def test_seeded_cave_elevation_has_coherent_basins(self):
        from reel_cave_elevation import cave_elevation
        cave=np.ones((30,30),bool)
        cave[1:-1,1:-1]=False
        a=cave_elevation(cave,7)
        b=cave_elevation(cave,7)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,cave_elevation(cave,8)))
        self.assertFalse(a.flags.writeable)
        self.assertGreater(float(np.ptp(a[~cave])),2.)
        self.assertLess(float(a[10:20,10:20].mean()),float(a[1:3,1:-1].mean()))

    def test_water_prefers_low_basin_and_uses_shared_elevation(self):
        elevation=np.zeros((7,7),np.float32)
        elevation[:,4:]=4
        event=FlashFlood(Spillway((3,3),(1,0),(((2,3),(4,3)),((1,3),(5,3)))),100,
                         elevation=elevation)
        frame=flow_for(event,2,lambda x,y:True)
        field=event.fluid
        left=frame.depth[3-field.top,1-field.left:3-field.left].sum()
        right=frame.depth[3-field.top,4-field.left:6-field.left].sum()
        self.assertGreater(left,right)
        self.assertEqual(float(field.field.bed[0,4-field.left]),4.)

    def test_reflection_reverses_normal_flux_without_water_through_rock(self):
        mask=np.array([[True,True,False]])
        h=np.array([[2.,2.,0.]],np.float32)
        field=LiquidField(mask,np.zeros_like(h),h,flow_x=np.array([[.8,0.]],np.float32),
                          restitution=.75,gravity=.25,drag=.9,max_transfer=.78)
        solid=np.zeros((4,1,3),bool);solid[1,0,1]=True
        field.step(solid_faces=solid)
        self.assertLess(float(field.qx[0,0]),0.)
        self.assertGreater(float(field.impacts[1,0,1]),.7)
        self.assertEqual(float(field.depth[0,2]),0.)
        self.assertAlmostEqual(float(field.depth.sum()),4.,places=5)

    def test_face_flux_has_exact_antisymmetric_volume_transfer(self):
        h=np.zeros((9,11),np.float32)
        h[4,2]=13
        mask=np.ones_like(h,bool);mask[:,5]=False
        field=LiquidField(mask,np.zeros_like(h),h,gravity=.32,drag=.91,max_transfer=.82)
        for _ in range(80):field.step()
        self.assertAlmostEqual(float(np.sum(field.depth)),13.,places=4)
        self.assertFalse(field.depth[:,5:].any())
        self.assertTrue(np.all(field.depth>=0))
        self.assertTrue(np.isfinite(field.velocity()[0]).all())

    def test_surge_splits_and_drains_conserving_ledger(self):
        event,cave=self.fixture()
        open_tile=lambda x,y:not cave[y][x]
        first=flow_for(event,0,open_tile)
        field=event.fluid
        self.assertFalse(first.wet[3-field.top,6-field.left])
        wave=flow_for(event,18,open_tile)
        idx=lambda x,y:(y-field.top,x-field.left)
        self.assertGreater(wave.depth[idx(5,3)],0)
        self.assertGreater(wave.depth[idx(5,5)],0)
        self.assertEqual(wave.depth[idx(5,4)],0)
        self.assertTrue(np.any(wave.flux>.04))
        # Vertical sideways components emerge at the branching passages,
        # not only the event's initial horizontal direction.
        self.assertGreater(np.max(np.abs(wave.v)),.03)
        last=flow_for(event,event.crest+event.hold_ticks+event.drain_ticks-1,open_tile)
        self.assertLess(last.depth.sum(),wave.depth.sum())
        self.assertAlmostEqual(field.supplied-field.drained,float(last.depth.sum()),places=3)
        np.testing.assert_array_equal(first.depth,flow_for(event,0,open_tile).depth)
        event2,_=self.fixture()
        np.testing.assert_array_equal(flow_for(event2,18,open_tile).depth,wave.depth)

    def test_unreached_tiles_receive_no_scripted_water(self):
        event,cave=self.fixture()
        # Plug the only outlet; even well beyond its nominal arrival,
        # every other cell remains dry and contains exactly zero water.
        source=event.lane.source
        cave[4][3]=1
        opened=lambda x,y:not cave[y][x]
        frame=flow_for(event,8,opened)
        field=event.fluid
        self.assertEqual(int(frame.wet.sum()),1)
        self.assertEqual(int((frame.arrival>=0).sum()),1)
        self.assertAlmostEqual(float(frame.depth.sum()),float(frame.depth[field.source]))
        cave[4][3]=0
        # The front now physically propagates from the reservoir, and the
        # previously scheduled cell does not claim an invented arrival.
        for tick in range(9,20):
            frame=flow_for(event,tick,opened)
        self.assertGreater(int(frame.wet.sum()),5)
        self.assertGreaterEqual(field.arrival_at((3,4),frame),9)
        self.assertAlmostEqual(field.supplied-field.drained,float(frame.depth.sum()),places=3)

    def test_new_boulder_removes_water_and_reflects_flow_at_its_face(self):
        event,cave=self.fixture()
        open_tile=lambda x,y:not cave[y][x]
        flow_for(event,8,open_tile)
        field=event.fluid
        cave[3][4]=1
        frame=flow_for(event,9,open_tile)
        self.assertEqual(frame.depth[3-field.top,4-field.left],0.)
        self.assertFalse(frame.wet[3-field.top,4-field.left])
        self.assertFalse(field.field.edge_x[3-field.top,3-field.left])
        self.assertFalse(field.field.edge_y[3-field.top,4-field.left])

    def test_recession_stops_source_and_drains_into_terrain_sinks(self):
        event,cave=self.fixture()
        opened=lambda x,y:not cave[y][x]
        flow_for(event,0,opened)
        field=event.fluid
        peak=flow_for(event,field.source_end-1,opened)
        supplied=field.supplied
        later=flow_for(event,field.end-1,opened)
        self.assertEqual(field.supplied,supplied)
        self.assertTrue(field.sinks)
        self.assertLess(float(later.depth.sum()),float(peak.depth.sum())*.25)
        self.assertLess(int(later.wet.sum()),int(peak.wet.sum()))
        wet_times=later.last_wet[later.last_wet>=0]
        self.assertGreater(int(wet_times.max()-wet_times.min()),3)

    def test_pond_tint_is_preserved_when_water_settles(self):
        from reel_pool import tint_pool_floor
        from reel_flood_fluid import FloodFrame
        event,cave=self.fixture()
        frame=flow_for(event,8,lambda x,y:not cave[y][x])
        field=event.fluid
        terrain=pg.Surface((120,100));terrain.fill((98,43,76))
        pond=terrain.copy();tint_pool_floor(pond)
        skin=FloodSurface(field,10,terrain)
        steady=FloodFrame(np.ones_like(frame.depth),np.zeros_like(frame.u),np.zeros_like(frame.v),
                          np.zeros_like(frame.flux),frame.wet,frame.arrival,None,None)
        overlay=skin.surface(steady,90,1)
        base=pond.subsurface(skin.box).copy()
        base.blit(overlay,(0,0))
        x,y=next((x,y) for y in range(field.height) for x in range(field.width) if frame.wet[y,x])
        expected=pond.get_at((0,0))[:3]
        actual=base.get_at((x*10+5,y*10+5))[:3]
        self.assertLessEqual(max(abs(a-b) for a,b in zip(actual,expected)),4)

    def test_surface_stays_on_legal_water_and_changes_with_motion(self):
        event,cave=self.fixture()
        open_tile=lambda x,y:not cave[y][x]
        a=flow_for(event,8,open_tile)
        field=event.fluid
        skin=FloodSurface(field,10)
        s=skin.surface(a,8,1)
        b=flow_for(event,16,open_tile)
        t=skin.surface(b,16,1)
        self.assertNotEqual(pg.image.tobytes(s,"RGBA"),pg.image.tobytes(t,"RGBA"))
        alpha=pg.surfarray.array_alpha(t)
        for y in range(field.height):
            for x in range(field.width):
                if not b.wet[y,x]:self.assertFalse(alpha[x*10:x*10+10,y*10:y*10+10].any())
        self.assertFalse(pg.surfarray.array_alpha(skin.surface(b,16,0)).any())

    def test_visual_filter_has_no_render_order_dependency(self):
        event,cave=self.fixture()
        opened=lambda x,y:not cave[y][x]
        early=flow_for(event,18,opened)
        skin=FloodSurface(event.fluid,10)
        a=pg.image.tobytes(skin.surface(early,18,1),"RGBA")
        flow_for(event,36,opened)
        skin.surface(event.fluid.frames[36],36,1)
        self.assertEqual(a,pg.image.tobytes(skin.surface(early,18,1),"RGBA"))

    def test_surface_does_not_flicker_if_current_reverses(self):
        from reel_flood_fluid import FloodFrame
        event,cave=self.fixture()
        frame=flow_for(event,18,lambda x,y:not cave[y][x])
        skin=FloodSurface(event.fluid,10)
        reverse=FloodFrame(frame.depth,-frame.u,-frame.v,frame.flux,frame.wet,frame.arrival,frame.impacts,frame.foam)
        a=pg.surfarray.array3d(skin.surface(frame,18,1)).astype(int)
        b=pg.surfarray.array3d(skin.surface(reverse,18,1)).astype(int)
        self.assertLessEqual(np.max(np.abs(a-b)),6)

    def test_carry_direction_responds_to_flow(self):
        event,cave=self.fixture()
        wave=flow_for(event,16,lambda x,y:not cave[y][x])
        field=event.fluid
        # At least one actual current differs from the static BFS direction.
        self.assertTrue(any(hypot(*(a-b for a,b in zip(field.direction(p,wave,d),d)))>.05
                            for p,d in event.current.items() if wave.wet[p[1]-field.top,p[0]-field.left]))

if __name__=="__main__":unittest.main()
