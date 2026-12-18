import unittest
from math import atan2, pi
from types import SimpleNamespace
from unittest.mock import patch

import pygame as pg

from reel_ant_sprites import DIRECTIONS, direction_frame, layered_sprite
from reel_art import Art, SIZE
from reel_event_camera import Closeup, RAMP_IN
from reel_hybrid import OreSiege
from reel_motion import FacingHistory, facing_actors, turn_toward


class TravelFacingTests(unittest.TestCase):
    def test_faces_collision_resolved_motion_not_simulation_angle(self):
        normal = SimpleNamespace(x=5.0,y=5.2,angle=0.)
        special = SimpleNamespace(x=3.8,y=7.,heading=pi/2)
        match = SimpleNamespace(ants=[normal],invader_kind="fire",
                                invader=SimpleNamespace(units=[special]))
        history = FacingHistory()
        before = {id(normal):(normal,5.,5.), id(special):(special,4.,7.)}
        history.update(before, facing_actors(match))
        self.assertEqual(history.poses[id(normal)], (pi/2,True))
        self.assertEqual(history.poses[id(special)], (pi,True))

        before = {id(a):(a,x,y) for a,x,y,_,_ in facing_actors(match)}
        history.update(before, facing_actors(match))
        self.assertEqual(history.poses[id(normal)], (pi/2,False))
        self.assertEqual(history.poses[id(special)], (special.heading,False))
        match.ants.clear()
        history.update(before, facing_actors(match))
        self.assertNotIn(id(normal), history.poses)

    def test_fresh_units_and_large_jumps_have_no_false_velocity(self):
        ant = SimpleNamespace(x=8.,y=8.,angle=-1.)
        history = FacingHistory()
        actors = [(ant,ant.x,ant.y,ant.angle,False)]
        for before in ({}, {id(ant):(object(),8.1,8.)}, {id(ant):(ant,3.,3.)}):
            history.update(before,actors)
            self.assertEqual(history.poses[id(ant)],(-1.,False))

    def test_shortest_turn_and_all_directional_sprites(self):
        self.assertAlmostEqual(turn_toward(.9*pi,-.9*pi,.5),pi)
        self.assertEqual(direction_frame(atan2(-1,0)),DIRECTIONS*3//4)
        for role in ("worker","warrior","hero"):
            sprites = [layered_sprite((123,221,176),role,d,-1) for d in range(DIRECTIONS)]
            self.assertEqual(len({pg.image.tobytes(s,"RGBA") for s in sprites}),DIRECTIONS)
            self.assertTrue(all(s.get_bounding_rect().inflate(2,2).clip(s.get_rect())
                                == s.get_bounding_rect().inflate(2,2) for s in sprites))

    @patch("reel_art.text", lambda *args, **kwargs: None)
    def test_closeup_receives_pose_but_wide_frames_do_not_change(self):
        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1,1))
        match = OreSiege(47)
        art = Art(match,47)
        surface = pg.Surface(SIZE)
        ant = match.ants[0]
        facings = {id(ant):(-pi/2,True)}
        shot = Closeup("last-stand",100,match.centers[0],135,2.15,1)
        match.tick = shot.tick + RAMP_IN
        with patch("reel_art.draw_segmented_ant") as draw:
            art.cave(surface,match,closeup=shot,ant_facings=facings)
            self.assertEqual(draw.call_args_list[0].kwargs["motion"],facings[id(ant)])
        art.cave(surface,match,ant_facings=facings)
        wide = pg.image.tobytes(surface,"RGB")
        art.cave(surface,match)
        self.assertEqual(pg.image.tobytes(surface,"RGB"),wide)
