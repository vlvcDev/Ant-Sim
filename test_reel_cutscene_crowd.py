import unittest
from math import dist
from unittest.mock import patch

import pygame as pg

from reel_cutscene_crowd import crowd_in_frame, crowd_pose, stage_crowd
from reel_flood_cutaway import FLOOD_ROUTES, flood_front
from reel_hero_entrance import HERO_ATTACKERS


class CrowdTests(unittest.TestCase):
    def test_staggered_casts_read_as_a_crowd(self):
        for routes,threat,count in ((FLOOD_ROUTES,(136,185),10),(HERO_ATTACKERS,(135,285),9)):
            self.assertEqual(len(routes),count)
            self.assertEqual(len({r.times[2] for r in routes}),count)
            peak = 0
            for tick in range(120):
                t = tick/30
                cast = [crowd_pose(r,t,threat) for r in routes]
                visible = [p for p in cast if p and 8 < p.center[0] < 262 and 14 < p.center[1] < 466]
                peak = max(peak,len(visible))
            self.assertGreaterEqual(peak,7)
            scout = routes[0]
            a = crowd_pose(scout,scout.times[1]+.25,threat)
            b = crowd_pose(scout,scout.times[1]+.36,threat)
            self.assertTrue(a.stopped)
            self.assertGreater(a.lift,.2)
            self.assertEqual(a.center,b.center)

    def test_no_pose_resets_and_flood_actors_stay_ahead_of_the_crest(self):
        for routes,threat in ((FLOOD_ROUTES,(136,185)),(HERO_ATTACKERS,(135,285))):
            for route in routes:
                for i in range(1,120):
                    prev = crowd_pose(route,(i-1)/30,threat)
                    pose = crowd_pose(route,i/30,threat)
                    if prev is not None:
                        self.assertLess(dist(prev.center,pose.center),14)
                    if routes is FLOOD_ROUTES and pose is not None and 60 < pose.center[0] < 210:
                        self.assertGreater(pose.center[1],flood_front(i/30)+8)

    def test_flood_ants_enter_from_beyond_the_whole_sprite_margin(self):
        for route in FLOOD_ROUTES:
            start,brakes,_,_ = route.times
            threat = (136,185)
            self.assertIsNone(crowd_pose(route,start-.001,threat))
            self.assertFalse(crowd_in_frame(route,crowd_pose(route,start,threat)),route)
            self.assertTrue(crowd_in_frame(route,crowd_pose(route,brakes,threat)),route)

    def test_every_fleeing_ant_keeps_running_until_fully_off_frame(self):
        for routes,threat in ((FLOOD_ROUTES,(136,185)),(HERO_ATTACKERS,(135,285))):
            for route in routes:
                seen_running = False
                for i in range(120):
                    t = i/30
                    pose = crowd_pose(route,t,threat)
                    if t >= route.times[2] and crowd_in_frame(route,pose):
                        seen_running = True
                        self.assertFalse(pose.stopped,route)
                self.assertTrue(seen_running)
                self.assertFalse(crowd_in_frame(route,crowd_pose(route,119/30,threat)),route)

    def test_shadows_go_under_centerpiece_and_ants(self):
        target = pg.Surface((270,480))
        shadows = pg.Surface((270,480),pg.SRCALPHA)
        order = []
        with patch("reel_cutscene_crowd.walker_shadow",side_effect=lambda *_: order.append("shadow")),              patch("reel_cutscene_crowd.walker",side_effect=lambda *_,**__: order.append("ant")):
            stage_crowd(target,shadows,HERO_ATTACKERS,2.1,(135,285),((123,170,222),),(),
                        centerpiece=lambda:order.append("hero"))
        center = order.index("hero")
        self.assertGreater(center,1)
        self.assertEqual(order[:center],["shadow"]*center)
        self.assertEqual(order[center+1:],["ant"]*center)
