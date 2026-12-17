from collections import deque
from random import getstate
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pygame as pg

from reel_hit_spray import HitSpray, SPRAY_TICKS, droplets
from reel_hybrid import OreSiege
from reel_race import Capture
from reel_war import Hit, WarAnt


class HitSprayTests(TestCase):
    def setUp(self):
        self.cave = [[0]*12 for _ in range(12)]
        self.teams = (SimpleNamespace(color=(240,78,30)), SimpleNamespace(color=(48,205,239)))

    def test_fan_points_away_from_blow_and_falls_back_to_floor(self):
        a = droplets(self.cave,10,8,70,(5.2,5.1),(1,0))
        self.assertEqual(len(a),4)
        self.assertEqual(a,droplets(self.cave,10,8,70,(5.2,5.1),(1,0)))
        for drop in a:
            self.assertGreater(drop.at(4)[0],drop.at(0)[0]+4)
            self.assertGreater(drop.at(4)[2],drop.at(0)[2])
            self.assertEqual(drop.at(22)[2],0)
            self.assertLess(drop.at(15)[0]-drop.at(14)[0],drop.at(3)[0]-drop.at(2)[0])
        self.assertGreater(max(d.at(6)[1] for d in a)-min(d.at(6)[1] for d in a),4)
        self.assertEqual(len(droplets(self.cave,10,8,70,(5.2,5.1),(1,0),damage=3)),5)

    def test_wall_reflects_droplets_without_leaking_into_next_room(self):
        for row in self.cave:
            row[6]=1
        result=droplets(self.cave,10,8,70,(5.9,5.1),(1,0))
        self.assertTrue(all(max(x for x,y,z in drop.path)<60 for drop in result))
        self.assertTrue(all(drop.at(6)[0]<drop.at(0)[0] for drop in result))

    def test_observes_skipped_frames_once_and_never_draws_a_future_hit(self):
        spray=HitSpray(8,10)
        race=SimpleNamespace(tick=70,cave=self.cave,teams=self.teams,external_hits=[],
                hit_marks=deque([Hit(70,(5.2,5.4),(5.2,5.4),0,(1,0),2)]),
                capture_marks=deque([Capture(70,(6.1,5.2),(6.0,5.2),0,1)]))
        spray.observe(race)
        race.tick+=2
        spray.observe(race)
        self.assertEqual(len(spray.active),2)
        target=pg.Surface((120,120))
        target.fill((18,22,30))
        before=pg.image.tobytes(target,"RGB")
        spray.draw(target,self.cave,69.5)
        self.assertEqual(pg.image.tobytes(target,"RGB"),before)
        spray.draw(target,self.cave,73.5)
        self.assertNotEqual(pg.image.tobytes(target,"RGB"),before)
        race.tick=70+SPRAY_TICKS+1
        spray.observe(race)
        self.assertFalse(spray.active)

    def test_fog_requires_visible_contact_and_visible_destination_pixels(self):
        spray=HitSpray(8,10)
        race=SimpleNamespace(tick=70,cave=self.cave,teams=self.teams,
                capture_marks=[],hit_marks=[Hit(70,(5.85,5.4),(6.2,5.4),0,(1,0))])
        spray.observe(race)
        target=pg.Surface((120,120))
        base=(18,22,30)
        target.fill(base)
        spray.draw(target,self.cave,73,visible=lambda x,y: x!=5)
        self.assertTrue(all(target.get_at((x,y))[:3]==base for y in range(40,65) for x in range(50,85)))
        spray.draw(target,self.cave,73,visible=lambda x,y:x<6)
        self.assertTrue(all(target.get_at((x,y))[:3]==base for y in range(40,65) for x in range(60,85)))
        spray.draw(target,self.cave,73)
        self.assertTrue(any(target.get_at((x,y))[:3]!=base for y in range(40,65) for x in range(60,85)))

    def test_impact_direction_survives_a_fully_blocked_shove(self):
        with patch.dict("os.environ",{"ANT_SIM_ACCEL":"0"}):
            race=OreSiege(8,starting_workers=4,territory_damage=False)
        attacker=WarAnt(4.8,5,race.nests[0],False,0,.2,0)
        victim=WarAnt(5,5,race.nests[1],False,0,.2,0)
        race.ants.extend((attacker,victim))
        race.tick=70
        with patch.object(race.map,"shove",return_value=(5,5)):
            race._resolve_strikes({victim:[attacker]})
        mark=race.hit_marks[-1]
        self.assertEqual(mark.contact,mark.displaced)
        self.assertEqual(mark.direction,(1.,0.))
        self.assertEqual(mark.damage,1)
        self.assertEqual(victim.hp,3)

    def test_observer_does_not_touch_global_random_stream(self):
        state = getstate()
        drops = droplets(self.cave, 10, 8, 70, (5.2,5.1), (1,0))
        self.assertEqual(len(drops),4)
        self.assertEqual(getstate(), state)
