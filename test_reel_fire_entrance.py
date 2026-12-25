"""The trio has distinct entries and one common final aim."""

import unittest
from unittest.mock import patch

import pygame as pg

from reel_cutscene import FRAMES
from reel_cutscene_art import W, mix
from reel_fire_cutaway import (ENTRY, FACING, FORMATION, TURN_AT, TURN_SPAN, INK,
                               FireTrioCutaway, _approach, formation_heading)
from reel_palette import select_palette



class FireTrioEntranceTests(unittest.TestCase):
    def test_separate_routes_converge_without_teleporting(self):
        self.assertLess(ENTRY[0][2][0],0)
        self.assertGreater(ENTRY[2][2][0],W)
        self.assertLess(ENTRY[1][2][1], min(y for _,y in FORMATION))
        for index,(at,duration,start,_,_) in enumerate(ENTRY):
            first = _approach(index,at)
            middle = _approach(index,at+duration/2)
            last = _approach(index,at+duration)
            self.assertEqual(first[0],start)
            self.assertNotIn(middle[0],(first[0],last[0]))
            self.assertEqual(last[0],FORMATION[index])
        headings = [formation_heading(i,TURN_AT) for i in range(3)]
        self.assertEqual(len(set(headings)),3)
        for i in range(3):
            switched = formation_heading(i,TURN_AT+TURN_SPAN+.01)
            self.assertEqual(switched,FACING)
            halfway = formation_heading(i,TURN_AT+TURN_SPAN/2)
            self.assertNotEqual(halfway,FACING)
            self.assertNotEqual(halfway,headings[i])

    def test_final_charge_keeps_colony_coat_and_lighting(self):
        pg.init()
        pg.display.set_mode((1,1))
        try:
            target=pg.Surface((540,960)).convert()
            coat=(230,130,210)
            c=FireTrioCutaway(select_palette(12180130,"auto"),coat)
            with patch("reel_fire_cutaway._rig",return_value=(110,220)) as rig:
                c.draw(target,105) # Just before the locked charge.
                before=[(call.args[2],call.kwargs["light"]) for call in rig.call_args_list]
            with patch("reel_fire_cutaway._rig",return_value=(110,220)) as rig:
                c.draw(target,FRAMES-1)
                after=[(call.args[2],call.kwargs["light"]) for call in rig.call_args_list[1::2]]
            self.assertEqual(before,after)
            self.assertEqual(before,[(mix(coat,INK,.09),7)]*3)
        finally:
            pg.quit()

    def test_all_three_ants_are_drawn_parallel_at_end_in_either_mirror(self):
        pg.init()
        pg.display.set_mode((1,1))
        try:
            target=pg.Surface((540,960)).convert()
            for direction in ((1.,0.),(-1.,0.)):
                c=FireTrioCutaway(select_palette(12180130,"auto"),(112,215,218),direction=direction)
                with patch("reel_fire_cutaway._rig",return_value=(110,220)) as rig:
                    c.draw(target,FRAMES-1)
                self.assertEqual(len(rig.call_args_list),6) # Three silhouettes, three rim lights.
                self.assertEqual({call.args[5] for call in rig.call_args_list},{FACING})
                c.draw(target,FRAMES-1)
                reference=pg.image.tobytes(target,"RGB")
                c.draw(target,FRAMES-1)
                self.assertEqual(pg.image.tobytes(target,"RGB"),reference)
        finally:
            pg.quit()


if __name__ == "__main__":
    unittest.main()
