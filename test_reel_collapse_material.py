"""Boulders and fragments share the cave's real wall mineral shading."""
import unittest
from unittest.mock import patch

import pygame as pg
from reel_palette import PALETTES, collapse_material
from reel_cave_in import CaveIn
from reel_art import Art, CELL, SIZE
from reel_hybrid import OreSiege

class CollapseMaterialTests(unittest.TestCase):
    def test_all_palettes_match_rock_hue_and_limit_highlights(self):
        for cave in PALETTES.values():
            with self.subTest(cave=cave.name):
                material=collapse_material(cave)
                self.assertEqual(material.rock,tuple(round(x+(y-x)*.86) for x,y in zip(cave.shadow,cave.rock)))
                self.assertEqual(material.edge,tuple(round(x+(y-x)*.32) for x,y in zip(material.rock,cave.edge)))
                self.assertLess(max(material.edge),max(cave.edge))
                self.assertNotEqual(collapse_material(cave,(1,2,3),(130,102,80)).rock,material.rock)
    def test_boulder_has_directional_wall_lip_without_ink_ring(self):
        from reel_art import _boulder, INK, mix
        for cave in PALETTES.values():
            material=collapse_material(cave)
            s=pg.Surface((50,50),pg.SRCALPHA)
            _boulder(s,s.get_rect(),material)
            old_outline=mix(material.shadow,INK,.56)
            opaque=[p for x in range(50) for y in range(50)
                    if (p:=s.get_at((x,y))).a]
            self.assertTrue(opaque)
            self.assertFalse(any(tuple(p)[:3]==old_outline for p in opaque))
            self.assertTrue(s.get_at((3,12)).a)
            self.assertNotEqual(s.get_at((3,12))[:3],old_outline)
            top_rim=mix(material.rock,material.edge,.18/.32)
            self.assertEqual(s.get_at((20,2))[:3],top_rim)
            self.assertEqual(s.get_at((20,48))[:3],material.edge)

    def test_warning_landing_fragments_and_dust_share_one_material(self):
        pg.display.init()
        pg.font.init()
        if pg.display.get_surface() is None:pg.display.set_mode((1,1))
        race=OreSiege(42,cave_in_event=True,fire_trio=False,acid_volley=False)
        art=Art(race,42,PALETTES["ember"])
        surface=pg.Surface(SIZE)
        cells=race._boulder_sites[0]
        race.cave_in=CaveIn(cells,100)
        race.tick=105
        with patch("reel_art.cave_in_mark") as warning:
            art.cave(surface,race)
        material=warning.call_args.args[3]
        self.assertEqual(material,art.boulder_material)
        race.cave_in.fell_at=120
        race.map.close_tunnel(cells)
        race.tick=122
        with patch("reel_art._landed_boulder") as boulder,patch("reel_art.draw_rubble") as fragments,patch("reel_art._boulder_dust") as dust:
            art.cave(surface,race)
        self.assertIs(boulder.call_args.args[2],material)
        self.assertIs(fragments.call_args.args[3],material)
        self.assertIs(dust.call_args.args[3],material)
        self.assertEqual(art.boulder_material_key,cells)

if __name__=="__main__":unittest.main()
