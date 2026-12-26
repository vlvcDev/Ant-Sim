"""Shared species selection keeps normal reels deterministic and showcases exclusive."""
from pathlib import Path
import unittest
from unittest.mock import patch

from reel_fire_trio import opening_tick as fire_opening
from reel_acid_volley import opening_tick as acid_opening
from reel_species_rotation import species_rotation


class SpeciesRotationTests(unittest.TestCase):
    def test_regular_rolls_are_exclusive_and_preserve_deployed_fire_seeds(self):
        counts=[0,0,0]
        for seed in range(1000):
            fire,acid=species_rotation(seed)
            self.assertEqual((fire,acid),species_rotation(seed))
            self.assertFalse(fire and acid)
            self.assertEqual(fire,fire_opening(seed,True) is not None)
            self.assertEqual(acid,not fire and acid_opening(seed,True) is not None)
            counts[0 if fire else 1 if acid else 2]+=1
        self.assertTrue(200<counts[0]<300)
        self.assertTrue(140<counts[1]<240)

    def test_explicit_options_and_non_hybrid(self):
        seed=next(s for s in range(100) if fire_opening(s,True) and acid_opening(s,True))
        self.assertEqual(species_rotation(seed),(True,False))
        self.assertEqual(species_rotation(seed,False,None),(False,True))
        self.assertEqual(species_rotation(seed,None,False),(True,False))
        self.assertEqual(species_rotation(seed,False,False),(False,False))
        self.assertEqual(species_rotation(seed,acid=True),(False,True))
        self.assertEqual(species_rotation(seed,fire=True),(True,False))
        self.assertEqual(species_rotation(seed,acid_force=True),(False,True))
        self.assertEqual(species_rotation(seed,fire_force=True),(True,False))
        self.assertEqual(species_rotation(seed,other_species=True),(False,False))
        self.assertEqual(species_rotation(seed,hybrid=False),(False,False))

    def test_direct_match_has_only_the_selected_species(self):
        from reel_hybrid import OreSiege
        from reel_cave_layouts import select_cave_layout
        seed=next(s for s in range(100) if species_rotation(s)==(False,True))
        race=OreSiege(seed,cave_layout=select_cave_layout(seed,"auto",ore_siege=True))
        self.assertIsNone(race._fire_trio_opening)
        self.assertEqual(race._acid_volley_opening,acid_opening(seed,True))
        self.assertIsNone(OreSiege(seed,acid_volley=False)._acid_volley_opening)
        self.assertIsNone(OreSiege(seed,bullet_ant_force=True)._acid_volley_opening)
        self.assertIsNone(OreSiege(seed,fire_trio_force=True)._acid_volley_opening)

    def test_natural_acid_volley_in_preplay_with_no_preview_flags(self):
        from render_reel import war_match_length
        from reel_cave_layouts import select_cave_layout
        from reel_cutscene import CutawayEvents,first_playback_frames
        seed=12190200
        for enabled in (None,False):
            catalog=CutawayEvents()
            playback,shots,cues=[],[],[]
            war_match_length(seed,hybrid=True,exact_finish=True,hero_event=True,cave_in_event=True,
                             capture_ore_cooldown=True,capture_garrison=True,
                             cave_layout=select_cave_layout(seed,"auto",ore_siege=True),
                             playback=playback,closeups=shots,event_ticks=cues,
                             **({} if enabled is None else {"acid_volley":False}),**catalog.preplay())
            self.assertFalse(catalog.fires)
            if enabled is None:
                acid,=catalog.acids
                self.assertIsNotNone(acid.fired_at)
                self.assertIn((acid.impact_tick,"acid-volley-splash"),cues)
                self.assertEqual(catalog.select(shots,first_playback_frames(playback),seed=seed).kind,"acid-volley")
                self.assertTrue(acid.slow_tiles)
            else:
                self.assertFalse(catalog.acids)

    def test_cli_and_preplay_share_default_and_opt_out(self):
        from render_reel import main,render
        for flags,expected in (([],None),(["--acid-spitters"],True),(["--no-acid-spitters"],False)):
            with patch("sys.argv",["render_reel.py","--mode","ore-siege",*flags]), \
                 patch("render_reel.render",return_value=[]) as m:
                main()
            self.assertIs(m.call_args.kwargs["acid_volley"],expected)
        seed=next(s for s in range(100) if species_rotation(s)==(False,True))
        for kwargs,expected in (({},True),({"acid_volley":False},False),
                                ({"fire_trio_force":True},False),({"bullet_ant_force":True},False),
                                ({"invader_kind":"acid"},True)):
            with patch("render_reel.war_match_length",side_effect=ValueError("preplay")) as m:
                with self.assertRaisesRegex(ValueError,"preplay"):
                    render(Path("unused.mp4"),seed,mode="ore-siege",**kwargs)
            self.assertIs(m.call_args.kwargs["acid_volley"],expected)

if __name__=="__main__":unittest.main()
