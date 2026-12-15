from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from render_reel import render
from reel_light_shafts import skylight_count


class LightingDefaultTests(unittest.TestCase):
    def test_renderer_defaults_to_lighting_only_in_ore_siege_and_allows_opt_out(self):
        for mode, options, expected, fog in (
            ("ore-siege", {}, True, True),
            ("ore-siege", {"event_lighting": False}, False, True),
            ("ore-siege", {"cave_depth": True}, True, True),
            ("ore-siege", {"discovery_fog": False}, True, False),
            ("war", {}, False, False),
            ("ore", {}, False, False),
        ):
            with self.subTest(mode=mode, options=options), TemporaryDirectory() as scratch:
                # Stop at the actual Art constructor without encoding a video.
                with (patch.dict("os.environ", {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}),
                      patch("render_reel.shutil.which", return_value="/ffmpeg"),
                      patch("render_reel.war_match_length", return_value=1),
                      patch("render_reel.Art", side_effect=RuntimeError("art reached")) as art):
                    with self.assertRaisesRegex(RuntimeError, "art reached"):
                        render(Path(scratch)/"test.mp4", 913, mode=mode, silent=True, **options)
                    self.assertIs(art.call_args.kwargs["event_lighting"], expected)
                    self.assertIs(art.call_args.kwargs["discovery_fog"], fog)
                    self.assertIs(art.call_args.kwargs["cave_depth"], options.get("cave_depth", False))

    def test_closeup_art_defaults_on_in_ore_siege_with_separate_controls(self):
        for mode, options, expected in (
            ("ore-siege", {}, (True, True)),
            ("ore-siege", {"ore_pickup_art": False}, (False, True)),
            ("ore-siege", {"ant_cave_lighting": False}, (True, False)),
            ("ore-siege", {"light_shafts": True}, (True, True)),
            ("ore-siege", {"large_light_shafts": True}, (True, True)),
            ("ore-siege", {"cave_skylight": True}, (True, True)),
            ("ore-siege", {"ceiling_skylight": True}, (True, True)),
            ("ore-siege", {"two_small_shafts": True}, (True, True)),
            ("ore-siege", {"no_light_shafts": True}, (True, True)),
            ("war", {}, (False, False)),
            ("ore", {}, (False, False)),
        ):
            with self.subTest(mode=mode, options=options), TemporaryDirectory() as scratch:
                with (patch("render_reel.shutil.which", return_value="/ffmpeg"),
                      patch("render_reel.war_match_length", return_value=1),
                      patch("render_reel.Art", side_effect=RuntimeError("art reached")) as art):
                    with self.assertRaisesRegex(RuntimeError, "art reached"):
                        render(Path(scratch)/"test.mp4", 913, mode=mode, silent=True, **options)
                    self.assertEqual(tuple(art.call_args.kwargs[key]
                                           for key in ("ore_pickup_art","ant_cave_lighting")),expected)
                    self.assertIs(art.call_args.kwargs["light_shafts"],options.get("light_shafts",False))
                    self.assertIs(art.call_args.kwargs["large_light_shafts"],
                                  options.get("large_light_shafts",False))
                    self.assertIs(art.call_args.kwargs["cave_skylight"],options.get("cave_skylight",False))

                    self.assertIs(art.call_args.kwargs["ceiling_skylight"],
                                  options.get("ceiling_skylight",False))

                    count = (2 if options.get("two_small_shafts") else
                             1 if options.get("ceiling_skylight") else
                             0 if options.get("no_light_shafts") else
                             skylight_count(913) if mode=="ore-siege" and not any(
                                 options.get(flag) for flag in ("light_shafts","large_light_shafts",
                                                                "cave_skylight","ceiling_skylight")) else None)
                    self.assertEqual(art.call_args.kwargs["shaft_count"],count)

    def test_only_one_shaft_profile_can_be_selected(self):
        with self.assertRaisesRegex(ValueError, "only one"):
            render(Path("unused.mp4"), 382, mode="ore-siege",
                   cave_skylight=True, ceiling_skylight=True)

    def test_cave_depth_does_not_apply_to_other_modes(self):
        with self.assertRaisesRegex(ValueError, "only applies to Ore Siege"):
            render(Path("unused.mp4"), 382, mode="war", cave_depth=True)
