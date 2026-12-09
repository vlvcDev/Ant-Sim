from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from render_reel import render


class LightingDefaultTests(unittest.TestCase):
    def test_renderer_defaults_to_lighting_only_in_ore_siege_and_allows_opt_out(self):
        for mode, options, expected, fog in (
            ("ore-siege", {}, True, True),
            ("ore-siege", {"event_lighting": False}, False, True),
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
