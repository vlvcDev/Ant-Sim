import random
import unittest

from map_gen import flood_fill_iterative
from reel_layout import CENTER, LAYOUTS, make_layout
from reel_race import Race


class LayoutTests(unittest.TestCase):
    def test_auto_varies_layout_and_nest_positions_without_using_match_rng(self):
        state = random.getstate()
        plans = [make_layout(seed) for seed in range(32)]
        self.assertEqual(random.getstate(), state)
        self.assertEqual({mode for mode, _, _ in plans}, set(LAYOUTS))
        self.assertGreater(len({tuple(sorted(nests)) for _, nests, _ in plans}), 24)
        self.assertEqual(plans[18], make_layout(18))

    def test_motherlode_is_exactly_one_reachable_center_site(self):
        for seed in (30, 18, 477):
            with self.subTest(seed=seed):
                race = Race(seed, "motherlode")
                self.assertEqual(len(race.food), 1)
                site = race.food[0]
                x, y = site["position"]
                size = site["size"]
                self.assertEqual((x + size // 2, y + size // 2), CENTER)
                self.assertGreaterEqual(site["initial"], 200)
                self.assertEqual(sum(row.count(3) for row in race.cave), size**2)
                self.assert_connected(race)

    def test_motherlode_gets_real_contest_from_all_four_colonies(self):
        race = Race(51, "motherlode")
        for _ in range(690):
            race.step()
        self.assertTrue(all(score > 0 for score in race.scores))
        self.assertGreater(sum(nest["ants_captured"] for nest in race.nests), 0)
        self.assertGreater(race.lead_changes, 0)

    def test_spread_layouts_have_multiple_connected_sites(self):
        for mode in ("scatter", "pockets"):
            for seed in (30, 18, 477):
                with self.subTest(mode=mode, seed=seed):
                    race = Race(seed, mode)
                    self.assertGreater(len(race.food), 1)
                    self.assert_connected(race)

    def assert_connected(self, race):
        self.assertEqual(len({nest["position"] for nest in race.nests}), 4)
        reached = [row[:] for row in race.cave]
        flood_fill_iterative(reached, *race.nests[0]["position"], (0, 2, 3), -1)
        for site in race.nests + race.food:
            x, y = site["position"]
            self.assertEqual(reached[y][x], -1)
