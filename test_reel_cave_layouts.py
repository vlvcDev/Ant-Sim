from math import hypot
from random import Random
import unittest

from reel_cave_layouts import CAVE_LAYOUTS, CAVE_ROTATION, select_cave_layout
from reel_hybrid import MIN_FORT_ORE_DISTANCE, VEINS, OreSiege
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP, WarMap


class CaveLayoutTests(unittest.TestCase):
    def test_classic_remains_default(self):
        for seed in (901, 12154007):
            a = WarMap(seed)
            b = WarMap(seed, cave_layout="classic")
            self.assertEqual((a.tiles,a.starts,a.camp_centers),
                             (b.tiles,b.starts,b.camp_centers))

    def test_experiments_have_connected_sites_and_similar_first_ore_distance(self):
        for seed in (0, 1, 42, 901, 1820, 1952, 12154007):
            for style in CAVE_LAYOUTS[1:]:
                with self.subTest(seed=seed, style=style):
                    match = OreSiege(seed, cave_layout=style)
                    world = match.map
                    self.assertEqual(len(match.forts), 9)
                    self.assertEqual(len(match.food), VEINS)
                    self.assertTrue(all(world.path(match.centers[0],f.center) for f in match.forts))
                    nearest = [min(world.path_length(spot,v["position"]) for v in match.food)
                               for spot in match.centers]
                    self.assertLessEqual(max(nearest)-min(nearest), 5)
                    self.assertTrue(all(hypot(v["position"][0]+.5-x,v["position"][1]+.5-y)
                                        >= MIN_FORT_ORE_DISTANCE
                                        for x,y in match.centers for v in match.food))

    def test_rotation_includes_fault_lines_and_preserves_other_seeds(self):
        actual = {select_cave_layout(seed) for seed in range(100)}
        self.assertEqual(actual, set(CAVE_ROTATION))
        for seed in range(100):
            layout = select_cave_layout(seed)
            is_fault = Random(f"ant-arena/ore-siege/fault-lines-rotation/v1/{seed}").randrange(6) == 0
            if is_fault:
                self.assertEqual(layout, "fault-lines")
            elif Random(f"ant-arena/ore-siege/anthill-rotation/v1/{seed}").randrange(5) == 0:
                self.assertEqual(layout, "anthill")
            else:
                previous = Random(f"ant-arena/ore-siege/cave-rotation/v1/{seed}").choice(
                    ("classic", "grand-caverns", "broken-ring", "cavern-chain"))
                self.assertEqual(layout, previous)
        self.assertEqual(select_cave_layout(41, "fault-lines"), "fault-lines")
        self.assertEqual(select_cave_layout(41, fortress_layout="wide"), "classic")
        self.assertEqual(select_cave_layout(41, ore_siege=False), "classic")
        with self.assertRaises(ValueError):
            select_cave_layout(41, "anthill", fortress_layout="wide")

    def test_fault_lines_keeps_open_lanes_without_empty_fields(self):
        playable = (BOTTOM-TOP+1)*(RIGHT-LEFT+1)
        for seed in (0, 42, 1820, 12154007):
            world = WarMap(seed, cave_layout="fault-lines")
            floor = sum(world.tiles[y][x] == 0 for y in range(TOP,BOTTOM+1)
                        for x in range(LEFT,RIGHT+1))
            self.assertGreater(floor, .67*playable)
            self.assertLess(floor, .78*playable)
            self.assertTrue(all(world.path(world.starts[0], site)
                                for site in world.starts + world.camp_centers))

    def test_layouts_differ_but_replay_exactly(self):
        seed = 12154007
        boards = [WarMap(seed, cave_layout=style).tiles for style in CAVE_LAYOUTS]
        for i, (style, board) in enumerate(zip(CAVE_LAYOUTS, boards)):
            self.assertEqual(board, WarMap(seed, cave_layout=style).tiles)
            for other in boards[i+1:]:
                different = sum(board[y][x] != other[y][x] for y in range(TOP,BOTTOM+1)
                                for x in range(LEFT,RIGHT+1))
                self.assertGreater(different, 350)
