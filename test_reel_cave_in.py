import unittest
from math import floor

from reel_cave_in import MIN_TRAFFIC, OPENING, WARNING, safe_to_close
from reel_hybrid import OreSiege


class SimpleCave:
    def __init__(self, floor):
        self.floor = set(floor)

    def open(self, x, y):
        return (floor(x), floor(y)) in self.floor


class CaveInTests(unittest.TestCase):
    def test_closure_rejects_disconnections_including_side_pockets(self):
        loop = [(x, y) for x in range(5) for y in (0, 2)] + [(0, 1), (4, 1)]
        self.assertTrue(safe_to_close(SimpleCave(loop), ((2, 0),)))
        self.assertFalse(safe_to_close(SimpleCave(loop+[(2, 1)]), ((2, 0), (2, 2))))
        self.assertFalse(safe_to_close(SimpleCave([(0, 0), (1, 0), (2, 0)]), ((1, 0),)))

    def test_collapse_crushes_only_ants_inside_the_warned_tiles(self):
        match = OreSiege(41, cave_in_event=True)
        start = match.centers[0]
        cells = next(span for span in match._cave_in_spans if safe_to_close(match.map, span))
        match._cave_in_spans = (cells,)
        old_floor = set(match.map._routes_to(start))
        original = list(match.ants)
        victims = original[:MIN_TRAFFIC]
        escaped = victims.pop()
        trapped = [*victims, escaped]
        for i, ant in enumerate(trapped):
            x, y = cells[i % len(cells)]
            ant.x, ant.y = x+.4, y+.4
        for x, y in cells:
            for grid in match.maps:
                grid[y, x] = 4
        match.tick = OPENING
        match._breach_step()
        event = match.cave_in
        self.assertEqual(event.cells, cells)
        self.assertEqual(match.ants, original)
        escaped.x, escaped.y = start
        match.tick += WARNING
        match._breach_step()
        self.assertEqual(len(event.losses), MIN_TRAFFIC-1)
        self.assertEqual(match.ants, [ant for ant in original if ant not in victims])
        self.assertTrue(all(not match.map.open(x+.5, y+.5) for x, y in cells))
        self.assertTrue(all(grid[y, x] == 0 for x, y in cells for grid in match.maps))
        self.assertEqual(set(match.map._routes_to(start)), old_floor - set(cells))
        match.tick += WARNING
        match._breach_step()
        self.assertIs(match.cave_in, event)

    def test_collapse_stays_off_unless_enabled(self):
        match = OreSiege(41)
        self.assertFalse(match._cave_in_spans)
        match.tick = OPENING
        match._breach_step()
        self.assertIsNone(match.cave_in)
