import unittest
from math import floor
from types import SimpleNamespace

from reel_art import Art, CELL, FIELD, cave_in_bounds
from reel_event_camera import event_closeups
from reel_cave_in import (BOULDER_MIN_TRAFFIC, CaveIn, OPENING, WARNING,
                          boulder_sites, busy_span, safe_to_close)
from reel_timing import FPS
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
        cells = next(span for span in match._boulder_sites if len(span)==21 and safe_to_close(match.map, span))
        match._boulder_sites = (cells,)
        old_floor = set(match.map._routes_to(start))
        original = list(match.ants)
        victims = original[:BOULDER_MIN_TRAFFIC]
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
        self.assertEqual(len(event.losses), BOULDER_MIN_TRAFFIC-1)
        self.assertEqual(match.ants, [ant for ant in original if ant not in victims])
        self.assertTrue(all(not match.map.open(x+.5, y+.5) for x, y in cells))
        self.assertTrue(all(grid[y, x] == 0 for x, y in cells for grid in match.maps))
        self.assertEqual(set(match.map._routes_to(start)), old_floor - set(cells))
        match.tick += WARNING
        match._breach_step()
        self.assertIs(match.cave_in, event)

    def test_large_boulder_can_wedge_into_a_narrow_passage_with_detour(self):
        # Two parallel 2-tile corridors connected at both ends form a loop.
        floor_tiles={(x,y) for x in range(10,25) for y in (30,31,38,39)}
        floor_tiles|={(x,y) for x in (10,11,23,24) for y in range(30,40)}
        cave=SimpleCave(floor_tiles)
        sites=boulder_sites(cave,(),())
        narrow=[site for site in sites if 7<=len(site)<21 and
                min(x for x,y in site)>12 and max(x for x,y in site)<22 and
                safe_to_close(cave,site)]
        self.assertTrue(narrow)
        cells=narrow[0]
        crowd=[SimpleNamespace(x=x+.5,y=y+.5) for x,y in cells[:BOULDER_MIN_TRAFFIC]]
        self.assertIsNone(busy_span(cave,(cells,),crowd[:-1]))
        self.assertEqual(busy_span(cave,(cells,),crowd),cells)
        x,y=cells[0]
        self.assertNotIn(cells,boulder_sites(cave,(),[{"position":(x,y),"size":1}]))
        self.assertNotIn(cells,boulder_sites(cave,[SimpleNamespace(center=(x,y),radius=2)],()))

    def test_no_small_collapse_fallback_and_rechecks_connectivity(self):
        match=OreSiege(41,cave_in_event=True)
        cells=next(s for s in match._boulder_sites if safe_to_close(match.map,s))
        match._boulder_sites=(cells,)
        for ant in match.ants[:BOULDER_MIN_TRAFFIC]:
            ant.x,ant.y=cells[0][0]+.5,cells[0][1]+.5
        match.tick=OPENING
        match._breach_step()
        self.assertIsNotNone(match.cave_in)
        self.assertTrue(match.cave_in.boulder)
        from unittest.mock import patch
        with patch("reel_hybrid.safe_to_close",return_value=False):
            match.tick+=WARNING
            match._breach_step()
        self.assertIsNone(match.cave_in)

    def test_closeup_centers_middle_tunnel_and_keeps_edge_tunnels_in_frame(self):
        for cells in (((1, 20), (2, 21)), ((50, 90), (51, 91)), ((24, 67), (25, 68)),
                      tuple((x, y) for x in range(24, 29) for y in range(67, 70))):
            event = CaveIn(cells, OPENING, fell_at=OPENING+WARNING)
            box = cave_in_bounds(event)
            match = SimpleNamespace(cave_in=event, tick=OPENING+8*FPS, rallies=[])
            shot, = event_closeups(match)
            art = Art.__new__(Art)
            art.camera_shot = None

            def crop(tick):
                return art._camera_view(SimpleNamespace(tick=tick), shot, True)

            self.assertIsNone(crop(shot.tick-1))
            self.assertLess(crop(OPENING-1).width, FIELD.width)
            zoom = crop(OPENING)
            self.assertLessEqual(zoom.width, FIELD.width / 2.6)
            for tick in range(OPENING, event.fell_at+5*FPS//2):
                view = crop(tick)
                self.assertTrue(FIELD.contains(view))
                self.assertTrue(view.contains(box))
            self.assertGreater(crop(shot.tick+shot.duration-5).width, zoom.width)
            self.assertIsNone(crop(shot.tick+shot.duration))
            self.assertIsNone(art._camera_view(match, None, True))

    def test_boulder_is_default_and_only_blocks_safe_footprints(self):
        match = OreSiege(47,cave_in_event=True,boulder_cave_in=True)
        self.assertEqual(OreSiege(47,cave_in_event=True)._boulder_sites,match._boulder_sites)
        cells = next(site for site in match._boulder_sites if len(site)==21 and safe_to_close(match.map,site))
        self.assertEqual(len(cells),21)
        self.assertEqual(cave_in_bounds(CaveIn(cells,0)).size,(5*CELL,5*CELL))
        # Center of the chosen landing footprint excludes a protected resource site.
        x,y = cells[len(cells)//2]
        self.assertNotIn(cells,boulder_sites(match.map,match.forts,[{"position":(x,y),"size":1}]))
        root = match.centers[0]
        old_floor = set(match.map._routes_to(root))
        match._boulder_sites = (cells,)
        victims = match.ants[:BOULDER_MIN_TRAFFIC]
        for ant,(x,y) in zip(victims,cells):
            ant.x,ant.y = x+.5,y+.5
        match.tick = OPENING
        match._breach_step()
        self.assertTrue(match.cave_in.boulder)
        self.assertEqual(match.cave_in.cells,cells)
        self.assertIsNone(match.cave_in.fell_at)
        escaped = victims[-1]
        escaped.x,escaped.y = root
        match.tick += WARNING
        match._breach_step()
        self.assertEqual(len(match.cave_in.losses),BOULDER_MIN_TRAFFIC-1)
        self.assertIn(escaped,match.ants)
        self.assertEqual(set(match.map._routes_to(root)),old_floor-set(cells))

    def test_collapse_stays_off_unless_enabled(self):
        match = OreSiege(41)
        self.assertFalse(match._boulder_sites)
        match.tick = OPENING
        match._breach_step()
        self.assertIsNone(match.cave_in)
