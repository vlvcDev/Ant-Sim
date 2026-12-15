import unittest


from reel_hybrid import OreSiege, Forager
from reel_living_bridge import (ASSEMBLY, WINDOW, Gap, LivingBridge, bridge_step,
                                cell_at, open_cell)


class LivingBridgeTests(unittest.TestCase):
    def test_bridge_keeps_the_old_route_and_releases_all_occupants(self):
        match = OreSiege(911, living_bridge=True)
        g = next(gap for gap in match.bridge_gaps if len(gap.cells)==2
                 and match.map.path_length(gap.near,gap.far)>gap.length+6)
        old = match.map.path_length(g.near,g.far)
        team = 0
        x,y = g.near
        crew = tuple(Forager(x+.5,y+.5,match.nests[team],False,0.,.15,0) for _ in range(3))
        match.ants.extend(crew)
        match.tick = ASSEMBLY
        match.living_bridge = LivingBridge(g,team,crew,0,old,g.length)
        original = {a:(a.x,a.y) for a in match.ants if a not in crew}
        bridge_step(match)
        event = match.living_bridge
        self.assertTrue(event.active)
        self.assertEqual(match.map.path_length(g.near,g.far),g.length)
        self.assertTrue(all(cell_at(a.x,a.y) in g.cells for a in crew))
        for a,pos in original.items():
            self.assertEqual((a.x,a.y),pos)
        match.tick += WINDOW
        bridge_step(match)
        self.assertFalse(event.active)
        self.assertEqual(match.map.path_length(g.near,g.far), old)
        self.assertTrue(all(open_cell(match.map,cell_at(a.x,a.y)) for a in crew))

    def test_crossing_counter_excludes_builders_turnarounds_and_side_entries(self):
        g = Gap((4,4),(7,4),((5,4),(6,4)))
        troop = lambda cargo: Forager(4.5,4.5,{"id":1},False,0.,.15,0,cargo=cargo)
        att = troop(True)
        crew = (troop(False),)
        e = LivingBridge(g,0,crew,6,12,3,opened_at=20)
        for a,pairs in (
            (crew[0], ((g.near,(5,4)),((6,4),g.far))),
            (att, ((g.near,(5,4)),((5,4),g.near),((5,3),(5,4)),((6,4),g.far))),
        ):
            for p,q in pairs:
                e.track(a,p,q)
        self.assertEqual(e.worker_crossings,0)
        e.track(att,g.near,(5,4))
        e.track(att,(5,4),(6,4))
        e.track(att,(6,4),g.far)
        self.assertEqual((e.worker_crossings,e.cargo_crossings),(1,1))
        self.assertEqual(e.cargo_to_deliver,{att})
        self.assertEqual(e.used_by,{1})

    def test_default_does_not_scan_or_create_bridges(self):
        m = OreSiege(911)
        self.assertEqual(m.bridge_gaps,())
        for _ in range(60):
            m.step()
        self.assertIsNone(m.living_bridge)
