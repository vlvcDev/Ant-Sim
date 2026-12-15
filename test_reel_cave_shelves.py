from collections import deque
import unittest

from reel_cave_shelves import NBR, motif
from reel_hybrid import OreSiege
from reel_war_map import _disk, CAMP_CLEAR, FORTRESS_CLEAR


def distance(from_, to, cells):
    q = deque([(from_,0)])
    visited = {from_}
    while q:
        p,d = q.popleft()
        if p == to:
            return d
        for dx,dy in NBR:
            nxt = p[0]+dx,p[1]+dy
            if nxt in cells and nxt not in visited:
                visited.add(nxt)
                q.append((nxt,d+1))
    return None


class ShelfChamberTests(unittest.TestCase):
    def test_narrow_pass_and_broad_bypass_join_same_neutral_camp(self):
        match = OreSiege(901,shelf_chambers=True)
        s = match.shelf_chamber
        self.assertIsNotNone(s)
        self.assertTrue(any(f.center == s.camp and f.owner is None for f in match.forts))
        self.assertTrue(all(match.map.open(x+.5,y+.5) for x,y in s.narrow | s.broad))
        self.assertTrue(all(not match.map.open(x+.5,y+.5) for x,y in s.banks))
        short = distance(s.entrance,s.camp,s.narrow)
        broad = distance(s.entrance,s.camp,s.broad)
        self.assertGreater(short, s.length)
        self.assertGreaterEqual(broad - short, 2)
        self.assertTrue(s.narrow-s.broad)
        dx=(s.camp[0]-s.entrance[0])//s.length
        dy=(s.camp[1]-s.entrance[1])//s.length
        def mid(p):
            return (p[0]-s.entrance[0])*dx+(p[1]-s.entrance[1])*dy == s.length//2
        self.assertEqual(sum(mid(p) for p in s.narrow),2)
        self.assertGreaterEqual(sum(mid(p) for p in s.broad),5)

    def test_rotated_shelves_bend_and_stay_connected(self):
        for dx, dy in NBR:
            for flip in (-1, 1):
                for length in (15, 17):
                    for depth, crest in ((3, .40), (4, .40), (4, .60)):
                        with self.subTest(dx=dx, dy=dy, flip=flip, length=length, depth=depth):
                            s = motif((0, 0), dx, dy, flip, length, depth=depth,
                                      crest=crest, rim=(0, -1, 1))
                            offsets = {}
                            for x, y in s.narrow:
                                u, v = x*dx + y*dy, (-x*dy + y*dx)*flip
                                offsets.setdefault(u, set()).add(v)
                            self.assertEqual(offsets[-length], {0, 1})
                            self.assertEqual(offsets[0], {0, 1})
                            self.assertEqual(min(map(min, offsets.values())), -depth)
                            self.assertTrue(all(len(row) == 2 for row in offsets.values()))
                            self.assertTrue(all(offsets[u] & offsets[u+1]
                                                for u in range(-length, 0)))
                            self.assertFalse(s.banks & (s.narrow | s.broad))
                            short = distance(s.entrance, s.camp, s.narrow)
                            broad = distance(s.entrance, s.camp, s.broad)
                            self.assertGreater(short, length)
                            self.assertGreater(broad, short)

    def test_opt_in_is_seeded_and_does_not_multiply_or_block_starting_sites(self):
        vanilla = OreSiege(901)
        first = OreSiege(901,shelf_chambers=True)
        second = OreSiege(901,shelf_chambers=True)
        self.assertIsNone(vanilla.shelf_chamber)
        self.assertEqual(first.shelf_chamber,second.shelf_chamber)
        self.assertEqual(first.cave,second.cave)
        self.assertEqual([f.center for f in first.forts],[f.center for f in vanilla.forts])
        for fort in first.forts:
            radius = FORTRESS_CLEAR if fort.home else CAMP_CLEAR
            self.assertTrue(all(first.map.open(x+.5,y+.5) for x,y in _disk(*fort.center,radius)))
            self.assertTrue(first.map.path(first.centers[0],fort.center))
