from dataclasses import dataclass
import unittest

from reel_motion import capture_positions, midpoint_positions, pose_at
from reel_rubble import Pose


@dataclass(eq=False)
class Ant:
    x: float
    y: float


class MotionTests(unittest.TestCase):
    def test_pose_interpolates_without_touching_simulation_positions(self):
        ant = Ant(2.15, 1.2)
        previous = capture_positions([ant])
        ant.x, ant.y = 2.45, 1.6
        point = midpoint_positions([ant], previous, [[0]*5 for _ in range(5)])[ant]
        self.assertAlmostEqual(point[0], 2.3)
        self.assertAlmostEqual(point[1], 1.4)
        self.assertEqual((ant.x, ant.y), (2.45, 1.6))

    def test_spawns_and_untraversable_poses_are_not_interpolated(self):
        a, b, c = Ant(1.8,2.1), Ant(1.,1.), Ant(1.,2.)
        previous = capture_positions([a,b])
        a.x, b.x = 2.2, 3.
        cave = [[0]*5 for _ in range(5)]
        cave[2][2] = 1
        self.assertEqual(midpoint_positions([a,b,c], previous, cave), {})

    def test_rubble_age_interpolates_position_and_height_without_overshooting(self):
        track = (Pose(1, 3, 7), Pose(5, 4, 1), Pose(5, 4, 0))
        self.assertEqual(pose_at(track, .5), Pose(3, 3.5, 4))
        self.assertIs(pose_at(track, 1), track[1])
        self.assertIs(pose_at(track, 20.5), track[-1])


if __name__ == "__main__":
    unittest.main()
