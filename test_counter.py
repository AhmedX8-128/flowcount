import unittest
from collections import defaultdict

from audit import review
from counting import Line, count_events, gate_for, remove_bounces
from external import DATA, OUT, rows


def passes(line, points):
    tracks = [{1: (x - 1, y - 5, x + 1, y)} if x is not None else {} for x, y in points]
    return count_events(tracks, line)


class CrossingTests(unittest.TestCase):
    def setUp(self):
        self.line = Line((10, 50), (90, 50), (50, 10), 100, 100, 12)

    def test_time_and_side(self):
        (event,) = passes(self.line, [(20, 54), (20, 50), (20, 46)])
        self.assertEqual(event["direction"], "IN")
        self.assertAlmostEqual(event["seconds"], 1 / 12)

    def test_diagonal(self):
        gate = Line((90, 90), (10, 10), (20, 45), 100, 100, 30)
        self.assertEqual(passes(gate, [(50, 70), (50, 30)])[0]["direction"], "OUT")

    def test_reset(self):
        self.assertFalse(passes(self.line, [(1, 65), (1, 25)]))
        self.assertFalse(
            passes(self.line, [(30, 62)] + [(None, None)] * 6 + [(30, 32)])
        )

    def test_jitter(self):
        self.assertFalse(passes(self.line, [(25, 58), (25, 49), (25, 51)]))
        events = passes(self.line, [(25, 58), (25, 40), (25, 57)])
        self.assertFalse(remove_bounces(events, 12))

    def test_bad_line(self):
        with self.assertRaises(ValueError):
            Line((0, 20), (20, 20), (15, 21), 100, 100, 25)

    def test_opposite(self):
        labels = [dict(direction="IN", lo=1, hi=2)]
        wrong = dict(seconds=1.5, direction="OUT")
        result = list(review(labels, [wrong, wrong]))
        self.assertEqual([r[0] for r in result], ["opposite_candidate", "extra"])

    def test_timing(self):
        labels = [dict(direction="OUT", lo=83.36, hi=84.32)]
        prediction = [dict(direction="OUT", seconds=83.32)]
        self.assertEqual(list(review(labels, prediction))[0][0], "timing")

    def test_original_events_unchanged(self):
        if not list((DATA.parent / "videos/test").glob("*.mpg")):
            self.skipTest("Requires private CAVIAR fixtures")
        for path in (DATA.parent / "videos/test").glob("*.mpg"):
            for tracker in ["bytetrack", "botsort"]:
                folder = OUT.parent / path.stem / tracker
                tracks = defaultdict(dict)
                for r in rows(folder / "tracks.csv"):
                    box = [int(r[k]) for k in ("x1", "y1", "x2", "y2")]
                    tracks[int(r["frame"])][int(r["track_id"])] = box
                seq = (tracks[i] for i in range(max(tracks, default=-1) + 1))
                actual = remove_bounces(count_events(seq, gate_for(path)))
                expected = rows(folder / "events.csv")
                self.assertEqual(
                    [{k: str(v) for k, v in e.items()} for e in actual], expected
                )


if __name__ == "__main__":
    unittest.main()
