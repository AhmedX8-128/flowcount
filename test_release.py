import tempfile
import unittest
from pathlib import Path

from counting import Line, remove_bounces
from crossing import CounterLine
from engine import source_key
from journal import Journal, last_count
from report import demo_report, render
from weights import verified


class ReleaseTests(unittest.TestCase):
    def test_live_delayed_confirmation(self):

        line = CounterLine(Line((0, 50), (99, 50), (40, 20), 100, 100, 1000))
        for index, y in enumerate([45] + [51] * 30 + [55]):
            result = line.step(index * 100, {1: (20, 0, 40, y)}, index)
        (event,) = result
        self.assertEqual((event["frame"], event["confirmed_frame"]), (1, 31))
        self.assertEqual(event["direction"], "OUT")
        self.assertAlmostEqual(event["seconds"], 0.083)
        self.assertAlmostEqual(event["confirmed_seconds"], 3.1)

    def test_live_bounce_uses_elapsed_time(self):
        first = dict(
            confirmed_frame=0, track_id=7, direction="IN", confirmed_seconds=0.02
        )
        last = dict(
            confirmed_frame=3, track_id=7, direction="OUT", confirmed_seconds=0.24
        )
        self.assertEqual(len(remove_bounces([first, last], 1000, live=True)), 2)
        last["confirmed_seconds"] = 0.22
        self.assertFalse(remove_bounces([first, last], 1000, live=True))

    def test_isolated_balances(self):
        a = source_key("rtsp://user:private@camera.example/a")
        b = source_key("rtsp://user:private@camera.example/b")
        self.assertNotIn("private", a)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.db"
            Journal(a, 12, {}, path).finish("ended", 30, 0)
            Journal(b, 3, {}, path).finish("ended", 30, 0)
            self.assertEqual(last_count(a, path), 12)
            self.assertEqual(last_count(b, path), 3)
            self.assertIsNone(last_count(source_key(0), path))

    def test_private_source_excluded(self):
        html = render({"source": "rtsp://private/001", "initial": None}, [])
        self.assertNotIn("rtsp://", html)
        self.assertIn('"initial": null', html)
        self.assertNotIn("'__FLOWCOUNT_DATA__'", html)

    def test_report_invalid_direction(self):
        with self.assertRaises(ValueError):
            render({}, [{"seconds": 1, "direction": "</script>"}])

    def test_demo_reproducible(self):
        self.assertEqual(demo_report(), demo_report())

    def test_expired_track(self):
        line = CounterLine(Line((0, 50), (99, 50), (40, 20), 100, 100, 25))
        line.step(0, {1: (20, 0, 40, 42)})
        self.assertFalse(line.step(12, {1: (20, 0, 40, 58)}))

    def test_fps_validation(self):
        with self.assertRaises(ValueError):
            Line((0, 50), (99, 50), (40, 20), 100, 100, float("nan"))

    def test_wrong_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "yolo11n.pt").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                verified("yolo11n", Path(tmp))

    def test_missing_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                verified("yolo11s", Path(tmp))
