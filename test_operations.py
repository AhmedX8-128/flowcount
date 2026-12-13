import csv
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np
from openpyxl import load_workbook

import engine as dashboard
from counting import Line, gate_for
from crossing import CounterLine
from detect import ROOT, VIDEO_PATH
from journal import Journal, export, last_count


class Operations(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "test.sqlite3"
        self.gate = Line((0, 50), (100, 50), (30, 20), 100, 100, 25)

    def test_handoff(self):
        line = CounterLine(self.gate)
        line.step(0, {1: (20, 10, 40, 45)})
        line.step(1, {1: (20, 10, 40, 50)})
        events = line.step(2, {2: (20, 10, 40, 55)})
        self.assertEqual(events[0]["direction"], "OUT")
        self.assertEqual(line.links, 1)

    def test_ambiguous(self):
        line = CounterLine(self.gate)
        line.step(0, {1: (20, 10, 40, 45)})
        line.step(1, {1: (20, 10, 40, 50)})
        self.assertFalse(line.step(2, {2: (20, 10, 40, 55), 3: (22, 10, 42, 55)}))
        self.assertEqual(line.links, 0)

    def test_ten_minutes_replay(self):
        if not (ROOT / "outputs" / VIDEO_PATH.stem / "bytetrack/tracks.csv").exists():
            self.skipTest("Requires private CAVIAR track fixture")
        frames = defaultdict(dict)
        with (ROOT / "outputs" / VIDEO_PATH.stem / "bytetrack/tracks.csv").open() as f:
            for row in list(csv.reader(f))[1:]:
                frame, key, *box = map(int, row)
                frames[frame][key] = box
        line = CounterLine(gate_for(VIDEO_PATH))
        counts = []
        for index in range(15600):
            for event in line.step(index, frames[index % 390]):
                counts.append(event["direction"])
        self.assertEqual(counts, ["OUT", "IN"] * 40)

    def test_journal_recovery(self):
        log = Journal("camera", 7, {}, self.db)
        log.append(
            [
                dict(
                    frame=0,
                    seconds=0,
                    direction="OUT",
                    track_id=1,
                    confirmed_frame=1,
                    confirmed_seconds=0.1,
                )
            ]
        )
        log.db.close()
        self.assertEqual(last_count("camera", self.db), 6)
        self.assertIsNone(last_count("rtsp", self.db))

    def test_reconnect_and_report(self):
        stop = Event()
        first, second = MagicMock(), MagicMock()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        first.read.side_effect = [(True, frame), (False, None)]
        second.read.return_value = (True, frame)
        boxes = [{1: (20, 10, 40, y)} for y in (45, 45, 50, 55)]

        def show(img, counts, time, fps, gaps):
            if counts["OUT"]:
                stop.set()

        def journal(*args):
            return Journal(*args, self.db)

        self.gate.fps = 1000
        with (
            patch.object(dashboard, "ROOT", self.root),
            patch.object(dashboard, "Journal", journal),
            patch.object(dashboard, "capture", side_effect=[first, second]),
            patch.object(dashboard, "update_people", side_effect=boxes),
            patch.object(dashboard, "YOLO"),
            patch.object(dashboard, "verified"),
            patch.object(
                dashboard,
                "monotonic",
                side_effect=[0, 0.01, 0.02, 1.1, 1.11, 1.15, 1.16, 1.2, 1.21],
            ),
        ):
            folder = dashboard.process(
                "rtsp://example.invalid/stream", self.gate, "bytetrack", show, stop, 3
            )
        self.assertNotIn("example.invalid", (folder / "run.json").read_text())
        self.assertIn("OUT", (folder / "events.csv").read_text())
        self.assertEqual(
            last_count(dashboard.source_key("rtsp://example.invalid/stream"), self.db),
            2,
        )
        export(self.root / "report.xlsx", self.db)
        report = load_workbook(self.root / "report.xlsx")
        self.assertEqual(report["Sessions"]["F2"].value, 1)
        self.assertEqual(report["Daily"]["C2"].value, 1)
        self.assertEqual(len(report["Hourly"]._charts), 1)
        report.close()
