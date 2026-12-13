"""Durable local events. No camera addresses or video frames are stored."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Font, PatternFill

OUTPUT = Path(__file__).resolve().parent / "outputs"
DATABASE = OUTPUT / "counter.sqlite3"


def connect(path=DATABASE):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY, source TEXT, started REAL, initial INTEGER,
        config TEXT, state TEXT, frames INTEGER DEFAULT 0, gaps INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS events (
        run TEXT, frame INTEGER, seconds REAL, track_id INTEGER, direction TEXT,
        confirmed_frame INTEGER, confirmed_seconds REAL,
        PRIMARY KEY(run,track_id,confirmed_frame));
    """)
    return db


class Journal:
    def __init__(self, source, initial, config, path=DATABASE):
        self.db = connect(path)
        now = datetime.now()
        self.id = now.strftime("%Y%m%d_%H%M%S_%f")
        with self.db:
            self.db.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,'running',0,0)",
                (self.id, source, now.timestamp(), initial, json.dumps(config)),
            )

    def append(self, events):
        if events:
            with self.db:
                self.db.executemany(
                    """INSERT INTO events VALUES
                    (:run,:frame,:seconds,:track_id,:direction,:confirmed_frame,:confirmed_seconds)""",
                    [dict(e, run=self.id) for e in events],
                )

    def finish(self, state, frames, gaps):
        with self.db:
            self.db.execute(
                "UPDATE runs SET state=?,frames=?,gaps=? WHERE id=?",
                (state, frames, gaps, self.id),
            )
        self.db.close()


def export(path, database=DATABASE):
    db = connect(database)
    book = Workbook()
    book.remove(book.active)
    try:
        queries = {
            "Sessions": """SELECT r.id, r.source, datetime(r.started,'unixepoch','localtime') started_local,
                r.state,r.frames,r.gaps,r.initial, count(CASE WHEN direction='IN' THEN 1 END) entered,
                count(CASE WHEN direction='OUT' THEN 1 END) exited,
                r.initial+coalesce(sum(CASE direction WHEN 'IN' THEN 1 WHEN 'OUT' THEN -1 END),0) final
                FROM runs r LEFT JOIN events e ON r.id=e.run GROUP BY r.id ORDER BY r.id DESC""",
            "Events": "SELECT * FROM events ORDER BY run, seconds",
        }
        for name, pattern in [("Hourly", "%Y-%m-%d %H:00"), ("Daily", "%Y-%m-%d")]:
            queries[
                name
            ] = f"""SELECT strftime('{pattern}',started+seconds,'unixepoch','localtime') period_local,
              sum(direction='IN') entered,sum(direction='OUT') exited
              FROM events JOIN runs ON run=id WHERE (source IN ('camera','rtsp') OR source LIKE 'rtsp:%' OR source LIKE 'camera:%')
              GROUP BY period_local ORDER BY period_local"""
        db.execute("BEGIN")
        for name, sql in queries.items():
            sheet = book.create_sheet(name)
            cursor = db.execute(sql)
            sheet.append([d[0] for d in cursor.description])
            for number, row in enumerate(cursor, 2):
                sheet.append(list(row))
                for column in range(1, len(row) + 1):
                    cell = sheet.cell(number, column)
                    if cell.data_type == "f":
                        cell.data_type = "s"
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(color="FFFFFF", bold=True)
                cell.fill = PatternFill("solid", fgColor="154D55")
                sheet.column_dimensions[cell.column_letter].width = (
                    27 if cell.column <= 3 else 19
                )
            if name in ("Hourly", "Daily") and sheet.max_row > 1:
                chart = BarChart()
                chart.title = name + " live crossings"
                chart.add_data(
                    Reference(
                        sheet, min_col=2, max_col=3, min_row=1, max_row=sheet.max_row
                    ),
                    titles_from_data=True,
                )
                chart.set_categories(
                    Reference(sheet, min_col=1, min_row=2, max_row=sheet.max_row)
                )
                sheet.add_chart(chart, "E2")
        book.save(path)
    finally:
        db.close()


def last_count(source, database=DATABASE):
    db = connect(database)
    try:
        row = db.execute(
            "SELECT * FROM runs WHERE source=? ORDER BY id DESC LIMIT 1", (source,)
        ).fetchone()
        if not row or row["initial"] is None:
            return None
        change = db.execute(
            "SELECT sum(CASE direction WHEN 'IN' THEN 1 ELSE -1 END) FROM events WHERE run=?",
            (row["id"],),
        ).fetchone()[0]
        return row["initial"] + (change or 0)
    finally:
        db.close()
