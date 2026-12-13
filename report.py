"""Build an offline report from a session. No raw video or network calls."""

import argparse
import csv
import json
import math
from pathlib import Path

TEMPLATE = Path(__file__).with_name("report.html")


def render(config, events, demo=False):
    rows = []
    for event in events:
        t = float(event["seconds"])
        direction = event["direction"]
        if not math.isfinite(t) or t < 0 or direction not in {"IN", "OUT"}:
            raise ValueError("Invalid crossing event")
        rows.append(
            [round(t, 3), direction, int(event["track_id"]), int(event["frame"])]
        )
    rows.sort(key=lambda row: row[0])
    initial = config.get("initial")
    duration = float(config.get("duration_seconds", 0))
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Invalid session duration")
    payload = dict(
        rows=rows,
        initial=None if initial is None else int(initial),
        duration=max(duration, rows[-1][0] if rows else 0),
        gaps=int(config.get("gaps", 0)),
        demo=demo,
        interrupted=config.get("status") == "interrupted",
    )
    return TEMPLATE.read_text(encoding="utf-8").replace(
        "/*SESSION*/null", json.dumps(payload, allow_nan=False)
    )


def write_report(folder):
    config = json.loads((folder / "run.json").read_text())
    with (folder / "events.csv").open(encoding="utf-8-sig", newline="") as f:
        html = render(config, csv.DictReader(f))
    dest = folder / "report.html"
    dest.write_text(html, encoding="utf-8")
    return dest


def demo_report():
    import random

    rng = random.Random(541)
    rows = []
    for i in range(1, 85):
        sec = i * 20 + rng.randrange(16)
        prob = [0.8, 0.64, 0.2, 0.76, 0.4, 0.62, 0.28][(i - 1) // 12]
        rows.append(
            dict(
                seconds=sec,
                direction="IN" if rng.random() < prob else "OUT",
                track_id=i + 10,
                frame=sec * 25,
            )
        )
    return render(dict(initial=12, duration_seconds=1800), rows, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    if args.folder:
        print(write_report(args.folder))
    else:
        path = Path("docs/demo.html")
        path.parent.mkdir(exist_ok=True)
        path.write_text(demo_report(), encoding="utf-8")
        print(path.resolve())
