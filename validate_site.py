"""Evaluate one previously unseen local recording against a frozen reference."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

from audit import review
from evaluate import scores
from external import rows


def validate(folder, reference, tolerance):
    if not math.isfinite(tolerance) or not 0 < tolerance <= 5:
        raise ValueError("Set a positive tolerance up to 5 seconds.")
    labels = []
    with reference.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"seconds", "direction"} <= set(reader.fieldnames or []):
            raise ValueError("Reference needs seconds,direction")
        for row in reader:
            t = float(row["seconds"])
            d = row["direction"].strip().upper()
            if d not in ("IN", "OUT") or not math.isfinite(t) or t < 0:
                raise ValueError(f"Check reference row {reader.line_num}")
            labels.append(dict(direction=d, lo=max(0, t - tolerance), hi=t + tolerance))
    events = rows(folder / "events.csv")
    counts = Counter()
    with (folder / "site_review.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "status",
                "expected",
                "window_start",
                "window_end",
                "detected",
                "seconds",
                "track_id",
            ]
        )
        for mode, ref, event in review(labels, events):
            writer.writerow(
                [
                    mode,
                    ref.get("direction"),
                    ref.get("lo"),
                    ref.get("hi"),
                    event.get("direction"),
                    event.get("seconds"),
                    event.get("track_id"),
                ]
            )
            if mode == "correct":
                counts["TP"] += 1
            else:
                counts["FP"] += bool(event)
                counts["FN"] += bool(ref)
                counts[mode] += 1
    for direction in ("IN", "OUT"):
        expected = sum(r["direction"] == direction for r in labels)
        predicted = sum(r["direction"] == direction for r in events)
        counts["error"] += abs(expected - predicted)
        print(direction, "reference", expected, "detected", predicted)
    print(
        "Reference, predicted, TP, FP, FN, precision, recall, F1, absolute count error"
    )
    print(*scores(counts))
    print("Possible direction swaps", counts["opposite_candidate"])
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.48)
    args = parser.parse_args()
    validate(args.folder, args.reference, args.tolerance)
