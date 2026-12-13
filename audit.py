"""Keep strict event scores and diagnose unmatched events separately."""

import json
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate import scores, write_table
from external import DATA, OUT, rows


def pair_events(labels, events, mode):
    """Prefer the maximum number of valid pairs, then nearest times."""
    cost = np.full((len(labels), len(events)), 1e6)
    for i, label in enumerate(labels):
        for j, event in enumerate(events):
            t = float(event["seconds"])
            lo, hi = label["lo"], label["hi"]
            gap = max(0, lo - t, t - hi)
            same = label["direction"] == event["direction"]
            if mode == "timing":
                eligible = same and 0 < gap <= 0.25
            else:
                eligible = (same == (mode == "correct")) and gap == 0
            if eligible:
                cost[i, j] = abs(t - (lo + hi) / 2)
    for i, j in zip(*linear_sum_assignment(cost)):
        if cost[i, j] < 1e6:
            yield labels[i], events[j]


def review(labels, events):
    pending = list(labels)
    extra = list(events)
    for mode in ("correct", "opposite_candidate", "timing"):
        for label, event in list(pair_events(pending, extra, mode)):
            pending.remove(label)
            extra.remove(event)
            yield mode, label, event
    for label in pending:
        yield "miss", label, {}
    for event in extra:
        yield "extra", {}, event


def samples(initial=False):
    manual = rows(DATA.parent / "annotations/manual_events.csv")
    for path in sorted((DATA.parent / "videos/test").glob("*.mpg")):
        labels = []
        for row in manual:
            if row["video"] == path.name:
                lo, hi = float(row["start_seconds"]), float(row["end_seconds"])
                labels.append(dict(lo=lo, hi=hi, direction=row["direction"]))
        yield "test", path.stem, OUT.parent / path.stem, labels

    reference = rows(DATA / ("initial.csv" if initial else "reference.csv"))
    for source in rows(DATA / "sources.csv"):
        name = source["video"]
        folder = OUT / name
        fps = json.loads((folder / "detections.json").read_text())["fps"]
        labels = []
        for row in reference:
            if row["video"] == name:
                t, tol = int(row["frame"]) / fps, float(row["tolerance_seconds"])
                labels.append(
                    dict(
                        lo=max(0, t - tol),
                        hi=t + tol,
                        direction=row["direction"],
                        frame=row["frame"],
                    )
                )
        yield "external", name, folder, labels


def audit(initial=False):
    suffix = "_initial" if initial else ""
    summary, details = [], []
    for method in ("bytetrack", "botsort"):
        totals = {}
        for group, name, folder, labels in samples(initial):
            events = rows(folder / method / "events.csv")
            counts = Counter()


            for mode, label, event in review(labels, events):
                if mode == "correct":
                    counts["TP"] += 1
                    counts[label["direction"]] += 1
                else:
                    counts["FN"] += bool(label)
                    counts["FP"] += bool(event)
                    counts[mode] += 1
                    if mode == "extra" and any(
                        r["direction"] != event["direction"]
                        and r["lo"] <= float(event["seconds"]) <= r["hi"]
                        for r in labels
                    ):
                        mode = "extra_opposite"
                        counts[mode] += 1
                details.append(
                    [
                        group,
                        name,
                        method,
                        mode,
                        label.get("direction", ""),
                        label.get("frame", ""),
                        label.get("lo", ""),
                        label.get("hi", ""),
                        event.get("direction", ""),
                        event.get("frame", ""),
                        event.get("seconds", ""),
                        event.get("track_id", ""),
                    ]
                )
            for direction in ("IN", "OUT"):
                counts["ref_" + direction] = sum(
                    r["direction"] == direction for r in labels
                )
                counts["pred_" + direction] = sum(
                    r["direction"] == direction for r in events
                )
            counts["error"] = sum(
                abs(counts["ref_" + d] - counts["pred_" + d]) for d in ("IN", "OUT")
            )
            totals.setdefault((group, name), Counter()).update(counts)
            totals.setdefault((group, "ALL"), Counter()).update(counts)
        for (group, name), counts in totals.items():
            keys = [
                "ref_IN",
                "pred_IN",
                "IN",
                "ref_OUT",
                "pred_OUT",
                "OUT",
                "opposite_candidate",
                "extra_opposite",
                "timing",
            ]
            summary.append(
                [group, name, method, *scores(counts), *[counts[k] for k in keys]]
            )
    write_table(
        f"audit{suffix}.csv",
        [
            "set",
            "video",
            "method",
            "reference",
            "predicted",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "sum_abs_count_error",
            "in_ref",
            "in_pred",
            "in_tp",
            "out_ref",
            "out_pred",
            "out_tp",
            "opposite_candidates",
            "extra_opposite",
            "timing",
        ],
        summary,
    )
    write_table(
        f"audit_events{suffix}.csv",
        [
            "set",
            "video",
            "method",
            "type",
            "ref_dir",
            "ref_frame",
            "start",
            "end",
            "pred_dir",
            "pred_frame",
            "pred_seconds",
            "track_id",
        ],
        details,
    )
    for row in summary:
        if row[1] == "ALL":
            print(*row[:11])


if __name__ == "__main__":
    audit(initial=True)
    audit()
