"""Replay the same person detections through each tracker and score crossing events."""

import argparse
import csv
from collections import Counter, defaultdict

import cv2
from ultralytics import YOLO

from counting import count_events, gate_for, remove_bounces, save_events
from detect import MODEL_PATH, ROOT, VIDEO_PATH
from track_quality import assess_tracks, read_boxes
from tracking import save_detections, track_video


def match_events(events, labels):

    remaining = sorted(labels, key=lambda row: float(row["end_seconds"]))
    for event in sorted(events, key=lambda row: row["seconds"]):
        for label in remaining:
            if label["direction"] != event["direction"]:
                continue
            if (
                float(label["start_seconds"])
                <= event["seconds"]
                <= float(label["end_seconds"])
            ):
                remaining.remove(label)
                yield "TP", event, label
                break
        else:
            yield "FP", event, {}
    for label in remaining:
        yield "FN", {}, label


def ratio(numerator, denominator):
    return f"{numerator / denominator:.1%}" if denominator else "N/A"


def scores(counts):
    tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
    return [
        tp + fn,
        tp + fp,
        tp,
        fp,
        fn,
        ratio(tp, tp + fp),
        ratio(tp, tp + fn),
        ratio(2 * tp, 2 * tp + fp + fn),
        counts["error"],
    ]


def write_table(name, header, rows):
    path = ROOT / "outputs" / name
    with path.open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(header)
        table.writerows(rows)


def compare_video(path, model, boxes):
    folder = ROOT / "outputs" / path.stem
    if model is not None or not (folder / "detections.json").is_file():
        save_detections(path, model if model is not None else YOLO(str(MODEL_PATH)))
    methods = ["bytetrack", "botsort"]
    if path.parent.name == "validation":
        methods.append("byte_iou")
    for method in methods:
        tracks, elapsed = track_video(path, method)
        if method == "bytetrack":
            baseline = count_events(
                tracks, gate_for(path, original=True), original=True
            )
            yield "original", baseline, None

        events = count_events(tracks, gate_for(path))
        filtered = remove_bounces(events)
        save_events(folder / method, filtered)
        annotated, matched, changes = assess_tracks(tracks, boxes)
        quality = [len(tracks), annotated, matched, changes, elapsed]
        yield method, events, quality
        yield method + "_filtered", filtered, None


def evaluate(refresh=False):
    with (ROOT / "data/annotations/manual_events.csv").open() as file:
        manual = list(csv.DictReader(file))
    with (ROOT / "data/annotations/sources.csv").open() as file:
        sources = list(csv.DictReader(file))
    sources.append({"video": "dim.avi", "split": "stress", "manual_events": 2})
    boxes = read_boxes()
    model = YOLO(str(MODEL_PATH)) if refresh else None
    details, reviews, quality = [], [], []
    track_totals = defaultdict(Counter)
    totals = defaultdict(Counter)
    for source in sources:
        split, name = source["split"], source["video"]
        video = ROOT / "data/videos" / split / name
        reference = VIDEO_PATH.name if split == "stress" else name
        labels = [row for row in manual if row["video"] == reference]
        if len(labels) != int(source["manual_events"]):
            raise ValueError(f"Check the annotation count for {name}")
        print(split, name, flush=True)
        for method, events, tracking in compare_video(video, model, boxes[reference]):
            if tracking:
                quality.append([split, name, method, *tracking])
                frames, annotated, matched, changes, elapsed = tracking
                track_totals[split, method].update(
                    frames=frames,
                    annotated=annotated,
                    matched=matched,
                    changes=changes,
                    seconds=elapsed,
                )
            counts = {"IN": Counter(), "OUT": Counter()}
            for status, event, label in match_events(events, labels):
                direction = (event or label)["direction"]
                counts[direction][status] += 1
                reviews.append(
                    [
                        split,
                        name,
                        method,
                        direction,
                        status,
                        label.get("start_seconds"),
                        label.get("end_seconds"),
                        event.get("seconds"),
                        event.get("confirmed_seconds"),
                        event.get("track_id"),
                    ]
                )
            for direction, count in counts.items():
                count["error"] = abs(count["FP"] - count["FN"])
                details.append([split, name, method, direction, *scores(count)])
                totals[split, method, direction].update(count)
                totals[split, method, "ALL"].update(count)
                if split == "test":
                    group = source["review_group"]
                    totals[group, method, "ALL"].update(count)

    fields = [
        "manual",
        "predicted",
        "TP",
        "FP",
        "FN",
        "precision",
        "recall",
        "F1",
        "absolute_count_error",
    ]
    summary = [[*key, *scores(values)] for key, values in totals.items()]
    write_table("metrics.csv", ["split", "method", "direction", *fields], summary)
    write_table(
        "by_video.csv", ["split", "video", "method", "direction", *fields], details
    )
    write_table(
        "review.csv",
        [
            "split",
            "video",
            "method",
            "direction",
            "status",
            "start",
            "end",
            "crossed_at",
            "confirmed_at",
            "track_id",
        ],
        reviews,
    )
    write_table(
        "tracking.csv",
        [
            "split",
            "video",
            "method",
            "frames",
            "annotated_boxes",
            "matched_boxes",
            "id_changes",
            "tracker_seconds",
        ],
        quality,
    )
    comparison = []
    for (split, method), total in track_totals.items():
        coverage = ratio(total["matched"], total["annotated"])
        ms = round(1000 * total["seconds"] / total["frames"], 3)
        comparison.append(
            [
                split,
                method,
                total["frames"],
                total["annotated"],
                total["matched"],
                coverage,
                total["changes"],
                ms,
            ]
        )
    write_table(
        "tracker_summary.csv",
        [
            "split",
            "method",
            "frames",
            "annotated_boxes",
            "matched_boxes",
            "coverage",
            "id_changes",
            "tracker_ms_per_frame",
        ],
        comparison,
    )
    for split, method, direction, *values in summary:
        if direction == "ALL":
            print(
                split,
                method,
                "Precision",
                values[5],
                "Recall",
                values[6],
                "F1",
                values[7],
            )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--retrack", action="store_true", help="Recompute YOLO detections as well"
    )
    evaluate(parser.parse_args().retrack)
