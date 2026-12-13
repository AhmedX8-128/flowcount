"""Paired diagnostic on known problem cases, not an independent test."""

import csv
import time
from collections import Counter

import cv2
import torch

from counting import count_events, gate_for, remove_bounces
from evaluate import match_events
from external import rows
from tracking import ROOT, YOLO, create_tracker, read_frames, update_people

CASES = [
    ("OneLeaveShopReenter2front", 7, 12),
    ("OneStopMoveEnter2front", 25, 30),
    ("OneStopMoveEnter2front", 81, 86),
    ("OneLeaveShopReenter1cor", 0, 15.6),
]


def compare():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    labels = rows(ROOT / "data/annotations/manual_events.csv")
    with (ROOT / "outputs/model_check.csv").open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(
            [
                "model",
                "video",
                "start",
                "end",
                "frames",
                "tp",
                "fp",
                "fn",
                "fps",
                "events_seconds",
            ]
        )
        for name in ["yolo11s", "yolo11n"]:
            model = YOLO(str(ROOT / "models" / (name + ".pt")))
            for stem, start, end in CASES:
                path = next((ROOT / "data/videos").rglob(stem + ".mpg"))
                tracker = create_tracker("bytetrack")
                frames = []
                for index, image in enumerate(read_frames(path)):
                    if index >= end * 25:
                        break
                    if index >= start * 25:
                        frames.append(image)
                options = dict(
                    classes=[0], imgsz=640, conf=0.10, verbose=False, device="cpu"
                )
                model.predict(frames[0], **options)
                tracks = []
                begin = time.perf_counter()
                for frame in frames:
                    result = model.predict(frame, **options)[0]
                    tracks.append(
                        update_people(
                            tracker, result.boxes.data.tolist(), frame.shape[:2], frame
                        )
                    )
                elapsed = time.perf_counter() - begin
                events = remove_bounces(count_events(tracks, gate_for(path)))
                for event in events:
                    event["seconds"] += start
                ref = [
                    r
                    for r in labels
                    if r["video"] == path.name
                    and start <= float(r["start_seconds"]) < end
                ]
                counts = Counter(status for status, _, _ in match_events(events, ref))
                result = [
                    name,
                    stem,
                    start,
                    end,
                    len(frames),
                    counts["TP"],
                    counts["FP"],
                    counts["FN"],
                    round(len(frames) / elapsed, 2),
                    " ".join(f"{e['direction']} {e['seconds']:.2f}" for e in events),
                ]
                table.writerow(result)
                file.flush()
                print(result, flush=True)


if __name__ == "__main__":
    compare()
