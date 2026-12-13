import csv
import hashlib
import json
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BOTSORT, BYTETracker
from ultralytics.utils import ROOT as ULTRALYTICS
from ultralytics.utils import YAML

from detect import MODEL_PATH, ROOT, VIDEO_PATH


def read_frames(path):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Cannot open {path}")
        if abs(video.get(cv2.CAP_PROP_FPS) - 25) > 0.01:
            raise ValueError("The supplied gates and timings use 25 FPS.")
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if frame.shape[:2] != (288, 384):
                raise ValueError("Calibrate the gate for this resolution first.")
            yield frame
    finally:
        video.release()


def detect_video(path, model):

    detections = []
    for frame in read_frames(path):
        result = model.predict(frame, classes=[0], conf=0.10, imgsz=640, verbose=False)[
            0
        ]
        detections.append(result.boxes.data.tolist())
    if not detections:
        raise ValueError(f"No frames decoded in {path}")
    return detections


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_detections(path, model):
    folder = ROOT / "outputs" / path.stem
    folder.mkdir(parents=True, exist_ok=True)
    detections = detect_video(path, model)
    cache = {
        "video": fingerprint(path),
        "model": fingerprint(MODEL_PATH),
        "frames": detections,
    }
    temp = folder / "detections.tmp"
    temp.write_text(json.dumps(cache), encoding="utf-8")
    temp.replace(folder / "detections.json")
    print(path.name, len(detections), "frames", flush=True)


def load_detections(path):
    folder = ROOT / "outputs" / path.stem
    cache = json.loads((folder / "detections.json").read_text(encoding="utf-8"))
    if cache["video"] != fingerprint(path) or cache["model"] != fingerprint(MODEL_PATH):
        raise ValueError(
            "Video or weights changed. Run counting.py --refresh or evaluate.py --retrack."
        )
    return cache["frames"]


def create_tracker(method):
    engine = "bytetrack" if method == "byte_iou" else method
    config = ULTRALYTICS / "cfg/trackers" / f"{engine}.yaml"
    settings = SimpleNamespace(**YAML.load(config))
    if method == "byte_iou":
        settings.fuse_score = False
    tracker_type = {"bytetrack": BYTETracker, "botsort": BOTSORT}[engine]

    return tracker_type(settings, frame_rate=30)


def update_people(tracker, rows, shape, frame=None):
    data = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    result = tracker.update(Boxes(data, shape), frame)
    return {int(row[4]): tuple(round(float(x)) for x in row[:4]) for row in result}


def track_video(path, method="bytetrack"):
    detections = load_detections(path)
    tracker = create_tracker(method)
    elapsed = 0
    tracks = []
    for frame, rows in zip(read_frames(path), detections, strict=True):
        data = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        boxes = Boxes(data, frame.shape[:2])
        start = perf_counter()
        result = tracker.update(boxes, frame)
        elapsed += perf_counter() - start
        people = {}
        for row in result:
            track_id = int(row[4])
            people[track_id] = tuple(round(float(x)) for x in row[:4])
        tracks.append(people)

    output = ROOT / "outputs" / path.stem / method
    output.mkdir(exist_ok=True)
    with (output / "tracks.csv").open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["frame", "track_id", "x1", "y1", "x2", "y2"])
        for index, people in enumerate(tracks):
            for track_id, box in people.items():
                table.writerow([index, track_id, *box])
    return tracks, elapsed


if __name__ == "__main__":
    save_detections(VIDEO_PATH, YOLO(str(MODEL_PATH)))
    track_video(VIDEO_PATH)
