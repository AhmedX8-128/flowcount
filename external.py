"""Replay ByteTrack offline. BoT-SORT also needs the video for camera motion."""

import argparse
import csv
import json
from urllib.request import urlopen

import cv2
from ultralytics import YOLO

from counting import Line, count_events, remove_bounces, save_events
from tracking import MODEL_PATH, ROOT, create_tracker, fingerprint, update_people

DATA = ROOT / "data/external"
OUT = ROOT / "outputs/external"


def rows(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def get_video(source):
    path = DATA / "videos" / (source["video"] + ".mp4")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(source["url"], timeout=60) as response:
            path.write_bytes(response.read())
    if fingerprint(path) != source["sha256"]:
        raise ValueError(f"Check download: {path}")
    return path


def frames(source):
    video = cv2.VideoCapture(str(get_video(source)))
    try:
        for index in range(int(source["frames"])):
            ok, image = video.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index} of {source['video']}")
            yield image, video.get(cv2.CAP_PROP_FPS)
    finally:
        video.release()


def detect(source, model, path):
    boxes = []
    for image, fps in frames(source):
        result = model.predict(image, classes=[0], conf=0.10, imgsz=640, verbose=False)[
            0
        ]
        boxes.append(result.boxes.data.tolist())
    height, width = image.shape[:2]
    data = dict(
        width=width,
        height=height,
        fps=fps,
        frames=boxes,
        video=source["sha256"],
        model=fingerprint(MODEL_PATH),
    )
    path.write_text(json.dumps(data))


def gate_for_scene(name, data):
    config = next(r for r in rows(DATA / "gates.csv") if r["video"] == name)
    w, h = data["width"], data["height"]
    y = round(float(config["y"]) * h)
    a = (round(float(config["x1"]) * w), y)
    b = (round(float(config["x2"]) * w), y)
    return Line(a, b, (w // 2, 0), w, h, data["fps"])


def run(both=False, refresh=False):
    model = YOLO(str(MODEL_PATH)) if refresh else None
    for source in rows(DATA / "sources.csv"):
        name = source["video"]
        folder = OUT / name
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / "detections.json"
        if refresh:
            detect(source, model, path)
        data = json.loads(path.read_text())
        if (
            data["video"] != source["sha256"]
            or data["model"] != fingerprint(MODEL_PATH)
            or len(data["frames"]) != int(source["frames"])
        ):
            raise ValueError("Detection cache mismatch. Run external.py --refresh")
        gate = gate_for_scene(name, data)
        for method in ["bytetrack", "botsort"] if both else ["bytetrack"]:
            tracker = create_tracker(method)
            dest = folder / method
            dest.mkdir(exist_ok=True)
            shape = (data["height"], data["width"])
            images = frames(source) if method == "botsort" else None
            tracks = []
            with (dest / "tracks.csv").open("w", newline="") as file:
                table = csv.writer(file)
                table.writerow(["frame", "track_id", "x1", "y1", "x2", "y2"])
                for index, boxes in enumerate(data["frames"]):
                    image = next(images)[0] if images else None
                    people = update_people(tracker, boxes, shape, image)
                    tracks.append(people)
                    for track_id, box in people.items():
                        table.writerow([index, track_id, *box])
            if images:
                images.close()
            events = remove_bounces(count_events(tracks, gate), gate.fps)
            save_events(dest, events)
            print(name, method, len(events), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--both", action="store_true", help="Download clips and include BoT-SORT"
    )
    parser.add_argument(
        "--refresh", action="store_true", help="Download clips and repeat YOLO"
    )
    args = parser.parse_args()
    run(args.both, args.refresh)
