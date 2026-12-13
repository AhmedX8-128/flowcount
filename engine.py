"""Shared processing pipeline for the GUI and the headless CLI."""

import hashlib
import json
from collections import Counter
from time import monotonic

import cv2
from ultralytics import YOLO

from counting import remove_bounces, save_events
from crossing import CounterLine
from journal import Journal
from report import write_report
from tracking import ROOT, create_tracker, update_people
from weights import verified


def source_key(source):
    if kind(source) == "file":
        return "file"

    return kind(source) + ":" + hashlib.sha256(str(source).encode()).hexdigest()[:24]


def kind(source):
    if isinstance(source, int):
        return "camera"
    return "rtsp" if source.lower().startswith(("rtsp://", "rtsps://")) else "file"


def capture(source):
    if kind(source) == "rtsp":
        return cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                5000,
            ],
        )
    return cv2.VideoCapture(source)


def process(source, gate, method, publish, stop, initial=None, weights="yolo11n"):
    live = kind(source) != "file"
    model = YOLO(str(verified(weights)))
    tracker = create_tracker(method)
    counter = CounterLine(gate)
    video = capture(source)
    label = source_key(source)
    config = dict(
        source=label,
        tracker=method,
        model=weights,
        timebase_hz=gate.fps,
        start=gate.a,
        end=gate.b,
        inside=gate.inside,
        initial=initial,
    )
    log = Journal(label, initial, config)
    folder = ROOT / "outputs/runs" / log.id
    folder.mkdir(parents=True)
    counts = Counter()
    pending = []
    index = gaps = failures = 0
    status = "interrupted"
    start = monotonic()

    def commit(ready):
        log.append(ready)
        counts.update(e["direction"] for e in ready)

    try:
        while not stop.is_set():
            ok, image = video.read()
            if not ok:
                if not live:
                    if not index:
                        raise ValueError("Cannot decode this video.")
                    status = "ended"
                    break
                if failures == 0:
                    gaps += 1
                    commit(pending)
                    pending = []
                failures += 1
                if failures > 3:
                    raise ValueError(
                        "Camera disconnected. Check the last count before restarting."
                    )
                video.release()
                if stop.wait(failures):
                    break
                video = capture(source)
                tracker = create_tracker(method)
                counter = CounterLine(gate)
                continue
            failures = 0
            if image.shape[:2] != gate.shape:
                raise ValueError(
                    "Resolution changed. Reopen the source and redraw the line."
                )
            tick = round((monotonic() - start) * gate.fps) if live else index
            result = model.predict(
                image, classes=[0], conf=0.10, imgsz=640, verbose=False
            )[0]
            people = update_people(
                tracker, result.boxes.data.tolist(), image.shape[:2], image
            )
            pending.extend(counter.step(tick, people, index if live else None))
            pending = remove_bounces(pending, gate.fps, live=live)

            def confirmed(e):
                return (
                    round(e["confirmed_seconds"] * gate.fps)
                    if live
                    else e["confirmed_frame"]
                )

            cutoff = tick - round(0.2 * gate.fps)
            commit([e for e in pending if confirmed(e) < cutoff])
            pending = [e for e in pending if confirmed(e) >= cutoff]
            for track_id, (left, top, right, bottom) in people.items():
                cv2.rectangle(image, (left, top), (right, bottom), (170, 230, 100), 2)
                cv2.putText(
                    image,
                    str(track_id),
                    (left, max(14, top - 4)),
                    0,
                    0.5,
                    (170, 230, 100),
                    2,
                )
            index += 1
            speed = index / max(0.001, monotonic() - start)
            publish(
                image,
                counts + Counter(e["direction"] for e in pending),
                tick / gate.fps,
                speed,
                gaps,
            )
        if stop.is_set():
            status = "stopped"
    finally:
        video.release()
        try:
            commit(pending)
            config.update(
                frames_read=index,
                gaps=gaps,
                status=status,
                duration_seconds=(
                    tick / gate.fps if live and index else index / gate.fps
                ),
                in_count=counts["IN"],
                out_count=counts["OUT"],
            )
            (folder / "run.json").write_text(json.dumps(config, indent=2))
            cursor = log.db.execute(
                "SELECT frame,seconds,track_id,direction,confirmed_frame,confirmed_seconds "
                "FROM events WHERE run=? ORDER BY seconds",
                (log.id,),
            )
            save_events(folder, (dict(row) for row in cursor))
        finally:
            log.finish(status, index, gaps)
    write_report(folder)
    return folder
