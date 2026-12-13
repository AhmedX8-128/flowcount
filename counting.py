import argparse
import csv
from dataclasses import dataclass
from math import hypot, isfinite

from ultralytics import YOLO

from detect import MODEL_PATH, ROOT, VIDEO_PATH
from render import render_video
from tracking import save_detections, track_video


@dataclass(frozen=True)
class Gate:
    axis: str
    line: int
    start: int
    end: int
    margin: int
    fps: float = 25

    def distance_at(self, x, y):
        position, along = (x, y) if self.axis == "x" else (y, x)
        if self.start <= along <= self.end:
            return position - self.line


class Line:
    """Two endpoints and one point on the IN side, in source pixels."""

    def __init__(self, a, b, inside, width, height, fps):
        if not isfinite(fps) or any(
            not (0 <= x <= width and 0 <= y <= height) for x, y in (a, b, inside)
        ):
            raise ValueError("Invalid frame rate or gate coordinates.")
        self.a, self.b, self.inside = a, b, inside
        self.shape = (height, width)
        dx, dy = b[0] - a[0], b[1] - a[1]
        self.length = hypot(dx, dy)
        if self.length < 8 or fps <= 0:
            raise ValueError("Use a longer line and a valid frame rate.")
        self.u, self.v = dx / self.length, dy / self.length
        self.margin = max(2, round(0.012 * min(width, height)))
        self.fps = fps
        side = self.offset(*inside)
        if abs(side) <= self.margin:
            raise ValueError("Click farther inside the entrance.")
        self.sign = -1 if side > 0 else 1

    def offset(self, x, y):
        return (y - self.a[1]) * self.u - (x - self.a[0]) * self.v

    def distance_at(self, x, y):
        along = (x - self.a[0]) * self.u + (y - self.a[1]) * self.v
        if 0 <= along <= self.length:
            return self.sign * self.offset(x, y)


def gate_for(path, original=False):
    if path.stem.endswith("front"):
        return Gate("y", 142 if original else 146, 210, 328, 3)
    if original:
        return Gate("x", 82, 160, 215, 5)
    return Gate("x", 80, 160, 215, 4)


@dataclass
class Position:
    frame: int
    distance: float
    side: str = ""
    stable_frame: int = 0
    crossing_frame: int = 0
    source_index: int | None = None


def check_crossing(
    state, track_id, frame, box, gate, original=False, source_index=None
):
    left, top, right, bottom = box
    x = (left + right) // 2
    distance = gate.distance_at(x, bottom)
    if distance is None:
        state.pop(track_id, None)
        return None

    previous = state.get(track_id)
    current = Position(frame, distance)
    state[track_id] = current
    max_gap = 5 if original else max(1, round(0.4 * gate.fps))
    if previous and original and frame - previous.stable_frame >= 20:
        previous = None
    if previous and frame - previous.frame <= max_gap:
        current.side = previous.side
        current.stable_frame = previous.stable_frame
        current.crossing_frame = previous.crossing_frame
        current.source_index = previous.source_index


        if previous.distance * distance < 0:
            current.source_index = source_index
            fraction = abs(previous.distance) / abs(distance - previous.distance)
            current.crossing_frame = round(
                previous.frame + fraction * (frame - previous.frame)
            )
        elif distance == 0:
            current.source_index = source_index
            current.crossing_frame = frame


    if abs(distance) < gate.margin:
        return None
    side = "IN" if distance < 0 else "OUT"
    old_side = current.side
    current.side = side
    current.stable_frame = frame
    if not old_side or old_side == side:
        return None

    event_frame = frame if original else current.crossing_frame
    return {
        "frame": current.source_index
        if current.source_index is not None
        else event_frame,
        "seconds": event_frame / gate.fps,
        "track_id": track_id,
        "direction": side,
        "confirmed_frame": frame if source_index is None else source_index,
        "confirmed_seconds": frame / gate.fps,
    }


def count_events(tracks, gate, original=False):
    state = {}
    events = []
    for frame, people in enumerate(tracks):
        for track_id, box in people.items():
            event = check_crossing(state, track_id, frame, box, gate, original)
            if event:
                events.append(event)
    return sorted(events, key=lambda event: event["frame"])


def remove_bounces(events, fps=25, *, live=False):
    """Cancel an immediate reversal by the same track in a recorded clip."""
    last = {}
    cancelled = set()
    for index, event in enumerate(events):
        track_id = event["track_id"]
        if track_id in last:
            prior = last[track_id]
            previous = events[prior]
            gap = event["confirmed_frame"] - previous["confirmed_frame"]
            if live:
                gap = round(
                    (event["confirmed_seconds"] - previous["confirmed_seconds"]) * fps
                )
            if (
                0 <= gap <= round(0.2 * fps)
                and event["direction"] != previous["direction"]
            ):
                cancelled.update([prior, index])
                del last[track_id]
                continue
        last[track_id] = index
    return [event for index, event in enumerate(events) if index not in cancelled]


def save_events(folder, events):
    fields = [
        "frame",
        "seconds",
        "track_id",
        "direction",
        "confirmed_frame",
        "confirmed_seconds",
    ]
    with (folder / "events.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(events)


def count_video(path, method, refresh=False):
    folder = ROOT / "outputs" / path.stem
    if refresh or not (folder / "detections.json").exists():
        save_detections(path, YOLO(str(MODEL_PATH)))
    tracks, _ = track_video(path, method)
    gate = gate_for(path)
    events = remove_bounces(count_events(tracks, gate))
    save_events(folder / method, events)
    render_video(path, tracks, events, gate, folder / method / "counted.mp4")
    for event in events:
        print(event["seconds"], event["direction"], "ID", event["track_id"])
    entered = sum(event["direction"] == "IN" for event in events)
    print("IN", entered, "OUT", len(events) - entered)
    print(folder / method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tracker", choices=["bytetrack", "botsort", "byte_iou"], default="bytetrack"
    )
    parser.add_argument(
        "--video", default=VIDEO_PATH.name, help="Filename in data/videos"
    )
    parser.add_argument("--refresh", action="store_true", help="Run YOLO again")
    args = parser.parse_args()
    videos = [p for p in (ROOT / "data/videos").rglob("*") if p.name == args.video]
    if len(videos) != 1:
        parser.error("Choose one video filename from data/videos.")
    count_video(videos[0], args.tracker, args.refresh)
