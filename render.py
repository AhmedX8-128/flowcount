from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from tracking import read_frames


def draw_frame(frame, people, gate, counts, message=""):
    image = cv2.resize(frame, (768, 576))
    if gate.axis == "x":
        a = (gate.line * 2, gate.start * 2)
        b = (gate.line * 2, gate.end * 2)
    else:
        a = (gate.start * 2, gate.line * 2)
        b = (gate.end * 2, gate.line * 2)
    cv2.line(image, a, b, (10, 205, 255), 3)
    for track_id, box in people.items():
        left, top, right, bottom = [v * 2 for v in box]
        color = (150, 246, 110)
        cv2.rectangle(image, (left, top), (right, bottom), color, 2)
        cv2.circle(image, ((left + right) // 4 * 2, bottom), 5, (255, 140, 15), -1)
        y = max(21, top)
        cv2.rectangle(image, (left, y - 21), (left + 55, y), (35, 31, 22), -1)
        cv2.putText(
            image, f"#{track_id}", (left + 3, y - 5), 0, 0.5, color, 1, cv2.LINE_AA
        )
    cv2.rectangle(image, (0, 526), (767, 575), (38, 31, 21), -1)
    for x, label in [(18, "IN"), (148, "OUT")]:
        cv2.putText(
            image,
            f"{label}  {counts[label]}",
            (x, 559),
            0,
            0.8,
            (244, 248, 249),
            2,
            cv2.LINE_AA,
        )
    cv2.putText(image, message, (450, 558), 0, 0.65, (10, 205, 255), 2, cv2.LINE_AA)
    return image


def render_video(path, tracks, events, gate, output):
    confirmed = defaultdict(list)
    for event in events:
        confirmed[event["confirmed_frame"]].append(event)
    counts = Counter()
    message = ""
    clear_at = 0
    with TemporaryDirectory(dir=output.parent) as temp:
        file = Path(temp) / output.name
        writer = cv2.VideoWriter(
            str(file), cv2.VideoWriter_fourcc(*"mp4v"), 25, (768, 576)
        )
        try:
            if not writer.isOpened():
                raise RuntimeError("Cannot create MP4")
            frames = zip(read_frames(path), tracks, strict=True)
            for index, (frame, people) in enumerate(frames):
                for event in confirmed.get(index, []):
                    counts[event["direction"]] += 1
                    message = f"ID {event['track_id']}  {event['direction']}  {event['seconds']:.2f} s"
                    clear_at = index + 32
                if index >= clear_at:
                    message = ""
                writer.write(draw_frame(frame, people, gate, counts, message))
        finally:
            writer.release()
        file.replace(output)
