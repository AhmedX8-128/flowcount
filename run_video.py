"""Process a local, constant-frame-rate clip without a desktop."""

import argparse
from pathlib import Path
from threading import Event

import cv2

from counting import Line
from engine import process


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument(
        "--gate",
        type=int,
        nargs=6,
        required=True,
        metavar=("AX", "AY", "BX", "BY", "INX", "INY"),
    )
    p.add_argument("--initial", type=int)
    p.add_argument("--model", choices=["yolo11n", "yolo11s"], default="yolo11n")
    p.add_argument("--tracker", choices=["bytetrack", "botsort"], default="bytetrack")
    args = p.parse_args()
    if not args.video.is_file() or (args.initial is not None and args.initial < 0):
        p.error("Choose a local video and a nonnegative initial count.")
    path = str(args.video.resolve())
    video = cv2.VideoCapture(path)
    try:
        ok, image = video.read()
        if not ok:
            p.error("Could not read the first frame.")
        h, w = image.shape[:2]
        coords = args.gate
        if any(
            not (0 <= x < w and 0 <= y < h) for x, y in zip(coords[::2], coords[1::2])
        ):
            p.error("Gate points must lie inside the frame.")
        gate = Line(
            coords[:2], coords[2:4], coords[4:], w, h, video.get(cv2.CAP_PROP_FPS)
        )
    finally:
        video.release()
    folder = process(
        path, gate, args.tracker, lambda *_: None, Event(), args.initial, args.model
    )
    print((folder / "run.json").read_text())
    print(folder / "report.html")


if __name__ == "__main__":
    main()
