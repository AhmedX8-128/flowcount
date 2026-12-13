"""Create a darker copy for a separate stress test."""

import cv2

from detect import ROOT, VIDEO_PATH


def make_dark_clip():
    path = ROOT / "data/videos/stress/dim.avi"
    path.parent.mkdir(exist_ok=True)
    video = cv2.VideoCapture(str(VIDEO_PATH))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (384, 288))
    try:
        if not video.isOpened() or not writer.isOpened():
            raise RuntimeError("Could not open the lighting test video.")
        while True:
            ok, frame = video.read()
            if not ok:
                break
            writer.write(cv2.convertScaleAbs(frame, alpha=0.45))
    finally:
        video.release()
        writer.release()
    return path
