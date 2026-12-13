import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
VIDEO_PATH = ROOT / "data/videos/development/OneLeaveShopReenter1cor.mpg"
MODEL_PATH = ROOT / "models/yolo11n.pt"
OUTPUT_VIDEO = ROOT / "outputs/videos/people_detection.mp4"
OUTPUT_CSV = ROOT / "outputs/detections/detections.csv"


def process_video(video, writer, table, model, fps):
    frame_number = 0
    frames_with_people = 0
    detections = 0
    table.writerow(["frame", "seconds", "confidence", "x1", "y1", "x2", "y2"])

    while True:
        success, frame = video.read()
        if not success:
            break


        result = model.predict(frame, classes=[0], conf=0.25, verbose=False)[0]
        boxes = result.boxes.cpu()
        if len(boxes) > 0:
            frames_with_people += 1

        seconds = round(frame_number / fps, 4)
        for coordinates, confidence in zip(boxes.xyxy.tolist(), boxes.conf.tolist()):
            corners = [round(value, 2) for value in coordinates]
            table.writerow([frame_number, seconds, round(confidence, 5), *corners])

        writer.write(result.plot(line_width=1))
        detections += len(boxes)
        frame_number += 1

    if frame_number == 0:
        raise ValueError("No frames could be read from the video.")
    return frame_number, frames_with_people, detections


def main():
    for path in (VIDEO_PATH, MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    model = YOLO(str(MODEL_PATH))
    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)


    with TemporaryDirectory(dir=ROOT / "outputs") as folder:
        video_file = Path(folder) / OUTPUT_VIDEO.name
        csv_file = Path(folder) / OUTPUT_CSV.name
        video = cv2.VideoCapture(str(VIDEO_PATH))
        writer = cv2.VideoWriter()
        try:
            fps = video.get(cv2.CAP_PROP_FPS)
            if not video.isOpened() or fps <= 0:
                raise ValueError(f"Cannot read video: {VIDEO_PATH}")

            width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
            codec = cv2.VideoWriter_fourcc(*"mp4v")
            if not writer.open(str(video_file), codec, fps, (width, height)):
                raise RuntimeError("Cannot create the MP4 video.")

            print(f"Processing {VIDEO_PATH.name} | {width} x {height} | {fps:g} FPS")
            with csv_file.open("w", newline="", encoding="utf-8") as file:
                frames, visible, detections = process_video(
                    video, writer, csv.writer(file), model, fps
                )
        finally:
            video.release()
            writer.release()

        video_file.replace(OUTPUT_VIDEO)
        csv_file.replace(OUTPUT_CSV)

    print(f"Frames: {frames} | Duration: {frames / fps:.2f} s")
    print(f"Frames with people: {visible} | Detections: {detections}")
    print(OUTPUT_VIDEO.relative_to(ROOT))
    print(OUTPUT_CSV.relative_to(ROOT))


if __name__ == "__main__":
    main()
