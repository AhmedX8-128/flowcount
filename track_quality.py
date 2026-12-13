"""Compare tracks with individual CAVIAR boxes near the doorway."""

import csv
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from detect import ROOT


def read_boxes():
    boxes = defaultdict(lambda: defaultdict(dict))
    with (ROOT / "data/annotations/gate_boxes.csv").open() as file:
        reader = csv.reader(file)
        next(reader)
        for video, frame, person, *box in reader:
            boxes[video][int(frame)][person] = tuple(map(float, box))
    return boxes


def overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    intersection = width * height
    return intersection / (area_a + area_b - intersection)


def match_boxes(reference, predicted):
    if not reference or not predicted:
        return []
    scores = np.array(
        [[overlap(a, b) for b in predicted.values()] for a in reference.values()]
    )

    weights = np.where(scores >= 0.5, scores + len(reference), 0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    people = list(reference)
    ids = list(predicted)
    return [(people[r], ids[c]) for r, c in zip(rows, cols) if weights[r, c] > 0]


def assess_tracks(tracks, reference):
    previous = {}
    total = matches = changes = 0
    for frame, people in sorted(reference.items()):
        total += len(people)
        for person, track_id in match_boxes(people, tracks[frame]):
            matches += 1
            if person in previous:
                last_frame, last_id = previous[person]
                if frame - last_frame <= 10 and last_id != track_id:
                    changes += 1
            previous[person] = frame, track_id
    return total, matches, changes
