"""Replay frozen tracks without altering prior scores."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from audit import review, samples
from counting import gate_for, remove_bounces
from crossing import CounterLine
from evaluate import scores, write_table
from external import gate_for_scene, rows


def replay():
    results, details = [], []
    for method in ("bytetrack", "botsort"):
        totals = defaultdict(Counter)
        for group, name, folder, labels in samples():
            if group == "test":
                gate = gate_for(Path(name))
            else:
                gate = gate_for_scene(
                    name, json.loads((folder / "detections.json").read_text())
                )
            tracks = defaultdict(dict)
            for r in rows(folder / method / "tracks.csv"):
                tracks[int(r["frame"])][int(r["track_id"])] = tuple(
                    int(r[k]) for k in ("x1", "y1", "x2", "y2")
                )
            counter = CounterLine(gate)
            events = []
            for frame, people in sorted(tracks.items()):
                events.extend(counter.step(frame, people))
            matches = review(labels, remove_bounces(events, gate.fps))
            counts = Counter(links=counter.links)
            for status, ref, event in matches:
                if status == "correct":
                    counts["TP"] += 1
                else:
                    counts["FP"] += bool(event)
                    counts["FN"] += bool(ref)
                details.append(
                    [
                        group,
                        name,
                        method,
                        status,
                        ref.get("direction"),
                        ref.get("lo"),
                        event.get("direction"),
                        event.get("seconds"),
                        event.get("track_id"),
                    ]
                )
            totals[group].update(counts)
            results.append([group, name, method, *scores(counts)[:-1], counter.links])
        for group, c in totals.items():
            results.append([group, "ALL", method, *scores(c)[:-1], c["links"]])
            print(*results[-1])
    write_table(
        "replay.csv",
        "set video tracker reference predicted TP FP FN precision recall F1 links".split(),
        results,
    )
    write_table(
        "replay_events.csv",
        "set video tracker status ref_dir window_start direction seconds id".split(),
        details,
    )


if __name__ == "__main__":
    replay()
