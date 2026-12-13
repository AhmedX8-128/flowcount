"""Carry an unfinished crossing over a short, unambiguous ID change."""

from collections import Counter

from counting import check_crossing
from track_quality import overlap


class CounterLine:
    def __init__(self, gate):
        self.gate = gate
        self.state = {}
        self.boxes = {}
        self.links = 0

    def step(self, tick, people, source_index=None):
        gate = self.gate
        candidates = {}
        for old, pos in list(self.state.items()):
            if tick - pos.frame > max(1, round(0.4 * gate.fps)):
                del self.state[old]
                self.boxes.pop(old, None)
                continue
            if old in people or not pos.side or abs(pos.distance) >= gate.margin:
                continue
            if tick - pos.frame > max(1, round(0.12 * gate.fps)):
                continue
            for new, box in people.items():
                if new in self.state and self.state[new].side:
                    continue
                d = gate.distance_at((box[0] + box[2]) // 2, box[3])
                if d is None or abs(d) > 3 * gate.margin:
                    continue
                if overlap(self.boxes[old], box) >= 0.40:
                    candidates.setdefault(new, []).append(old)

        uses = Counter(old for group in candidates.values() for old in group)
        for new, group in candidates.items():
            if len(group) == 1 and uses[group[0]] == 1:
                old = group[0]
                self.state[new] = self.state.pop(old)
                self.boxes.pop(old)
                self.links += 1
        events = []
        for key, box in people.items():
            event = check_crossing(
                self.state, key, tick, box, gate, source_index=source_index
            )
            if key in self.state:
                self.boxes[key] = box
            else:
                self.boxes.pop(key, None)
            if event:
                events.append(event)
        return events
