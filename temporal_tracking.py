"""Observed posture duration with optional ByteTrack. No clinical priority score."""
from dataclasses import dataclass
from types import SimpleNamespace
import math
import numpy as np


def estimate_posture(box):
    x1, y1, x2, y2 = box
    ratio = (y2 - y1) / max(x2 - x1, 1)
    return 'STANDING' if ratio > 1.6 else 'SITTING' if ratio >= 1 else 'LYING'


@dataclass
class Observation:
    track_id: int
    bbox: tuple
    confidence: float
    posture: str
    observed_seconds: float


class PostureClock:
    """Continuous observed segment only; a missed update resets duration."""
    def __init__(self, max_gap_seconds=1.0, retention_seconds=2.0):
        if max_gap_seconds <= 0 or retention_seconds < max_gap_seconds:
            raise ValueError('Invalid observation timing limits')
        self.max_gap = max_gap_seconds
        self.retention = retention_seconds
        self.states = {}
        self.last_timestamp = None
        self.frame = 0

    def update(self, current, timestamp):
        if not math.isfinite(timestamp) or (self.last_timestamp is not None and timestamp <= self.last_timestamp):
            raise ValueError('Timestamps must be finite and strictly increasing')
        self.last_timestamp = timestamp
        self.frame += 1
        output = []
        for track_id, box, confidence, *supplied in current:
            posture = supplied[0] if supplied else estimate_posture(box)
            previous = self.states.get(track_id)
            continuous = (previous is not None and previous['frame'] == self.frame - 1
                          and timestamp - previous['seen'] <= self.max_gap
                          and previous['posture'] == posture)
            started = previous['started'] if continuous else timestamp
            self.states[track_id] = dict(started=started, seen=timestamp, frame=self.frame, posture=posture)
            output.append(Observation(track_id, tuple(box), confidence, posture, timestamp-started))
        self.states = {k: v for k, v in self.states.items() if timestamp-v['seen'] <= self.retention}
        return output


class _Detections:
    """Small NumPy adapter for ByteTrack's detection interface."""
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32).reshape(-1, 6)
        self.conf = self.values[:, 4]
        self.cls = self.values[:, 5]
        boxes = self.values[:, :4]
        self.xywh = np.column_stack(((boxes[:, 0]+boxes[:, 2])/2,
                                    (boxes[:, 1]+boxes[:, 3])/2,
                                    boxes[:, 2]-boxes[:, 0], boxes[:, 3]-boxes[:, 1]))

    def __getitem__(self, indices):
        return _Detections(self.values[indices])

    def __len__(self):
        return len(self.values)


class TemporalTracker:
    """ByteTrack IDs for current detections; no predicted boxes are displayed."""
    def __init__(self):
        from ultralytics.trackers.byte_tracker import BYTETracker
        self.tracker = BYTETracker(SimpleNamespace(track_high_thresh=0.4, track_low_thresh=0.1,
            new_track_thresh=0.4, track_buffer=30, match_thresh=0.8, fuse_score=True))
        self.clock = PostureClock()

    def update(self, detections, timestamp, postures=None):
        if not math.isfinite(timestamp) or (self.clock.last_timestamp is not None and timestamp <= self.clock.last_timestamp):
            raise ValueError('Timestamps must be finite and strictly increasing')
        values = np.asarray(detections, dtype=np.float32).reshape(-1, 6)
        valid = (np.isfinite(values).all(axis=1) & (values[:, 2] > values[:, 0])
                 & (values[:, 3] > values[:, 1]) & (values[:, 5] == 0)
                 & (values[:, 4] > 0.1) & (values[:, 4] <= 1))
        values = values[valid]
        labels = None if postures is None else [p for p, keep in zip(postures, valid) if keep]
        tracks = self.tracker.update(_Detections(values))
        current = []
        for row in tracks:
            index = int(row[-1])
            if 0 <= index < len(values):
                detection = values[index]
                extra = () if labels is None else (labels[index],)
                current.append((int(row[4]), detection[:4], float(detection[4]), *extra))
        return self.clock.update(current, timestamp)
