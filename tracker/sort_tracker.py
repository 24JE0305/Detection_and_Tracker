from filterpy.kalman import KalmanFilter
import numpy as np
from collections import deque 
from scipy.optimize import linear_sum_assignment
import numpy as np

class TrackState:
    TENTATIVE = 1   # just born, not yet confirmed
    CONFIRMED = 2   # seen enough times, show on screen
    DELETED   = 3   # dead, ready for cleanup

class Track:
    count = 0  # class-level ID counter

    def __init__(self, bbox):
        Track.count += 1
        self.id = Track.count
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([[1, 0, 0, 0, 1, 0, 0],
                              [0, 1, 0, 0, 0, 1, 0],
                              [0, 0, 1, 0, 0, 0, 1],
                              [0, 0, 0, 1, 0, 0, 0],
                              [0, 0, 0, 0, 1, 0, 0],
                              [0, 0, 0, 0, 0, 1, 0],
                              [0, 0, 0, 0, 0, 0, 1]])
        self.kf.H = np.array([[1, 0, 0, 0, 0, 0, 0],
                              [0, 1, 0, 0, 0, 0, 0],
                              [0, 0, 1, 0, 0, 0, 0],
                              [0, 0, 0, 1, 0, 0, 0]])
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        s = (x2 - x1) * (y2 - y1)
        r = (x2 - x1) / (y2 - y1)
        self.kf.x[:7] = np.array([[cx], [cy], [s], [r], [0], [0], [0]])
        self.time_since_update = 0
        self.history = deque(maxlen=30) 
        self.state = TrackState.TENTATIVE
        self.hits = 0

    def predict(self):
        self.kf.predict()
        self.time_since_update += 1

    def update(self, bbox):

        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        s = (x2 - x1) * (y2 - y1)
        r = (x2 - x1) / (y2 - y1)
        self.kf.update(np.array([[cx], [cy], [s], [r]]))
        self.time_since_update = 0
        self.hits += 1
        self.history.append((cx, cy))
        if self.hits >= 3:
            self.state = TrackState.CONFIRMED

    def get_state(self):
        cx, cy, s, r = self.kf.x[:4].flatten()
        
        # Guard against negative values from Kalman drift
        if s <= 0 or r <= 0:
            return None
            
        w = np.sqrt(s * r)
        h = np.sqrt(s / r)
        x1 = cx - w/2
        y1 = cy - h/2
        x2 = cx + w/2
        y2 = cy + h/2
        return [x1, y1, x2, y2]


class SORTTracker:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks = []

    def update(self, detections):
        # detections: list of [x1,y1,x2,y2,conf,class_id]

        
        # Step 1: predict all existing tracks forward one frame
        
        # Step 2: build IoU cost matrix (tracks × detections)
        
        # Step 3: run Hungarian algorithm on cost matrix
        
        # Step 4: for matched pairs — call track.update(bbox)
        
        # Step 5: for unmatched detections — create new Track
        
        # Step 6: for unmatched tracks — mark DELETED if too old
        # Step 7: return only CONFIRMED tracks
        for track in self.tracks:
            track.predict()
        matched_tracks = set()
        matched_dets = set()
        if len(self.tracks) > 0:
            cost_matrix = np.zeros((len(self.tracks), len(detections)), dtype=np.float32)
            for i, track in enumerate(self.tracks):
                state = track.get_state()
                if state is None:
                    cost_matrix[i, :] = 1.0
                    continue
                for j, det in enumerate(detections):
                    cost_matrix[i, j] = 1 - self._iou(state, det[:4])
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] <= 1 - self.iou_threshold:
                    self.tracks[r].update(detections[c][:4])
                    matched_tracks.add(r)
                    matched_dets.add(c)
        for j in range(len(detections)):
            if j not in matched_dets:
                self.tracks.append(Track(detections[j][:4]))
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                if track.time_since_update > self.max_age:
                    track.state = TrackState.DELETED
        self.tracks = [t for t in self.tracks if t.state != TrackState.DELETED]
        return [track.get_state() for track in self.tracks if track.state == TrackState.CONFIRMED]

        # TODO: compute IoU between two boxes [x1,y1,x2,y2]
        # IoU = intersection area / union area
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union_area = area1 + area2 - inter_area
        return inter_area / union_area if union_area > 0 else 0