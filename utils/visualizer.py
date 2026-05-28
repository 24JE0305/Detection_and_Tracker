# utils/visualizer.py
import cv2
import numpy as np

class Visualizer:
    def __init__(self):
        # TODO: create a color map — each track ID gets a unique color
        self.color_map = {i: np.random.randint(0, 255, size=3).tolist() for i in range(100)}

    def get_color(self, track_id):
        # TODO: return a consistent color for a given track_id
        # same ID should always get same color
        return self.color_map[track_id % len(self.color_map)]  # Use modulo to wrap around if ID exceeds pre-generated colors
    
    def draw_tracks(self, frame, tracks):
        # tracks: list of Track objects (already filtered to CONFIRMED)
        # TODO: for each track:
        #   1. get bounding box from track.get_state()
        #   2. draw rectangle with track's color
        #   3. draw text label "ID: {track.id}"
        #   4. draw the tail using track.history
        for track in tracks:
            x1, y1, x2, y2 = track.get_state()
            color = self.get_color(track.id)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f'ID: {track.id}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            # Draw tail
            for i in range(1, len(track.history)):
                p1 = (int(track.history[i-1][0]), int(track.history[i-1][1]))
                p2 = (int(track.history[i][0]), int(track.history[i][1]))
                # skip if points are too far apart (ID switch artifact)
                dist = ((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2) ** 0.5
                if dist > 50:  # pixels
                    continue
                cv2.line(frame, p1, p2, color, 2)
                

    def draw_counter_line(self, frame, line_y, count):
        # TODO: draw a horizontal line across the frame
        # TODO: draw the count text on screen
        cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0, 0, 255), 2)
        cv2.putText(frame, f'Count: {count}', (10, line_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
