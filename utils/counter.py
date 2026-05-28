# utils/counter.py

class LineCounter:
    def __init__(self, line_y):
        self.line_y = line_y
        self.count = 0
        self.crossed_ids = set()  # To keep track of which track IDs have already been counted
        self.prev_y = {}  # Store previous y positions to detect crossings

    def update(self, tracks):
        # tracks: list of confirmed Track objects
        for track in tracks:
            # Get bounding box [x1, y1, x2, y2] and compute center y
            x1, y1, x2, y2 = track.get_state()
            cy = (y1 + y2) / 2
            
            # Check if track was seen before to detect crossing
            if track.id in self.prev_y:
                prev_cy = self.prev_y[track.id]
                # Detect crossing: object went from one side of line to the other
                if (prev_cy < self.line_y <= cy) or (prev_cy >= self.line_y > cy):
                    if track.id not in self.crossed_ids:
                        self.count += 1
                        self.crossed_ids.add(track.id)
            
            # Update previous y position for next frame
            self.prev_y[track.id] = cy
        