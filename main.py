# main.py
import cv2
from detector.yolo_detector import YoloDetector
from tracker.sort_tracker import SORTTracker, Track, TrackState
from utils.visualizer import Visualizer
from utils.counter import LineCounter

def main():
    # --- Config ---
    VIDEO_PATH    = "input/test_1.mp4"
    OUTPUT_PATH   = "output/test_1.mp4"
    MODEL_PATH    = "yolov8n.pt"
    TARGET_CLASSES = None  # COCO class 2 = car
    LINE_Y        = 400    # horizontal counting line

    # --- Init ---
    # TODO: initialize detector, tracker, visualizer, counter
    detector = YoloDetector(MODEL_PATH, confidence=0.25, target_classes=TARGET_CLASSES)
    tracker = SORTTracker(max_age=30, min_hits=2, iou_threshold=0.1)
    visualizer = Visualizer()
    counter = LineCounter(LINE_Y)

    # --- Video I/O ---
    # TODO: open VideoCapture
    # TODO: get fps, width, height from cap
    # TODO: create VideoWriter for output
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    # --- Main Loop ---
    while True:
        # TODO: read frame, break if done
        # TODO: detect
        # TODO: track
        # TODO: count
        # TODO: visualize
        # TODO: write frame
        # TODO: show frame with cv2.imshow
        # TODO: break on 'q' keypress
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.detect(frame)
        tracker.update(detections)
        confirmed_tracks = [t for t in tracker.tracks if t.state == TrackState.CONFIRMED]
        counter.update(confirmed_tracks)
        visualizer.draw_tracks(frame, confirmed_tracks)
        visualizer.draw_counter_line(frame, LINE_Y, counter.count)
        writer.write(frame)
        cv2.imshow('Frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # --- Cleanup ---
    # TODO: release cap and writer
    # TODO: cv2.destroyAllWindows()
    cap.release()
    print(width, height)  # sanity check for writer
    writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()