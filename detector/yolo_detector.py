from ultralytics import YOLO

class YoloDetector:
    def __init__(self, model_path, confidence=0.5, target_classes=None):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.target_classes = target_classes

    def detect(self, frame):
        results = self.model(frame, conf=self.confidence)
        detections = []
        for result in results:
            for box in result.boxes:
                conf = box.conf.item()
                if conf < self.confidence:
                    continue
                class_id = int(box.cls.item())

                if self.target_classes is not None and class_id not in self.target_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append([x1, y1, x2, y2, conf, class_id])
        return detections