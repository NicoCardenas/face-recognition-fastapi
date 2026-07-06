import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO


class SupervisionService:
    def __init__(self):
        # Initialize basic supervision annotators
        self.box_annotator = sv.BoxAnnotator(
            thickness=1
        )
        self.label_annotator = sv.LabelAnnotator(
            text_thickness=1,
            text_scale=0.5
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO("yolo26n.pt").to(device)
        self.tracker = sv.ByteTrack()
        # self.trace_annotator = sv.TraceAnnotator()

    def image_processing(self, frame: np.ndarray) -> np.ndarray:
        results = self.model(frame)[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = self.tracker.update_with_detections(detections)

        labels = [
            f"#{tracker_id} {class_name}"
            for class_name, tracker_id
            in zip(detections.data["class_name"], detections.tracker_id)
        ]

        annotated_frame = self.box_annotator.annotate(frame.copy(), detections=detections)

        annotated_frame = self.label_annotator.annotate(annotated_frame, detections=detections, labels=labels)
        return annotated_frame
        # return self.trace_annotator.annotate(annotated_frame, detections=detections)
