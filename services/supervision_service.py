import numpy as np
import supervision as sv
import torch
from inference import get_model
from ultralytics import YOLO


class SupervisionService:
    def __init__(self):
        self.box_annotator = sv.BoxAnnotator(thickness=1)
        self.label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO("yolo26n.pt").to(self.device)
        if self.device == "cuda":
            self.model.model.half()
        self._warmup()

    def _warmup(self):
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(3):
            self.model(dummy, imgsz=640, device=self.device, verbose=False)

    def image_processing(self, frame: np.ndarray) -> np.ndarray:
        torch.cuda.synchronize()
        results = self.model(
            frame,
            imgsz=640,
            device=self.device,
            quantize='fp16',
            verbose=False,
        )[0]
        torch.cuda.synchronize()

        detections = sv.Detections.from_ultralytics(results)

        labels = [
            f"{class_name} {confidence:.2f}"
            for class_name, confidence
            in zip(detections['class_name'], detections.confidence)
        ]

        annotated_frame = self.box_annotator.annotate(scene=frame, detections=detections)

        annotated_frame = self.label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        return annotated_frame

    def image_inference(self, frame: np.ndarray) -> np.ndarray:
        model = get_model(model_id="yolov8n-seg-640")
        results = model.infer(frame)[0]
        detections = sv.Detections.from_inference(results)

        mask_annotator = sv.MaskAnnotator()
        label_annotator = sv.LabelAnnotator(text_position=sv.Position.CENTER_OF_MASS, text_scale=2)

        labels = [
            f"{class_name} {confidence:.2f}"
            for class_name, confidence
            in zip(detections['class_name'], detections.confidence)
        ]

        annotated_image = mask_annotator.annotate(
            scene=frame,
            detections=detections,
        )
        annotated_image = label_annotator.annotate(
            scene=annotated_image,
            detections=detections,
            labels=labels,
        )
        return annotated_image