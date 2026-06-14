from pathlib import Path
from time import perf_counter

from ultralytics import YOLO


class YOLODetector:
    """
    Класс обертка над YOLO-моделью.

    Зачем нужна обертка:
    - модель загружается один раз;
    - параметры inference хранятся в одном месте;
    - код можно переиспользовать в CLI, FastAPI и benchmark;
    - позже будет проще добавить ONNX backend.
    """

    def __init__(
        self,
        weights_path: str,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        ):
        """
        :param weights_path: путь к весам модели, например models/yolov8n.pt
        :param confidence_threshold: минимальная уверенность детекции. Если confidence ниже этого значения, YOLO отбросит объект.
        :param iou_threshold: IoU threshold для NMS. Он влияет на удаление дублирующихся bbox.
        """

        self.weights_path = weights_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

        self.model = YOLO(weights_path)

        self.class_names = self.model.names

    def predict_image(self, image_path: str) -> dict:
        """
        Запускает object detection на одном изображении.

        :param image_path: путь к изображению
        :return: словарь:
        {
            "image_path": "..."
            "model_name": "..."
            "latency_ms": 34.2
            "detections": [...]
        }
        """
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        start_time = perf_counter()

        results = self.model.predict(source=str(image_path),
                                     conf=self.confidence_threshold,
                                     iou=self.iou_threshold,
                                     verbose=False)

        end_time = perf_counter()

        latency_ms = (end_time - start_time) * 1000

        detections = self._parse_results(results)

        return {
            "image_path": str(image_path),
            "model_name": Path(self.weights_path).stem,
            "latency_ms": round(latency_ms, 2),
            "detections": detections
        }

    def _parse_results(self, results) -> list[dict]:
        """
        Превращает сырые результаты YOLO в список словарей.

        :param results: результаты работы YOLO
        :return: list of detection.
        Detection:
        {
            "class_id": 0,
            "class_name": "person",
            "confidence": 0.91,
            "bbox": [120.0, 55.0, 300.0, 410.0]
        }
        """

        detections = []

        for result in results:
            for box in result.boxes:
                bbox = [round(float(coord), 2) for coord in box.xyxy[0].tolist()]
                class_id = int(box.cls[0])
                confidence = round(float(box.conf[0]), 4)

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": self.class_names[class_id],
                        "confidence": confidence,
                        "bbox": bbox
                    }
                )
        return detections