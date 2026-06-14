from pathlib import Path

import cv2
import yaml


def draw_detections(
        image_path: str,
        detections: list[dict],
        output_path: str,
) -> None:
    """
    Рисует bounding boxes на изображении и сохраняет результат.
    :param image_path: путь к исходному изображению.
    :param detections: список detection-словарей.
    {
            "class_id": 2,
            "class_name": "car",
            "confidence": 0.96,
            "bbox": [x1, y1, x2, y2]
    }
    :param output_path: путь, куда сохраняем изображение с bbox.
    """

    image_path = Path(image_path)
    output_path = Path(output_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image {image_path}")

    for det in detections:
        bbox = det["bbox"]
        class_name = det["class_name"]
        confidence = det["confidence"]

        x1, y1, x2, y2 = [int(v) for v in bbox]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        label = f"{class_name} {confidence:.2f}"

        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise ValueError(f"Could not save image {output_path}")


def load_yaml_config(config_path: str) -> dict:
    """
    Загружает YAML-конфиг и возвразает его как Python dict.
    """

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Could not find config file {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Config is empty: {config_path}")

    return config


def validate_inference_config(config: dict) -> None:
    """
    Проверяет базовую корректность inference-конфига.
    """

    required_sections = ["model", "api", "logging"]

    for section in required_sections:
        if section not in config:
            raise ValueError(f"Required section {section} is missing")

    model_config = config["model"]
    required_model_keys = [
        "backend",
        "weights",
        "confidence_threshold",
        "iou_threshold",
    ]

    for key in required_model_keys:
        if key not in model_config:
            raise ValueError(f"Required model key {key} is missing")

    allowed_backends = {"pytorch", "onnxruntime"}

    backend = model_config["backend"]
    if backend not in allowed_backends:
        raise ValueError(f"Unsupported backend {backend}. "
                         f"Allowed backends: sorted{allowed_backends}"
        )

    weights_path = Path(model_config["weights"])
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    confidence_threshold = model_config["confidence_threshold"]
    iou_threshold = model_config["iou_threshold"]

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(f"Confidence threshold must be between 0 and 1, got: {confidence_threshold}")

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"Iou threshold must be between 0 and 1, got: {iou_threshold}")

    logging_config = config["logging"]

    if "predictions_log_path" not in logging_config:
        raise ValueError("Missing logging config key: predictions_log_path")

    if not logging_config["predictions_log_path"]:
        raise ValueError("predictions_log_path must not be empty")