import argparse
import json
from pathlib import Path

from app.inference import YOLODetector
from app.utils import draw_detections


def parse_args():
    """
    Читает аргументы командной строки.

    Пример запуска:
    python scripts/predict_image.py --image data/samples/test.jpg --weights models/yolov8n.pt
    """

    parser = argparse.ArgumentParser(
        description="Run YOLO object detection on a single image."
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image.",
    )

    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to YOLO weights.",
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default="outputs/prediction.json",
        help="Path where prediction JSON will be saved."
    )

    parser.add_argument(
        "--output-image",
        type=str,
        default="outputs/prediction.jpg",
        help="Path where prediction image will be saved."
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold."
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="IoU threshold for NMS."
    )

    return parser.parse_args()


def save_json(data: dict, output_path: str) -> None:
    """
    Сохраняет словарь в JSON-файл.

    :param data: словарь с результатом prediction.
    :param output_path: путь, куда сохранить JSON.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )


def main():
    """
    Главная функция скрипта.
    """

    args = parse_args()

    detector = YOLODetector(args.weights, args.conf, args.iou)

    prediction = detector.predict_image(args.image)

    save_json(prediction, args.output_json)

    draw_detections(
        image_path=args.image,
        detections=prediction["detections"],
        output_path=args.output_image,
    )

    print(f"Prediction saved to: {args.output_json}")
    print(f"Detections: {len(prediction['detections'])}")
    print(f"Image saved to: {args.output_image}")
    print(f"Latency: {prediction['latency_ms']:.2f} ms")

if __name__ == "__main__":
    main()