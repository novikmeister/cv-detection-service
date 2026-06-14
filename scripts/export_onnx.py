import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    """
    Читает аргументы командной строки.

    Пример:
    python -m scripts.export_onnx --weights yolov8n.pt --output models/yolov8n.onnx
    :return:
    """
    parser = argparse.ArgumentParser(
        description="Export YOLO model to ONNX",
    )

    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to YOLO .pt weights.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="models/yolov8n.onnx",
        help="Path to output ONNX model.",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size used for ONNX exports.",
    )

    parser.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset version."
    )

    return parser.parse_args()


def export_to_onnx(
        weigths_path: str,
        output_path: str,
        imgsz: int,
        opset: int,
) -> Path:
    """
    Экспортирует YOLO .pt модель в ONNX.

    :param weigths_path: путь к .pt весам, например yolov8n.pt
    :param output_path: куда положить итоговый .onnx файл
    :param imgsz: размер входного изображения для export, обычно 640
    :param opset: версия ONNX opset version
    """

    weigths_path = Path(weigths_path)
    output_path = Path(output_path)

    if not weigths_path.exists():
        raise FileNotFoundError(f"Weight path {weigths_path} not found.")

    output_path.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weigths_path))

    exported_path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
    )

    exported_path = Path(exported_path)

    if exported_path.resolve() != output_path.resolve():
        shutil.copy2(exported_path, output_path)

    return output_path


def main():
    args = parse_args()

    output_path = export_to_onnx(
        weigths_path=args.weights,
        output_path=args.output,
        imgsz=args.imgsz,
        opset=args.opset,
    )

    print(f"ONNX model saved to {output_path}")


if __name__ == "__main__":
    main()