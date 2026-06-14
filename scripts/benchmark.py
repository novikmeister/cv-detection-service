import argparse
from statistics import mean, median
from pathlib import Path
import json

import numpy as np

from app.inference import YOLODetector


def parse_args():
    """
    Читает аргументы командной строки.

    Пример:
    python -m scripts.benchmark --image data/samples/test.jpg --weights yolov8n.pt --runs 50
    """

    parser = argparse.ArgumentParser(
        description="Benchmark YOLO inference latency."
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
        "--runs",
        type=int,
        default=50,
        help="Number of benchmark runs.",
    )

    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=5,
        help="Number of warmup runs before measuring.",
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default="outputs/benchmark_pytorch.json",
        help="Path where benchmark_pytorch JSON will be saved."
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


def calculate_fps(latency_ms: float) -> float:
    """
    Переводит latency в fps.
    """
    if latency_ms <= 0:
        return 0.0
    else:
        return 1000 / latency_ms


def calculate_percentile(values: list[float], percentile: float) -> float:
    """
    Считает percentile для списка значений.
    """
    return float(np.percentile(values, percentile))


def run_benchmark(
        detector: YOLODetector,
        image_path: str,
        runs: int,
        warmup_runs: int,
) -> dict:
    """
    Запускаем benchmark.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    print(f"Warmup runs: {warmup_runs}")

    for _ in range(warmup_runs):
        detector.predict_image(str(image_path))

    latencies = []

    print(f"Benchmark runs: {runs}")

    for i in range(runs):
        prediction = detector.predict_image(str(image_path))

        latency_ms = prediction["latency_ms"]
        latencies.append(latency_ms)

        if (i + 1) % 10 == 0:
            print(f"Completed {i + 1}/{runs} runs")

    mean_latency = mean(latencies)
    median_latency = median(latencies)
    p95_latency = calculate_percentile(latencies, 95)
    min_latency = min(latencies)
    max_latency = max(latencies)

    return {
        "backend": "onnxruntime" if Path(detector.weights_path).suffix == ".onnx" else "pytorch",
        "model_name": Path(detector.weights_path).stem,
        "image_path": str(image_path),
        "runs": runs,
        "warmup_runs": warmup_runs,
        "confidence_threshold": detector.confidence_threshold,
        "iou_threshold": detector.iou_threshold,
        "mean_latency_ms": round(mean_latency, 2),
        "p50_latency_ms": round(median_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "min_latency_ms": round(min_latency, 2),
        "max_latency_ms": round(max_latency, 2),
        "fps": round(calculate_fps(mean_latency), 2),
    }


def print_report(report: dict) -> None:
    """
    Красиво печатает результат benchmark.
    """
    print("\nBenchmark report")
    print("================")
    print(f"Backend:       {report['backend']}")
    print(f"Model:         {report['model_name']}")
    print(f"Image:         {report['image_path']}")
    print(f"Runs:          {report['runs']}")
    print(f"Warmup runs:   {report['warmup_runs']}")
    print(f"Confidence threshold: {report['confidence_threshold']}")
    print(f"IoU threshold: {report['iou_threshold']}")
    print("----------------")
    print(f"Mean latency:  {report['mean_latency_ms']} ms")
    print(f"P50 latency:   {report['p50_latency_ms']} ms")
    print(f"P95 latency:   {report['p95_latency_ms']} ms")
    print(f"Min latency:   {report['min_latency_ms']} ms")
    print(f"Max latency:   {report['max_latency_ms']} ms")
    print(f"FPS:           {report['fps']}")


def save_json(data: dict, output_path: str) -> None:
    """
    Сохраняет benchmark report в JSON-файл.
    """
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()

    detector = YOLODetector(
        weights_path=args.weights,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
    )

    report = run_benchmark(
        detector=detector,
        image_path=args.image,
        runs=args.runs,
        warmup_runs=args.warmup_runs,
    )

    print_report(report)
    save_json(report, args.output_json)
    print(f"\nBenchmark report saved to: {args.output_json}")


if __name__ == "__main__":
    main()