import json
from datetime import datetime, timezone
from pathlib import Path


def build_prediction_log(
        request_id: str,
        prediction: dict,
) -> dict:
    """
    Создает компактную запись лога по результату prediction.
    """

    detections = prediction["detections"]

    confidences = [det["confidence"] for det in detections]
    if confidences:
        mean_confidence = round(sum(confidences) / len(confidences), 4)
    else:
        mean_confidence = 0.0

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "model_name": prediction["model_name"],
        "latency_ms": prediction["latency_ms"],
        "num_detections": len(detections),
        "mean_confidence": mean_confidence,
    }


def write_jsonl(
        data: dict,
        log_path: str = "logs/predictions.jsonl",
) -> None:
    """
    Записывает один JSON-объект одной строкой в jsonl файл.
    """

    log_path = Path(log_path)

    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "a", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
        f.write("\n")