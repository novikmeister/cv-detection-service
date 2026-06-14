import json

from app.logging_utils import build_prediction_log, write_jsonl


def make_prediction(detections: list[dict]) -> dict:
    """
    Создает тестовый prediction dict в том формате,
    который возвращает YOLODetector.predict_image()
    """

    return {
        "image_path": "data/samples/test.jpg",
        "model_name": "yolov8n",
        "latency_ms": 42.5,
        "detections": detections,
    }


def test_build_prediction_log_with_detections():
    prediction = make_prediction(
        detections=[
            {
                "class_id": 2,
                "class_name": "car",
                "confidence": 0.9,
                "bbox": [1.0, 2.0, 3.0, 4.0],
            },
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.7,
                "bbox": [5.0, 6.0, 7.0, 8.0],
            }
        ]
    )

    log_record = build_prediction_log(
        request_id="test-request-id",
        prediction=prediction,
    )

    assert log_record["request_id"] == "test-request-id"
    assert log_record["model_name"] == "yolov8n"
    assert log_record["latency_ms"] == 42.5
    assert log_record["num_detections"] == 2
    assert log_record["mean_confidence"] == 0.8
    assert "timestamp" in log_record


def test_build_prediction_log_without_detections():
    prediction = make_prediction(detections=[])

    log_record = build_prediction_log(
        request_id="empty-request-id",
        prediction=prediction,
    )

    assert log_record["request_id"] == "empty-request-id"
    assert log_record["num_detections"] == 0
    assert log_record["mean_confidence"] == 0.0


def test_write_jsonl_writes_one_line(tmp_path):
    log_path = tmp_path / "predictions.jsonl"

    data = {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "request_id": "abc",
        "model_name": "yolov8n",
        "latency_ms": 42.5,
        "num_detections": 1,
        "mean_confidence": 0.9,
    }

    write_jsonl(data, log_path=str(log_path))

    content = log_path.read_text(encoding="utf-8").strip()
    loaded = json.loads(content)

    assert loaded == data


def test_write_jsonl_append_lines(tmp_path):
    log_path = tmp_path / "predictions.jsonl"

    first_record = {"request_id": "first"}
    second_record = {"request_id": "second"}

    write_jsonl(first_record, log_path=str(log_path))
    write_jsonl(second_record, log_path=str(log_path))

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()

    assert len(lines) == 2
    assert json.loads(lines[0]) == first_record
    assert json.loads(lines[1]) == second_record