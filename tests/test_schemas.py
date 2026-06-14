import pytest
from pydantic import ValidationError

from app.schemas import Detection, PredictionResponse


def test_detection_schema_accepts_valid_detection():
    detection = Detection(
        class_id=2,
        class_name="car",
        confidence=0.95,
        bbox=[10.0, 20.0, 100.0, 200.0],
    )

    assert detection.class_id == 2
    assert detection.class_name == "car"
    assert detection.confidence == 0.95
    assert detection.bbox == [10.0, 20.0, 100.0, 200.0]


def test__prediction_response_accepts_valid_response():
    response = PredictionResponse(
        request_id="test-request-id",
        model_name="yolov8n",
        latency_ms=42.5,
        detections=[
            {
                "class_id": 2,
                "class_name": "car",
                "confidence": 0.95,
                "bbox": [10.0, 20.0, 100.0, 200.0],
            }
        ],
    )

    assert response.request_id == "test-request-id"
    assert response.model_name == "yolov8n"
    assert response.latency_ms == 42.5
    assert len(response.detections) == 1
    assert response.detections[0].class_name == "car"


def test_detection_schema_rejects_missing_required_field():
    with pytest.raises(ValidationError):
        Detection(
            class_id=2,
            class_name="car",
            confidence=0.95,
        )


def test_prediction_response_rejects_invalid_detections_type():
    with pytest.raises(ValidationError):
        PredictionResponse(
            request_id="test-request-id",
            model_name="yolov8n",
            latency_ms=42.5,
            detections="not-a-list"
        )