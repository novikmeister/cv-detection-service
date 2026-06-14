from pydantic import BaseModel, Field
from typing import Annotated


BBox = Annotated[
    list[float],
    Field(
        min_length=4,
        max_length=4,
        description="Bounding box in [x1, y1, x2, y2] format."
    ),
]


class Detection(BaseModel):
    """
    Одна найденная моделью детекция.

    Пример:
    {
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.9679,
        "bbox": [574.16, 234.04, 1062.94, 348.59]
    }
    """

    class_id: int = Field(..., ge=0, description="Numeric class id.")
    class_name: str = Field(..., description="Name of class.")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence of detection.")
    bbox: BBox


class PredictionResponse(BaseModel):
    """
    Ответ API для object detection.
    """

    request_id: str = Field(..., description="Request ID.")
    model_name: str = Field(..., description="Name of model.")
    latency_ms: float = Field(..., ge=0, description="Latency of detection in ms.")
    detections: list[Detection] = Field(..., description="List of detections.")