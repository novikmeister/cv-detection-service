from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile, status

from app.inference import YOLODetector
from app.schemas import PredictionResponse
from app.logging_utils import build_prediction_log, write_jsonl
from app.utils import load_yaml_config, validate_inference_config

CONFIG_PATH = "configs/inference.yaml"
config = load_yaml_config(CONFIG_PATH)
validate_inference_config(config)

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = FastAPI(
    title=config["api"]["title"],
    description=config["api"]["description"],
    version=config["api"]["version"],
)


detector = YOLODetector(
    weights_path=config["model"]["weights"],
    confidence_threshold=config["model"]["confidence_threshold"],
    iou_threshold=config["model"]["iou_threshold"],
)


@app.get("/health")
def health_check() -> dict:
    """
    Health check endpoint.

    Нужен, чтобы быстро проверить, что API-сервис запущен.
    """
    return {
        "status": "ok",
        "model_name": Path(detector.weights_path).stem,
        "backend": config["model"]["backend"],
        "weights": config["model"]["weights"],
    }


def validate_upload_file(file: UploadFile) -> str:
    """
    Проверяет базовую корректность загруженного файла.

    Возвращает расширение файла, если все хорошо.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a filename.",
        )

    suffix = Path(file.filename).suffix.lower()

    if not suffix:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have an image extention."
        )

    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file extension: {suffix}. "
                f"Allowed extensions: {sorted(ALLOWED_IMAGE_EXTENSIONS)}."
            )
        )

    return suffix


@app.post("/predict/image", response_model=PredictionResponse)
async def predict_image(file: UploadFile = File(...)) -> PredictionResponse:
    """
    Принимает изображение через multipart/form-data,
    запускает YOLO inference и возвращает detections.

    Почему файл сохраняем временно:
    текущий YOLODetector.predict_image() принимает путь к изображению,
    поэтому загруженный файл нужно сначала сохранить на диск.
    """

    suffix = validate_upload_file(file)
    tmp_path = None
    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            prediction = detector.predict_image(tmp_path)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="inference failed."
            ) from exc

        request_id = str(uuid4())

        log_record = build_prediction_log(
            request_id=request_id,
            prediction=prediction,
        )
        write_jsonl(
            log_record,
            log_path=config["logging"]["predictions_log_path"],
        )

        return PredictionResponse(
            request_id=request_id,
            model_name=prediction["model_name"],
            latency_ms=prediction["latency_ms"],
            detections=prediction["detections"],
        )
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)