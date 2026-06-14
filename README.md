# CV Detection Service

Production-like object detection service built with YOLO, FastAPI, ONNX Runtime, Docker, benchmarking, logging and automated tests.

The goal of this project is not to train a custom detector from scratch, but to show how a computer vision model can be wrapped into a reproducible inference service with a clean API, configuration, logging, benchmarking and deployment setup.

## Features

* YOLO-based object detection inference
* FastAPI HTTP API
* Image upload via `multipart/form-data`
* Pydantic response schemas
* Request-level `request_id`
* JSONL prediction logging
* YAML-based inference configuration
* Config validation at application startup
* PyTorch and ONNX model support through Ultralytics
* ONNX export script
* Benchmark script with mean, p50, p95 latency and FPS
* Dockerfile and Docker Compose setup
* Pytest test suite
* Basic API error handling for invalid uploads

## Project Structure

```text
cv-detection-service/
├── app/
│   ├── __init__.py
│   ├── api.py
│   ├── inference.py
│   ├── schemas.py
│   ├── logging_utils.py
│   └── utils.py
├── scripts/
│   ├── predict_image.py
│   ├── export_onnx.py
│   └── benchmark.py
├── tests/
│   ├── test_api.py
│   ├── test_config.py
│   ├── test_logging_utils.py
│   └── test_schemas.py
├── configs/
│   └── inference.yaml
├── data/
│   └── samples/
├── models/
│   ├── yolov8n.pt
│   └── yolov8n.onnx
├── outputs/
├── logs/
├── notes/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## Model Files

This project expects YOLO model files in the `models/` directory:

```text
models/yolov8n.pt
models/yolov8n.onnx
```

Model files are usually not committed to Git because they can be large. For local development, place the required model files manually into `models/`.

The ONNX model can be exported from the PyTorch model using:

```powershell
.\.venv\Scripts\python.exe -m scripts.export_onnx --weights models\yolov8n.pt --output models\yolov8n.onnx
```

## Configuration

Inference settings are stored in:

```text
configs/inference.yaml
```

Example:

```yaml
model:
  backend: "onnxruntime"
  weights: "models/yolov8n.onnx"
  confidence_threshold: 0.25
  iou_threshold: 0.7

api:
  title: "CV Detection Service"
  description: "Production-like object detection API using YOLO"
  version: "0.1.0"

logging:
  predictions_log_path: "logs/predictions.jsonl"
```

The service validates this config at startup. Invalid backend names, missing model files or invalid thresholds cause the application to fail fast with a clear error.

## Local Setup

Create and activate a virtual environment.

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the API locally:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Health check:

```powershell
curl.exe http://localhost:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "model_name": "yolov8n",
  "backend": "onnxruntime",
  "weights": "models/yolov8n.onnx"
}
```

## API Usage

### Health Check

```http
GET /health
```

Example:

```powershell
curl.exe http://localhost:8000/health
```

Response:

```json
{
  "status": "ok",
  "model_name": "yolov8n",
  "backend": "onnxruntime",
  "weights": "models/yolov8n.onnx"
}
```

### Image Prediction

```http
POST /predict/image
```

The endpoint accepts an image file through `multipart/form-data`.

Example:

```powershell
curl.exe -X POST "http://localhost:8000/predict/image" -F "file=@data\samples\test.jpg"
```

Example response:

```json
{
  "request_id": "878b4128-804e-469b-88e2-19b4c0831a46",
  "model_name": "yolov8n",
  "latency_ms": 107.69,
  "detections": [
    {
      "class_id": 2,
      "class_name": "car",
      "confidence": 0.9604,
      "bbox": [576.26, 277.91, 1062.51, 598.24]
    }
  ]
}
```

Bounding boxes are returned in `[x1, y1, x2, y2]` format.

## API Error Handling

The API validates uploaded files before inference.

Examples:

Invalid extension:

```json
{
  "detail": "Unsupported file extension: .txt. Allowed extensions: ['.bmp', '.jpeg', '.jpg', '.png', '.webp']."
}
```

Empty image file:

```json
{
  "detail": "Uploaded file is empty."
}
```

Client-side upload errors return `400 Bad Request`.

Internal inference errors return `500 Internal Server Error` with a generic message.

## CLI Prediction

Run detection on a local image and save JSON + visualized output:

```powershell
.\.venv\Scripts\python.exe -m scripts.predict_image --image data\samples\test.jpg --weights models\yolov8n.onnx --output-json outputs\prediction.json --output-image outputs\prediction.jpg
```

Outputs:

```text
outputs/prediction.json
outputs/prediction.jpg
```

## Benchmark

Run benchmark:

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark --image data\samples\test.jpg --weights models\yolov8n.pt --runs 50 --warmup-runs 5 --output-json outputs\benchmark_pytorch.json
```

ONNX Runtime benchmark:

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark --image data\samples\test.jpg --weights models\yolov8n.onnx --runs 50 --warmup-runs 5 --output-json outputs\benchmark_onnx_ultralytics.json
```

Benchmark settings:

* Model: YOLOv8n
* Image: `data/samples/test.jpg`
* Runs: 50
* Warmup runs: 5
* Confidence threshold: 0.25
* IoU threshold: 0.7
* Device: CPU

Results from the local test environment:

| Backend                    | Mean latency | P50 latency | P95 latency |   FPS |
| -------------------------- | -----------: | ----------: | ----------: | ----: |
| PyTorch / Ultralytics      |     39.32 ms |    39.28 ms |    41.09 ms | 25.43 |
| ONNX Runtime / Ultralytics |     40.62 ms |    40.28 ms |    42.73 ms | 24.62 |

In this environment, ONNX Runtime performance was close to PyTorch/Ultralytics but not faster. This shows why model backends should be benchmarked under the same conditions instead of assuming that ONNX always improves latency.

## Docker

Build and run the service with Docker Compose:

```powershell
docker compose up --build
```

Run in detached mode:

```powershell
docker compose up --build -d
```

Stop the service:

```powershell
docker compose down
```

View logs:

```powershell
docker compose logs -f
```

After the container starts, check the API:

```powershell
curl.exe http://localhost:8000/health
```

Send an image:

```powershell
curl.exe -X POST "http://localhost:8000/predict/image" -F "file=@data\samples\test.jpg"
```

The Docker Compose setup maps:

```yaml
ports:
  - "8000:8000"

volumes:
  - ./logs:/app/logs
  - ./outputs:/app/outputs
```

This means the API is available on `localhost:8000`, and logs written inside the container are saved to the local `logs/` directory.

## Logs

Prediction logs are stored as JSONL:

```text
logs/predictions.jsonl
```

Example log record:

```json
{
  "timestamp": "2026-06-12T21:39:54.581909+00:00",
  "request_id": "878b4128-804e-469b-88e2-19b4c0831a46",
  "model_name": "yolov8n",
  "latency_ms": 107.69,
  "num_detections": 7,
  "mean_confidence": 0.7678
}
```

The `request_id` connects an API response with its corresponding log record.

## Tests

Run all tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

Current test coverage includes:

* YAML config loading
* Config validation
* Prediction log creation
* JSONL append behavior
* Pydantic response schemas
* FastAPI `/health`
* API upload error handling

Expected result:

```text
20 passed
```

## Swagger UI

FastAPI automatically provides interactive API documentation:

```text
http://localhost:8000/docs
```

This page can be used to inspect endpoints, request formats and response schemas.

## Production Notes

This project demonstrates several production-oriented ML engineering practices:

* model loading once at application startup;
* separate inference logic from API logic;
* explicit API response schema;
* request-level tracing through `request_id`;
* structured JSONL logs;
* config-based model/backend selection;
* config validation at startup;
* benchmark with warmup, p50 and p95 latency;
* ONNX export and backend comparison;
* Docker-based reproducible service startup;
* tests for infrastructure logic and API validation.

## Limitations

* The model is pretrained YOLOv8n and is not fine-tuned on a custom dataset.
* ONNX inference is currently executed through the Ultralytics wrapper.
* The `/predict/image` endpoint is designed for single-image inference.
* There is no authentication or rate limiting.
* There is no GPU/TensorRT optimization.
* The inference endpoint is not fully mocked in tests yet.
* Large model files should be handled through external storage or mounted volumes in real production.

## Possible Next Improvements

* Add a pure `onnxruntime.InferenceSession` backend.
* Add dependency injection for easier API testing.
* Add mocked tests for `/predict/image` success path.
* Add GitHub Actions CI for pytest.
* Add structured application logging.
* Add request size limits.
* Add batch inference.
* Add model versioning.
* Add Prometheus-style metrics endpoint.
* Add production-specific `requirements-prod.txt`.
* Optimize Docker image size.
