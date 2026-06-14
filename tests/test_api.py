from  fastapi.testclient import TestClient

from app.api import app


client = TestClient(app)


def test_health_endpoint_returns_status_ok():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert "model_name" in data
    assert "backend" in data
    assert "weights" in data


def test_health_endpoint_contains_config_values():
    response = client.get("/health")

    data = response.json()

    assert data["model_name"] == "yolov8n"
    assert data["backend"] in {"pytorch", "onnxruntime"}
    assert data["weights"].endswith((".pt", ".onnx"))


def test_predict_image_rejects_unsupported_extension(tmp_path):
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("hello", encoding="utf-8")

    with open(bad_file, "rb") as f:
        response = client.post(
            "/predict/image",
            files={"file": ("bad.txt", f, "text/plain")},
        )

    assert response.status_code == 400

    data = response.json()

    assert "Unsupported file extension" in data["detail"]
    assert ".txt" in data["detail"]


def test_predict_image_rejects_empty_image_file(tmp_path):
    empty_file = tmp_path / "empty.jpg"
    empty_file.write_bytes(b"")

    with open(empty_file, "rb") as f:
        response = client.post(
            "/predict/image",
            files={"file": ("empty.jpg", f, "image/jpeg")},
        )

    assert response.status_code == 400

    data = response.json()

    assert data["detail"] == "Uploaded file is empty."