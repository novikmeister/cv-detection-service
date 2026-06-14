from pathlib import Path

import pytest
import yaml

from app.utils import load_yaml_config, validate_inference_config


def make_valid_config(weights_path: Path) -> dict:
    """
    Создает валидный тестовый конфиг.
    """

    return {
        "model": {
            "backend": "onnxruntime",
            "weights": str(weights_path),
            "confidence_threshold": 0.25,
            "iou_threshold": 0.7,
        },
        "api": {
            "title": "CV Detection Service",
            "description": "Test API",
            "version": "0.1.0",
        },
        "logging": {
            "predictions_log_path": "logs/predictions.jsonl",
        },
    }


def test_load_yaml_config_reads_valid_yaml(tmp_path):
    """
    Проверяем, что load_yaml_config умеет читать YAML-файл.
    :param tmp_path: временная папка, которую pytest создает для теста.
    """

    config_path = tmp_path / "inference.yaml"

    config_data = {
        "model":{
            "backend": "pytorch",
            "weights": "models/yolov8n.pt",
            "confidence_threshold": 0.25,
            "iou_threshold": 0.7,
        }
    }

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_data, f)

    loaded_config = load_yaml_config(str(config_path))

    assert loaded_config == config_data


def test_load_yaml_config_raises_error_for_missing_file(tmp_path):
    """
    Проверяем, что при несуществующем файле получаем FileNotFoundError.
    """

    missing_config_path = tmp_path / "missing.yaml"


    with pytest.raises(FileNotFoundError):
        load_yaml_config(str(missing_config_path))


def test_load_yaml_config_raises_error_for_empty_file(tmp_path):
    """
    Проверяем, что пустой YAML-файл считается ошибкой.
    """

    config_path = tmp_path / "empty.yaml"
    config_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        load_yaml_config(str(config_path))


def test_validate_inference_config_accepts_valid_config(tmp_path):
    """
    Проверяем, что валидный конфиг проходит без ошибок.
    """

    weights_path = tmp_path / "model.onnx"
    weights_path.write_bytes(b"fake model content")

    config = make_valid_config(weights_path)
    validate_inference_config(config)


def test_validate_inference_config_rejects_invalid_backend(tmp_path):
    """
    Проверяем, что неподдерживаемый backend вызывает ValueError.
    """

    weights_path = tmp_path / "model.onnx"
    weights_path.write_bytes(b"fake model content")

    config = make_valid_config(weights_path)
    config["model"]["backend"] = "tensorrt"

    with pytest.raises(ValueError):
        validate_inference_config(config)


def test_validate_inference_config_rejects_missing_weights(tmp_path):
    """
    Проверяем, что если файл весов не существует, получим FileNotFoundError.
    """

    missing_weights_path = tmp_path / "missing_model.onnx"

    config = make_valid_config(missing_weights_path)

    with pytest.raises(FileNotFoundError):
        validate_inference_config(config)


def test_validate_inference_config_rejects_invalid_confidence_threshold(tmp_path):
    """
    Проверяем, что confidence_threshold должен быть от 0 до 1.
    """

    weights_path = tmp_path / "model.onnx"
    weights_path.write_bytes(b"fake model content")

    config = make_valid_config(weights_path)
    config["model"]["confidence_threshold"] = 1.25

    with pytest.raises(ValueError):
        validate_inference_config(config)


def test_validate_inference_config_rejects_invalid_iou_threshold(tmp_path):
    """
    Проверяем, что iou_threshold должен быть от 0 до 1.
    """

    weights_path = tmp_path / "model.onnx"
    weights_path.write_bytes(b"fake model content")

    config = make_valid_config(weights_path)
    config["model"]["iou_threshold"] = -0.1

    with pytest.raises(ValueError):
        validate_inference_config(config)

