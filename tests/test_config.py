import pytest

from config.settings import load_config


def test_load_config_returns_required_sections():
    config = load_config()

    assert "train" in config
    assert "inference" in config
    assert "model" in config["train"]


def test_environment_variables_override_config(monkeypatch):
    monkeypatch.setenv("MODEL_THRESHOLD", "0.65")
    monkeypatch.setenv("MODEL_VERSION", "2.0.0")

    config = load_config()
    inference = config["inference"]

    assert inference["threshold"] == 0.65
    assert inference["model_version"] == "2.0.0"


def test_invalid_threshold_is_rejected(monkeypatch):
    monkeypatch.setenv("MODEL_THRESHOLD", "1.5")

    with pytest.raises(ValueError):
        load_config()
