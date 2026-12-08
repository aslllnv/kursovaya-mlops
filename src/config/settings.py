import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()


# Корневая директория проекта
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | None = None) -> dict:
    """Загружает и проверяет конфигурацию проекта."""

    # Определяем путь к конфигурационному файлу
    path = Path(
        config_path or os.getenv("CONFIG_PATH", "configs/config.yaml")
    )

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Файл конфигурации не найден: {path}"
        )

    # Читаем YAML-конфигурацию
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Конфигурация должна содержать YAML-словарь")

    # Проверяем наличие обязательных разделов
    for section in ("train", "inference"):
        if not isinstance(config.get(section), dict):
            raise ValueError(
                f"Отсутствует или некорректен раздел конфигурации: {section}"
            )

    train = config["train"]
    model = train.get("model")
    inference = config["inference"]

    if not isinstance(model, dict):
        raise ValueError("Отсутствует или некорректен раздел train.model")

    # Проверяем параметры обучения
    required_train = (
        "random_state",
        "test_size",
        "validation_size",
    )
    required_model = (
        "name",
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "class_weight",
        "n_jobs",
    )
    required_inference = (
        "model_path",
        "threshold",
        "model_version",
        "host",
        "port",
    )

    for key in required_train:
        if train.get(key) is None:
            raise ValueError(
                f"Не указан обязательный параметр train.{key}"
            )

    for key in required_model:
        if model.get(key) is None:
            raise ValueError(
                f"Не указан обязательный параметр train.model.{key}"
            )

    for key in required_inference:
        if inference.get(key) is None:
            raise ValueError(
                f"Не указан обязательный параметр inference.{key}"
            )

    # Переменные окружения могут переопределять настройки инференса
    threshold = float(
        os.getenv("MODEL_THRESHOLD", inference["threshold"])
    )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("MODEL_THRESHOLD должен быть от 0 до 1")

    model_path = Path(
        os.getenv("MODEL_PATH", inference["model_path"])
    )
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    inference["model_path"] = str(model_path)
    inference["model_source"] = os.getenv(
        "MODEL_SOURCE", inference.get("model_source", "local")
    )
    inference["clearml_task_id"] = os.getenv(
        "CLEARML_TASK_ID", inference.get("clearml_task_id")
    )
    inference["clearml_artifact_name"] = os.getenv(
        "CLEARML_ARTIFACT_NAME",
        inference.get("clearml_artifact_name", "final_model"),
    )
    inference["threshold"] = threshold
    inference["model_version"] = os.getenv(
        "MODEL_VERSION", str(inference["model_version"])
    )
    inference["host"] = os.getenv("API_HOST", inference["host"])
    inference["port"] = int(
        os.getenv("API_PORT", inference["port"])
    )

    if inference["model_source"] not in ("local", "clearml"):
        raise ValueError("MODEL_SOURCE должен быть local или clearml")

    if (
        inference["model_source"] == "clearml"
        and not inference["clearml_task_id"]
    ):
        raise ValueError("Для ClearML необходимо указать CLEARML_TASK_ID")

    if not 1 <= inference["port"] <= 65535:
        raise ValueError("Порт API должен быть от 1 до 65535")

    return config
