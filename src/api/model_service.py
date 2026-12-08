
from pathlib import Path

import joblib
import pandas as pd

from config.settings import load_config


class ModelService:
    def __init__(
        self,
        model_path: Path | None = None,
        threshold: float | None = None,
        model_version: str | None = None,
    ):
        config = load_config()
        inference = config["inference"]

        self.model_source = (
            "local" if model_path is not None
            else inference.get("model_source", "local")
        )

        self.model_path = Path(
            model_path or inference.get(
                "model_path",
                "models/bank_marketing_final_model.joblib",
            )
        )

        self.clearml_task_id = inference.get("clearml_task_id")
        self.clearml_artifact_name = inference.get(
            "clearml_artifact_name",
            "final_model",
        )

        self.threshold = (
            threshold if threshold is not None else inference["threshold"]
        )
        self.model_version = model_version or inference["model_version"]
        self.model = None

    def _get_model_path(self) -> Path:
        if self.model_source == "clearml":
            if not self.clearml_task_id:
                raise ValueError(
                    "Для загрузки модели из ClearML "
                    "не задан clearml_task_id"
                )

            from clearml import Task

            task = Task.get_task(task_id=self.clearml_task_id)

            if task is None:
                raise RuntimeError(
                    f"Задача ClearML не найдена: {self.clearml_task_id}"
                )

            artifact = task.artifacts.get(self.clearml_artifact_name)

            if artifact is None:
                raise RuntimeError(
                    f"Артефакт {self.clearml_artifact_name} "
                    f"не найден. Доступные артефакты: "
                    f"{list(task.artifacts.keys())}"
                )

            downloaded_path = artifact.get_local_copy()

            if not downloaded_path:
                raise RuntimeError(
                    "Не удалось скачать модель из ClearML"
                )

            model_path = Path(downloaded_path)

            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Скачанный файл модели не найден: {model_path}"
                )

            return model_path

        if self.model_source == "local":
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Файл модели не найден: {self.model_path}"
                )

            return self.model_path

        raise ValueError(
            f"Неизвестный источник модели: {self.model_source}"
        )

    def load_model(self) -> None:
        model_path = self._get_model_path()
        self.model = joblib.load(model_path)

    def predict(self, features: dict) -> dict:
        if self.model is None:
            raise RuntimeError("Модель ещё не загружена")

        input_data = pd.DataFrame([features])
        probability = float(self.model.predict_proba(input_data)[0, 1])
        prediction = int(probability >= self.threshold)

        return {
            "prediction": prediction,
            "probability": probability,
            "threshold": self.threshold,
            "model_version": self.model_version,
        }
