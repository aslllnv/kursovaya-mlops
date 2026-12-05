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
        # Загружаем настройки проекта
        config = load_config()
        inference = config["inference"]

        self.model_path = Path(model_path or inference["model_path"])
        self.threshold = (
            threshold if threshold is not None else inference["threshold"]
        )
        self.model_version = model_version or inference["model_version"]
        self.model = None

    def load_model(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Файл модели не найден: {self.model_path}"
            )

        self.model = joblib.load(self.model_path)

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
