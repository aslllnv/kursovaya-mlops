import shutil
from pathlib import Path

from clearml import Task

TASK_ID = "7339c8901835461bab5eaf639d593b3c"
ARTIFACT_NAME = "final_model"
MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "bank_marketing_final_model.joblib"
)


def main() -> None:
    task = Task.get_task(task_id=TASK_ID)
    artifact = task.artifacts[ARTIFACT_NAME]
    source_path = artifact.get_local_copy()

    if source_path is None:
        raise RuntimeError("Не удалось загрузить артефакт модели из ClearML")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, MODEL_PATH)

    print(f"Модель загружена: {MODEL_PATH}")


if __name__ == "__main__":
    main()
