from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from clearml import Task
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from config.settings import load_config
from data.preprocessing import (
    create_preprocessor,
    load_data,
    prepare_features,
    split_data,
)

MLFLOW_EXPERIMENT = "bank-marketing-final-evaluation"
CLEARML_PROJECT = "bank-marketing-mlops"
TASK_NAME = "BankMarketing_Final_RandomForest"


def main():
    # Загружаем параметры обучения и инференса
    config = load_config()
    train_config = config["train"]
    model_config = train_config["model"]
    inference_config = config["inference"]
    random_state = train_config["random_state"]
    threshold = inference_config["threshold"]

    # Initialize ClearML task
    task = Task.init(
        project_name=CLEARML_PROJECT,
        task_name=TASK_NAME,
        task_type=Task.TaskTypes.training,
    )

    # Load and split data
    df = load_data()
    X, y = prepare_features(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X,
        y,
        test_size=train_config["test_size"],
        validation_size=train_config["validation_size"],
        random_state=train_config["random_state"],
    )

    # Combine train and validation sets
    X_train_final = pd.concat([X_train, X_val], ignore_index=True)
    y_train_final = pd.concat([y_train, y_val], ignore_index=True)

    # Create final model pipeline
    model = RandomForestClassifier(
        n_estimators=model_config["n_estimators"],
        max_depth=model_config["max_depth"],
        min_samples_leaf=model_config["min_samples_leaf"],
        class_weight=model_config["class_weight"],
        random_state=random_state,
        n_jobs=model_config["n_jobs"],
    )

    pipeline = Pipeline(
        [
            ("preprocessor", create_preprocessor()),
            ("model", model),
        ]
    )

    # Train final model
    pipeline.fit(X_train_final, y_train_final)

    # Evaluate on test set
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    # Log to MLflow
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name="Final_RandomForest_Test"):
        mlflow.log_params(model.get_params())
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("training_data", "train+validation")
        mlflow.log_param("test_data_usage", "final_evaluation_only")

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="final_model",
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )

    # Save model locally
    output_dir = Path("models")
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "bank_marketing_final_model.joblib"
    joblib.dump(pipeline, model_path)

    # Upload model artifact to ClearML
    task.upload_artifact(
        name="final_model",
        artifact_object=str(model_path),
    )

    # Log metrics and parameters to ClearML
    logger = task.get_logger()

    for metric_name, metric_value in metrics.items():
        logger.report_scalar(
            title="Test Metrics",
            series=metric_name,
            value=metric_value,
            iteration=0,
        )

    task.connect(
        {
            "model": model_config["name"],
            "threshold": threshold,
            "n_estimators": model_config["n_estimators"],
            "max_depth": model_config["max_depth"],
            "min_samples_leaf": model_config["min_samples_leaf"],
            "class_weight": model_config["class_weight"],
            "random_state": random_state,
            "test_size": train_config["test_size"],
            "validation_size": train_config["validation_size"],
        }
    )

    print("\nFinal Test Metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    print(f"\nModel saved to: {model_path}")
    print("Model uploaded to ClearML.")
    task.close()


if __name__ == "__main__":
    main()
