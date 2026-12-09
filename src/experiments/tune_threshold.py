import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from data.preprocessing import (
    create_preprocessor,
    load_data,
    prepare_features,
    split_data,
)

RANDOM_STATE = 42
EXPERIMENT_NAME = "bank-marketing-threshold-optimization"


def get_models():
    return {
        "LogisticRegression": LogisticRegression(
            C=0.1,
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_at_threshold(probabilities, y, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
    }


def log_metrics(metrics, prefix):
    mlflow.log_metrics(
        {
            f"{prefix}_{metric_name}": metric_value
            for metric_name, metric_value in metrics.items()
        }
    )


def main():
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()
    X, y = prepare_features(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    models = get_models()

    thresholds = np.arange(0.10, 0.91, 0.05)

    # Weights are calculated only from the training target
    gb_sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    for model_name, model in models.items():
        run_name = f"ThresholdTuning_{model_name}"

        with mlflow.start_run(run_name=run_name):
            pipeline = Pipeline(
                [
                    ("preprocessor", create_preprocessor()),
                    ("model", model),
                ]
            )

            # Train each model using the Class Weight strategy
            if model_name == "GradientBoosting":
                pipeline.fit(
                    X_train,
                    y_train,
                    model__sample_weight=gb_sample_weights,
                )
            else:
                pipeline.fit(X_train, y_train)

            # Get Validation probabilities once
            probabilities = pipeline.predict_proba(X_val)[:, 1]

            results = []

            for threshold in thresholds:
                threshold = round(float(threshold), 2)

                metrics = evaluate_at_threshold(
                    probabilities,
                    y_val,
                    threshold,
                )

                results.append(
                    {
                        "threshold": threshold,
                        **metrics,
                    }
                )

                # Log metrics for each threshold
                mlflow.log_metrics(
                    {
                        f"threshold_{threshold:.2f}_{metric}": value
                        for metric, value in metrics.items()
                    }
                )

                print(f"\nModel: {model_name}")
                print(f"Threshold: {threshold:.2f}")

                for metric_name, metric_value in metrics.items():
                    print(f"{metric_name}: {metric_value:.4f}")

            # Select best threshold based on Validation F1
            best_result = max(results, key=lambda result: result["f1"])

            mlflow.log_params(model.get_params())
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("random_state", RANDOM_STATE)
            mlflow.log_param("experiment_stage", "threshold_optimization")
            mlflow.log_param("class_weight_strategy", "balanced")
            mlflow.log_param("threshold_min", 0.10)
            mlflow.log_param("threshold_max", 0.90)
            mlflow.log_param("threshold_step", 0.05)
            mlflow.log_param("selection_metric", "validation_f1")

            # Log the best threshold and metrics
            mlflow.log_metrics(
                {
                    "best_threshold": best_result["threshold"],
                    "best_val_f1": best_result["f1"],
                    "best_val_precision": best_result["precision"],
                    "best_val_recall": best_result["recall"],
                    "best_val_accuracy": best_result["accuracy"],
                    "best_val_roc_auc": best_result["roc_auc"],
                }
            )

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="pickle",
            )

            print("\n" + "=" * 40)
            print(f"BEST RESULT: {model_name}")
            print("=" * 40)

            for metric_name, metric_value in best_result.items():
                print(f"{metric_name}: {metric_value}")


if __name__ == "__main__":
    main()
