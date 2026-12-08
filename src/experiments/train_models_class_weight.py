import mlflow
import mlflow.sklearn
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
EXPERIMENT_NAME = "bank-marketing-model-class-weight"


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


def evaluate_model(model, X, y):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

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

    # Sample weights are calculated only from the training target
    gb_sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    for model_name, model in models.items():
        run_name = f"ClassWeighted_{model_name}"

        with mlflow.start_run(run_name=run_name):
            pipeline = Pipeline(
                [
                    ("preprocessor", create_preprocessor()),
                    ("model", model),
                ]
            )

            if model_name == "GradientBoosting":
                pipeline.fit(
                    X_train,
                    y_train,
                    model__sample_weight=gb_sample_weights,
                )
            else:
                pipeline.fit(X_train, y_train)

            train_metrics = evaluate_model(pipeline, X_train, y_train)
            val_metrics = evaluate_model(pipeline, X_val, y_val)

            mlflow.log_params(model.get_params())
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("random_state", RANDOM_STATE)
            mlflow.log_param("experiment_stage", "class_weight")
            mlflow.log_param("evaluation_threshold", 0.5)
            mlflow.log_param("class_weight_strategy", "balanced")

            log_metrics(train_metrics, "train")
            log_metrics(val_metrics, "val")

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="pickle",
            )

            print(f"\nModel: {model_name}")
            print("Train metrics:")
            for metric_name, metric_value in train_metrics.items():
                print(f"{metric_name}: {metric_value:.4f}")

            print("Validation metrics:")
            for metric_name, metric_value in val_metrics.items():
                print(f"{metric_name}: {metric_value:.4f}")


if __name__ == "__main__":
    main()
