import pandas as pd

from data.preprocessing import (
    create_preprocessor,
    prepare_features,
    split_data,
)


def test_duration_is_removed():
    df = pd.DataFrame(
        {
            "age": [25, 40],
            "pdays": [999, 5],
            "duration": [100, 200],
            "y": ["no", "yes"],
        }
    )

    X, y = prepare_features(df)

    assert "duration" not in X.columns


def test_target_is_encoded():
    df = pd.DataFrame(
        {
            "age": [25, 40],
            "pdays": [999, 5],
            "duration": [100, 200],
            "y": ["no", "yes"],
        }
    )

    X, y = prepare_features(df)

    assert y.tolist() == [0, 1]


def test_previously_contacted_feature():
    df = pd.DataFrame(
        {
            "age": [25, 40, 35],
            "pdays": [999, 5, 10],
            "duration": [100, 200, 150],
            "y": ["no", "yes", "no"],
        }
    )

    X, y = prepare_features(df)

    assert X["previously_contacted"].tolist() == [0, 1, 1]
    assert pd.isna(X.loc[0, "pdays"])
    assert X.loc[1, "pdays"] == 5
    assert X.loc[2, "pdays"] == 10


def test_split_is_reproducible():
    X = pd.DataFrame({"feature": range(100)})
    y = pd.Series([0, 1] * 50)

    split_1 = split_data(X, y)
    split_2 = split_data(X, y)

    for first, second in zip(split_1, split_2):
        assert first.equals(second)


def test_split_sizes():
    X = pd.DataFrame({"feature": range(100)})
    y = pd.Series([0, 1] * 50)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    assert len(X_train) == 60
    assert len(X_val) == 20
    assert len(X_test) == 20


def test_split_indices_do_not_overlap():
    X = pd.DataFrame({"feature": range(100)})
    y = pd.Series([0, 1] * 50)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    train_indices = set(X_train.index)
    val_indices = set(X_val.index)
    test_indices = set(X_test.index)

    assert train_indices.isdisjoint(val_indices)
    assert train_indices.isdisjoint(test_indices)
    assert val_indices.isdisjoint(test_indices)


def test_preprocessor_transforms_features():
    X = pd.DataFrame(
        {
            "age": [25, 40, None, 35],
            "campaign": [1, 2, 1, 3],
            "previous": [0, 1, 0, 2],
            "emp.var.rate": [1.1, 1.4, 0.5, 0.2],
            "cons.price.idx": [93.9, 94.0, 93.5, 93.8],
            "cons.conf.idx": [-36.4, -40.0, -30.0, -35.0],
            "euribor3m": [4.8, 4.9, 4.5, 4.7],
            "nr.employed": [5191, 5192, 5180, 5190],
            "pdays": [None, 5, 10, None],
            "job": ["admin.", "technician", "admin.", "services"],
            "marital": ["married", "single", "married", "single"],
            "education": [
                "university.degree",
                "high.school",
                "basic.9y",
                "high.school",
            ],
            "default": ["no", "no", "unknown", "no"],
            "housing": ["yes", "no", "yes", "no"],
            "loan": ["no", "no", "yes", "no"],
            "contact": ["cellular", "telephone", "cellular", "telephone"],
            "month": ["aug", "may", "jun", "jul"],
            "day_of_week": ["thu", "mon", "tue", "wed"],
            "poutcome": [
                "nonexistent",
                "failure",
                "success",
                "nonexistent",
            ],
            "previously_contacted": [0, 1, 1, 0],
        }
    )

    preprocessor = create_preprocessor()
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > X.shape[1]
    assert not pd.isna(transformed).any()
