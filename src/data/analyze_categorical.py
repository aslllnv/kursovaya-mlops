from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/raw/bank-additional-full.csv")
TARGET = "y"


def main():
    df = pd.read_csv(DATA_PATH, sep=";")

    categorical_columns = df.select_dtypes(include=["object", "str"]).columns
    categorical_columns = categorical_columns.drop(TARGET, errors="ignore")

    for column in categorical_columns:
        print("=" * 70)
        print(f"FEATURE: {column}")
        print(f"Unique categories: {df[column].nunique()}")
        print("\nCategory frequency:")
        print(df[column].value_counts().to_string())

        print("\nSubscription rate by category (%):")
        rate = (
            df.groupby(column, observed=True)[TARGET]
            .apply(lambda values: (values == "yes").mean() * 100)
            .sort_values(ascending=False)
        )
        print(rate.round(2).to_string())


if __name__ == "__main__":
    main()
