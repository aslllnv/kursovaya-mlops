from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/raw/bank-additional-full.csv")


def main():
    df = pd.read_csv(DATA_PATH, sep=";")

    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)

    print(f"\nShape: {df.shape}")
    print(f"\nColumns:\n{df.columns.tolist()}")

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print(f"\nDuplicates: {df.duplicated().sum()}")

    print("\nTarget distribution (y):")
    print(df["y"].value_counts().to_string())

    print("\nTarget distribution (%):")
    print((df["y"].value_counts(normalize=True) * 100).round(2).to_string())

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
