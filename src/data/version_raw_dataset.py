from pathlib import Path

from clearml import Dataset


DATA_PATH = Path("data/raw/bank-additional-full.csv")

PROJECT_NAME = "bank-marketing-mlops"
DATASET_NAME = "bank-marketing-raw"
DATASET_VERSION = "v1"


def main():
    dataset = Dataset.create(
        dataset_name=DATASET_NAME,
        dataset_project=PROJECT_NAME,
        dataset_tags=["raw", "v1"],
        description="Original Bank Marketing dataset without modifications.",
    )

    dataset.add_files(str(DATA_PATH))

    dataset.upload()
    dataset.finalize()

    print(f"Dataset registered: {DATASET_NAME}")
    print(f"Dataset ID: {dataset.id}")
    print(f"Version: {DATASET_VERSION}")


if __name__ == "__main__":
    main()