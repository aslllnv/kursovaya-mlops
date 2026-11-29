from pathlib import Path
import hashlib

from clearml import Dataset

from preprocessing import load_data, prepare_features


PROJECT_NAME = "bank-marketing-mlops"
DATASET_NAME = "bank-marketing-processed"
DATASET_VERSION = "v1"

RAW_DATASET_ID = "c7ab551ca3ec4dd298f5493c3d058e76"

OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "bank-marketing-processed.csv"


def calculate_sha256(path: Path) -> str:
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():
    raw_df = load_data()
    X, y = prepare_features(raw_df)

    processed_df = X.copy()
    processed_df["y"] = y

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(OUTPUT_FILE, index=False)

    print(f"Processed dataset saved: {OUTPUT_FILE}")
    print(f"Shape: {processed_df.shape}")
    print(f"SHA-256: {calculate_sha256(OUTPUT_FILE)}")
    print(f"Target distribution:\n{processed_df['y'].value_counts()}")

    dataset = Dataset.create(
        dataset_name=DATASET_NAME,
        dataset_project=PROJECT_NAME,
        dataset_version=DATASET_VERSION,
        dataset_tags=["processed", "v1"],
        parent_datasets=[RAW_DATASET_ID],
        description=(
            "Processed Bank Marketing dataset v1. "
            "Duration removed, pdays=999 replaced with missing values, "
            "previously_contacted feature added, target encoded as 0/1. "
            "Parent dataset: bank-marketing-raw v1."
        ),
    )

    dataset.add_files(str(OUTPUT_FILE))
    dataset.upload()
    dataset.finalize()

    print("\nProcessed dataset registered in ClearML.")
    print(f"Dataset ID: {dataset.id}")


if __name__ == "__main__":
    main()
