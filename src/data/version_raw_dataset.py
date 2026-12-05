from pathlib import Path
import hashlib

from clearml import Dataset


DATA_PATH = Path("data/raw/bank-additional-full.csv")

PROJECT_NAME = "bank-marketing-mlops"
DATASET_NAME = "bank-marketing-raw"
DATASET_VERSION = "v1"

EXPECTED_SHA256 = (
    "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
)


def calculate_sha256(path: Path) -> str:
    """Calculate SHA-256 checksum of a file."""
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    actual_sha256 = calculate_sha256(DATA_PATH)

    print(f"File: {DATA_PATH}")
    print(f"SHA-256: {actual_sha256}")

    if actual_sha256 != EXPECTED_SHA256:
        raise ValueError("SHA-256 mismatch! Dataset file has changed.")

    print("Checksum verified.")

    dataset = Dataset.create(
        dataset_name=DATASET_NAME,
        dataset_project=PROJECT_NAME,
        dataset_version=DATASET_VERSION,
        dataset_tags=["raw", "v1"],
        description="Original Bank Marketing dataset without modifications.",
    )

    dataset.add_files(str(DATA_PATH))
    dataset.upload()
    dataset.finalize()

    print("\nDataset successfully registered in ClearML.")
    print(f"Dataset name: {DATASET_NAME}")
    print(f"Dataset version: {DATASET_VERSION}")
    print(f"Dataset ID: {dataset.id}")


if __name__ == "__main__":
    main()