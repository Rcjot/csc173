"""Download the complete MIT-Adobe FiveK image dataset (DNG + experts A-E).

The existing nine-image debug download is kept separate under data/fivek_pilot.
This script downloads the official train, val, and test splits into data/fivek_full.
The MITAboveFiveK utility skips files that already exist, so rerunning this script
can resume an interrupted download.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UTILITY_DIR = PROJECT_ROOT / "third_party" / "fivek_utils"

if not UTILITY_DIR.is_dir():
    raise FileNotFoundError(
        f"FiveK utility repository was not found: {UTILITY_DIR}\n"
        "Expected the cloned mit-adobe-fivek-dataset repository in third_party/fivek_utils."
    )

sys.path.insert(0, str(UTILITY_DIR))

from dataset.fivek import MITAboveFiveK  # noqa: E402


DATA_ROOT = PROJECT_ROOT / "data" / "fivek_full"
EXPERTS = ["a", "b", "c", "d", "e"]
EXPECTED_COUNTS = {
    "train": 3500,
    "val": 500,
    "test": 1000,
}
DOWNLOAD_WORKERS = 2


def main() -> None:
    print("Starting full MIT-Adobe FiveK download...")
    print("Destination root:", DATA_ROOT)
    print("Dataset directory:", DATA_ROOT / "MITAboveFiveK")
    print("Experts:", ", ".join(expert.upper() for expert in EXPERTS))
    print("Splits:", ", ".join(EXPECTED_COUNTS))
    print(
        "Note: existing files are reused by the dataset utility; "
        "this script does not delete or replace the pilot dataset."
    )


    total_originals = 0
    all_basenames: set[str] = set()

    for split, expected_count in EXPECTED_COUNTS.items():
        print(f"\nDownloading split: {split} (expected {expected_count:,})")

        dataset = MITAboveFiveK(
            root=str(DATA_ROOT),
            split=split,
            download=True,
            experts=EXPERTS,
            download_workers=DOWNLOAD_WORKERS,
        )

        count = len(dataset)
        print(f"{split}: {count:,} original photographs")
        if count != expected_count:
            raise RuntimeError(
                f"Unexpected {split} split size: expected {expected_count:,}, got {count:,}."
            )
        if count == 0:
            raise RuntimeError(f"The {split} split is empty; cannot inspect a sample.")

        # Enumerating metadata only; this does not decode image pixels.
        split_basenames = [dataset[index]["basename"] for index in range(count)]
        duplicate_basenames = sorted(
            basename
            for basename in set(split_basenames)
            if split_basenames.count(basename) > 1
        )
        if duplicate_basenames:
            raise RuntimeError(
                f"Duplicate basenames inside {split}: {duplicate_basenames[:10]}"
            )

        overlap = all_basenames.intersection(split_basenames)
        if overlap:
            raise RuntimeError(
                f"The {split} split overlaps an earlier split. Examples: {sorted(overlap)[:10]}"
            )
        all_basenames.update(split_basenames)
        total_originals += count

        sample = dataset[0]
        print("Example basename:", sample["basename"])
        print("Example DNG:", sample["files"]["dng"])
        for expert in EXPERTS:
            filepath = sample["files"]["tiff16"][expert]
            print(f"Example Expert {expert.upper()} TIFF:", filepath)

    expected_total = sum(EXPECTED_COUNTS.values())
    print("\nDownload and split-inventory checks completed.")
    print("Total original photographs:", f"{total_originals:,}")
    print("Unique basenames across splits:", f"{len(all_basenames):,}")
    print("Expected total:", f"{expected_total:,}")
    print("Dataset location:", DATA_ROOT / "MITAboveFiveK")

    if total_originals != expected_total or len(all_basenames) != expected_total:
        raise RuntimeError(
            "Full dataset inventory check failed: expected exactly "
            f"{expected_total:,} distinct source photographs."
        )


if __name__ == "__main__":
    main()
