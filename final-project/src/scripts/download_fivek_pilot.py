from pathlib import Path
import sys

# Resolve project directories (src/scripts/<file>.py -> src -> repo root).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Import the downloaded FiveK utility.
UTILITY_DIR = PROJECT_ROOT / "third_party" / "fivek_utils"
sys.path.insert(0, str(UTILITY_DIR))

from dataset.fivek import MITAboveFiveK


def main():
    # Pilot data goes into:
    # data/fivek_pilot/MITAboveFiveK/
    data_root = PROJECT_ROOT / "data" / "fivek_pilot"

    print("Starting FiveK pilot download...")
    print("Destination:", data_root)

    dataset = MITAboveFiveK(
        root=str(data_root),
        split="debug",
        download=True,
        experts=["a", "b", "c", "d", "e"],
        download_workers=2,
    )

    print("\nDownload completed.")
    print("Number of original photographs:", len(dataset))

    # Inspect one returned dataset record.
    sample = dataset[0]

    print("\nSample:", sample["basename"])
    print("Categories:", sample["categories"])
    print("Camera:", sample["camera"])

    print("\nDNG:")
    dng = Path(sample["files"]["dng"])
    print(dng, "| Exists:", dng.is_file())

    print("\nExpert TIFFs:")
    for expert, filepath in sample["files"]["tiff16"].items():
        tif = Path(filepath)
        print(
            f"Expert {expert.upper()}:",
            tif,
            "| Exists:",
            tif.is_file(),
        )


if __name__ == "__main__":
    main()
