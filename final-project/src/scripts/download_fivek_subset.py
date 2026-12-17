"""Download a configurable subset of MIT-Adobe FiveK.

The script downloads only the image files selected from the official split
metadata: one DNG per source and the requested expert TIFF renditions.
It does not import the third-party MITAboveFiveK Dataset/Builder classes.

Default: 200 sources from the official training split, with Experts A-E.
The selection is deterministic for a given seed. Increasing a split count while
keeping the same seed extends the same shuffled ordering, so a 500-source run
contains the 200-source selection from a 200-source run.

Example:
    python src/scripts/download_fivek_subset.py --train 200 --workers 4

Scale-up example:
    python src/scripts/download_fivek_subset.py --train 1000 --workers 6

Full official split inventory:
    python src/scripts/download_fivek_subset.py \
        --train 3500 --val 500 --test 1000 --workers 6

The downloader resumes automatically: non-empty files already at their target
paths are skipped. Use --overwrite to fetch them again.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "fivek_subset"
DATASET_FOLDER_NAME = "MITAboveFiveK"

SPLITS: dict[str, dict[str, Any]] = {
    "train": {
        "json_name": "training.json",
        "url": "https://huggingface.co/datasets/yuukicammy/MIT-Adobe-FiveK/raw/main/training.json",
        "available": 3500,
    },
    "val": {
        "json_name": "validation.json",
        "url": "https://huggingface.co/datasets/yuukicammy/MIT-Adobe-FiveK/raw/main/validation.json",
        "available": 500,
    },
    "test": {
        "json_name": "testing.json",
        "url": "https://huggingface.co/datasets/yuukicammy/MIT-Adobe-FiveK/raw/main/testing.json",
        "available": 1000,
    },
}
VALID_EXPERTS = ("a", "b", "c", "d", "e")


@dataclass(frozen=True)
class DownloadTask:
    split: str
    basename: str
    kind: str                 # "dng" or "tiff"
    expert: str | None
    url: str
    destination: Path

    @property
    def label(self) -> str:
        suffix = f" expert {self.expert.upper()}" if self.expert else ""
        return f"{self.split}:{self.basename}:{self.kind}{suffix}"


def safe_directory_name(value: str) -> str:
    """Make a camera name safe as one directory component."""
    value = value.strip().replace(" ", "_")
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    value = value.strip(" ._")
    if not value:
        raise ValueError("Camera make/model produced an empty directory name.")
    return value


def parse_experts(value: str) -> list[str]:
    experts = [part.strip().lower() for part in value.split(",") if part.strip()]
    invalid = sorted(set(experts) - set(VALID_EXPERTS))
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Invalid expert(s): {', '.join(invalid)}. Choose from a,b,c,d,e."
        )
    if not experts:
        raise argparse.ArgumentTypeError("At least one expert must be selected.")
    if len(set(experts)) != len(experts):
        raise argparse.ArgumentTypeError("Expert names must not be repeated.")
    return experts


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fetch_split_metadata(dataset_dir: Path, split: str, refresh: bool) -> dict[str, Any]:
    config = SPLITS[split]
    json_path = dataset_dir / config["json_name"]

    if json_path.is_file() and json_path.stat().st_size > 0 and not refresh:
        print(f"Using cached metadata: {json_path.name}")
    else:
        print(f"Fetching split metadata: {split}")
        response = requests.get(config["url"], timeout=(15, 90))
        response.raise_for_status()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = json_path.with_suffix(json_path.suffix + ".part")
        temporary.write_bytes(response.content)
        temporary.replace(json_path)

    with json_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    if not isinstance(metadata, dict) or not metadata:
        raise RuntimeError(f"Metadata file is empty or has an unexpected format: {json_path}")
    return metadata


def select_sources(
    metadata_by_split: dict[str, dict[str, Any]],
    counts: dict[str, int],
    seed: int,
) -> list[dict[str, Any]]:
    """Choose deterministic source records; increasing counts extends the selection."""
    selected: list[dict[str, Any]] = []
    seen_basenames: dict[str, str] = {}

    # A separate deterministic shuffle per split means changing one split's count
    # does not change the selection order in the other splits.
    for split in ("train", "val", "test"):
        count = counts[split]
        if count == 0:
            continue
        metadata = metadata_by_split[split]
        available = len(metadata)
        if count < 0 or count > available:
            raise ValueError(
                f"Requested {count} {split} sources, but metadata contains {available}."
            )

        basenames = sorted(metadata.keys())
        rng = random.Random(f"fivek:{seed}:{split}")
        rng.shuffle(basenames)

        for basename in basenames[:count]:
            if basename in seen_basenames:
                raise RuntimeError(
                    f"Source {basename!r} appears in both {seen_basenames[basename]!r} "
                    f"and {split!r} metadata splits."
                )
            seen_basenames[basename] = split
            item = metadata[basename]
            camera = item.get("camera") or {}
            urls = item.get("urls") or {}
            tiff_urls = urls.get("tiff16") or {}
            if not urls.get("dng"):
                raise KeyError(f"Missing DNG URL for {split}/{basename}")
            if not camera.get("make") or not camera.get("model"):
                raise KeyError(f"Missing camera make/model for {split}/{basename}")
            missing_experts = [e for e in VALID_EXPERTS if not tiff_urls.get(e)]
            if missing_experts:
                raise KeyError(
                    f"Missing TIFF URL(s) for {split}/{basename}: {missing_experts}"
                )

            selected.append({
                "split": split,
                "basename": basename,
                "dataset_id": item.get("id", ""),
                "license": item.get("license", ""),
                "camera_make": camera["make"],
                "camera_model": camera["model"],
                "category_location": (item.get("categories") or {}).get("location", ""),
                "category_time": (item.get("categories") or {}).get("time", ""),
                "category_light": (item.get("categories") or {}).get("light", ""),
                "category_subject": (item.get("categories") or {}).get("subject", ""),
            })

    return selected


def build_download_tasks(
    selected: list[dict[str, Any]],
    metadata_by_split: dict[str, dict[str, Any]],
    dataset_dir: Path,
    experts: list[str],
) -> list[DownloadTask]:
    tasks: list[DownloadTask] = []
    raw_dir = dataset_dir / "raw"
    processed_dir = dataset_dir / "processed"

    # Create all five expert folders to satisfy the downstream manifest notebook,
    # even when this particular run downloads only a subset of experts.
    for expert in VALID_EXPERTS:
        (processed_dir / f"tiff16_{expert}").mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    for row in selected:
        split = row["split"]
        basename = row["basename"]
        item = metadata_by_split[split][basename]
        camera_folder = safe_directory_name(
            f"{row['camera_make']}_{row['camera_model']}"
        )
        dng_path = raw_dir / camera_folder / f"{basename}.dng"
        tasks.append(DownloadTask(
            split=split,
            basename=basename,
            kind="dng",
            expert=None,
            url=item["urls"]["dng"],
            destination=dng_path,
        ))

        for expert in experts:
            tiff_path = processed_dir / f"tiff16_{expert}" / f"{basename}.tif"
            tasks.append(DownloadTask(
                split=split,
                basename=basename,
                kind="tiff",
                expert=expert,
                url=item["urls"]["tiff16"][expert],
                destination=tiff_path,
            ))

    return tasks


def download_one(
    task: DownloadTask,
    overwrite: bool,
    attempts: int,
    connect_timeout: float,
    read_timeout: float,
) -> dict[str, Any]:
    destination = task.destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file() and destination.stat().st_size > 0 and not overwrite:
        return {
            "split": task.split,
            "basename": task.basename,
            "kind": task.kind,
            "expert": task.expert or "",
            "path": str(destination),
            "status": "skipped_existing",
            "bytes": destination.stat().st_size,
            "error": "",
        }

    temporary = destination.with_name(destination.name + ".part")
    last_error = "Unknown download error"

    for attempt in range(1, attempts + 1):
        try:
            if temporary.exists():
                temporary.unlink()

            bytes_written = 0
            with requests.get(
                task.url,
                stream=True,
                timeout=(connect_timeout, read_timeout),
                headers={"User-Agent": "FiveK-Subset-Downloader/1.0"},
            ) as response:
                response.raise_for_status()
                content_length = response.headers.get("Content-Length")
                expected_bytes = int(content_length) if content_length and content_length.isdigit() else None

                with temporary.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
                            bytes_written += len(chunk)

            if bytes_written <= 0:
                raise IOError("Server returned an empty file.")
            if expected_bytes is not None and bytes_written != expected_bytes:
                raise IOError(
                    f"Incomplete transfer: expected {expected_bytes} bytes, received {bytes_written}."
                )

            temporary.replace(destination)
            return {
                "split": task.split,
                "basename": task.basename,
                "kind": task.kind,
                "expert": task.expert or "",
                "path": str(destination),
                "status": "downloaded",
                "bytes": bytes_written,
                "error": "",
            }

        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            last_error = f"HTTP error {status}: {exc}"
            retryable = status in (408, 425, 429, 500, 502, 503, 504)
            if not retryable:
                break
        except (requests.RequestException, OSError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"

        if attempt < attempts:
            time.sleep(min(2 ** (attempt - 1), 20))

    if temporary.exists():
        temporary.unlink()

    return {
        "split": task.split,
        "basename": task.basename,
        "kind": task.kind,
        "expert": task.expert or "",
        "path": str(destination),
        "status": "failed",
        "bytes": 0,
        "error": last_error,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a reproducible, resumable subset of MIT-Adobe FiveK."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="Root containing the MITAboveFiveK dataset folder.")
    parser.add_argument("--train", type=int, default=200,
                        help="Number of sources to select from official train (default: 200).")
    parser.add_argument("--val", type=int, default=0,
                        help="Number of sources to select from official validation split.")
    parser.add_argument("--test", type=int, default=0,
                        help="Number of sources to select from official test split.")
    parser.add_argument("--experts", type=parse_experts, default=parse_experts("a,b,c,d,e"),
                        help="Comma-separated experts, e.g. a,b,c,d,e or a,e.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Deterministic subset seed (default: 42).")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent file downloads (default: 4).")
    parser.add_argument("--attempts", type=int, default=5,
                        help="Maximum attempts per file (default: 5).")
    parser.add_argument("--refresh-metadata", action="store_true",
                        help="Re-download the small split JSON metadata files.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-download image files even when non-empty files exist.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Create selection/task manifests and show the plan without image downloads.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    counts = {"train": args.train, "val": args.val, "test": args.test}
    if any(value < 0 for value in counts.values()):
        raise ValueError("Split counts cannot be negative.")
    if not any(counts.values()):
        raise ValueError("At least one of --train, --val, or --test must be greater than zero.")
    if args.workers < 1 or args.attempts < 1:
        raise ValueError("--workers and --attempts must both be at least 1.")

    dataset_dir = args.output_root.resolve() / DATASET_FOLDER_NAME
    dataset_dir.mkdir(parents=True, exist_ok=True)

    print("MIT-Adobe FiveK subset downloader")
    print("Dataset directory:", dataset_dir)
    print("Requested sources:", counts)
    print("Experts:", ", ".join(e.upper() for e in args.experts))
    print("Seed:", args.seed)
    print("Download workers:", args.workers)

    metadata_by_split: dict[str, dict[str, Any]] = {}
    for split, count in counts.items():
        if count:
            metadata_by_split[split] = fetch_split_metadata(
                dataset_dir, split, refresh=args.refresh_metadata
            )

    selected = select_sources(metadata_by_split, counts, args.seed)
    if not selected:
        raise RuntimeError("No sources were selected.")

    selection_path = dataset_dir / "selection_manifest.csv"
    selection_fields = [
        "split", "basename", "dataset_id", "license", "camera_make", "camera_model",
        "category_location", "category_time", "category_light", "category_subject",
    ]
    write_csv(selection_path, selected, selection_fields)
    print(f"\nSelected {len(selected):,} unique source photographs.")
    print("Selection manifest:", selection_path)

    tasks = build_download_tasks(selected, metadata_by_split, dataset_dir, args.experts)
    task_fields = ["split", "basename", "kind", "expert", "url", "path"]
    task_rows = [{
        "split": task.split,
        "basename": task.basename,
        "kind": task.kind,
        "expert": task.expert or "",
        "url": task.url,
        "path": str(task.destination),
    } for task in tasks]
    task_manifest_path = dataset_dir / "download_plan.csv"
    write_csv(task_manifest_path, task_rows, task_fields)

    print(f"Planned image files: {len(tasks):,}")
    print("  DNG originals:", f"{len(selected):,}")
    print("  Expert TIFFs:", f"{len(selected) * len(args.experts):,}")
    print("Download plan:", task_manifest_path)

    if args.dry_run:
        print("\nDry run complete. No image files were downloaded.")
        return 0

    results: list[dict[str, Any]] = []
    print("\nDownloading files (existing non-empty files will be skipped)...")
    try:
        from tqdm import tqdm
        progress = tqdm(total=len(tasks), unit="file")
    except ImportError:
        progress = None

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_task = {
            executor.submit(
                download_one,
                task,
                args.overwrite,
                args.attempts,
                20.0,
                180.0,
            ): task
            for task in tasks
        }
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                result = future.result()
            except Exception as exc:  # defensive: preserve the rest of the batch
                result = {
                    "split": task.split,
                    "basename": task.basename,
                    "kind": task.kind,
                    "expert": task.expert or "",
                    "path": str(task.destination),
                    "status": "failed",
                    "bytes": 0,
                    "error": f"Unexpected {type(exc).__name__}: {exc}",
                }
            results.append(result)
            if progress is not None:
                progress.update(1)
                progress.set_postfix(status=result["status"])
            elif result["status"] == "failed":
                print("FAILED:", task.label, "->", result["error"])

    if progress is not None:
        progress.close()

    results.sort(key=lambda row: (row["split"], row["basename"], row["kind"], row["expert"]))
    result_fields = ["split", "basename", "kind", "expert", "path", "status", "bytes", "error"]
    results_path = dataset_dir / "download_results.csv"
    write_csv(results_path, results, result_fields)

    failures = [row for row in results if row["status"] == "failed"]
    downloaded = sum(row["status"] == "downloaded" for row in results)
    skipped = sum(row["status"] == "skipped_existing" for row in results)

    print("\nDownload summary")
    print("  Newly downloaded:", f"{downloaded:,}")
    print("  Reused existing:", f"{skipped:,}")
    print("  Failed:", f"{len(failures):,}")
    print("  Results:", results_path)

    if failures:
        failures_path = dataset_dir / "download_failures.csv"
        write_csv(failures_path, failures, result_fields)
        print("Failure report:", failures_path)
        print("Rerun the same command after resolving network/server errors; completed files will be skipped.")
        return 1

    # Final existence/size check at the exact paths expected by Notebook03.
    missing = [row["path"] for row in results
               if not Path(row["path"]).is_file() or Path(row["path"]).stat().st_size <= 0]
    if missing:
        print("Inventory verification failed. Missing/empty files:")
        for path in missing[:20]:
            print(" -", path)
        return 1

    print("\nSubset download and file-inventory verification completed.")
    print("Next dataset root for Notebook03:", args.output_root.resolve())
    print("Set FIVEK_DATASET_ROOT to that path, or update DATASET_ROOT accordingly.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Completed files remain on disk; rerun to resume.", file=sys.stderr)
        raise SystemExit(130)
