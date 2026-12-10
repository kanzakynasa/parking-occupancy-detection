"""Download and extract the PKLot Dataset (COCO format) from Kaggle.

Source: https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import requests

KAGGLE_DATASET_PAGE = "https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset"
KAGGLE_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/ammarnassanalhajali/pklot-dataset"


def download_pklot(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "pklot-dataset.zip"

    if not zip_path.exists() or zip_path.stat().st_size < 800_000_000:
        print(f"Downloading PKLot Dataset from {KAGGLE_DATASET_PAGE} ...")
        with requests.get(KAGGLE_DOWNLOAD_URL, stream=True, timeout=60, allow_redirects=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            last_pct = -1
            with open(zip_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = int(downloaded * 100 / total)
                            if pct >= last_pct + 5:
                                print(f"  Progress: {pct:3d}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)")
                                last_pct = pct
        print(f"Download complete: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"Archive already exists: {zip_path}")

    extract_dir = output_dir / "extracted"
    if not (extract_dir / "train").exists():
        print(f"Extracting archive to {extract_dir} ...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        print("Extraction complete.")
    else:
        print(f"Extracted directory already exists: {extract_dir}")

    return extract_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PKLot dataset from Kaggle")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/pklot_raw"),
        help="Target directory for dataset zip and extracted splits",
    )
    args = parser.parse_args()
    download_pklot(args.output_dir)


if __name__ == "__main__":
    main()
