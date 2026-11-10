"""Download and prepare the CC BY 4.0 PlantDoc classification dataset.

This downloads images from the authors' public GitHub repository and extracts
only its train/test image folders. Images and license attribution stay local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"
REPOSITORY = "PlantDoc-Dataset-master"
LICENSE_MARKER = "Creative Commons Attribution 4.0 International"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def prepare_archive(archive_path: Path, destination: Path) -> dict:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Destination is not empty: {destination}. Move it aside before downloading again.")
    extracted = Counter()
    manifest = Counter()
    class_map: dict[str, str] = {}
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        license_name = next((name for name in names if name.endswith(
            "/LICENSE.txt") or name.endswith("/LICENSE")), None)
        if not license_name:
            raise ValueError(
                "Downloaded source does not contain a license file; refusing to extract its images.")
        license_text = archive.read(license_name).decode(
            "utf-8", errors="replace")
        if LICENSE_MARKER.casefold() not in license_text.casefold():
            raise ValueError(
                "PlantDoc upstream license did not match the expected CC BY 4.0 terms.")
        images = []
        for name in names:
            path = PurePosixPath(name)
            parts = path.parts
            if len(parts) >= 4 and parts[0] == REPOSITORY and parts[1] in {"train", "test"} and path.suffix.lower() in IMAGE_EXTENSIONS:
                images.append((name, parts[1], parts[2], path.name))
        if not images:
            raise ValueError(
                "No PlantDoc train/test images were found in the downloaded archive.")
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "train").mkdir(exist_ok=True)
        (destination / "test").mkdir(exist_ok=True)
        for name, split, class_name, filename in images:
            class_slug = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_",
                                "_".join(class_name.strip().split())).strip(". ")
            if not class_slug:
                raise ValueError(
                    f"Invalid empty class name in archive member: {name}")
            # Prefix the original folder name to keep case-only source classes
            # distinct on case-insensitive Windows filesystems.
            safe_class = f"{hashlib.sha256(class_name.encode()).hexdigest()[:8]}_{class_slug}"
            class_map[safe_class] = class_name
            target_dir = destination / split / safe_class
            target_dir.mkdir(parents=True, exist_ok=True)
            # Case-only duplicate source filenames otherwise overwrite one another
            # on default Windows filesystems.
            extension = path.suffix.lower()
            target = target_dir / \
                f"{hashlib.sha256(name.encode()).hexdigest()[:16]}{extension}"
            if target.exists():
                raise FileExistsError(
                    f"Duplicate archive member after normalization: {name}")
            with archive.open(name) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            extracted[split] += 1
            manifest[f"{split}/{class_name}"] += 1
        (destination / "LICENSE.txt").write_text(license_text, encoding="utf-8")
        (destination / "class-map.json").write_text(json.dumps(class_map,
                                                               indent=2, ensure_ascii=False), encoding="utf-8")
        counts = {split: int(value) for split, value in extracted.items()}
        metadata = {
            "dataset": "PlantDoc",
            "source_url": "https://github.com/pratikkayal/PlantDoc-Dataset",
            "download_url": SOURCE_URL,
            "license": "CC BY 4.0",
            "license_file": "LICENSE.txt",
            "attribution": "Singh et al., PlantDoc: A Dataset for Visual Plant Disease Detection, CoDS-COMAD 2020, https://doi.org/10.1145/3371158.3371196",
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "image_counts": counts,
            "class_counts": dict(sorted(manifest.items())),
            "limitations": "Small web-collected field dataset; verify labels and class balance. The repository declares CC BY 4.0, but underlying third-party image rights may need independent review. A held-out test score is not field validation.",
        }
        (destination / "dataset-provenance.json").write_text(json.dumps(metadata,
                                                                        indent=2), encoding="utf-8")
        return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT /
                        "data" / "plant_disease" / "plantdoc")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    archive_path = args.output.parent / ".plantdoc-upstream.zip"
    if archive_path.exists():
        try:
            with zipfile.ZipFile(archive_path) as existing:
                existing.namelist()
        except (OSError, zipfile.BadZipFile):
            archive_path.unlink()
    if not archive_path.exists():
        request = urllib.request.Request(
            SOURCE_URL, headers={"User-Agent": "AgroVision/1.0 dataset-acquisition"})
        print(f"Downloading PlantDoc from {SOURCE_URL}", flush=True)
        with urllib.request.urlopen(request, timeout=120) as response, archive_path.open("wb") as output:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if downloaded // (20 * 1024 * 1024) != (downloaded - len(chunk)) // (20 * 1024 * 1024):
                    suffix = f" / {total:,} bytes" if total else " bytes"
                    print(f"Downloaded {downloaded:,}{suffix}", flush=True)
    result = prepare_archive(archive_path, args.output)
    archive_path.unlink()
    print(json.dumps(result, indent=2))
    print(f"Prepared dataset at: {args.output}")


if __name__ == "__main__":
    main()
