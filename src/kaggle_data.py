"""Download and cache a Kaggle dataset outside the Git repository."""
from __future__ import annotations
import os
import re
from pathlib import Path

def dataset_cache_dir(slug: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "__", slug.strip())
    home = Path(os.environ.get("PLANTNUTRIAI_DATA_HOME", Path.home() / ".cache" / "plantnutriai"))
    return home / safe

def fetch_kaggle_dataset(slug: str) -> Path:
    """Fetch a Kaggle dataset using credentials supplied through environment variables."""
    if "/" not in slug or not all(slug.split("/", 1)):
        raise ValueError("KAGGLE_DATASET_SLUG must use Kaggle format owner/dataset-slug.")
    destination = dataset_cache_dir(slug)
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".kaggle_download_complete"
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    if marker.is_file() and any(p.suffix.lower() in extensions for p in destination.rglob("*")):
        return destination
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise RuntimeError("Kaggle package missing. Install dependencies from requirements.txt.") from exc
    try:
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(slug, path=str(destination), unzip=True, quiet=False)
    except Exception as exc:
        raise RuntimeError(
            "Kaggle download failed. Verify KAGGLE_DATASET_SLUG, KAGGLE_API_TOKEN "
            "(or legacy KAGGLE_USERNAME/KAGGLE_KEY), internet access and dataset permissions. Original error: " + str(exc)
        ) from exc
    marker.write_text(slug + "\\n", encoding="utf-8")
    return destination
