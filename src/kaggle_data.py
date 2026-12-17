"""Download and cache a Kaggle dataset outside the Git repository."""
from __future__ import annotations
import os
import re
from pathlib import Path

def dataset_cache_dir(slug: str, dataset_key: str | None = None) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "__", (dataset_key or slug).strip())
    home = Path(os.environ.get("PLANTNUTRIAI_DATA_HOME", Path.home() / ".cache" / "plantnutriai"))
    return home / safe

def fetch_kaggle_dataset(slug: str, dataset_key: str | None = None) -> Path:
    """Fetch a Kaggle dataset using credentials supplied through environment variables."""
    if "/" not in slug or not all(slug.split("/", 1)):
        raise ValueError("KAGGLE_DATASET_SLUG must use Kaggle format owner/dataset-slug.")
    destination = dataset_cache_dir(slug, dataset_key)
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".kaggle_download_complete"
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    if marker.is_file() and any(p.suffix.lower() in extensions for p in destination.rglob("*")):
        return destination
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("KaggleHub package missing. Install dependencies from requirements.txt.") from exc
    try:
        cache_home = os.environ.get("PLANTNUTRIAI_DATA_HOME")
        if cache_home:
            os.environ["KAGGLEHUB_CACHE"] = str(Path(cache_home).expanduser() / "kagglehub")
        downloaded = Path(kagglehub.dataset_download(slug))
        if downloaded.resolve() != destination.resolve():
            return downloaded
    except Exception as exc:
        raise RuntimeError(
            "Kaggle download failed. Verify KAGGLE_DATASET_SLUG, KAGGLE_API_TOKEN "
            "(or legacy KAGGLE_USERNAME/KAGGLE_KEY), internet access and dataset permissions. Original error: " + str(exc)
        ) from exc
    marker.write_text(slug + "\n", encoding="utf-8")
    return destination


def fetch_configured_datasets(cfg: dict) -> list[tuple[str, str, Path]]:
    """Download each enabled Kaggle dataset to an external per-dataset cache."""
    import re

    configured = cfg.get("datasets") or {}
    selected: list[tuple[str, str, Path]] = []
    for key, item in configured.items():
        if not isinstance(item, dict) or not item.get("enabled", False):
            continue
        url = item.get("url")
        if not url:
            continue
        match = re.search(r"kaggle\.com/(?:datasets/)?([^/]+/[^/?#]+)", str(url))
        if not match:
            raise ValueError(f"Invalid Kaggle dataset URL for '{key}': {url}")
        slug = match.group(1).rstrip("/")
        root = fetch_kaggle_dataset(slug, dataset_key=str(key))
        selected.append((str(key), str(item.get("crop") or ""), root))
    if not selected:
        raise RuntimeError("No enabled Kaggle datasets are configured. Add at least one valid datasets.<name>.url.")
    return selected
