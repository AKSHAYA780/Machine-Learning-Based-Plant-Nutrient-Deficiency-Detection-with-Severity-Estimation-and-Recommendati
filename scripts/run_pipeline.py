"""Run the complete real-data training pipeline."""
from __future__ import annotations

from src.common import load_config
from src.data_loader import prepare_dataset
from src.features import extract_all
from src.train import run_training
from src.evaluate import evaluate


def main() -> None:
    cfg = load_config()
    print("Step 1/4: Fetch dataset and create train/test split")
    prepare_dataset(cfg, allow_dummy=False)
    print("Step 2/4: Extract image features")
    extract_all(cfg)
    print("Step 3/4: Train and select model using training-only cross-validation")
    run_training(cfg)
    print("Step 4/4: Evaluate the selected model once on the held-out test split")
    evaluate(cfg)
    print("Pipeline complete. Launch the dashboard with: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
