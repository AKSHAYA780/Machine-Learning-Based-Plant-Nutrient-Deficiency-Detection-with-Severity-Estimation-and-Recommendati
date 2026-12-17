# PlantNutriAI

PlantNutriAI detects six visual leaf categories (Healthy, Nitrogen, Phosphorus, Potassium, Iron and Magnesium), estimates visual severity using a rule-based HSV ratio, and provides agronomic recommendations.

## Dataset handling: Kaggle API (no dataset files in Git)

The project downloads the dataset on demand into a cache outside the repository. The default cache is:

- Windows: `%USERPROFILE%\.cache\plantnutriai\`
- macOS/Linux: `~/.cache/plantnutriai/`

Downloaded images, feature caches, trained models and generated outputs are excluded from Git.

### 1. Configure Kaggle

1. Create a Kaggle account and accept the dataset's terms/access requirements.
2. In Kaggle, open Account / Settings and create an API token.
3. Copy `.env.example` to `.env` and set:
   - `KAGGLE_API_TOKEN` (recommended current token), or the legacy pair `KAGGLE_USERNAME` and `KAGGLE_KEY`
   - `KAGGLE_DATASET_SLUG=owner/dataset-slug`

Do not commit `.env`, `kaggle.json`, or API keys. On hosting platforms, add these as environment secrets instead. The app does not ask users to enter Kaggle credentials.

### 2. Install and run

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

The application loads the untracked `.env` file automatically. On deployment, configure the same values as environment secrets, then run:

```bash
python -m scripts.run_pipeline
streamlit run app/streamlit_app.py
```

The pipeline downloads/unzips the Kaggle dataset only when the cache is missing, creates the split, extracts features, compares pipelines using training-only stratified cross-validation, selects the winner, and evaluates it once on the untouched test split.

### 3. Expected dataset layout

The loader supports class folders nested under crop folders, for example:

```text
dataset/
  banana/
    Healthy/
    Nitrogen/
    Phosphorus/
    Potassium/
    Iron/
    Magnesium/
  coffee/
    Healthy/
    Nitrogen/
    Phosphorus/
    Potassium/
    Iron/
    Magnesium/
```

It also supports a dataset containing class folders directly under its root. Class folder names are matched using aliases in `config.yaml`. Unrecognised folders are skipped with warnings. The selected Kaggle dataset must contain labelled leaf images for the six classes; the exact dataset slug and its folder layout must be checked before claiming the full pipeline runs successfully.

### 4. Optional existing dataset folder

Instead of Kaggle, set `PLANTNUTRIAI_RAW_DIR` to a directory that already contains the expected folder structure. This directory is read in place and is not copied into the repository.

### 5. Development commands

```bash
python -m src.data_loader
python -m src.features
python -m src.train
python -m src.evaluate
python -m src.predict --image path/to/leaf.jpg
pytest -v
```

Synthetic data is never generated automatically. For a clearly labelled local smoke test only, run `python -m scripts.make_dummy_data` explicitly.

## Important limitations

- Severity is a visual, rule-based estimate from non-green pixels, not a trained severity model or a laboratory nutrient measurement.
- A leaf image alone cannot confirm a nutrient deficiency. Similar symptoms can have different causes; confirm with soil/tissue testing and local agricultural guidance.
- Model quality depends on the chosen dataset's labels, crop coverage, image quality and independent test data.
