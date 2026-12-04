# Tyre Life AI — project context

A web app that looks at a photo of a tyre and estimates its condition and remaining life.
This is a portfolio project: the owner must be able to explain every file and decision in an interview.

## Versions
- **V1 (current):** image classifier with 4 classes: `good`, `worn`, `bald`, `cracked`.
  Trained on merged public datasets (Roboflow first, then Kaggle). The class is mapped to a
  rule-based life estimate (see below).
- **V2 (later):** regression model that predicts tread depth in mm, trained on the owner's own
  photos measured with a tread depth gauge. Remaining km = f(depth, monthly driving).

## Stack
- **Training:** Python 3.12, PyTorch + `timm` (EfficientNet-B0 / ResNet-50, transfer learning).
  Runs locally on an M4 MacBook Air via the `mps` device, or on Colab/Kaggle for bigger runs.
- **Export:** ONNX (CPU inference, no PyTorch needed at serve time).
- **Backend:** FastAPI, main endpoint `POST /predict` → `condition`, `confidence`,
  `estimated_life`, `warnings`. Rejects non-images, large files and low-confidence predictions.
- **Frontend:** Next.js + Tailwind, mobile-first. Three screens: upload/capture, result, about.
- **Deploy:** backend on Hugging Face Spaces or Render, frontend on Vercel. No Node server.

## Layout
```
data/raw/        downloaded datasets, one subfolder per source (gitignored)
data/processed/  merged, cleaned, split data (gitignored)
notebooks/       exploration and experiments
scripts/         one-off utilities (e.g. dataset download)
training/        dataset.py, train.py, evaluate.py
models/          exported models (gitignored; use Git LFS or Hugging Face)
backend/         FastAPI app
frontend/        Next.js app
```

## Rules that matter
- **Split by tyre, not by image** (70/15/15). Photos of the same tyre must never be in both
  train and test, or the test accuracy is meaningless (data leakage).
- Preprocessing at inference must match training exactly.
- Always report a confusion matrix, not just accuracy. `bald` predicted as `good` is the
  dangerous error.
- Check Grad-CAM heatmaps to make sure the model looks at the tread, not the background.
- Credit every dataset and its license in the README.
- Secrets live in `.env` (gitignored). Never print or commit API keys.

## Life estimate rules (V1)
| Class   | Approx. tread | Message |
|---------|---------------|---------|
| good    | 5 mm+         | Plenty of life left |
| worn    | 3–5 mm        | Plan to replace within months |
| bald    | < 3 mm        | Replace soon (1.6 mm is the UK/EU legal minimum) |
| cracked | any           | Have it inspected; cracks are a safety issue regardless of tread |
Optional DOT date code input: tyres older than ~6 years should be replaced regardless of tread.

## How to work with the owner
- Explain the concept before writing the code for it.
- Small, specific tasks; one working step per commit.
- The owner writes some core pieces (e.g. the training loop) themselves; Claude reviews.
- Keep code simple and commented where the *why* isn't obvious.

## Commands
```bash
source .venv/bin/activate          # activate the Python environment
pip install -r requirements.txt    # install dependencies
python scripts/download_kaggle.py <owner>/<dataset>
python scripts/download_roboflow.py --workspace <ws> --project <proj> --version <n>
python scripts/find_duplicates.py data/raw/<dataset>   # QA report + review.html per dataset
python scripts/make_splits.py      # writes data/splits.csv from QA reports + data/exclude.csv
jupyter lab                        # open notebooks
```

## Data pipeline
- `data/raw/` is never edited by hand. Exclusions go in `data/exclude.csv` with a reason.
- `data/splits.csv` (committed) is the single source of truth for which image is in which split.
  Regenerate it after any change to the QA reports or `data/exclude.csv`.
- Known shortcuts in the Kaggle tyre-quality set: image shape (tall→good), low resolution
  (→defective), dirt (→defective). Resize + crop (never squash), use colour augmentation, and
  check them in evaluation.
