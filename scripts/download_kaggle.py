"""Download a dataset from Kaggle into data/raw/.

Where to find the argument: open the dataset on kaggle.com. Its URL looks like
    https://www.kaggle.com/datasets/<owner>/<dataset-name>
and the handle is "<owner>/<dataset-name>".

Kaggle datasets don't share one folder layout. Some have train/valid/test folders, others just
one folder per class. The exploration notebook handles both, and the merge step later maps every
source onto our own classes and does its own split.

Usage:
    python scripts/download_kaggle.py <owner>/<dataset-name>
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("handle", help='Kaggle dataset handle, e.g. "owner/dataset-name"')
    args = parser.parse_args()

    owner, _, name = args.handle.partition("/")
    if not owner or not name:
        raise SystemExit('The handle must look like "owner/dataset-name".')

    # kagglehub reads KAGGLE_USERNAME and KAGGLE_KEY from the environment, so load .env first.
    # Import kagglehub only after that, so it's guaranteed to see the credentials.
    load_dotenv(PROJECT_ROOT / ".env")
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        if not os.getenv(var) or os.getenv(var, "").startswith("your_"):
            raise SystemExit(f"{var} is missing. Copy .env.example to .env and fill in your Kaggle details.")
    import kagglehub

    # One subfolder per source dataset, so we can later map each source's labels onto ours.
    out_dir = RAW_DIR / f"kaggle__{owner}__{name}"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists. Delete it first if you want to re-download.")

    path = kagglehub.dataset_download(args.handle, output_dir=str(out_dir))
    print(f"\nSaved to {Path(path).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
