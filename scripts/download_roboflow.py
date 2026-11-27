"""Download a classification dataset from Roboflow Universe into data/raw/.

Where to find the arguments: open the dataset on universe.roboflow.com. Its URL looks like
    https://universe.roboflow.com/<workspace>/<project>/dataset/<version>
so for example --workspace some-user --project tyre-quality --version 2.

The "folder" format saves images as  train/<class>/*.jpg, valid/<class>/*.jpg, test/<class>/*.jpg.
That layout is what PyTorch's ImageFolder and our notebook expect. It only exists for
*classification* datasets; object-detection datasets (boxes around tyres) can't be exported
this way, so pick datasets whose type says "Classification".

Usage:
    python scripts/download_roboflow.py --workspace <ws> --project <proj> --version <n>
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--format", default="folder", help="Roboflow export format (default: folder)")
    args = parser.parse_args()

    # The key is read from .env so it never appears in code or in git history.
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise SystemExit("ROBOFLOW_API_KEY is missing. Copy .env.example to .env and paste your key.")

    # One subfolder per source dataset, so we can later map each source's labels onto ours.
    out_dir = RAW_DIR / f"{args.workspace}__{args.project}__v{args.version}"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists. Delete it first if you want to re-download.")

    rf = Roboflow(api_key=api_key)
    version = rf.workspace(args.workspace).project(args.project).version(args.version)
    version.download(args.format, location=str(out_dir))
    print(f"\nSaved to {out_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
