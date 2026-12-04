"""Split the cleaned images into train / validation / test sets and write data/splits.csv.

Why three sets:
  train       the model learns from these.
  validation  checked during development to choose settings (learning rate, epochs, model).
              Because we make decisions based on it, the model indirectly "fits" it a little.
  test        touched ONCE at the end to report the final score. It must stay unseen by every
              decision, or the reported score is optimistic.

Two rules this script enforces:
  1. Group-aware: images in the same duplicate group (same photo re-saved, or the same tyre shot
     twice; see find_duplicates.py) always go to the SAME split. Otherwise the model could be
     tested on a near-copy of a training image and look better than it really is (leakage).
  2. Stratified: each split keeps roughly the same class mix as the whole dataset, so e.g. the
     test set can't end up 70% "good" by chance.

Inputs : data/processed/qa/<dataset>/report.csv (from find_duplicates.py) for every dataset,
         and data/exclude.csv (images left out, with reasons).
Output : data/splits.csv with columns path, class, group, split. It's small and committed to git,
         so anyone can reproduce exactly which image was in which split.

Usage:
    python scripts/make_splits.py [--seed 42] [--val 0.15] [--test 0.15]
"""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QA_DIR = PROJECT_ROOT / "data" / "processed" / "qa"
EXCLUDE_CSV = PROJECT_ROOT / "data" / "exclude.csv"
SPLITS_CSV = PROJECT_ROOT / "data" / "splits.csv"


def read_csv_skipping_comments(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42, help="random seed, so the split is reproducible")
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    args = parser.parse_args()

    reports = sorted(QA_DIR.glob("*/report.csv"))
    if not reports:
        raise SystemExit("No QA reports found. Run scripts/find_duplicates.py on each dataset first.")

    excluded = {r["path"] for r in read_csv_skipping_comments(EXCLUDE_CSV)} if EXCLUDE_CSV.exists() else set()

    # Build "units": a duplicate group, or a single image that has no group.
    # Group numbers restart at 1 in every report, so prefix them with the dataset name.
    units = defaultdict(list)  # unit id -> list of (path, class)
    n_excluded = 0
    for report in reports:
        dataset = report.parent.name
        for row in read_csv_skipping_comments(report):
            if row["path"] in excluded:
                n_excluded += 1
                continue
            unit = f"{dataset}#g{row['group']}" if row["group"] else row["path"]
            units[unit].append((row["path"], row["class"]))

    # Stratify by class: split each class's units separately, then combine.
    units_by_class = defaultdict(list)
    for unit, members in units.items():
        classes = {c for _, c in members}
        if len(classes) > 1:
            raise SystemExit(f"Group {unit} mixes labels {classes}; resolve it in data/exclude.csv first.")
        units_by_class[classes.pop()].append(unit)

    rng = random.Random(args.seed)
    split_of = {}
    for cls in sorted(units_by_class):
        cls_units = sorted(units_by_class[cls])  # sort first so the shuffle is reproducible
        rng.shuffle(cls_units)
        total = sum(len(units[u]) for u in cls_units)
        targets = {"test": args.test * total, "val": args.val * total}
        filled = {"test": 0, "val": 0}
        # Fill test, then val, up to their targets; everything left is train. A whole group
        # moves together, so sizes land close to (not exactly on) the targets.
        for u in cls_units:
            size = len(units[u])
            for split in ("test", "val"):
                if filled[split] + size <= targets[split] + 0.5:
                    split_of[u] = split
                    filled[split] += size
                    break
            else:
                split_of[u] = "train"

    rows = []
    for unit, members in units.items():
        group = unit if "#g" in unit else ""
        for path, cls in members:
            rows.append({"path": path, "class": cls, "group": group, "split": split_of[unit]})
    rows.sort(key=lambda r: r["path"])

    # Sanity checks: these must hold, or the split is broken.
    splits_per_group = defaultdict(set)
    for r in rows:
        if r["group"]:
            splits_per_group[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in splits_per_group.values()), "a group was split across sets"
    assert not excluded & {r["path"] for r in rows}, "an excluded image slipped through"

    with open(SPLITS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "group", "split"])
        w.writeheader()
        w.writerows(rows)

    # Summary table.
    counts = Counter((r["split"], r["class"]) for r in rows)
    classes = sorted({r["class"] for r in rows})
    print(f"{len(rows)} images ({n_excluded} excluded), {len(splits_per_group)} groups kept whole, seed {args.seed}\n")
    print(f"{'split':<7}" + "".join(f"{c:>12}" for c in classes) + f"{'total':>8}{'share':>8}")
    for split in ("train", "val", "test"):
        n = [counts[(split, c)] for c in classes]
        mix = "  ".join(f"{c} {100 * k / max(sum(n), 1):.0f}%" for c, k in zip(classes, n))
        print(f"{split:<7}" + "".join(f"{k:>12}" for k in n) + f"{sum(n):>8}{100 * sum(n) / len(rows):>7.1f}%   ({mix})")
    print(f"\nWrote {SPLITS_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
