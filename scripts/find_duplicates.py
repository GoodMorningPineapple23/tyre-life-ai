"""Find corrupt, duplicate, near-duplicate and tiny images in one dataset under data/raw/.

Nothing is deleted or moved. The script writes, under data/processed/qa/<dataset>/:
  report.csv   one row per image: class, size, fingerprints, group, flags, suggested action
  review.html  open in a browser to look at every flagged image and decide what to exclude

How near-duplicates are found (perceptual hashing, "dHash"):
  1. Shrink the image to 17x16 pixels in greyscale. Fine detail is gone; only the layout of
     light and dark remains, so resizing or re-compressing a photo barely changes it.
  2. For each row, compare each pixel with its right-hand neighbour: brighter -> 1, else 0.
     That gives 16 x 16 = 256 bits: the image's fingerprint.
  3. The Hamming distance between two fingerprints (how many of the 256 bits differ) measures
     how alike two images look. 0 = practically identical; around 128 = unrelated.
  The common textbook version uses 8x8 = 64 bits. On this data it was too coarse: close-ups of
  dark rubber all share a similar rough layout, so unrelated photos got grouped together.

Choosing the threshold (checked by eye on the Kaggle tyre-quality set):
   0-10 bits   the same photo, re-saved or resized
  30-43 bits   the same tyre shot twice from a slightly different position (still leakage!)
     44+ bits  different tyres
  The default of 43 catches both kinds; it was raised from 40 after the split check found two
  same-tyre pairs at 41-43 bits landing in different splits. Re-check it by
  eye on every new dataset: a threshold is a judgement about the data, not a universal constant.
  Images within --threshold bits of each other are joined into one group (if A~B and B~C,
  then A, B and C are one group, even if A and C are further apart).

The groups matter twice: duplicates inflate accuracy if copies land in both train and test,
and later the split step keeps each group together in one split (our stand-in for "same tyre").

Usage:
    python scripts/find_duplicates.py data/raw/<dataset> [--threshold 43] [--tiny 300]
"""

import argparse
import csv
import hashlib
import html
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
QA_DIR = PROJECT_ROOT / "data" / "processed" / "qa"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train", "valid", "val", "test"}
THUMB_SIZE = 220
HASH_SIZE = 16  # fingerprint is HASH_SIZE x HASH_SIZE bits
N_BITS = HASH_SIZE * HASH_SIZE


def find_images(dataset_dir: Path) -> list[tuple[Path, str]]:
    """Same rule as the exploration notebook: a folder that holds images is a class."""
    found = []
    for f in sorted(dataset_dir.rglob("*")):
        hidden = any(p.startswith(".") for p in f.relative_to(dataset_dir).parts)  # e.g. .complete/
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not hidden:
            label = f.parent.name
            found.append((f, label))
    return found


def dhash(img: Image.Image) -> int:
    small = img.convert("L").resize((HASH_SIZE + 1, HASH_SIZE), Image.Resampling.LANCZOS)
    px = np.asarray(small, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def analyse(path: Path) -> dict:
    data = path.read_bytes()
    row = {"md5": hashlib.md5(data).hexdigest(), "width": "", "height": "", "dhash": None, "corrupt": False}
    try:
        with Image.open(path) as img:
            img.verify()  # checks the file structure; the image can't be used after this
        with Image.open(path) as img:
            row["width"], row["height"] = img.size
            # JPEG "draft" mode decodes at reduced resolution: much faster for 4000px photos,
            # and we only need a 17x16 version anyway.
            img.draft("L", (64, 64))
            img.load()  # forces a full decode, which catches truncated files
            row["dhash"] = dhash(img)
    except Exception as e:  # any failure to read means the file is unusable
        row["corrupt"] = True
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def group_near_duplicates(hashes: list[int | None], threshold: int) -> list[int]:
    """Union-find over all pairs within `threshold` bits. Returns a group id per image."""
    parent = list(range(len(hashes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    valid = [i for i, h in enumerate(hashes) if h is not None]
    # Unpack each hash into an array of bits so numpy can compare one image with all others at once.
    bits = np.array([[(hashes[i] >> k) & 1 for k in range(N_BITS)] for i in valid], dtype=np.uint8)
    for a in range(len(valid)):
        dist = (bits[a + 1:] != bits[a]).sum(axis=1)
        for offset in np.nonzero(dist <= threshold)[0]:
            b = a + 1 + offset
            parent[root(valid[a])] = root(valid[b])
    return [root(i) for i in range(len(hashes))]


def make_thumb(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        with Image.open(src) as img:
            img.draft("RGB", (THUMB_SIZE * 2, THUMB_SIZE * 2))
            img = img.convert("RGB")
            img.thumbnail((THUMB_SIZE, THUMB_SIZE))
            img.save(dst, quality=85)
    except Exception:
        pass  # corrupt images simply get no thumbnail


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--threshold", type=int, default=43, help=f"max differing bits (out of {N_BITS}) for near-duplicates (default 43)")
    parser.add_argument("--tiny", type=int, default=300, help="flag images whose shorter side is below this (default 300)")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    images = find_images(dataset_dir)
    if not images:
        raise SystemExit(f"No images found in {dataset_dir}")
    print(f"Analysing {len(images)} images in {dataset_dir.name} ...")

    rows = []
    for n, (path, label) in enumerate(images, 1):
        row = {"path": str(path.relative_to(RAW_DIR)), "class": label, **analyse(path)}
        rows.append(row)
        if n % 200 == 0:
            print(f"  {n}/{len(images)}")

    # Exact duplicates: identical bytes. Near duplicates: similar fingerprints.
    by_md5 = defaultdict(list)
    for i, r in enumerate(rows):
        by_md5[r["md5"]].append(i)
    group_of = group_near_duplicates([r["dhash"] for r in rows], args.threshold)
    members = defaultdict(list)
    for i, g in enumerate(group_of):
        members[g].append(i)

    # Number the multi-image groups 1, 2, 3... (singletons get no group number).
    group_ids = {}
    for g, idx in sorted(members.items(), key=lambda kv: -len(kv[1])):
        if len(idx) > 1:
            group_ids[g] = len(group_ids) + 1

    for i, r in enumerate(rows):
        flags = []
        g = group_of[i]
        r["group"] = group_ids.get(g, "")
        r["dhash"] = "" if r["dhash"] is None else f"{r['dhash']:0{N_BITS // 4}x}"
        if r["corrupt"]:
            flags.append("corrupt")
        if len(by_md5[r["md5"]]) > 1:
            flags.append("exact_duplicate")
        if r["group"]:
            flags.append("near_duplicate")
            if len({rows[j]["class"] for j in members[g]}) > 1:
                flags.append("conflicting_labels")
        if r["width"] and min(r["width"], r["height"]) < args.tiny:
            flags.append("tiny")
        r["flags"] = " ".join(flags)

    # Suggestions only; the owner makes the final call after looking at review.html.
    for md5, idx in by_md5.items():
        if len(idx) > 1:
            same_class = len({rows[i]["class"] for i in idx}) == 1
            for k, i in enumerate(idx):
                if not same_class:
                    rows[i]["suggested"] = "review: same file, different labels"
                else:
                    rows[i]["suggested"] = "keep" if k == 0 else "exclude: exact copy"
    for r in rows:
        if "suggested" in r:
            continue
        if r["corrupt"]:
            r["suggested"] = "exclude: corrupt"
        elif "conflicting_labels" in r["flags"]:
            r["suggested"] = "review: lookalikes with different labels"
        elif r["flags"]:
            r["suggested"] = "review"
        else:
            r["suggested"] = "keep"

    out_dir = QA_DIR / dataset_dir.name
    thumbs = out_dir / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)

    fields = ["path", "class", "width", "height", "md5", "dhash", "group", "flags", "suggested"]
    with open(out_dir / "report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # ---- review page ----
    def card(i: int) -> str:
        r = rows[i]
        thumb = thumbs / f"{i:05d}.jpg"
        make_thumb(RAW_DIR / r["path"], thumb)
        name = Path(r["path"]).name
        return (f'<figure><a href="{html.escape((RAW_DIR / r["path"]).as_uri())}" target="_blank">'
                f'<img src="thumbs/{thumb.name}" loading="lazy"></a>'
                f'<figcaption><b class="{html.escape(r["class"])}">{html.escape(r["class"])}</b> '
                f'{r["width"]}×{r["height"]}<br><small>{html.escape(name)}</small><br>'
                f'<small>{html.escape(r["suggested"])}</small></figcaption></figure>')

    sections = []
    corrupt = [i for i, r in enumerate(rows) if r["corrupt"]]
    if corrupt:
        sections.append(("Corrupt files", [corrupt]))
    groups = sorted((idx for g, idx in members.items() if len(idx) > 1), key=len, reverse=True)
    conflicting = [idx for idx in groups if len({rows[i]["class"] for i in idx}) > 1]
    same_label = [idx for idx in groups if len({rows[i]["class"] for i in idx}) == 1]
    if conflicting:
        sections.append(("Lookalike groups with DIFFERENT labels (check these first)", conflicting))
    if same_label:
        sections.append(("Duplicate / lookalike groups, same label", same_label))
    tiny = [i for i, r in enumerate(rows) if "tiny" in r["flags"]]
    if tiny:
        sections.append((f"Tiny images (shorter side under {args.tiny}px)", [tiny]))

    body = []
    for title, blocks in sections:
        n_imgs = sum(len(b) for b in blocks)
        body.append(f"<h2>{html.escape(title)} <small>({len(blocks)} group(s), {n_imgs} images)</small></h2>")
        for b in blocks:
            body.append('<div class="group">' + "".join(card(i) for i in b) + "</div>")

    counts = defaultdict(int)
    for r in rows:
        for fl in r["flags"].split():
            counts[fl] += 1
    summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "nothing flagged"

    page = f"""<!doctype html><meta charset="utf-8"><title>QA: {html.escape(dataset_dir.name)}</title>
<style>
 body{{font:14px system-ui,sans-serif;margin:24px;max-width:1400px}}
 .group{{display:flex;flex-wrap:wrap;gap:8px;padding:10px;margin:10px 0;border:1px solid #ccc;border-radius:8px}}
 figure{{margin:0;width:{THUMB_SIZE}px}} img{{max-width:{THUMB_SIZE}px;max-height:{THUMB_SIZE}px;display:block}}
 figcaption{{font-size:12px;margin-top:4px;word-break:break-all}}
 .defective,.bald,.cracked{{color:#b00}} .good{{color:#070}} .worn{{color:#a60}}
</style>
<h1>Data QA: {html.escape(dataset_dir.name)}</h1>
<p>{len(rows)} images. Flags: {html.escape(summary)}. Near-duplicate threshold: {args.threshold} bits.
Click a thumbnail to open the full image. Decisions go in <code>data/exclude.csv</code>, not here.</p>
{''.join(body)}"""
    (out_dir / "review.html").write_text(page)

    print(f"\nFlags: {summary}")
    print(f"Multi-image groups: {len(groups)} ({len(conflicting)} with conflicting labels)")
    print(f"Report: {(out_dir / 'report.csv').relative_to(PROJECT_ROOT)}")
    print(f"Review: open {(out_dir / 'review.html').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
