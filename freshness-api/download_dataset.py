"""
Download a large **human-edible fruit / food** fresh vs spoiled image set and lay it out
for ``train.py`` (folders ``dataset/train/{fresh,rotten}`` and ``dataset/validation/...``).

Default source: Hugging Face ``Densu341/Fresh-rotten-fruit`` (~30k images of fruits and
similar foods people eat; labels are fine-grained, e.g. apple fresh vs apple rotten).

Only samples whose label name clearly indicates **fresh** or **rotten/stale/spoiled**
are kept, so the model learns **safe for humans vs not**.

Usage::

    pip install -r requirements.txt
    python download_dataset.py
    python train.py

Optional::

    set HF_DATASET_NAME=OtherOrg/other-dataset
    python download_dataset.py --val-ratio 0.12

Requires network access the first time; images are cached under ``dataset/_hf_cache``.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from PIL import Image

BASE = Path(__file__).resolve().parent
OUT_TRAIN_FRESH = BASE / "dataset" / "train" / "fresh"
OUT_TRAIN_ROTTEN = BASE / "dataset" / "train" / "rotten"
OUT_VAL_FRESH = BASE / "dataset" / "validation" / "fresh"
OUT_VAL_ROTTEN = BASE / "dataset" / "validation" / "rotten"

# Human-food freshness: map label *names* to binary buckets.
ROTTEN_SUBSTR = (
    "rotten",
    "stale",
    "spoiled",
    "spoil",
    "bad",
    "mold",
    "mould",
    "damaged",
    "decay",
    "waste",
    "unfresh",
)
FRESH_SUBSTR = (
    "fresh",
    "good",
    "ripe",
    "normal",
    "fine",
    "healthy",
)


def _label_name(ds: Dataset, idx: int) -> str:
    feat = ds.features.get("label")
    lab = ds[idx]["label"]
    if feat is not None and hasattr(feat, "int2str"):
        return str(feat.int2str(int(lab)))
    if feat is not None and hasattr(feat, "names") and isinstance(lab, int):
        return str(feat.names[lab])
    if isinstance(lab, str):
        return lab
    return str(lab)


def classify_bucket(name: str) -> str | None:
    n = name.lower().replace("_", " ").replace("-", " ")
    if any(s in n for s in ROTTEN_SUBSTR):
        return "rotten"
    if any(s in n for s in FRESH_SUBSTR):
        return "fresh"
    return None


def _ensure_dirs(clean: bool) -> None:
    for p in (
        OUT_TRAIN_FRESH,
        OUT_TRAIN_ROTTEN,
        OUT_VAL_FRESH,
        OUT_VAL_ROTTEN,
    ):
        if clean and p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)


def _save_row(img: Image.Image, path: Path, stem: str) -> None:
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    else:
        img = img.convert("RGB")
    dest = path / f"{stem}.jpg"
    img.save(dest, format="JPEG", quality=92)


def build_split(
    name: str,
    val_ratio: float,
    seed: int,
    max_samples: int | None,
) -> tuple[list[tuple[str, str, Image.Image]], list[tuple[str, str, Image.Image]]]:
    raw: DatasetDict = load_dataset(name, trust_remote_code=False)
    if "train" in raw:
        combined = raw["train"]
    else:
        key = list(raw.keys())[0]
        combined = raw[key]

    rows: list[tuple[str, str, Image.Image]] = []
    n = len(combined)
    for i in range(n):
        try:
            bucket = classify_bucket(_label_name(combined, i))
            if bucket is None:
                continue
            ex = combined[i]
            img = ex["image"]
            if not isinstance(img, Image.Image):
                img = Image.open(img) if hasattr(img, "read") else Image.fromarray(img)
            stem = f"{bucket}_{i:06d}"
            rows.append((stem, bucket, img.convert("RGB")))
        except Exception:  # noqa: BLE001 — skip corrupt rows
            continue

    rng = random.Random(seed)
    rng.shuffle(rows)
    if max_samples is not None and len(rows) > max_samples:
        rows = rows[:max_samples]

    n_val = max(1, int(len(rows) * val_ratio))
    val_set = rows[:n_val]
    train_set = rows[n_val:]
    if len(train_set) < 10:
        raise RuntimeError(
            f"Too few training images after split ({len(train_set)}). "
            "Try lowering --val-ratio or check HF_DATASET_NAME."
        )
    return train_set, val_set


def main() -> None:
    parser = argparse.ArgumentParser(description="Download fruit/human-food fresh vs rotten images.")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction reserved for validation (default 0.1).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap total images (for quick tests). Default: use all mapped samples.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not delete existing images under dataset/train and dataset/validation.",
    )
    args = parser.parse_args()

    ds_name = os.environ.get("HF_DATASET_NAME", "Densu341/Fresh-rotten-fruit")
    print(f"Loading dataset: {ds_name}")
    train_rows, val_rows = build_split(ds_name, args.val_ratio, args.seed, args.max_samples)

    _ensure_dirs(clean=not args.no_clean)

    for stem, bucket, img in train_rows:
        folder = OUT_TRAIN_FRESH if bucket == "fresh" else OUT_TRAIN_ROTTEN
        _save_row(img, folder, stem)
    for stem, bucket, img in val_rows:
        folder = OUT_VAL_FRESH if bucket == "fresh" else OUT_VAL_ROTTEN
        _save_row(img, folder, stem)

    print("Done.")
    print(f"  Train fresh: {len(list(OUT_TRAIN_FRESH.glob('*.jpg')))}")
    print(f"  Train rotten: {len(list(OUT_TRAIN_ROTTEN.glob('*.jpg')))}")
    print(f"  Val fresh: {len(list(OUT_VAL_FRESH.glob('*.jpg')))}")
    print(f"  Val rotten: {len(list(OUT_VAL_ROTTEN.glob('*.jpg')))}")
    print("Next: python train.py")


if __name__ == "__main__":
    main()
