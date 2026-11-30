#!/usr/bin/env python3
"""Schema-agnostic Exploratory Data Analysis (EDA) script for SemEval-2027 Task 3."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_EXTENSIONS = {".tsv", ".csv", ".json", ".jsonl", ".txt"}
DIST_KEYWORDS = (
    "period",
    "time",
    "year",
    "decade",
    "slice",
    "lang",
    "target",
    "lemma",
    "word",
    "label",
    "sense",
    "cluster",
)
VOCAB_KEYWORDS = ("target", "lemma", "word")


def truncate(val: Any, max_len: int = 60) -> str:
    """Return a single-line string representation truncated to max_len characters."""
    text = str(val).replace("\n", "\\n").replace("\r", "\\r")
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def discover_files(data_dir: Path) -> list[Path]:
    """Recursively find supported data files under data_dir, ignoring .gitkeep."""
    if not data_dir.exists():
        return []
    files = [
        p
        for p in sorted(data_dir.rglob("*"))
        if p.is_file()
        and p.name != ".gitkeep"
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def summarize_dataframe(df: pd.DataFrame, max_uniques: int) -> None:
    """Print row/column counts, per-column stats, distributions, and vocabulary info."""
    n_rows, n_cols = df.shape
    print(f"  Shape: {n_rows:,} rows x {n_cols:,} columns")

    if n_cols == 0:
        return

    print("  Columns:")
    for col in df.columns:
        series = df[col]
        null_pct = (series.isna().mean() * 100.0) if n_rows > 0 else 0.0
        nunique = int(series.nunique(dropna=True))
        non_null = series.dropna()
        sample = truncate(non_null.iloc[0]) if len(non_null) > 0 else "<all-null>"
        print(
            f"    - {col} | dtype={series.dtype} | null={null_pct:.1f}% "
            f"| nunique={nunique:,} | sample={sample!r}"
        )

    for col in df.columns:
        col_lower = str(col).lower()
        if not any(kw in col_lower for kw in DIST_KEYWORDS):
            continue

        series = df[col].dropna()
        nunique = int(series.nunique())
        if 1 < nunique <= max_uniques:
            print(f"  Distribution for '{col}' (nunique={nunique}):")
            counts = series.value_counts()
            total = len(series)
            for val, cnt in counts.items():
                pct = (cnt / total) * 100.0 if total > 0 else 0.0
                print(f"    {truncate(val, 40)}: {cnt:,} ({pct:.1f}%)")
        elif nunique > max_uniques and any(kw in col_lower for kw in VOCAB_KEYWORDS):
            print(f"  Vocabulary for '{col}': {nunique:,} unique items")
            top5 = series.value_counts().head(5)
            for val, cnt in top5.items():
                print(f"    {truncate(val, 40)}: {cnt:,}")


def summarize_dict_json(data: dict[str, Any]) -> None:
    """Print top-level keys and types/lengths of values for dictionary-rooted JSON."""
    print(f"  JSON Object (dict) with {len(data):,} top-level keys:")
    for key, val in data.items():
        val_type = type(val).__name__
        if isinstance(val, (list, dict, str, tuple, set)):
            print(f"    - {key!r}: {val_type} (len={len(val):,})")
        else:
            print(f"    - {key!r}: {val_type} (value={truncate(val)!r})")


def inspect_file(path: Path, data_dir: Path, max_uniques: int) -> None:
    """Safely parse and print EDA summary for a single file."""
    rel_path = path.relative_to(data_dir)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"\n=== {rel_path} ({size_mb:.3f} MB) ===")

    ext = path.suffix.lower()
    try:
        if ext == ".tsv":
            df = pd.read_csv(path, sep="\t", encoding="utf-8")
            summarize_dataframe(df, max_uniques)
        elif ext == ".csv":
            df = pd.read_csv(path, encoding="utf-8")
            summarize_dataframe(df, max_uniques)
        elif ext == ".jsonl":
            df = pd.read_json(path, lines=True, encoding="utf-8")
            summarize_dataframe(df, max_uniques)
        elif ext == ".json":
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                summarize_dict_json(data)
            elif isinstance(data, list):
                df = pd.DataFrame(data)
                summarize_dataframe(df, max_uniques)
            else:
                print(f"  JSON scalar ({type(data).__name__}): {truncate(data)!r}")
        elif ext == ".txt":
            df = pd.read_csv(path, sep="\t", encoding="utf-8", header=None)
            if df.shape[1] == 1:
                df.columns = ["line"]
            summarize_dataframe(df, max_uniques)
    except Exception as exc:
        print(f"  [ERROR] Failed to parse {rel_path}: {type(exc).__name__}: {exc}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Schema-agnostic EDA tool for SemEval-2027 Task 3 datasets."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Root directory containing dataset files (default: data/raw).",
    )
    parser.add_argument(
        "--max-uniques",
        type=int,
        default=15,
        help="Max unique values to print full distribution (default: 15).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir: Path = args.data_dir

    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return 0

    files = discover_files(data_dir)
    if not files:
        print(f"No supported dataset files found under {data_dir}.")
        return 0

    print(f"Discovered {len(files)} file(s) under {data_dir}:")
    for file_path in files:
        inspect_file(file_path, data_dir, args.max_uniques)

    return 0


if __name__ == "__main__":
    sys.exit(main())
