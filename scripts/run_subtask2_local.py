#!/usr/bin/env python3
"""Local CPU sweep runner for Subtask 2 using cached .npy score arrays."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from src.data_loader import load_dev_split
from src.subtask2_matcher import evaluate_subtask2_sweep


def main() -> int:
    data_dir = Path("data/raw/dev/SV")
    emb_dir = Path("embeddings")
    records = load_dev_split(data_dir)

    score_dict: dict[str, np.ndarray] = {}
    for npy_path in sorted(emb_dir.glob("dev_sv_s2_*.npy")):
        name = npy_path.stem.removeprefix("dev_sv_s2_")
        arr = np.load(npy_path)
        if len(arr) == len(records):
            score_dict[name] = arr

    if not score_dict:
        print("No cached Subtask 2 score arrays found in embeddings/dev_sv_s2_*.npy.")
        return 0

    results = evaluate_subtask2_sweep(records, score_dict, gold_dir=Path("data/raw/dev"))
    best = max(results, key=lambda x: x["macro_f1"])
    out_path = Path("data/submissions/best_subtask2/SV_subtask2.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in best["preds"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved best Subtask 2 predictions ({best['model']} / {best['rule']}) -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
