"""Local wrapper around external/official_eval/evaluation.py."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def evaluate_predictions(
    sub1_preds: list[dict[str, Any]],
    sub2_preds: list[dict[str, Any]] | None,
    gold_dir: Path,
    out_dir: Path,
    eval_script: Path = Path("external/official_eval/evaluation.py"),
    fallback_sub2: Path = Path("data/raw/submission_dev_random/SV_subtask2.jsonl"),
) -> dict[str, Any]:
    """Write submission JSONLs, zip them, run official evaluation.py, and return scores."""
    out_dir.mkdir(parents=True, exist_ok=True)

    normalized_s1 = []
    for rec in sub1_preds:
        lbl = rec["label"]
        if not isinstance(lbl, list):
            lbl = [int(lbl)]
        else:
            lbl = [int(x) for x in lbl]
        normalized_s1.append(
            {
                "word": str(rec["word"]),
                "period_label": str(rec["period_label"]),
                "sentence_id": str(rec["sentence_id"]),
                "label": lbl,
            }
        )

    s1_path = out_dir / "SV_subtask1.jsonl"
    _write_jsonl(s1_path, normalized_s1)

    s2_path = out_dir / "SV_subtask2.jsonl"
    if sub2_preds is not None:
        _write_jsonl(s2_path, sub2_preds)
    elif fallback_sub2.exists():
        shutil.copy2(fallback_sub2, s2_path)
    else:
        dummy_s2 = [
            {
                "word": str(rec["word"]),
                "sentence_id": str(rec["sentence_id"]),
                "label": 0,
            }
            for rec in normalized_s1
        ]
        _write_jsonl(s2_path, dummy_s2)

    zip_path = out_dir / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(s1_path, arcname="SV_subtask1.jsonl")
        zf.write(s2_path, arcname="SV_subtask2.jsonl")

    scores_path = out_dir / "scores.json"
    cmd = [
        sys.executable,
        str(eval_script),
        str(zip_path),
        str(gold_dir),
        "-o",
        str(scores_path),
    ]
    subprocess.run(cmd, check=True)

    with scores_path.open("r", encoding="utf-8") as f:
        scores = json.load(f)
    print(json.dumps(scores.get("results", scores), indent=2))
    return scores
