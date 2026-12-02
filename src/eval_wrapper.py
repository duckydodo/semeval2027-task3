"""Local wrapper around external/official_eval/evaluation.py."""

from __future__ import annotations

import json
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
    sub1_preds: list[dict[str, Any]] | None,
    sub2_preds: list[dict[str, Any]] | None,
    gold_dir: Path,
    out_dir: Path,
    eval_script: Path = Path("external/official_eval/evaluation.py"),
) -> dict[str, Any]:
    """Write submission JSONLs (with symmetric dummy fallbacks), zip, and run evaluation.py."""
    if sub1_preds is None and sub2_preds is None:
        raise ValueError("At least one of sub1_preds or sub2_preds must be provided.")

    out_dir.mkdir(parents=True, exist_ok=True)

    if sub1_preds is not None:
        normalized_s1 = []
        for rec in sub1_preds:
            item: dict[str, Any] = {
                "word": str(rec["word"]),
                "sentence_id": str(rec["sentence_id"]),
                "label": [int(x) for x in rec["label"]]
                if isinstance(rec["label"], list)
                else [int(rec["label"])],
            }
            if "period_label" in rec and rec["period_label"] is not None:
                item["period_label"] = str(rec["period_label"])
            normalized_s1.append(item)
    else:
        assert sub2_preds is not None
        normalized_s1 = []
        for rec in sub2_preds:
            item = {
                "word": str(rec["word"]),
                "sentence_id": str(rec["sentence_id"]),
                "label": [0],
            }
            if "period_label" in rec and rec["period_label"] is not None:
                item["period_label"] = str(rec["period_label"])
            normalized_s1.append(item)

    if sub2_preds is not None:
        normalized_s2 = [
            {
                "word": str(rec["word"]),
                "sentence_id": str(rec["sentence_id"]),
                "label": int(rec["label"]),
            }
            for rec in sub2_preds
        ]
    else:
        normalized_s2 = [
            {
                "word": str(rec["word"]),
                "sentence_id": str(rec["sentence_id"]),
                "label": 0,
            }
            for rec in normalized_s1
        ]

    s1_path = out_dir / "SV_subtask1.jsonl"
    s2_path = out_dir / "SV_subtask2.jsonl"
    _write_jsonl(s1_path, normalized_s1)
    _write_jsonl(s2_path, normalized_s2)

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


if __name__ == "__main__":
    from src.data_loader import load_dev_split

    dev_records = load_dev_split(Path("data/raw/dev/SV"))
    dummy_s2 = [
        {"word": r.word, "sentence_id": r.sentence_id, "label": 0}
        for r in dev_records
    ]
    res = evaluate_predictions(
        sub1_preds=None,
        sub2_preds=dummy_s2,
        gold_dir=Path("data/raw/dev"),
        out_dir=Path("data/submissions/sanity_check_s2_only"),
    )
    assert not res.get("errors"), f"Unexpected evaluation errors: {res.get('errors')}"
    print("Self-test PASSED: sub1_preds=None with dummy sub2_preds succeeded.")
