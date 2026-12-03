"""Unified data loader for SemEval-2027 Task 3 Dev and Synthetic datasets."""

from __future__ import annotations

import ast
import json
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _norm_stem(s: str) -> str:
    return s.lower().replace("ä", "a").replace("ö", "o").replace("å", "a")


def validate_and_repair_span(
    text: str, word: str, start: int, end: int
) -> tuple[int, int, bool]:
    """Validate (start, end) against word; repair via regex word-boundary search if corrupted."""
    pref = min(3, len(word))
    w_norm = _norm_stem(word)
    if 0 <= start < end <= len(text):
        span = text[start:end]
        if span == span.strip() and any(ch.isalnum() for ch in span):
            s_norm = _norm_stem(span)
            if s_norm.startswith(w_norm[:pref]) or (
                len(w_norm) >= 2 and s_norm.startswith(w_norm[0]) and w_norm[-1] in s_norm
            ):
                return start, end, False

    tokens = list(re.finditer(r"\w+", text, flags=re.UNICODE))
    exact = [m for m in tokens if _norm_stem(m.group(0)) == w_norm]
    candidates = exact or [
        m for m in tokens if _norm_stem(m.group(0)).startswith(w_norm[:pref])
    ]
    if candidates:
        best = min(candidates, key=lambda m: abs(m.start() - start))
        return best.start(), best.end(), True
    return max(0, min(start, len(text))), max(0, min(end, len(text))), False


@dataclass
class UsageRecord:
    """Normalized usage record across Dev and Synthetic splits."""

    word: str
    sentence_id: str
    text: str
    pos: str | None
    period_label: str
    start: int
    end: int
    year: int | None
    definition: str | None = None
    gold_s1: list[int] | None = None
    gold_s2: int | None = None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _parse_int_list(val: Any) -> list[int] | None:
    if val is None:
        return None
    if isinstance(val, list):
        return [int(x) for x in val]
    if isinstance(val, str):
        parsed = ast.literal_eval(val)
        if isinstance(parsed, list):
            return [int(x) for x in parsed]
        return [int(parsed)]
    return [int(val)]


def _parse_optional_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(val)


def _bin_year_20(year: int) -> str:
    start_yr = (year // 20) * 20
    return f"{start_yr}-{start_yr + 19}"


def load_dev_split(split_dir: Path) -> list[UsageRecord]:
    """Load and normalize a Dev split directory (e.g. data/raw/dev/SV)."""
    usages_path = split_dir / "usages.jsonl"
    if not usages_path.exists():
        raise FileNotFoundError(f"Missing usages.jsonl in {split_dir}")

    defs_by_word: dict[str, str] = {}
    defs_path = split_dir / "definitions.jsonl"
    if defs_path.exists():
        for rec in _read_jsonl(defs_path):
            defs_by_word[str(rec["word"])] = str(rec["definition"])

    s1_by_key: dict[tuple[str, str], list[int]] = {}
    s1_path = split_dir / "subtask1.jsonl"
    if s1_path.exists():
        for rec in _read_jsonl(s1_path):
            key = (str(rec["word"]), str(rec["sentence_id"]))
            parsed = _parse_int_list(rec.get("label"))
            if parsed is not None:
                s1_by_key[key] = parsed

    s2_by_key: dict[tuple[str, str], int] = {}
    s2_path = split_dir / "subtask2.jsonl"
    if s2_path.exists():
        for rec in _read_jsonl(s2_path):
            key = (str(rec["word"]), str(rec["sentence_id"]))
            parsed = _parse_optional_int(rec.get("label"))
            if parsed is not None:
                s2_by_key[key] = parsed

    records: list[UsageRecord] = []
    for rec in _read_jsonl(usages_path):
        word = str(rec["word"])
        sent_id = str(rec["sentence_id"])
        text = str(rec["text"])
        start, end, repaired = validate_and_repair_span(
            text, word, int(rec["start"]), int(rec["end"])
        )
        if repaired:
            logger.warning(
                "Repaired span for %s (%s): (%s, %s) -> (%s, %s) [%r]",
                sent_id,
                word,
                rec["start"],
                rec["end"],
                start,
                end,
                text[start:end],
            )
        key = (word, sent_id)
        records.append(
            UsageRecord(
                word=word,
                sentence_id=sent_id,
                text=text,
                pos=str(rec["pos"]) if rec.get("pos") is not None else None,
                period_label=str(rec["period_label"]),
                start=start,
                end=end,
                year=_parse_optional_int(rec.get("year")),
                definition=defs_by_word.get(word),
                gold_s1=s1_by_key.get(key),
                gold_s2=s2_by_key.get(key),
            )
        )
    return records


def load_synthetic_lemmas(
    meta_dir: Path,
    sent_dir: Path,
    max_lemmas: int | None = None,
    seed: int = 42,
) -> list[UsageRecord]:
    """Load English synthetic lemmas, binning years into 20-year periods."""
    rng = random.Random(seed)
    sent_files = sorted(sent_dir.rglob("*.jsonl"))
    if max_lemmas is not None:
        sent_files = sent_files[:max_lemmas]

    records: list[UsageRecord] = []
    for sent_path in sent_files:
        rel = sent_path.relative_to(sent_dir)
        meta_path = meta_dir / rel.with_suffix(".json")
        meta: dict[str, Any] = {}
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)

        raw_sents = _read_jsonl(sent_path)
        if not raw_sents:
            continue

        sense_ids = sorted({str(r["sense_id"]) for r in raw_sents})
        sense_to_int = {sid: idx for idx, sid in enumerate(sense_ids)}
        target_sense = rng.choice(sense_ids)

        for idx, r in enumerate(raw_sents):
            lemma = str(r["lemma"])
            sid = str(r["sense_id"])
            year = int(r["year"])
            _sense_meta = meta.get(sid, {})
            records.append(
                UsageRecord(
                    word=lemma,
                    sentence_id=f"{lemma}_{idx}",
                    text=str(r["text"]),
                    pos=str(r["pos"]) if r.get("pos") is not None else None,
                    period_label=_bin_year_20(year),
                    start=int(r["start"]),
                    end=int(r["end"]),
                    year=year,
                    definition=None,
                    gold_s1=[sense_to_int[sid]],
                    gold_s2=1 if sid == target_sense else 0,
                )
            )
    return records


if __name__ == "__main__":
    dev_records = load_dev_split(Path("data/raw/dev/SV"))
    assert len(dev_records) == 1983, f"Expected 1983 dev records, got {len(dev_records)}"
    for rec in dev_records[:50]:
        span = rec.text[rec.start : rec.end]
        assert len(span) > 0, f"Empty span for {rec.word} {rec.sentence_id}"
        assert isinstance(rec.gold_s1, list) and all(isinstance(x, int) for x in rec.gold_s1)
        assert rec.gold_s2 in (0, 1)

    syn_records = load_synthetic_lemmas(
        Path("data/raw/metadata"),
        Path("data/raw/sentences/generated_sentences"),
        max_lemmas=5,
    )
    assert len(syn_records) > 0, "Expected synthetic records"
    for rec in syn_records[:50]:
        span = rec.text[rec.start : rec.end]
        assert len(span) > 0, f"Empty span for synthetic {rec.word} {rec.sentence_id}"
        assert isinstance(rec.gold_s1, list) and len(rec.gold_s1) == 1
        assert rec.gold_s2 in (0, 1)

    print(
        f"Self-test PASSED: dev/SV={len(dev_records):,} records, "
        f"synthetic(5 lemmas)={len(syn_records):,} records."
    )
