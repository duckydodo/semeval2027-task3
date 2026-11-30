#!/usr/bin/env python3
"""Comprehensive schema and distribution audit for all datasets under data/raw/."""

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def truncate(val: Any, max_len: int = 80) -> str:
    s = str(val).replace("\n", "\\n")
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def print_sample_schema(name: str, records: list[dict[str, Any]]) -> None:
    print(f"\n--- {name} (n={len(records):,}) ---")
    if not records:
        print("  <empty>")
        return
    all_keys = list(dict.fromkeys(k for r in records[:100] for k in r.keys()))
    print(f"  Keys: {all_keys}")
    sample = {k: truncate(v) for k, v in records[0].items()}
    print(f"  Sample[0]: {sample}")


def get_field(rec: dict[str, Any], *candidates: str) -> Any:
    for c in candidates:
        if c in rec:
            return rec[c]
    return None


def summarize_usages(name: str, records: list[dict[str, Any]]) -> None:
    print(f"\n[Usages Summary: {name}]")
    by_word: dict[str, list[dict[str, Any]]] = defaultdict(list)
    period_counts: Counter = Counter()

    for r in records:
        w = get_field(r, "word", "target word", "target_word", "lemma") or "<unknown>"
        p = get_field(r, "period_label", "period label", "period", "year") or "<unknown>"
        by_word[str(w)].append(r)
        period_counts[str(p)] += 1

    counts_per_word = [len(v) for v in by_word.values()]
    periods_per_word = [
        len({str(get_field(r, "period_label", "period label", "period", "year") or "<unknown>") for r in v})
        for v in by_word.values()
    ]

    print(f"  Target words: {len(by_word):,}")
    print(f"  Total usages: {len(records):,}")
    if counts_per_word:
        print(
            f"  Usages/word: min={min(counts_per_word)}, "
            f"median={statistics.median(counts_per_word):.1f}, "
            f"max={max(counts_per_word)}"
        )
        print(
            f"  Distinct period_label/word: min={min(periods_per_word)}, "
            f"median={statistics.median(periods_per_word):.1f}, "
            f"max={max(periods_per_word)}"
        )
    print(f"  Usages per period_label: {dict(sorted(period_counts.items()))}")

    # Offset sanity check
    checked = 0
    matched = 0
    mismatches = []
    for r in records[:200]:
        sent = get_field(r, "sentence", "text", "context")
        start = get_field(r, "start")
        end = get_field(r, "end")
        word = get_field(r, "word", "target word", "target_word", "lemma")
        if isinstance(sent, str) and isinstance(start, int) and isinstance(end, int) and word:
            checked += 1
            span = sent[start:end]
            if str(word).lower() in span.lower() or span.lower() in str(word).lower():
                matched += 1
            elif len(mismatches) < 3:
                mismatches.append((word, span, start, end))
    if checked > 0:
        print(f"  Offset sanity check (first {checked} rows): {matched}/{checked} aligned")
        if mismatches:
            print(f"    Sample non-exact spans (inflected/lemmatized?): {mismatches}")


def summarize_subtask1(name: str, records: list[dict[str, Any]]) -> None:
    print(f"\n[Subtask 1 Gold Diagnostics: {name}]")
    senses_per_word: dict[str, set[Any]] = defaultdict(set)
    multi_label = 0
    for r in records:
        w = str(get_field(r, "word", "target word", "target_word") or "<unknown>")
        lbl = r.get("label")
        if isinstance(lbl, list):
            if len(lbl) > 1:
                multi_label += 1
            for item in lbl:
                senses_per_word[w].add(item)
        elif lbl is not None:
            senses_per_word[w].add(lbl)

    pct_multi = (multi_label / len(records) * 100.0) if records else 0.0
    sense_counts = [len(s) for s in senses_per_word.values()]
    print(f"  Words: {len(senses_per_word):,}, Usages: {len(records):,}")
    print(f"  Multi-label usages (len(label) > 1): {multi_label:,} ({pct_multi:.2f}%)")
    if sense_counts:
        print(
            f"  Gold senses/word: min={min(sense_counts)}, "
            f"median={statistics.median(sense_counts):.1f}, max={max(sense_counts)}"
        )


def summarize_subtask2(name: str, records: list[dict[str, Any]]) -> None:
    print(f"\n[Subtask 2 Gold Diagnostics: {name}]")
    by_word: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        w = str(get_field(r, "word", "target word", "target_word") or "<unknown>")
        lbl = r.get("label")
        by_word[w][lbl] += 1

    total_pos = sum(c[1] for c in by_word.values())
    total_neg = sum(c[0] for c in by_word.values())
    total = total_pos + total_neg
    pos_pct = (total_pos / total * 100.0) if total else 0.0
    print(f"  Words: {len(by_word):,}, Total: {total:,} (pos={total_pos:,} [{pos_pct:.1f}%], neg={total_neg:,})")
    sample_words = list(sorted(by_word.items()))[:5]
    for w, c in sample_words:
        print(f"    {w}: pos={c[1]}, neg={c[0]}")


def inspect_synthetic(raw_dir: Path) -> None:
    meta_dir = raw_dir / "metadata"
    sent_dir = raw_dir / "sentences"
    if meta_dir.exists():
        meta_files = sorted(meta_dir.rglob("*.json"))
        print(f"\n=== Synthetic Metadata ({len(meta_files):,} .json files) ===")
        if meta_files:
            with meta_files[0].open("r", encoding="utf-8") as f:
                sample = json.load(f)
            print(f"  Sample file: {meta_files[0].relative_to(raw_dir)}")
            if isinstance(sample, dict):
                print(f"  Top-level keys: {list(sample.keys())}")
                for k, v in list(sample.items())[:5]:
                    print(f"    {k}: {truncate(v, 70)}")
    if sent_dir.exists():
        sent_files = sorted(sent_dir.rglob("*.json*"))
        print(f"\n=== Synthetic Sentences ({len(sent_files):,} files) ===")
        if sent_files:
            p = sent_files[0]
            print(f"  Sample file: {p.relative_to(raw_dir)}")
            with p.open("r", encoding="utf-8") as f:
                if p.suffix == ".jsonl":
                    rec = json.loads(f.readline())
                    print(f"  Keys: {list(rec.keys())}")
                else:
                    data = json.load(f)
                    if isinstance(data, list) and data:
                        print(f"  List of {len(data)} items; item[0] keys: {list(data[0].keys()) if isinstance(data[0], dict) else type(data[0])}")
                    elif isinstance(data, dict):
                        print(f"  Dict keys: {list(data.keys())}")


def main() -> int:
    raw_dir = Path("data/raw")
    if not raw_dir.exists():
        print("data/raw not found.")
        return 1

    print("=" * 70)
    print("SEMEVAL-2027 TASK 3 — FULL DATASET AUDIT")
    print("=" * 70)

    for split_dir in [raw_dir / "dev" / "SV", raw_dir / "input_data_development"]:
        if not split_dir.exists():
            continue
        rel = split_dir.relative_to(raw_dir)
        print(f"\n{'=' * 70}\nSPLIT: {rel}\n{'=' * 70}")
        for fname in ["usages.jsonl", "definitions.jsonl", "subtask1.jsonl", "subtask2.jsonl"]:
            fpath = split_dir / fname
            if not fpath.exists():
                continue
            recs = read_jsonl(fpath)
            print_sample_schema(f"{rel}/{fname}", recs)
            if fname == "usages.jsonl":
                summarize_usages(str(rel), recs)
            elif fname == "subtask1.jsonl":
                summarize_subtask1(str(rel), recs)
            elif fname == "subtask2.jsonl":
                summarize_subtask2(str(rel), recs)

    inspect_synthetic(raw_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
