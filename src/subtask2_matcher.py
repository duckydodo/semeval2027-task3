"""Subtask 2: Multilingual Hypothesis-Driven Sense Detection & Adaptive Thresholding."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score
from sklearn.mixture import GaussianMixture

from src.data_loader import UsageRecord
from src.eval_wrapper import evaluate_predictions
from src.subtask1_wsi import extract_embeddings, format_target_span


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _minmax_norm(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-8:
        return np.full_like(x, 0.5, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def score_xl_lexeme(
    records: list[UsageRecord],
    model_name: str = "pierluigic/xl-lexeme",
    batch_size: int = 32,
    device: str | None = None,
    cache_path: Path | None = Path("embeddings/dev_sv_s2_xl_lexeme.npy"),
) -> np.ndarray:
    """Cosine similarity between target-span embedding and definition embedding."""
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        if len(cached) == len(records):
            return cached

    usage_embs = extract_embeddings(
        records,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
        cache_path=None,
    )

    unique_words = sorted({r.word for r in records})
    word_to_def = {}
    for r in records:
        if r.word not in word_to_def:
            word_to_def[r.word] = r.definition or r.word

    def_records = [
        UsageRecord(
            word=w,
            sentence_id=f"def_{w}",
            text=f"{w}: {word_to_def[w]}",
            pos=None,
            period_label="",
            start=0,
            end=len(w),
            year=None,
        )
        for w in unique_words
    ]
    def_embs = extract_embeddings(
        def_records,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
        cache_path=None,
    )
    def_map = {w: def_embs[i] for i, w in enumerate(unique_words)}

    scores = np.array(
        [float(np.dot(usage_embs[i], def_map[r.word])) for i, r in enumerate(records)],
        dtype=np.float32,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, scores)
    return scores


def score_cross_encoder(
    records: list[UsageRecord],
    model_name: str = "BAAI/bge-reranker-v2-m3",
    batch_size: int = 32,
    device: str | None = None,
    cache_path: Path | None = Path("embeddings/dev_sv_s2_bge_reranker.npy"),
) -> np.ndarray:
    """Score (definition, marked_usage) pairs with a multilingual cross-encoder."""
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        if len(cached) == len(records):
            return cached

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()

    pairs_a = [f"{r.word}: {r.definition or r.word}" for r in records]
    pairs_b = [format_target_span(r.text, r.start, r.end) for r in records]

    all_scores: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            enc = tokenizer(
                pairs_a[i : i + batch_size],
                pairs_b[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.squeeze(-1)
            all_scores.append(_sigmoid(logits.cpu().numpy()))

    scores = np.concatenate(all_scores).astype(np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, scores)
    return scores


def predict_global_threshold(
    records: list[UsageRecord],
    scores: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    """Predict binary Subtask 2 labels using a single global threshold."""
    return [
        {
            "word": rec.word,
            "sentence_id": rec.sentence_id,
            "label": int(score >= threshold),
        }
        for rec, score in zip(records, scores)
    ]


def _gmm_split_threshold(word_scores: np.ndarray) -> float:
    """Find 1D bimodal split using a 2-component GaussianMixture."""
    if len(word_scores) < 4:
        return float(np.median(word_scores))
    gmm = GaussianMixture(n_components=2, random_state=42, n_init=3)
    gmm.fit(word_scores.reshape(-1, 1))
    means = sorted(float(m) for m in gmm.means_.flatten())
    return 0.5 * (means[0] + means[1])


def predict_per_word_adaptive(
    records: list[UsageRecord],
    scores: np.ndarray,
    min_spread: float = 0.08,
    fallback_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Adaptively threshold each target word independently via 2-component GMM."""
    by_word: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_word[rec.word].append(idx)

    word_thresholds: dict[str, float] = {}
    for word, indices in by_word.items():
        w_scores = scores[indices]
        spread = float(np.max(w_scores) - np.min(w_scores))
        if spread >= min_spread:
            th = _gmm_split_threshold(w_scores)
            word_thresholds[word] = float(np.clip(th, 0.15, 0.85))
        else:
            word_thresholds[word] = fallback_threshold

    return [
        {
            "word": rec.word,
            "sentence_id": rec.sentence_id,
            "label": int(score >= word_thresholds[rec.word]),
        }
        for rec, score in zip(records, scores)
    ]


def _per_word_macro_f1(
    records: list[UsageRecord],
    preds: list[dict[str, Any]],
) -> dict[str, float]:
    by_word_gold: dict[str, list[int]] = defaultdict(list)
    by_word_pred: dict[str, list[int]] = defaultdict(list)
    for rec, pred in zip(records, preds):
        if rec.gold_s2 is not None:
            by_word_gold[rec.word].append(rec.gold_s2)
            by_word_pred[rec.word].append(int(pred["label"]))
    return {
        w: float(f1_score(by_word_gold[w], by_word_pred[w], average="macro"))
        for w in sorted(by_word_gold)
    }


def evaluate_subtask2_sweep(
    records: list[UsageRecord],
    score_dict: dict[str, np.ndarray],
    gold_dir: Path = Path("data/raw/dev"),
    out_root: Path = Path("data/submissions/subtask2_sweep"),
    dummy_sub1_path: Path = Path("data/raw/submission_dev_random/SV_subtask1.jsonl"),
) -> list[dict[str, Any]]:
    """Evaluate global thresholds, adaptive thresholding, and ensemble on dev/SV."""
    import json

    dummy_s1: list[dict[str, Any]] = []
    with dummy_sub1_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                dummy_s1.append(json.loads(line))

    if len(score_dict) >= 2:
        normed = [_minmax_norm(s) for s in score_dict.values()]
        score_dict = {**score_dict, "ensemble_avg": np.mean(normed, axis=0)}

    thresholds = [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    results: list[dict[str, Any]] = []

    print(f"{'Model':>18} | {'Rule':>14} | {'Macro-F1':>8}")
    print("-" * 48)
    for name, scores in score_dict.items():
        for th in thresholds:
            preds = predict_global_threshold(records, scores, th)
            res = evaluate_predictions(
                dummy_s1, preds, gold_dir, out_root / f"{name}_th_{th}"
            )
            f1 = float(res["results"]["subtask2"]["average"])
            print(f"{name:>18} | {f'th={th:.2f}':>14} | {f1:8.4f}")
            results.append({"model": name, "rule": f"th={th:.2f}", "macro_f1": f1, "preds": preds})

        adap_preds = predict_per_word_adaptive(records, scores)
        res = evaluate_predictions(
            dummy_s1, adap_preds, gold_dir, out_root / f"{name}_adaptive"
        )
        f1 = float(res["results"]["subtask2"]["average"])
        print(f"{name:>18} | {'adaptive_gmm':>14} | {f1:8.4f}")
        results.append({"model": name, "rule": "adaptive_gmm", "macro_f1": f1, "preds": adap_preds})

    best = max(results, key=lambda x: x["macro_f1"])
    print(f"\nBest: {best['model']} ({best['rule']}) -> Macro-F1={best['macro_f1']:.4f}")
    per_word = _per_word_macro_f1(records, best["preds"])
    for w, wf1 in per_word.items():
        print(f"  {w}: {wf1:.4f}")
    return results
