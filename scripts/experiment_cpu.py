#!/usr/bin/env python3
"""Fast local CPU experiments on cached .npy embeddings and Subtask 2 scores."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import f1_score

from src.data_loader import UsageRecord, load_dev_split
from src.eval_wrapper import evaluate_predictions


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.full_like(x, 0.5) if hi - lo < 1e-8 else (x - lo) / (hi - lo)


def _softmax(x: np.ndarray, temp: float) -> np.ndarray:
    z = (x - np.max(x, axis=-1, keepdims=True)) / temp
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def run_soft_jsd_experiment(
    records: list[UsageRecord],
    embs: np.ndarray,
    gold_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Experiment 1: Subtask 1b Continuous Soft-JSD + Subtask 1a BCubed F1."""
    print("\n=== Experiment 1: Subtask 1b Continuous Soft-JSD ===")
    by_word: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_word[r.word].append(i)

    best_s1: dict[str, Any] = {"fcubed": -1.0, "preds": []}
    print(f"{'Threshold':>9} | {'Temp':>6} | {'BCubed F1':>9} | {'Soft Spearman':>13}")
    print("-" * 46)

    for th in [0.30, 0.32, 0.35, 0.40]:
        hard_preds: list[dict[str, Any] | None] = [None] * len(records)
        word_clusters: dict[str, np.ndarray] = {}
        word_centroids: dict[str, np.ndarray] = {}

        for word, idxs in by_word.items():
            w_emb = embs[idxs]
            if len(w_emb) == 1:
                lbls = np.array([0])
            else:
                lbls = AgglomerativeClustering(
                    n_clusters=None, metric="cosine", linkage="average", distance_threshold=th
                ).fit_predict(w_emb)
            word_clusters[word] = lbls
            uniq = sorted(set(int(c) for c in lbls))
            cents = _l2_normalize(np.vstack([w_emb[lbls == c].mean(axis=0) for c in uniq]))
            word_centroids[word] = cents
            for idx, c in zip(idxs, lbls):
                r = records[idx]
                hard_preds[idx] = {
                    "word": r.word,
                    "period_label": r.period_label,
                    "sentence_id": r.sentence_id,
                    "label": [int(c)],
                }

        s1_preds = [p for p in hard_preds if p is not None]
        res = evaluate_predictions(
            s1_preds, None, gold_dir, Path(f"data/submissions/exp_cpu/s1_th_{th}")
        )
        fcubed = float(res["results"]["subtask1a"]["average"]["fcubed"])
        if fcubed > best_s1["fcubed"]:
            best_s1 = {"fcubed": fcubed, "threshold": th, "preds": s1_preds}

        for temp in [0.05, 0.10, 0.20]:
            pred_jsds: list[float] = []
            gold_jsds: list[float] = []
            for word, idxs in by_word.items():
                w_emb = embs[idxs]
                cents = word_centroids[word]
                probs = _softmax(w_emb @ cents.T, temp)

                by_period_pred: dict[str, list[np.ndarray]] = defaultdict(list)
                by_period_gold: dict[str, list[int]] = defaultdict(list)
                for local_i, idx in enumerate(idxs):
                    r = records[idx]
                    by_period_pred[r.period_label].append(probs[local_i])
                    if r.gold_s1:
                        by_period_gold[r.period_label].extend(r.gold_s1)

                periods = sorted(by_period_pred.keys())
                for p1, p2 in zip(periods, periods[1:]):
                    d1 = np.mean(by_period_pred[p1], axis=0)
                    d2 = np.mean(by_period_pred[p2], axis=0)
                    pred_jsds.append(float(jensenshannon(d1, d2, base=2.0)))

                    g_vocab = sorted(set(by_period_gold[p1]) | set(by_period_gold[p2]))
                    g1 = np.array([by_period_gold[p1].count(v) for v in g_vocab], dtype=float)
                    g2 = np.array([by_period_gold[p2].count(v) for v in g_vocab], dtype=float)
                    g1 /= g1.sum()
                    g2 /= g2.sum()
                    gold_jsds.append(float(jensenshannon(g1, g2, base=2.0)))

            rho, _ = spearmanr(gold_jsds, pred_jsds)
            print(f"{th:9.2f} | {temp:6.2f} | {fcubed:9.4f} | {float(rho):13.4f}")

    return best_s1, best_s1["preds"]


def run_subtask2_experiment(
    records: list[UsageRecord],
    scores_dict: dict[str, np.ndarray],
    embs: np.ndarray | None,
    gold_dir: Path,
) -> dict[str, Any]:
    """Experiment 2: Cluster-Pooled Sense Matching (or instance ensemble if embs missing)."""
    print("\n=== Experiment 2: Subtask 2 Cluster-Pooled Sense Matching ===")
    by_word: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_word[r.word].append(i)

    eval_models: dict[str, np.ndarray] = dict(scores_dict)
    combos = [
        ("xl_lexeme+bge_reranker", ("xl_lexeme", "bge_reranker")),
        ("xl_lexeme+xnli", ("xl_lexeme", "xnli")),
        ("xl_lexeme+bge_reranker+xnli", ("xl_lexeme", "bge_reranker", "xnli")),
    ]
    for combo_name, keys in combos:
        if all(k in scores_dict for k in keys):
            eval_models[combo_name] = np.mean([_minmax(scores_dict[k]) for k in keys], axis=0)
    if len(scores_dict) >= 2 and len(eval_models) == len(scores_dict):
        eval_models["ensemble"] = np.mean([_minmax(v) for v in scores_dict.values()], axis=0)

    clusters_by_word: dict[str, np.ndarray] = {}
    if embs is not None:
        for word, idxs in by_word.items():
            w_emb = embs[idxs]
            clusters_by_word[word] = (
                np.array([0])
                if len(w_emb) == 1
                else AgglomerativeClustering(
                    n_clusters=None, metric="cosine", linkage="average", distance_threshold=0.35
                ).fit_predict(w_emb)
            )
        alphas = [0.0, 0.5, 0.7, 1.0]
    else:
        print("  [INFO] Subtask 1 embeddings not cached; running instance-level sweep (alpha=0.0).")
        alphas = [0.0]

    best: dict[str, Any] = {"macro_f1": -1.0, "preds": []}
    for name, inst_scores in eval_models.items():
        best_raw: tuple[float, float] = (-1.0, 0.0)
        best_pooled: tuple[float, float, float] = (-1.0, 0.0, 0.0)
        for alpha in alphas:
            blended = inst_scores.copy()
            if alpha > 0.0 and embs is not None:
                for word, idxs in by_word.items():
                    lbls = clusters_by_word[word]
                    w_scores = inst_scores[idxs]
                    c_means = {c: float(np.mean(w_scores[lbls == c])) for c in set(lbls)}
                    for local_i, idx in enumerate(idxs):
                        blended[idx] = alpha * c_means[lbls[local_i]] + (1.0 - alpha) * inst_scores[idx]

            for th in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
                preds = [
                    {"word": r.word, "sentence_id": r.sentence_id, "label": int(s >= th)}
                    for r, s in zip(records, blended)
                ]
                per_word = {}
                for w, idxs in by_word.items():
                    g = [records[i].gold_s2 for i in idxs]
                    p = [preds[i]["label"] for i in idxs]
                    per_word[w] = float(f1_score(g, p, average="macro"))
                macro_f1 = float(np.mean(list(per_word.values())))
                if alpha == 0.0 and macro_f1 > best_raw[0]:
                    best_raw = (macro_f1, th)
                if alpha > 0.0 and macro_f1 > best_pooled[0]:
                    best_pooled = (macro_f1, alpha, th)
                if macro_f1 > best["macro_f1"]:
                    best = {
                        "model": name,
                        "alpha": alpha,
                        "th": th,
                        "macro_f1": macro_f1,
                        "per_word": per_word,
                        "preds": preds,
                    }
        pooled_str = f", pooled={best_pooled[0]:.4f} (alpha={best_pooled[1]}, th={best_pooled[2]:.2f})" if best_pooled[0] >= 0 else ""
        print(f"  {name:30s} | raw={best_raw[0]:.4f} (th={best_raw[1]:.2f}){pooled_str}")

    print(
        f"Best Subtask 2: model={best['model']}, alpha={best['alpha']}, "
        f"th={best['th']:.2f} -> Macro-F1={best['macro_f1']:.4f}"
    )
    for w in ["kvinna", "fröken"]:
        if w in best["per_word"]:
            print(f"  {w}: {best['per_word'][w]:.4f}")
    evaluate_predictions(None, best["preds"], gold_dir, Path("data/submissions/exp_cpu/best_s2"))
    return best


def main() -> int:
    records = load_dev_split(Path("data/raw/dev/SV"))
    gold_dir = Path("data/raw/dev")
    emb_dir = Path("embeddings")

    s1_emb_path = emb_dir / "dev_sv_xl_lexeme.npy"
    embs = np.load(s1_emb_path) if s1_emb_path.exists() else None

    s2_scores: dict[str, np.ndarray] = {}
    for prefix in ("dev_sv_s2_", "dev_sv_sub2_"):
        for p in sorted(emb_dir.glob(f"{prefix}*.npy")):
            s2_scores[p.stem.removeprefix(prefix)] = np.load(p)

    out_dir = Path("data/submissions/dev_best")
    out_dir.mkdir(parents=True, exist_ok=True)

    if embs is not None:
        best_s1, s1_preds = run_soft_jsd_experiment(records, embs, gold_dir)
        with (out_dir / "SV_subtask1.jsonl").open("w", encoding="utf-8") as f:
            for rec in s1_preds:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Saved best Subtask 1 (BCubed F1={best_s1['fcubed']:.4f}) -> {out_dir / 'SV_subtask1.jsonl'}")
    else:
        print("[INFO] embeddings/dev_sv_xl_lexeme.npy not found; skipping Experiment 1.")

    if s2_scores:
        best_s2 = run_subtask2_experiment(records, s2_scores, embs, gold_dir)
        with (out_dir / "SV_subtask2.jsonl").open("w", encoding="utf-8") as f:
            for rec in best_s2["preds"]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Saved best Subtask 2 (Macro-F1={best_s2['macro_f1']:.4f}) -> {out_dir / 'SV_subtask2.jsonl'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
