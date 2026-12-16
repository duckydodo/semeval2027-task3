#!/usr/bin/env python3
"""Fast local CPU experiments on cached .npy embeddings and Subtask 2 scores."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import f1_score
from sklearn.mixture import GaussianMixture

from src.data_loader import UsageRecord, load_dev_split
from src.eval_wrapper import evaluate_predictions
from src.subtask1_wsi import predict_subtask1


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.full_like(x, 0.5) if hi - lo < 1e-8 else (x - lo) / (hi - lo)


def _eval_s2_macro_f1(
    records: list[UsageRecord],
    by_word: dict[str, list[int]],
    pred_labels: list[int],
) -> tuple[float, dict[str, float]]:
    per_word: dict[str, float] = {}
    for w, idxs in by_word.items():
        g = [records[i].gold_s2 for i in idxs]
        p = [pred_labels[i] for i in idxs]
        per_word[w] = float(f1_score(g, p, average="macro"))
    return float(np.mean(list(per_word.values()))), per_word


def _adaptive_gap_threshold(cluster_scores: list[float], fallback: float = 0.65) -> float:
    if len(cluster_scores) <= 1:
        return fallback
    vals = sorted(cluster_scores)
    gaps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    best_i = int(np.argmax(gaps))
    return 0.5 * (vals[best_i] + vals[best_i + 1])


def _adaptive_gmm_threshold(cluster_scores: list[float], fallback: float = 0.65) -> float:
    if len(cluster_scores) <= 1 or float(np.std(cluster_scores)) < 1e-8:
        return fallback
    arr = np.array(cluster_scores, dtype=np.float64).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=42)
    gmm.fit(arr)
    means = sorted(float(m) for m in gmm.means_.ravel())
    return 0.5 * (means[0] + means[1])


def run_unified_subtask1_sweep(
    records: list[UsageRecord],
    embs: np.ndarray,
    gold_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Experiment 1: Unified Subtask 1a + 1b Multi-Label Sweep on dev_sv_xl_lexeme.npy."""
    print("\n=== Experiment 1: Unified Subtask 1a + 1b Multi-Label Sweep ===")
    thresholds = [0.32, 0.35, 0.38, 0.40, 0.42]
    margins = [0.00, 0.04, 0.06, 0.08]

    rows: list[dict[str, Any]] = []
    best_unified: dict[str, Any] = {"unified": -1.0, "preds": []}
    best_1a: dict[str, Any] = {"fcubed": -1.0}
    best_1b: dict[str, Any] = {"rho": -1.0}

    for th in thresholds:
        for delta in margins:
            margin_arg = None if delta == 0.0 else delta
            s1_preds = predict_subtask1(
                records,
                embs,
                distance_threshold=th,
                linkage="average",
                multilabel_margin=margin_arg,
            )
            out_dir = Path(f"data/submissions/exp_cpu/s1_th_{th:.2f}_d_{delta:.2f}")
            res = evaluate_predictions(s1_preds, None, gold_dir, out_dir)
            fcubed = float(res["results"]["subtask1a"]["average"]["fcubed"])
            rho = float(res["results"]["subtask1b"]["average"])
            unified = 0.5 * (fcubed + rho)

            row = {
                "th": th,
                "delta": delta,
                "fcubed": fcubed,
                "rho": rho,
                "unified": unified,
                "preds": s1_preds,
            }
            rows.append(row)
            if unified > best_unified["unified"]:
                best_unified = row
            if fcubed > best_1a["fcubed"]:
                best_1a = row
            if rho > best_1b["rho"]:
                best_1b = row

    print("\n--- Subtask 1a + 1b Multi-Label Sweep Summary ---")
    print(f"{'th':>6} | {'delta':>6} | {'1a BCubed F1':>12} | {'1b Spearman':>11} | {'Unified':>8}")
    print("-" * 55)
    for r in rows:
        print(
            f"{r['th']:6.2f} | {r['delta']:6.2f} | {r['fcubed']:12.4f} | "
            f"{r['rho']:11.4f} | {r['unified']:8.4f}"
        )

    print(
        f"\nBest Unified: th={best_unified['th']:.2f}, delta={best_unified['delta']:.2f} "
        f"-> 1a={best_unified['fcubed']:.4f}, 1b={best_unified['rho']:.4f}, "
        f"unified={best_unified['unified']:.4f}"
    )
    print(
        f"Peak Subtask 1a: th={best_1a['th']:.2f}, delta={best_1a['delta']:.2f} "
        f"-> BCubed F1={best_1a['fcubed']:.4f} (1b={best_1a['rho']:.4f})"
    )
    print(
        f"Peak Subtask 1b: th={best_1b['th']:.2f}, delta={best_1b['delta']:.2f} "
        f"-> Spearman={best_1b['rho']:.4f} (1a={best_1b['fcubed']:.4f})"
    )
    return best_unified, best_unified["preds"]


def run_subtask2_experiment(
    records: list[UsageRecord],
    scores_dict: dict[str, np.ndarray],
    embs: np.ndarray | None,
    gold_dir: Path,
) -> dict[str, Any]:
    """Experiment 2: Full Threshold Grid + Cluster-Level Sense Classification."""
    print("\n=== Experiment 2: Subtask 2 Threshold Grid & Cluster-Sense Classification ===")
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
    if "xl_lexeme" in scores_dict and "xnli" in scores_dict:
        for w in [0.90, 0.85, 0.80]:
            eval_models[f"xl_lexeme_w{w:.2f}_xnli"] = (
                w * scores_dict["xl_lexeme"] + (1.0 - w) * scores_dict["xnli"]
            )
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
                    n_clusters=None, metric="cosine", linkage="average", distance_threshold=0.40
                ).fit_predict(w_emb)
            )

    inst_thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.73, 0.75, 0.78, 0.80, 0.82, 0.85]
    cluster_thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.73, 0.75, 0.78, 0.80, 0.82, 0.85]

    table_rows: list[tuple[str, str, str, float]] = []
    best: dict[str, Any] = {"macro_f1": -1.0, "preds": [], "per_word": {}}

    def _consider(
        model_name: str,
        method: str,
        param: str,
        pred_labels: list[int],
    ) -> float:
        nonlocal best
        macro_f1, per_word = _eval_s2_macro_f1(records, by_word, pred_labels)
        if macro_f1 > best["macro_f1"]:
            best = {
                "model": model_name,
                "method": method,
                "param": param,
                "macro_f1": macro_f1,
                "per_word": per_word,
                "preds": [
                    {"word": r.word, "sentence_id": r.sentence_id, "label": lbl}
                    for r, lbl in zip(records, pred_labels)
                ],
            }
        return macro_f1

    for name, inst_scores in eval_models.items():
        # 1. Global instance-level threshold sweep
        best_inst = (-1.0, 0.0)
        for th in inst_thresholds:
            pred_labels = [int(s >= th) for s in inst_scores]
            f1 = _consider(name, "instance_global", f"th={th:.2f}", pred_labels)
            if f1 > best_inst[0]:
                best_inst = (f1, th)
        table_rows.append((name, "instance_global", f"th={best_inst[1]:.2f}", best_inst[0]))

        # 2. Cluster-level Sense Classification (th=0.40 clusters)
        if embs is None:
            continue

        for agg_name, agg_fn in [("cluster_mean", np.mean), ("cluster_p75", lambda x: np.percentile(x, 75))]:
            cluster_assigned_scores = np.zeros(len(records), dtype=np.float32)
            word_cluster_vals: dict[str, list[float]] = {}
            for word, idxs in by_word.items():
                lbls = clusters_by_word[word]
                w_scores = inst_scores[idxs]
                c_vals: dict[int, float] = {
                    int(c): float(agg_fn(w_scores[lbls == c])) for c in set(int(x) for x in lbls)
                }
                word_cluster_vals[word] = list(c_vals.values())
                for local_i, idx in enumerate(idxs):
                    cluster_assigned_scores[idx] = c_vals[int(lbls[local_i])]

            # 2a. Global thresholds on cluster-aggregated scores
            best_cg = (-1.0, 0.0)
            for th in cluster_thresholds:
                pred_labels = [int(s >= th) for s in cluster_assigned_scores]
                f1 = _consider(name, f"{agg_name}_global", f"th={th:.2f}", pred_labels)
                if f1 > best_cg[0]:
                    best_cg = (f1, th)
            table_rows.append((name, f"{agg_name}_global", f"th={best_cg[1]:.2f}", best_cg[0]))

            # 2b. Per-word adaptive thresholds (largest gap & 2-component GMM, fallback=0.65)
            for adapt_name, adapt_fn in [
                (f"{agg_name}_gap", _adaptive_gap_threshold),
                (f"{agg_name}_gmm2", _adaptive_gmm_threshold),
            ]:
                pred_labels = [0] * len(records)
                for word, idxs in by_word.items():
                    th_w = adapt_fn(word_cluster_vals[word], fallback=0.65)
                    for idx in idxs:
                        pred_labels[idx] = int(cluster_assigned_scores[idx] >= th_w)
                f1 = _consider(name, adapt_name, "fallback=0.65", pred_labels)
                table_rows.append((name, adapt_name, "fallback=0.65", f1))

    print(f"\n{'Model':30s} | {'Method':22s} | {'Param':14s} | {'Macro-F1':>8}")
    print("-" * 83)
    for model_name, method, param, f1 in table_rows:
        print(f"{model_name:30s} | {method:22s} | {param:14s} | {f1:8.4f}")

    print(
        f"\nBest Subtask 2: model={best['model']}, method={best['method']}, "
        f"{best['param']} -> Macro-F1={best['macro_f1']:.4f}"
    )
    print("Per-word Macro-F1:")
    for w in sorted(best["per_word"]):
        print(f"  {w:15s}: {best['per_word'][w]:.4f}")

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
        best_s1, s1_preds = run_unified_subtask1_sweep(records, embs, gold_dir)
        with (out_dir / "SV_subtask1.jsonl").open("w", encoding="utf-8") as f:
            for rec in s1_preds:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"Saved best Subtask 1 (th={best_s1['th']:.2f}, delta={best_s1['delta']:.2f}, "
            f"1a={best_s1['fcubed']:.4f}, 1b={best_s1['rho']:.4f}) -> {out_dir / 'SV_subtask1.jsonl'}"
        )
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
