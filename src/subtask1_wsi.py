"""Subtask 1 WSI pipeline using XL-LEXEME embeddings and Agglomerative Clustering."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from src.data_loader import UsageRecord
from src.eval_wrapper import evaluate_predictions


def format_target_span(text: str, start: int, end: int) -> str:
    """Insert <t> and </t> markers around text[start:end] for XL-LEXEME."""
    return f"{text[:start]}<t>{text[start:end]}</t>{text[end:]}"


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return x / norms


def extract_embeddings(
    records: list[UsageRecord],
    model_name: str = "pierluigic/xl-lexeme",
    batch_size: int = 32,
    device: str | None = None,
    cache_path: Path | None = Path("embeddings/dev_sv_xl_lexeme.npy"),
) -> np.ndarray:
    """Extract L2-normalized target-token embeddings and cache to .npy."""
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        if len(cached) == len(records):
            return cached

    import torch
    from transformers import AutoModel, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    t_start_id = tokenizer.convert_tokens_to_ids("<t>")
    t_end_id = tokenizer.convert_tokens_to_ids("</t>")

    texts = [format_target_span(r.text, r.start, r.end) for r in records]
    all_embs: list[np.ndarray] = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            out = model(**enc).last_hidden_state

            batch_vecs = []
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]
            for b in range(input_ids.size(0)):
                ids = input_ids[b]
                s_pos = (ids == t_start_id).nonzero(as_tuple=True)[0]
                e_pos = (ids == t_end_id).nonzero(as_tuple=True)[0]
                if len(s_pos) > 0 and len(e_pos) > 0 and e_pos[0] > s_pos[0] + 1:
                    span_vec = out[b, s_pos[0] + 1 : e_pos[0]].mean(dim=0)
                else:
                    valid = attn_mask[b].bool()
                    span_vec = out[b, valid].mean(dim=0)
                batch_vecs.append(span_vec.cpu().numpy())
            all_embs.append(np.vstack(batch_vecs))

    embs = _l2_normalize(np.vstack(all_embs).astype(np.float32))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embs)
    return embs


def cluster_word_usages(
    embeddings: np.ndarray,
    distance_threshold: float = 0.32,
    linkage: str = "average",
    multilabel_margin: float | None = None,
) -> list[list[int]]:
    """Cluster a single word's L2-normalized embeddings with optional multi-label assignment."""
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage=linkage,
        distance_threshold=distance_threshold,
    )
    labels = clustering.fit_predict(embeddings)

    if multilabel_margin is None:
        return [[int(lbl)] for lbl in labels]

    unique_clusters = sorted(set(int(x) for x in labels))
    centroids = np.vstack(
        [embeddings[labels == c].mean(axis=0) for c in unique_clusters]
    )
    centroids = _l2_normalize(centroids)

    # Cosine distance = 1 - cosine_similarity
    dists = 1.0 - (embeddings @ centroids.T)
    results: list[list[int]] = []
    for i in range(n):
        row_dists = dists[i]
        best_dist = float(np.min(row_dists))
        assigned = [
            unique_clusters[j]
            for j, d in enumerate(row_dists)
            if float(d) <= best_dist + multilabel_margin
        ]
        results.append(assigned if assigned else [int(labels[i])])
    return results


def predict_subtask1(
    records: list[UsageRecord],
    embeddings: np.ndarray,
    distance_threshold: float = 0.32,
    linkage: str = "average",
    multilabel_margin: float | None = None,
) -> list[dict[str, Any]]:
    """Run per-word clustering and return Subtask 1 prediction dicts."""
    by_word: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_word[rec.word].append(idx)

    preds: list[dict[str, Any] | None] = [None] * len(records)
    for word, indices in by_word.items():
        word_embs = embeddings[indices]
        word_labels = cluster_word_usages(
            word_embs,
            distance_threshold=distance_threshold,
            linkage=linkage,
            multilabel_margin=multilabel_margin,
        )
        for idx, lbls in zip(indices, word_labels):
            rec = records[idx]
            preds[idx] = {
                "word": rec.word,
                "period_label": rec.period_label,
                "sentence_id": rec.sentence_id,
                "label": lbls,
            }
    return [p for p in preds if p is not None]


def sweep_thresholds(
    records: list[UsageRecord],
    embeddings: np.ndarray,
    gold_dir: Path = Path("data/raw/dev"),
    out_root: Path = Path("data/submissions/sweep"),
    thresholds: list[float] | None = None,
    margins: list[float | None] | None = None,
) -> list[dict[str, Any]]:
    """Grid-search distance_threshold and multilabel_margin against dev/SV."""
    if thresholds is None:
        thresholds = [0.25, 0.30, 0.32, 0.35, 0.40, 0.45, 0.50]
    if margins is None:
        margins = [None, 0.02, 0.04, 0.06]

    rows: list[dict[str, Any]] = []
    print(f"{'Threshold':>9} | {'Margin':>6} | {'BCubed F1':>9} | {'Spearman':>8}")
    print("-" * 42)
    for th in thresholds:
        for margin in margins:
            preds = predict_subtask1(
                records,
                embeddings,
                distance_threshold=th,
                multilabel_margin=margin,
            )
            run_dir = out_root / f"th_{th}_m_{margin}"
            scores = evaluate_predictions(preds, None, gold_dir, run_dir)
            res = scores["results"]
            f1 = res["subtask1a"]["average"]["fcubed"]
            rho = res["subtask1b"]["average"]
            m_str = "None" if margin is None else f"{margin:.2f}"
            print(f"{th:9.2f} | {m_str:>6} | {f1:9.4f} | {rho:8.4f}")
            rows.append(
                {
                    "threshold": th,
                    "margin": margin,
                    "fcubed": f1,
                    "spearman": rho,
                }
            )
    return rows
