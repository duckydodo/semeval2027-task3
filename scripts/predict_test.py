#!/usr/bin/env python3
"""Multi-language test inference and Codabench submission ZIP packaging."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from src.data_loader import UsageRecord, load_dev_split
from src.subtask1_wsi import format_target_span, predict_subtask1


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.where(norms == 0, 1.0, norms)).astype(np.float32)


def _encode_target_spans(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: list[str],
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    t_start_id = tokenizer.convert_tokens_to_ids("<t>")
    t_end_id = tokenizer.convert_tokens_to_ids("</t>")
    all_embs: list[np.ndarray] = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            out = model(**enc).last_hidden_state
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]
            batch_vecs = []
            for b in range(input_ids.size(0)):
                ids = input_ids[b]
                s_pos = (ids == t_start_id).nonzero(as_tuple=True)[0]
                e_pos = (ids == t_end_id).nonzero(as_tuple=True)[0]
                if len(s_pos) > 0 and len(e_pos) > 0 and e_pos[0] > s_pos[0] + 1:
                    span_vec = out[b, s_pos[0] + 1 : e_pos[0]].mean(dim=0)
                else:
                    span_vec = out[b, attn_mask[b].bool()].mean(dim=0)
                batch_vecs.append(span_vec.float().cpu().numpy())
            all_embs.append(np.vstack(batch_vecs))

    return _l2_normalize(np.vstack(all_embs))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _verify_zip(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if not names:
            raise RuntimeError(f"Generated zip is empty: {zip_path}")
        for name in names:
            if not name.endswith(".jsonl"):
                raise RuntimeError(f"Unexpected file in submission zip: {name}")
            lines = [ln for ln in zf.read(name).decode("utf-8").splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError(f"Empty JSONL in submission zip: {name}")
            json.loads(lines[0])
        print(f"Verified {zip_path} ({len(names)} files): {names}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-language test inference and build Codabench zip.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with language subdirs (e.g. EN, SV).")
    parser.add_argument("--task", choices=["subtask1", "subtask2", "both"], default="both")
    parser.add_argument("--th", type=float, default=0.38, help="Agglomerative cosine distance threshold (Subtask 1).")
    parser.add_argument("--delta", type=float, default=0.04, help="Multi-label secondary cluster margin (Subtask 1).")
    parser.add_argument("--s2-th", type=float, default=0.73, help="Global cosine threshold for Subtask 2.")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size.")
    parser.add_argument("--model-name", type=str, default="pierluigic/xl-lexeme")
    parser.add_argument("--out-zip", type=Path, default=Path("data/submissions/test_submission.zip"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    lang_dirs = sorted(
        d for d in args.input_dir.iterdir() if d.is_dir() and (d / "usages.jsonl").exists()
    )
    if not lang_dirs:
        raise FileNotFoundError(f"No language subdirectories with usages.jsonl found in {args.input_dir}")

    transformers.logging.set_verbosity_error()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {args.model_name} on device={device}, dtype={dtype} for {len(lang_dirs)} languages...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()

    args.out_zip.parent.mkdir(parents=True, exist_ok=True)
    margin = None if args.delta == 0.0 else args.delta

    with tempfile.TemporaryDirectory() as tmp_str, zipfile.ZipFile(
        args.out_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zf:
        tmp_dir = Path(tmp_str)
        for lang_dir in lang_dirs:
            lang = lang_dir.name
            records: list[UsageRecord] = load_dev_split(lang_dir)
            print(f"[{lang}] Loaded {len(records)} usages (with span validation/repair).")

            usage_texts = [format_target_span(r.text, r.start, r.end) for r in records]
            embs = _encode_target_spans(model, tokenizer, usage_texts, device=device, batch_size=args.batch_size)

            if args.task in ("subtask1", "both"):
                s1_preds = predict_subtask1(
                    records,
                    embs,
                    distance_threshold=args.th,
                    linkage="average",
                    multilabel_margin=margin,
                )
                s1_file = tmp_dir / f"{lang}_subtask1.jsonl"
                _write_jsonl(s1_file, s1_preds)
                zf.write(s1_file, arcname=s1_file.name)
                print(f"[{lang}] Wrote {s1_file.name} ({len(s1_preds)} rows)")

            if args.task in ("subtask2", "both"):
                unique_words = sorted({r.word for r in records})
                word_to_def = {}
                for r in records:
                    if r.word not in word_to_def:
                        word_to_def[r.word] = r.definition or r.word
                def_texts = [f"<t>{w}</t>: {word_to_def[w]}" for w in unique_words]
                def_embs = _encode_target_spans(
                    model, tokenizer, def_texts, device=device, batch_size=args.batch_size
                )
                def_map = {w: def_embs[i] for i, w in enumerate(unique_words)}
                s2_preds = [
                    {
                        "word": r.word,
                        "sentence_id": r.sentence_id,
                        "label": int(float(np.dot(embs[i], def_map[r.word])) >= args.s2_th),
                    }
                    for i, r in enumerate(records)
                ]
                s2_file = tmp_dir / f"{lang}_subtask2.jsonl"
                _write_jsonl(s2_file, s2_preds)
                zf.write(s2_file, arcname=s2_file.name)
                print(f"[{lang}] Wrote {s2_file.name} ({len(s2_preds)} rows)")

    _verify_zip(args.out_zip)
    return 0


if __name__ == "__main__":
    sys.exit(main())
