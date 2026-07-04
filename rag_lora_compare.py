"""
Compare LoRA-only summarization against RAG-augmented LoRA summarization.

Pipeline:
    retrieve() -> prompt -> LoRA

Outputs:
    results/rag_lora_results.csv
    results/rag_lora_metrics.json

Example:
    python rag_lora_compare.py --limit 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from rouge_score import rouge_scorer

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from config import TEST_FILE
from inference_lora import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_MAX_NEW_TOKENS,
    build_rag_prompt,
    generate_from_prompt,
    generate_summary,
    load_lora_model,
)
from rag import retrieve
from test_lora import ROUGE_NAMES, load_test_rows, score_pair


DEFAULT_OUTPUT_FILE = "results/rag_lora_results.csv"
DEFAULT_METRICS_FILE = "results/rag_lora_metrics.json"


def iter_rows(df: pd.DataFrame):
    iterator = df.iterrows()
    if tqdm is None:
        return iterator
    return tqdm(iterator, total=len(df), desc="Comparing RAG + LoRA")


def average(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row.get(key, 0.0)) for row in rows) / len(rows) if rows else 0.0


def aggregate(rows: list[dict[str, Any]], prefix: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for rouge_name in ROUGE_NAMES:
        metrics[f"{prefix}_{rouge_name}_fmeasure"] = average(
            rows, f"{prefix}_{rouge_name}_fmeasure"
        )
    metrics[f"{prefix}_average_inference_time_seconds"] = average(
        rows, f"{prefix}_inference_time_seconds"
    )
    return metrics


def get_context(article: str, k: int) -> list[str]:
    query = " ".join(article.split()[:120])
    chunks = retrieve(query, k=k)
    return [
        chunk
        for chunk in chunks
        if chunk and not chunk.lower().startswith("no faiss index found")
    ]


def compare(args: argparse.Namespace) -> dict[str, Any]:
    df = load_test_rows(args.test_file, args.limit)
    if df.empty:
        raise ValueError("No test rows available after filtering empty values.")

    output_path = Path(args.output_file)
    metrics_path = Path(args.metrics_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    model, tokenizer, device = load_lora_model(
        adapter_dir=args.adapter_dir,
        base_model_name=args.base_model,
        local_files_only=not args.allow_download,
    )
    scorer = rouge_scorer.RougeScorer(ROUGE_NAMES, use_stemmer=True)

    rows: list[dict[str, Any]] = []
    started_at = time.time()
    for index, row in iter_rows(df):
        article = str(row["input_text"])
        reference = str(row["expected_output"])

        lora_prediction, lora_time = generate_summary(
            article=article,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

        context_chunks = get_context(article, args.k)
        rag_prompt = build_rag_prompt(article, context_chunks)
        rag_prediction, rag_time = generate_from_prompt(
            prompt=rag_prompt,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

        rows.append(
            {
                "row_id": int(index),
                "input_text": article,
                "expected_output": reference,
                "retrieved_context": "\n\n".join(context_chunks),
                "lora_prediction": lora_prediction,
                "rag_lora_prediction": rag_prediction,
                "lora_inference_time_seconds": lora_time,
                "rag_lora_inference_time_seconds": rag_time,
                **score_pair(scorer, reference, lora_prediction, prefix="lora_"),
                **score_pair(scorer, reference, rag_prediction, prefix="rag_lora_"),
            }
        )

    pd.DataFrame(rows).to_csv(output_path, index=False)

    metrics: dict[str, Any] = {
        "samples": len(rows),
        "test_file": args.test_file,
        "adapter_dir": args.adapter_dir,
        "elapsed_seconds": round(time.time() - started_at, 2),
        "output_file": str(output_path),
        "metrics_file": str(metrics_path),
        **aggregate(rows, "lora"),
        **aggregate(rows, "rag_lora"),
    }
    metrics["rougeL_delta_rag_lora_minus_lora"] = (
        metrics["rag_lora_rougeL_fmeasure"] - metrics["lora_rougeL_fmeasure"]
    )
    metrics["time_delta_rag_lora_minus_lora_seconds"] = (
        metrics["rag_lora_average_inference_time_seconds"]
        - metrics["lora_average_inference_time_seconds"]
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare LoRA-only and RAG + LoRA summarization.")
    parser.add_argument("--test-file", default=TEST_FILE)
    parser.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--limit", type=int, default=5, help="Use 0 for all rows.")
    parser.add_argument("--k", type=int, default=3, help="Number of retrieved chunks.")
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--metrics-file", default=DEFAULT_METRICS_FILE)
    parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if args.limit == 0:
        args.limit = None
    return args


def main() -> None:
    metrics = compare(parse_args())
    print("\nLoRA vs RAG + LoRA")
    print("=" * 40)
    for key in [
        "samples",
        "lora_rougeL_fmeasure",
        "rag_lora_rougeL_fmeasure",
        "rougeL_delta_rag_lora_minus_lora",
        "lora_average_inference_time_seconds",
        "rag_lora_average_inference_time_seconds",
        "output_file",
        "metrics_file",
    ]:
        print(f"{key}: {metrics.get(key)}")


if __name__ == "__main__":
    main()
