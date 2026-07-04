"""
Evaluate the LoRA summarization adapter on a CSV test split.

Outputs:
    results/lora_results.csv
    results/metrics.json

Examples:
    python test_lora.py --limit 10
    python test_lora.py --test-file dataset/test_clean.csv --adapter-dir lora_model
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
except Exception:  # pragma: no cover - tqdm is optional for CLI comfort.
    tqdm = None

from config import TEST_FILE
from inference_lora import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_MAX_NEW_TOKENS,
    generate_summary,
    load_lora_model,
)


DEFAULT_RESULTS_DIR = "results"
DEFAULT_OUTPUT_FILE = f"{DEFAULT_RESULTS_DIR}/lora_results.csv"
DEFAULT_METRICS_FILE = f"{DEFAULT_RESULTS_DIR}/metrics.json"
ROUGE_NAMES = ["rouge1", "rouge2", "rougeL"]


def load_test_rows(test_file: str, limit: int | None) -> pd.DataFrame:
    df = pd.read_csv(test_file)
    required_columns = {"input_text", "expected_output"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {test_file}: {sorted(missing)}")

    df = df.dropna(subset=["input_text", "expected_output"]).reset_index(drop=True)
    if limit:
        df = df.head(limit)
    return df


def score_pair(
    scorer: rouge_scorer.RougeScorer,
    reference: str,
    prediction: str,
    prefix: str = "",
) -> dict[str, float]:
    scores = scorer.score(str(reference), str(prediction))
    flattened: dict[str, float] = {}
    for metric_name, score in scores.items():
        name = f"{prefix}{metric_name}" if prefix else metric_name
        flattened[f"{name}_precision"] = score.precision
        flattened[f"{name}_recall"] = score.recall
        flattened[f"{name}_fmeasure"] = score.fmeasure
    return flattened


def average_numeric_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}

    metric_keys = [
        key
        for key, value in rows[0].items()
        if isinstance(value, (int, float)) and key != "row_id"
    ]
    return {
        key: sum(float(row.get(key, 0.0)) for row in rows) / len(rows)
        for key in metric_keys
    }


def iter_rows(df: pd.DataFrame):
    iterator = df.iterrows()
    if tqdm is None:
        return iterator
    return tqdm(iterator, total=len(df), desc="Evaluating LoRA")


def evaluate_lora(args: argparse.Namespace) -> dict[str, Any]:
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

    results: list[dict[str, Any]] = []
    started_at = time.time()
    for index, row in iter_rows(df):
        prediction, inference_time = generate_summary(
            article=str(row["input_text"]),
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

        metric_row = score_pair(scorer, row["expected_output"], prediction)
        results.append(
            {
                "row_id": int(index),
                "input_text": row["input_text"],
                "expected_output": row["expected_output"],
                "lora_prediction": prediction,
                "reference_words": len(str(row["expected_output"]).split()),
                "prediction_words": len(prediction.split()),
                "inference_time_seconds": inference_time,
                **metric_row,
            }
        )

    pd.DataFrame(results).to_csv(output_path, index=False)

    averages = average_numeric_metrics(results)
    metrics: dict[str, Any] = {
        **averages,
        "samples": len(results),
        "average_inference_time_seconds": averages.get("inference_time_seconds", 0.0),
        "elapsed_seconds": round(time.time() - started_at, 2),
        "test_file": args.test_file,
        "adapter_dir": args.adapter_dir,
        "device": str(device),
        "output_file": str(output_path),
        "metrics_file": str(metrics_path),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LoRA predictions and ROUGE metrics.")
    parser.add_argument("--test-file", default=TEST_FILE, help="CSV file with input_text and expected_output columns.")
    parser.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR, help="Path to the saved LoRA adapter.")
    parser.add_argument("--base-model", default=None, help="Optional base model name/path override.")
    parser.add_argument("--limit", type=int, default=10, help="Number of examples to evaluate. Use 0 for all rows.")
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE, help="CSV path for per-row predictions and scores.")
    parser.add_argument("--metrics-file", default=DEFAULT_METRICS_FILE, help="JSON path for aggregate metrics.")
    parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face downloads instead of using only locally cached files.",
    )
    args = parser.parse_args()
    if args.limit == 0:
        args.limit = None
    return args


def main() -> None:
    metrics = evaluate_lora(parse_args())

    print("\nLoRA Metrics")
    print("=" * 40)
    for key in [
        "samples",
        "rouge1_fmeasure",
        "rouge2_fmeasure",
        "rougeL_fmeasure",
        "average_inference_time_seconds",
        "elapsed_seconds",
        "output_file",
        "metrics_file",
    ]:
        value = metrics.get(key)
        if value is not None:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
