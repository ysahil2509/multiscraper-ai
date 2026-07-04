"""
Compare the base Qwen model against the fine-tuned LoRA adapter.

The parent process runs base and LoRA generation in separate child processes.
That avoids local runtime crashes caused by unloading and reloading large models
inside one Python process on some macOS/PyTorch setups.

Outputs:
    results/base_lora_comparison.csv
    results/base_lora_metrics.json
    results/base_lora_summary.md

Example:
    python compare_base_lora.py --limit 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from rouge_score import rouge_scorer

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from config import MODEL_NAME, TEST_FILE
from inference_lora import DEFAULT_ADAPTER_DIR, DEFAULT_MAX_INPUT_TOKENS, DEFAULT_MAX_NEW_TOKENS
from test_lora import ROUGE_NAMES, load_test_rows, score_pair


DEFAULT_OUTPUT_FILE = "results/base_lora_comparison.csv"
DEFAULT_METRICS_FILE = "results/base_lora_metrics.json"
DEFAULT_SUMMARY_FILE = "results/base_lora_summary.md"


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate(rows: list[dict[str, Any]], prefix: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for rouge_name in ROUGE_NAMES:
        key = f"{prefix}_{rouge_name}_fmeasure"
        metrics[key] = average([float(row[key]) for row in rows])
    metrics[f"{prefix}_average_inference_time_seconds"] = average(
        [float(row[f"{prefix}_inference_time_seconds"]) for row in rows]
    )
    metrics[f"{prefix}_average_prediction_words"] = average(
        [float(row[f"{prefix}_prediction_words"]) for row in rows]
    )
    return metrics


def iter_rows(df: pd.DataFrame, desc: str):
    iterator = df.iterrows()
    if tqdm is None:
        return iterator
    return tqdm(iterator, total=len(df), desc=desc)


def write_summary(summary_path: Path, metrics: dict[str, Any]) -> None:
    base_rouge = metrics.get("base_rougeL_fmeasure", 0.0)
    lora_rouge = metrics.get("lora_rougeL_fmeasure", 0.0)
    base_time = metrics.get("base_average_inference_time_seconds", 0.0)
    lora_time = metrics.get("lora_average_inference_time_seconds", 0.0)
    winner = "LoRA" if lora_rouge >= base_rouge else "Base Qwen"

    summary_path.write_text(
        "\n".join(
            [
                "# Base Model vs LoRA Comparison",
                "",
                f"- Samples evaluated: {metrics.get('samples', 0)}",
                f"- Base Qwen ROUGE-L F1: {base_rouge:.4f}",
                f"- LoRA ROUGE-L F1: {lora_rouge:.4f}",
                f"- Base Qwen average inference time: {base_time:.3f}s",
                f"- LoRA average inference time: {lora_time:.3f}s",
                f"- Overall summary: {winner} performed better on ROUGE-L for this run.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def run_generation_worker(args: argparse.Namespace) -> None:
    from inference_lora import generate_summary, load_base_model, load_lora_model

    df = load_test_rows(args.test_file, args.limit)
    if df.empty:
        raise ValueError("No test rows available after filtering empty values.")

    if args.worker_kind == "base":
        model, tokenizer, device = load_base_model(
            base_model_name=args.base_model,
            tokenizer_source=args.adapter_dir,
            local_files_only=not args.allow_download,
        )
        desc = "Generating Base Qwen"
    else:
        model, tokenizer, device = load_lora_model(
            adapter_dir=args.adapter_dir,
            base_model_name=args.base_model,
            local_files_only=not args.allow_download,
        )
        desc = "Generating LoRA"

    rows: list[dict[str, Any]] = []
    for index, row in iter_rows(df, desc):
        prediction, inference_time = generate_summary(
            article=str(row["input_text"]),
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
                "input_text": row["input_text"],
                "expected_output": row["expected_output"],
                f"{args.worker_kind}_prediction": prediction,
                f"{args.worker_kind}_prediction_words": len(prediction.split()),
                f"{args.worker_kind}_inference_time_seconds": inference_time,
            }
        )

    worker_output = Path(args.worker_output)
    worker_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(worker_output, index=False)


def call_worker(args: argparse.Namespace, kind: str, output_path: Path) -> None:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-kind",
        kind,
        "--worker-output",
        str(output_path),
        "--test-file",
        args.test_file,
        "--base-model",
        args.base_model,
        "--adapter-dir",
        args.adapter_dir,
        "--limit",
        str(args.limit or 0),
        "--max-input-tokens",
        str(args.max_input_tokens),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
    ]
    if args.allow_download:
        command.append("--allow-download")

    subprocess.run(command, cwd=Path(__file__).resolve().parent, check=True)


def compare(args: argparse.Namespace) -> dict[str, Any]:
    output_path = Path(args.output_file)
    metrics_path = Path(args.metrics_file)
    summary_path = Path(args.summary_file)
    temp_dir = output_path.parent / ".tmp"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    base_temp = temp_dir / "base_predictions.csv"
    lora_temp = temp_dir / "lora_predictions.csv"

    started_at = time.time()
    call_worker(args, "base", base_temp)
    call_worker(args, "lora", lora_temp)

    base_df = pd.read_csv(base_temp)
    lora_df = pd.read_csv(lora_temp)
    merged = base_df.merge(
        lora_df[["row_id", "lora_prediction", "lora_prediction_words", "lora_inference_time_seconds"]],
        on="row_id",
        how="inner",
    )

    scorer = rouge_scorer.RougeScorer(ROUGE_NAMES, use_stemmer=True)
    rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        reference = str(row["expected_output"])
        base_prediction = str(row["base_prediction"])
        lora_prediction = str(row["lora_prediction"])
        rows.append(
            {
                **row.to_dict(),
                **score_pair(scorer, reference, base_prediction, prefix="base_"),
                **score_pair(scorer, reference, lora_prediction, prefix="lora_"),
            }
        )

    pd.DataFrame(rows).to_csv(output_path, index=False)

    metrics: dict[str, Any] = {
        "samples": len(rows),
        "test_file": args.test_file,
        "base_model": args.base_model,
        "adapter_dir": args.adapter_dir,
        "elapsed_seconds": round(time.time() - started_at, 2),
        "output_file": str(output_path),
        "metrics_file": str(metrics_path),
        "summary_file": str(summary_path),
        **aggregate(rows, "base"),
        **aggregate(rows, "lora"),
    }
    metrics["rougeL_delta_lora_minus_base"] = (
        metrics["lora_rougeL_fmeasure"] - metrics["base_rougeL_fmeasure"]
    )
    metrics["time_delta_lora_minus_base_seconds"] = (
        metrics["lora_average_inference_time_seconds"]
        - metrics["base_average_inference_time_seconds"]
    )

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_summary(summary_path, metrics)

    for temp_file in [base_temp, lora_temp]:
        temp_file.unlink(missing_ok=True)
    try:
        temp_dir.rmdir()
    except OSError:
        pass

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare base Qwen and LoRA summarization.")
    parser.add_argument("--test-file", default=TEST_FILE)
    parser.add_argument("--base-model", default=MODEL_NAME)
    parser.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--limit", type=int, default=5, help="Use 0 for all rows.")
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--metrics-file", default=DEFAULT_METRICS_FILE)
    parser.add_argument("--summary-file", default=DEFAULT_SUMMARY_FILE)
    parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--worker-kind", choices=["base", "lora"], default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.limit == 0:
        args.limit = None
    return args


def main() -> None:
    args = parse_args()
    if args.worker_kind:
        if not args.worker_output:
            raise ValueError("--worker-output is required with --worker-kind.")
        run_generation_worker(args)
        return

    metrics = compare(args)
    print("\nBase Qwen vs LoRA")
    print("=" * 40)
    for key in [
        "samples",
        "base_rougeL_fmeasure",
        "lora_rougeL_fmeasure",
        "rougeL_delta_lora_minus_base",
        "base_average_inference_time_seconds",
        "lora_average_inference_time_seconds",
        "output_file",
        "metrics_file",
        "summary_file",
    ]:
        print(f"{key}: {metrics.get(key)}")


if __name__ == "__main__":
    main()
