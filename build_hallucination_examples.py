"""
Build a compact hallucination example table from LoRA evaluation results.

Output:
    hallucination_analysis.md

Example:
    python build_hallucination_examples.py --limit 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_RESULTS_FILE = "results/lora_results.csv"
DEFAULT_OUTPUT_FILE = "hallucination_analysis.md"


def truncate(text: str, max_chars: int = 180) -> str:
    cleaned = " ".join(str(text).replace("|", "/").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def hallucination_label(row: pd.Series) -> str:
    prediction = str(row.get("lora_prediction", "")).strip()
    rouge_l = float(row.get("rougeL_fmeasure", 0.0))

    if not prediction:
        return "Yes - empty or unusable prediction"
    if rouge_l < 0.15:
        return "High - weak overlap with reference"
    if rouge_l < 0.35:
        return "Medium - partial mismatch or missing facts"
    return "Low - mostly aligned with reference"


def build_table(results_file: Path, output_file: Path, limit: int) -> None:
    if not results_file.exists():
        raise FileNotFoundError(
            f"{results_file} not found. Run test_lora.py before building hallucination examples."
        )

    df = pd.read_csv(results_file).head(limit)
    rows = [
        "# Hallucination Analysis",
        "",
        "RAG reduces hallucination risk by grounding generation in retrieved document chunks. "
        "The table below uses LoRA evaluation outputs and ROUGE-L overlap as a quick review signal.",
        "",
        "| Input | Reference | Prediction | Hallucination |",
        "|---|---|---|---|",
    ]

    for _, row in df.iterrows():
        rows.append(
            "| {input_text} | {reference} | {prediction} | {label} |".format(
                input_text=truncate(row.get("input_text", "")),
                reference=truncate(row.get("expected_output", "")),
                prediction=truncate(row.get("lora_prediction", "")),
                label=hallucination_label(row),
            )
        )

    rows.extend(
        [
            "",
            "Review rule: low ROUGE or unsupported added facts should be manually checked as hallucination risk.",
            "",
        ]
    )
    output_file.write_text("\n".join(rows), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create hallucination example table from LoRA results.")
    parser.add_argument("--results-file", default=DEFAULT_RESULTS_FILE)
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--limit", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_table(Path(args.results_file), Path(args.output_file), args.limit)
    print(f"Updated {args.output_file}")


if __name__ == "__main__":
    main()
