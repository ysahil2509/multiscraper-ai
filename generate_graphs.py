"""
Create project graphs from evaluation metrics and trainer logs.

Output:
    results/graphs.png

Example:
    python generate_graphs.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


def configure_matplotlib(results_dir: Path) -> None:
    mpl_dir = Path(tempfile.gettempdir()) / "genai_webscrapper_matplotlib"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_sort_key(path: Path) -> int:
    match = re.search(r"checkpoint-(\d+)", str(path))
    return int(match.group(1)) if match else -1


def load_loss_history(adapter_dir: Path) -> tuple[list[int], list[float]]:
    trainer_states = sorted(
        adapter_dir.glob("checkpoint-*/trainer_state.json"),
        key=checkpoint_sort_key,
    )
    if not trainer_states:
        return [], []

    data = load_json(trainer_states[-1])
    steps: list[int] = []
    losses: list[float] = []
    for row in data.get("log_history", []):
        if "loss" in row and "step" in row:
            steps.append(int(row["step"]))
            losses.append(float(row["loss"]))
    return steps, losses


def collect_rouge_metrics(
    lora_metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    rag_metrics: dict[str, Any],
) -> tuple[list[str], list[float]]:
    labels: list[str] = []
    values: list[float] = []

    if base_metrics:
        labels.extend(["Base Qwen", "LoRA"])
        values.extend(
            [
                float(base_metrics.get("base_rougeL_fmeasure", 0.0)),
                float(base_metrics.get("lora_rougeL_fmeasure", 0.0)),
            ]
        )
    elif lora_metrics:
        labels.append("LoRA")
        values.append(float(lora_metrics.get("rougeL_fmeasure", 0.0)))

    if rag_metrics:
        if "LoRA" not in labels:
            labels.append("LoRA")
            values.append(float(rag_metrics.get("lora_rougeL_fmeasure", 0.0)))
        labels.append("RAG + LoRA")
        values.append(float(rag_metrics.get("rag_lora_rougeL_fmeasure", 0.0)))

    return labels, values


def collect_time_metrics(
    lora_metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    rag_metrics: dict[str, Any],
) -> tuple[list[str], list[float]]:
    labels: list[str] = []
    values: list[float] = []

    if base_metrics:
        labels.extend(["Base Qwen", "LoRA"])
        values.extend(
            [
                float(base_metrics.get("base_average_inference_time_seconds", 0.0)),
                float(base_metrics.get("lora_average_inference_time_seconds", 0.0)),
            ]
        )
    elif lora_metrics:
        labels.append("LoRA")
        values.append(float(lora_metrics.get("average_inference_time_seconds", 0.0)))

    if rag_metrics:
        if "LoRA" not in labels:
            labels.append("LoRA")
            values.append(float(rag_metrics.get("lora_average_inference_time_seconds", 0.0)))
        labels.append("RAG + LoRA")
        values.append(float(rag_metrics.get("rag_lora_average_inference_time_seconds", 0.0)))

    return labels, values


def create_graphs(args: argparse.Namespace) -> Path:
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    configure_matplotlib(results_dir)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lora_metrics = load_json(results_dir / "metrics.json")
    base_metrics = load_json(results_dir / "base_lora_metrics.json")
    rag_metrics = load_json(results_dir / "rag_lora_metrics.json")
    loss_steps, loss_values = load_loss_history(Path(args.adapter_dir))

    rouge_labels, rouge_values = collect_rouge_metrics(lora_metrics, base_metrics, rag_metrics)
    time_labels, time_values = collect_time_metrics(lora_metrics, base_metrics, rag_metrics)

    colors = ["#2563eb", "#059669", "#dc2626", "#7c3aed"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor("#f8fafc")

    axes[0].set_title("ROUGE-L Comparison")
    if rouge_labels:
        axes[0].bar(rouge_labels, rouge_values, color=colors[: len(rouge_labels)])
        axes[0].set_ylim(0, max(0.1, max(rouge_values) * 1.2))
        axes[0].set_ylabel("F1 score")
    else:
        axes[0].text(0.5, 0.5, "Run evaluations first", ha="center", va="center")

    axes[1].set_title("Inference Time Comparison")
    if time_labels:
        axes[1].bar(time_labels, time_values, color=colors[: len(time_labels)])
        axes[1].set_ylim(0, max(0.1, max(time_values) * 1.2))
        axes[1].set_ylabel("Seconds")
    else:
        axes[1].text(0.5, 0.5, "Run evaluations first", ha="center", va="center")

    axes[2].set_title("Training Loss")
    if loss_steps and loss_values:
        axes[2].plot(loss_steps, loss_values, color="#ea580c", linewidth=2)
        axes[2].set_xlabel("Step")
        axes[2].set_ylabel("Loss")
    else:
        axes[2].text(0.5, 0.5, "No trainer_state loss found", ha="center", va="center")

    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(axis="x", labelrotation=15)

    output_path = results_dir / "graphs.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ROUGE, inference-time, and loss graphs.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--adapter-dir", default="lora_model")
    return parser.parse_args()


def main() -> None:
    output_path = create_graphs(parse_args())
    print(f"Saved graphs to {output_path}")


if __name__ == "__main__":
    main()
