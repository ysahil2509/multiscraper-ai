"""
LoRA inference helper for the CNN/DailyMail summarization adapter.

Examples:
    python inference_lora.py --text "Long article text here..."
    python inference_lora.py --input-file article.txt --adapter-dir lora_model
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Iterable, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import MODEL_NAME


DEFAULT_ADAPTER_DIR = "lora_model"
DEFAULT_MAX_INPUT_TOKENS = 1024
DEFAULT_MAX_NEW_TOKENS = 128


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_dtype(device: torch.device) -> torch.dtype:
    if device.type in {"cuda", "mps"}:
        return torch.float16
    return torch.float32


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def resolve_base_model_name(adapter_dir: str, fallback: str = MODEL_NAME) -> str:
    config_path = Path(adapter_dir) / "adapter_config.json"
    if not config_path.exists():
        return fallback

    with config_path.open("r", encoding="utf-8") as file:
        adapter_config = json.load(file)

    return adapter_config.get("base_model_name_or_path") or fallback


def build_prompt(article: str) -> str:
    return f"""You are an expert news summarizer.

Summarize the following news article.

### Article

{article.strip()}

### Summary

"""


def build_rag_prompt(article: str, context_chunks: Iterable[str]) -> str:
    context = "\n\n".join(chunk.strip() for chunk in context_chunks if chunk and chunk.strip())
    return f"""You are an expert news summarizer.

Use the retrieved context only when it supports the article. Do not invent facts.

### Retrieved Context

{context}

### Article

{article.strip()}

### Summary

"""


def clean_summary(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:text)?|```$", "", cleaned, flags=re.IGNORECASE).strip()

    markers = [
        "### Summary",
        "Summary:",
        "SUMMARY:",
        "Final summary:",
        "Final Summary:",
    ]
    for marker in markers:
        if marker in cleaned:
            cleaned = cleaned.split(marker, 1)[-1].strip()

    cleaned = re.sub(r"^(assistant|model)\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def load_tokenizer(
    tokenizer_source: str,
    fallback_model_name: str,
    local_files_only: bool = True,
):
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            fallback_model_name,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(
    base_model_name: str = MODEL_NAME,
    tokenizer_source: str | None = None,
    local_files_only: bool = True,
):
    device = get_device()
    dtype = get_dtype(device)

    tokenizer = load_tokenizer(
        tokenizer_source=tokenizer_source or base_model_name,
        fallback_model_name=base_model_name,
        local_files_only=local_files_only,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=dtype,
        trust_remote_code=True,
        local_files_only=local_files_only,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, device


def load_lora_model(
    adapter_dir: str = DEFAULT_ADAPTER_DIR,
    base_model_name: Optional[str] = None,
    local_files_only: bool = True,
):
    device = get_device()
    dtype = get_dtype(device)
    base_model_name = base_model_name or resolve_base_model_name(adapter_dir)

    tokenizer = load_tokenizer(
        tokenizer_source=adapter_dir,
        fallback_model_name=base_model_name,
        local_files_only=local_files_only,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=dtype,
        trust_remote_code=True,
        local_files_only=local_files_only,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(
        base_model,
        adapter_dir,
        local_files_only=local_files_only,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.inference_mode()
def generate_from_prompt(
    prompt: str,
    model,
    tokenizer,
    device: torch.device,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
) -> tuple[str, float]:
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": 1.05,
    }
    if temperature and temperature > 0:
        generation_kwargs.update(
            {
                "do_sample": True,
                "temperature": temperature,
                "top_p": 0.9,
            }
        )
    else:
        generation_kwargs["do_sample"] = False

    synchronize_device(device)
    start_time = time.perf_counter()
    output_ids = model.generate(**inputs, **generation_kwargs)
    synchronize_device(device)
    inference_time = time.perf_counter() - start_time

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
    summary = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return clean_summary(summary), inference_time


def generate_summary(
    article: str,
    model,
    tokenizer,
    device: torch.device,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
) -> tuple[str, float]:
    return generate_from_prompt(
        prompt=build_prompt(article),
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with the LoRA summarization adapter.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--text", help="Article text to summarize.")
    input_group.add_argument("--input-file", help="Path to a text file containing the article.")
    parser.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR, help="Path to the saved LoRA adapter.")
    parser.add_argument("--base-model", default=None, help="Optional base model name/path override.")
    parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--json-output", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face downloads instead of using only locally cached files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    article = args.text
    if args.input_file:
        article = Path(args.input_file).read_text(encoding="utf-8")

    model, tokenizer, device = load_lora_model(
        adapter_dir=args.adapter_dir,
        base_model_name=args.base_model,
        local_files_only=not args.allow_download,
    )

    summary, inference_time = generate_summary(
        article=article,
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    if args.json_output:
        print(
            json.dumps(
                {
                    "summary": summary,
                    "inference_time_seconds": round(inference_time, 4),
                    "adapter_dir": args.adapter_dir,
                    "device": str(device),
                },
                indent=2,
            )
        )
        return

    print("\nGenerated Summary\n" + "=" * 40)
    print(summary)
    print(f"\nInference Time: {inference_time:.3f} seconds")


if __name__ == "__main__":
    main()
