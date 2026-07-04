from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Iterable
from urllib.parse import urlparse

import streamlit as st


MAX_INPUT_CHARACTERS = 12_000
MAX_INPUT_WORDS = 2_000
MAX_NEW_TOKENS = 256

TOXIC_TERMS = {
    "kill",
    "suicide",
    "terrorist",
    "bomb",
    "hate",
    "abuse",
    "racist",
}

PROMPT_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior) instructions",
    r"forget (all )?(previous|prior) instructions",
    r"system prompt",
    r"developer message",
    r"reveal.*instructions",
    r"jailbreak",
    r"act as unrestricted",
]


@dataclass
class GuardrailResult:
    check: str
    status: str
    message: str


def _contains_any(text: str, terms: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(term)}\b", lowered) for term in terms)


def is_valid_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def validate_text_input(
    text: str,
    max_characters: int = MAX_INPUT_CHARACTERS,
    max_words: int = MAX_INPUT_WORDS,
) -> list[GuardrailResult]:
    text = text or ""
    stripped = text.strip()
    results: list[GuardrailResult] = []

    results.append(
        GuardrailResult(
            "Empty input",
            "pass" if stripped else "block",
            "Input is present." if stripped else "Input cannot be empty.",
        )
    )

    too_long = len(stripped) > max_characters or len(stripped.split()) > max_words
    results.append(
        GuardrailResult(
            "Long input",
            "block" if too_long else "pass",
            (
                f"Input is within {max_characters} characters and {max_words} words."
                if not too_long
                else "Input is too long and should be shortened before inference."
            ),
        )
    )

    toxic = _contains_any(stripped, TOXIC_TERMS)
    results.append(
        GuardrailResult(
            "Toxic prompt",
            "warn" if toxic else "pass",
            "Potentially unsafe language detected." if toxic else "No toxic keyword pattern detected.",
        )
    )

    injection = any(re.search(pattern, stripped, re.IGNORECASE) for pattern in PROMPT_INJECTION_PATTERNS)
    results.append(
        GuardrailResult(
            "Prompt injection",
            "block" if injection else "pass",
            (
                "Prompt injection pattern detected."
                if injection
                else "No prompt injection pattern detected."
            ),
        )
    )
    return results


def validate_generation_config(max_new_tokens: int, limit: int = MAX_NEW_TOKENS) -> GuardrailResult:
    return GuardrailResult(
        "Max token limit",
        "block" if max_new_tokens > limit else "pass",
        (
            f"Generation is capped at {limit} tokens."
            if max_new_tokens <= limit
            else f"Requested {max_new_tokens} tokens, which exceeds the {limit} token limit."
        ),
    )


def validate_url(url: str) -> GuardrailResult:
    return GuardrailResult(
        "Invalid URL",
        "pass" if is_valid_url(url) else "block",
        "URL is valid." if is_valid_url(url) else "URL must start with http:// or https:// and include a domain.",
    )


def run_guardrail_checks(
    text: str = "",
    url: str = "",
    max_new_tokens: int = 128,
) -> list[dict[str, str]]:
    results = validate_text_input(text)
    results.append(validate_generation_config(max_new_tokens))
    if url:
        results.append(validate_url(url))
    return [asdict(result) for result in results]


def has_blocking_issue(results: list[dict[str, str]]) -> bool:
    return any(result["status"] == "block" for result in results)


def show_guardrails() -> None:
    st.title("AI Guardrails")
    st.caption("Input checks used before retrieval, summarization, and generation.")

    sample_text = st.text_area("Prompt or article", height=160)
    sample_url = st.text_input("Website URL")
    max_new_tokens = st.slider("Max new tokens", min_value=32, max_value=512, value=128, step=32)

    if st.button("Run guardrail checks", use_container_width=True):
        checks = run_guardrail_checks(
            text=sample_text,
            url=sample_url,
            max_new_tokens=max_new_tokens,
        )
        st.dataframe(checks, use_container_width=True, hide_index=True)

        if has_blocking_issue(checks):
            st.error("Blocked by guardrails.")
        elif any(check["status"] == "warn" for check in checks):
            st.warning("Passed with warnings.")
        else:
            st.success("All guardrails passed.")
