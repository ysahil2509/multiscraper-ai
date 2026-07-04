from __future__ import annotations

import io
import os
import re
from pathlib import Path

import google.generativeai as genai
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pdfminer.high_level import extract_text
from youtube_transcript_api import YouTubeTranscriptApi

from guardrails import has_blocking_issue, run_guardrail_checks, show_guardrails, validate_url


RESULTS_DIR = Path("results")
DATASET_DIR = Path("dataset")


st.set_page_config(page_title="Multiscraper AI", layout="wide")


st.markdown(
    """
    <style>
    :root {
        --ink: #111827;
        --muted: #64748b;
        --line: #dbe4ef;
        --surface: #ffffff;
        --surface-soft: #f8fafc;
        --teal: #0f766e;
        --teal-dark: #115e59;
        --indigo: #4f46e5;
        --amber: #d97706;
    }
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(15, 118, 110, 0.10), transparent 32rem),
            linear-gradient(180deg, #f8fafc 0%, #eef4f8 100%);
        color: var(--ink);
    }
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }
    section[data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.94);
        border-right: 1px solid var(--line);
        box-shadow: 4px 0 24px rgba(15, 23, 42, 0.04);
    }
    h1, h2, h3 {
        letter-spacing: 0;
    }
    h2, h3 {
        color: var(--ink);
    }
    p, label, .stMarkdown {
        color: var(--ink);
    }
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
    }
    div[data-testid="stMetricValue"] {
        color: var(--teal-dark);
        font-weight: 800;
    }
    .stTextInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] > div,
    .stFileUploader section,
    div[data-baseweb="radio"] {
        border-radius: 8px;
    }
    .stTextInput input:focus,
    .stTextArea textarea:focus {
        border-color: var(--teal);
        box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.12);
    }
    .stButton > button {
        background: linear-gradient(135deg, var(--teal), var(--indigo));
        color: #ffffff;
        border: 0;
        border-radius: 8px;
        min-height: 44px;
        font-weight: 700;
        box-shadow: 0 12px 24px rgba(15, 118, 110, 0.20);
        transition: transform 120ms ease, box-shadow 120ms ease, filter 120ms ease;
    }
    .stButton > button:hover {
        filter: brightness(0.97);
        color: #ffffff;
        transform: translateY(-1px);
        box-shadow: 0 16px 28px rgba(79, 70, 229, 0.20);
    }
    .stButton > button:active {
        transform: translateY(0);
    }
    .hero-band {
        position: relative;
        overflow: hidden;
        background:
            linear-gradient(135deg, rgba(15, 118, 110, 0.96), rgba(79, 70, 229, 0.88)),
            #0f766e;
        border: 1px solid rgba(255, 255, 255, 0.28);
        border-radius: 8px;
        padding: 28px;
        margin-bottom: 20px;
        box-shadow: 0 18px 42px rgba(15, 23, 42, 0.18);
    }
    .hero-band:after {
        content: "";
        position: absolute;
        inset: auto -8rem -9rem auto;
        width: 24rem;
        height: 24rem;
        background: rgba(255, 255, 255, 0.12);
        border-radius: 999px;
    }
    .hero-band h1 {
        position: relative;
        margin: 0;
        color: #ffffff;
        font-size: 2.45rem;
        line-height: 1.05;
    }
    .hero-band p {
        position: relative;
        margin: 10px 0 0;
        color: rgba(255, 255, 255, 0.88);
        max-width: 760px;
        font-size: 1.02rem;
    }
    .hero-actions {
        position: relative;
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 18px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        min-height: 32px;
        padding: 6px 11px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.16);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.25);
        font-size: 0.86rem;
        font-weight: 700;
    }
    .tool-card {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 18px;
        margin: 0 0 16px;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
    }
    .tool-card h3 {
        margin: 0 0 6px;
        font-size: 1.08rem;
    }
    .tool-card p {
        margin: 0;
        color: var(--muted);
    }
    .mini-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 18px;
    }
    .mini-card {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 14px;
    }
    .mini-card strong {
        display: block;
        color: var(--ink);
        margin-bottom: 4px;
    }
    .mini-card span {
        color: var(--muted);
        font-size: 0.92rem;
    }
    .section-label {
        color: var(--teal-dark);
        font-weight: 800;
        text-transform: uppercase;
        font-size: 0.76rem;
        letter-spacing: 0.04em;
        margin-bottom: 5px;
    }
    div[data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        background: rgba(255, 255, 255, 0.82);
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 10px 16px;
    }
    .stTabs [aria-selected="true"] {
        border-color: rgba(15, 118, 110, 0.45);
        color: var(--teal-dark);
    }
    @media (max-width: 760px) {
        .hero-band {
            padding: 22px;
        }
        .hero-band h1 {
            font-size: 2rem;
        }
        .mini-grid {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_dataset(path: str, rows: int = 500) -> pd.DataFrame:
    return pd.read_csv(path).head(rows)


@st.cache_resource(show_spinner="Loading LoRA model...")
def cached_lora_model(adapter_dir: str):
    from inference_lora import load_lora_model

    return load_lora_model(adapter_dir=adapter_dir, local_files_only=True)


def configure_google() -> None:
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-band">
            <div class="section-label" style="color:rgba(255,255,255,.78);">Research automation workspace</div>
            <h1>Multiscraper AI</h1>
            <p>RAG, LoRA summarization, dataset review, evaluation results, and guardrail checks in one workspace.</p>
            <div class="hero-actions">
                <span class="status-pill">RAG-ready</span>
                <span class="status-pill">LoRA evaluation</span>
                <span class="status-pill">Guardrail checks</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tool_intro(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="tool-card">
            <div class="section-label">Active tool</div>
            <h3>{title}</h3>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def extract_video_id(video_link: str) -> str | None:
    match = re.search(r"(?:v=|/)([0-9A-Za-z_-]{11})(?:[?&].*)?$", video_link)
    return match.group(1) if match else None


def extract_languages(video_id: str) -> list[str]:
    try:
        if hasattr(YouTubeTranscriptApi, "list_transcripts"):
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
            return sorted({transcript.language_code for transcript in transcript_list})

        api = YouTubeTranscriptApi()
        transcript_list = api.list(video_id)
        return sorted({transcript.language_code for transcript in transcript_list})
    except Exception as exc:
        st.error(f"Transcript language error: {exc}")
        return []


def extract_transcript(video_id: str, language: str) -> str:
    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=[language])
        else:
            api = YouTubeTranscriptApi()
            transcript = api.fetch(video_id, languages=[language])

        lines = []
        for item in transcript:
            if isinstance(item, dict):
                lines.append(str(item.get("text", "")))
            else:
                lines.append(str(getattr(item, "text", "")))
        return " ".join(line for line in lines if line)
    except Exception as exc:
        st.error(f"Transcript error: {exc}")
        return ""


def generate_general_summary(text: str) -> str:
    text = text[:8000]
    api_key = os.getenv("GOOGLE_API_KEY")

    if api_key:
        try:
            model = genai.GenerativeModel(model_name="gemini-2.0-flash")
            response = model.generate_content("Summarize this content:\n" + text)
            return response.text.strip()
        except Exception:
            pass

    try:
        from langchain_ollama import OllamaLLM

        model = OllamaLLM(model="llama3", temperature=0)
        return str(model.invoke("Summarize this content:\n" + text)).strip()
    except Exception as exc:
        return f"Summary error: {exc}"


def render_youtube() -> None:
    render_tool_intro(
        "YouTube Video Summarizer",
        "Paste a public YouTube link, choose an available transcript language, and generate a concise summary.",
    )
    input_col, preview_col = st.columns([1.1, 0.9], vertical_alignment="top")

    with input_col:
        video_link = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
        st.caption("The app reads transcript text when captions are available.")

    video_id = extract_video_id(video_link) if video_link else None

    if video_link and not video_id:
        st.error("Please enter a valid YouTube URL.")
        return

    if not video_id:
        with preview_col:
            st.info("Add a YouTube URL to preview the video thumbnail and transcript languages.")
        return

    languages = extract_languages(video_id)
    if not languages:
        st.warning("No transcripts available.")
        return

    with preview_col:
        st.image(f"https://img.youtube.com/vi/{video_id}/0.jpg", use_container_width=True)
        st.metric("Transcript languages", len(languages))

    selected_language = input_col.selectbox("Transcript language", languages)
    if input_col.button("Summarize video", use_container_width=True):
        with st.spinner("Reading transcript and drafting summary..."):
            transcript = extract_transcript(video_id, selected_language)
        if transcript:
            st.progress(1.0, text=f"Transcript ready: {len(transcript.split()):,} words")
            summary = generate_general_summary(transcript)
            st.chat_message("assistant").write(summary)


def render_lora() -> None:
    from inference_lora import DEFAULT_MAX_NEW_TOKENS, generate_summary

    render_tool_intro(
        "LoRA Summarizer",
        "Compare local fine-tuned adapters and generate summaries with guardrail validation before inference.",
    )
    settings_col, article_col = st.columns([0.36, 0.64], vertical_alignment="top")
    with settings_col:
        adapter_dir = st.selectbox("Adapter", ["lora_model", "lora_model_100"], index=0)
        max_new_tokens = st.slider("Max summary tokens", 32, 256, DEFAULT_MAX_NEW_TOKENS, step=32)
        st.metric("Target length", f"{max_new_tokens} tokens")
        st.caption("Longer summaries may take more time on local hardware.")

    with article_col:
        article = st.text_area("Article", height=300, placeholder="Paste the article or scraped content here...")

    article_words = len(article.split())
    c1, c2, c3 = st.columns(3)
    c1.metric("Input words", f"{article_words:,}")
    c2.metric("Adapter", adapter_dir.replace("_", " "))
    c3.metric("Guardrails", "Enabled")

    if st.button("Generate LoRA summary", use_container_width=True, disabled=not article.strip()):
        checks = run_guardrail_checks(text=article, max_new_tokens=max_new_tokens)
        if has_blocking_issue(checks):
            st.dataframe(checks, use_container_width=True, hide_index=True)
            st.error("Input blocked by guardrails.")
            return

        with st.spinner("Loading adapter and generating summary..."):
            model, tokenizer, device = cached_lora_model(adapter_dir)
            summary, inference_time = generate_summary(
                article=article,
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_new_tokens=max_new_tokens,
            )
        left, right = st.columns(2)
        left.metric("Inference time", f"{inference_time:.3f}s")
        right.metric("Summary words", len(summary.split()))
        st.chat_message("assistant").write(summary)


def build_text_index(text: str) -> int:
    from rag import build_index
    from scrape import split_dom_content

    chunks = split_dom_content(text)
    build_index(chunks)
    return len(chunks)


def answer_from_index(query: str) -> tuple[str, str]:
    from evaluation import evaluate
    from parse import parse_with_ollama
    from rag import retrieve

    retrieved = retrieve(query)
    context = "\n\n".join(retrieved)
    answer = parse_with_ollama([context], query)
    if not answer or not answer.strip():
        return context, ""

    try:
        score = evaluate(context[:500], answer)
        rouge_line = f"ROUGE-1: {score['rouge1'].fmeasure:.3f} | ROUGE-L: {score['rougeL'].fmeasure:.3f}"
    except Exception:
        rouge_line = ""
    return context, f"{answer}\n\n{rouge_line}".strip()


def render_parser() -> None:
    render_tool_intro(
        "PDF / Website RAG",
        "Index a PDF or website, then ask questions against the retrieved content with optional evaluation scores.",
    )
    parser_mode = st.radio("Source", ["PDF file", "Website URL"], horizontal=True)

    if parser_mode == "Website URL":
        from scrape import clean_body_content, extract_body_content, scrape_website

        url = st.text_input("Website URL", placeholder="https://example.com/article")
        if url:
            url_check = validate_url(url)
            if url_check.status == "block":
                st.error(url_check.message)
                return

        if url and st.button("Scrape and index website", use_container_width=True):
            with st.spinner("Scraping website and building vector index..."):
                html = scrape_website(url)
                cleaned = clean_body_content(extract_body_content(html))
            st.session_state.dom_content = cleaned
            chunk_count = build_text_index(cleaned)
            st.success(f"Website indexed with {chunk_count} chunks.")

    if parser_mode == "PDF file":
        uploaded = st.file_uploader("Upload PDF", type=["pdf"])
        if uploaded is not None and uploaded.size > 20 * 1024 * 1024:
            st.error("Maximum PDF size is 20 MB.")
            return

        if uploaded and st.button("Process and index PDF", use_container_width=True):
            with st.spinner("Extracting PDF text and building vector index..."):
                text = extract_text(io.BytesIO(uploaded.getvalue()))
            st.session_state.dom_content = text
            chunk_count = build_text_index(text)
            st.success(f"PDF indexed with {chunk_count} chunks.")

    if "dom_content" not in st.session_state:
        st.info("Index a PDF or website first. The question box appears after content is ready.")
        return

    st.markdown(
        """
        <div class="mini-grid">
            <div class="mini-card"><strong>1. Indexed</strong><span>Your source content is chunked and searchable.</span></div>
            <div class="mini-card"><strong>2. Retrieved</strong><span>Relevant passages are shown in context.</span></div>
            <div class="mini-card"><strong>3. Answered</strong><span>The parser responds using the indexed material.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    query = st.chat_input("Ask about the indexed content")
    if query:
        checks = run_guardrail_checks(text=query)
        if has_blocking_issue(checks):
            st.dataframe(checks, use_container_width=True, hide_index=True)
            return

        st.chat_message("user").write(query)
        context, answer = answer_from_index(query)
        with st.expander("Retrieved context"):
            st.write(context)

        if answer:
            st.chat_message("assistant").write(answer)
        else:
            st.warning("No relevant answer was generated.")


def render_dataset() -> None:
    render_tool_intro(
        "CNN/DailyMail Dataset",
        "Preview clean dataset splits, build a searchable article index, and query indexed training examples.",
    )
    train_path = DATASET_DIR / "train_clean.csv"
    validation_path = DATASET_DIR / "validation_clean.csv"
    test_path = DATASET_DIR / "test_clean.csv"

    train = load_dataset(str(train_path), rows=500)
    validation = load_dataset(str(validation_path), rows=500)
    test = load_dataset(str(test_path), rows=500)

    col1, col2, col3 = st.columns(3)
    col1.metric("Training preview", f"{len(train):,}")
    col2.metric("Validation preview", f"{len(validation):,}")
    col3.metric("Testing preview", f"{len(test):,}")

    tab_train, tab_validation, tab_test = st.tabs(["Training", "Validation", "Testing"])
    with tab_train:
        st.dataframe(train.head(10), use_container_width=True)
    with tab_validation:
        st.dataframe(validation.head(10), use_container_width=True)
    with tab_test:
        st.dataframe(test.head(10), use_container_width=True)

    index_rows = st.slider("Rows to index", 100, 2000, 500, step=100)
    if st.button("Build dataset index", use_container_width=True):
        from rag import build_index

        with st.spinner("Building searchable dataset index..."):
            articles = pd.read_csv(train_path, usecols=["input_text"]).head(index_rows)["input_text"].dropna().tolist()
            build_index(articles)
        st.success(f"Indexed {len(articles)} dataset articles.")

    query = st.chat_input("Ask about indexed dataset articles")
    if query:
        context, answer = answer_from_index(query)
        with st.expander("Retrieved context"):
            st.write(context)
        st.chat_message("assistant").write(answer or "No answer generated.")


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        import json

        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def render_results() -> None:
    render_tool_intro(
        "Results Dashboard",
        "Track summarization quality, inference speed, and comparison files generated by your evaluation scripts.",
    )
    metrics = read_json(RESULTS_DIR / "metrics.json")
    base_metrics = read_json(RESULTS_DIR / "base_lora_metrics.json")
    rag_metrics = read_json(RESULTS_DIR / "rag_lora_metrics.json")

    col1, col2, col3 = st.columns(3)
    col1.metric("LoRA ROUGE-L", f"{metrics.get('rougeL_fmeasure', 0):.3f}")
    col2.metric("Avg inference", f"{metrics.get('average_inference_time_seconds', 0):.3f}s")
    col3.metric("Samples", metrics.get("samples", 0))

    comparison_tab, graph_tab, files_tab = st.tabs(["Comparisons", "Graph", "Result Files"])

    with comparison_tab:
        if base_metrics:
            st.markdown("#### Base Qwen vs LoRA")
            b1, b2, b3 = st.columns(3)
            b1.metric("Base ROUGE-L", f"{base_metrics.get('base_rougeL_fmeasure', 0):.3f}")
            b2.metric("LoRA ROUGE-L", f"{base_metrics.get('lora_rougeL_fmeasure', 0):.3f}")
            b3.metric("Delta", f"{base_metrics.get('rougeL_delta_lora_minus_base', 0):.3f}")

        if rag_metrics:
            st.markdown("#### LoRA vs RAG + LoRA")
            r1, r2, r3 = st.columns(3)
            r1.metric("LoRA ROUGE-L", f"{rag_metrics.get('lora_rougeL_fmeasure', 0):.3f}")
            r2.metric("RAG + LoRA ROUGE-L", f"{rag_metrics.get('rag_lora_rougeL_fmeasure', 0):.3f}")
            r3.metric("Delta", f"{rag_metrics.get('rougeL_delta_rag_lora_minus_lora', 0):.3f}")

    with graph_tab:
        graph_path = RESULTS_DIR / "graphs.png"
        if graph_path.exists():
            st.image(str(graph_path), use_container_width=True)
        else:
            st.info("Run graph generation to populate this panel.")

    with files_tab:
        for csv_name in ["lora_results.csv", "base_lora_comparison.csv", "rag_lora_results.csv"]:
            csv_path = RESULTS_DIR / csv_name
            if csv_path.exists():
                with st.expander(csv_name):
                    st.dataframe(pd.read_csv(csv_path).head(20), use_container_width=True)


def main() -> None:
    configure_google()
    render_header()

    st.sidebar.markdown("### Multiscraper AI")
    st.sidebar.caption("Pick a workspace tool and run the flow from source to answer.")
    tool_choice = st.sidebar.radio(
        "Choose a tool",
        [
            "YouTube Summarizer",
            "LoRA Summarizer",
            "PDF / Website RAG",
            "Results Dashboard",
            "CNN Dataset",
            "Guardrails",
        ],
    )
    st.sidebar.divider()
    st.sidebar.markdown("**Session state**")
    st.sidebar.caption("Indexed content ready" if "dom_content" in st.session_state else "No indexed content yet")

    if tool_choice == "LoRA Summarizer":
        render_lora()
    elif tool_choice == "PDF / Website RAG":
        render_parser()
    elif tool_choice == "Results Dashboard":
        render_results()
    elif tool_choice == "CNN Dataset":
        render_dataset()
    elif tool_choice == "YouTube Summarizer":
        render_youtube()
    elif tool_choice == "Guardrails":
        show_guardrails()


if __name__ == "__main__":
    main()
