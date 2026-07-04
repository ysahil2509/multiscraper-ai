# Multiscraper AI

Multiscraper AI is a Streamlit workspace for AI-assisted scraping, summarization, retrieval-augmented generation, LoRA evaluation, dataset inspection, and guardrail checks.

## Features

- YouTube transcript summarization with transcript language selection
- PDF and website indexing for RAG-style question answering
- Local LoRA summarization workflow
- CNN/DailyMail dataset preview and indexing tools
- Evaluation dashboard for ROUGE scores and inference timing
- Guardrail checks for safer user inputs
- Professional Streamlit dashboard UI

## Project Structure

```text
.
├── app.py                         # Streamlit application
├── scrape.py                      # Website scraping helpers
├── parse.py                       # Ollama parsing helpers
├── rag.py                         # Vector index and retrieval utilities
├── inference_lora.py              # LoRA model loading and inference
├── guardrails.py                  # Input validation and safety checks
├── generate_graphs.py             # Evaluation visualization script
├── requirements.txt               # Python dependencies
├── dataset/                       # Local dataset files, ignored by Git
└── results/                       # Generated reports, ignored by Git
```

## Requirements

- Python 3.10 or newer
- Streamlit
- Ollama, if you want to use the local LLM fallback
- A Google Gemini API key, if you want Gemini-based summarization

## Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/YOUR_USERNAME/multiscraper-ai.git
cd multiscraper-ai
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create your environment file:

```bash
cp .env.example .env
```

Then update `.env` with your API key:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

## Run the App

```bash
streamlit run app.py
```

Open the local Streamlit URL shown in the terminal.

## Data and Models

Large files are intentionally excluded from GitHub:

- `dataset/*.csv`
- `lora_model/`
- `lora_model_100/`
- `documents.pkl`
- `faiss_index.bin`
- generated files in `results/`

Keep these files locally, download them separately, or publish them through a release asset, cloud storage, Hugging Face, or Git LFS if you need to share them.

Expected local dataset files:

```text
dataset/train_clean.csv
dataset/validation_clean.csv
dataset/test_clean.csv
```

Expected local LoRA folders, if using the LoRA summarizer:

```text
lora_model/
lora_model_100/
```

## Common Commands

Run the Streamlit app:

```bash
streamlit run app.py
```

Generate evaluation graphs:

```bash
python3 generate_graphs.py
```

Run LoRA comparison:

```bash
python3 compare_base_lora.py
```

## GitHub Upload Checklist

Before publishing, verify:

- `.env` is not committed
- virtual environments are not committed
- large datasets and model checkpoints are not committed
- `README.md` explains setup and usage
- `requirements.txt` is up to date
- the app starts with `streamlit run app.py`

## License

Add a license before making the repository public if you want others to reuse the code.
