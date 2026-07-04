"""
==========================================================
Dataset Loader for LoRA Fine-Tuning
Author: Sahil Yadav
==========================================================
"""

import pandas as pd
from datasets import Dataset

from config import USE_SAMPLE



# ---------------------------------------------------------
# Prompt Template
# ---------------------------------------------------------

def format_prompt(article, summary):

    return f"""You are an expert news summarizer.

Summarize the following news article.

### Article

{article}

### Summary

{summary}
"""

# ---------------------------------------------------------
# Read CSV
# ---------------------------------------------------------

def load_csv(file_path, sample_size=None):

    df = pd.read_csv(file_path)

    if USE_SAMPLE and sample_size is not None:
        df = df.head(sample_size)

    df = df.dropna()

    df = df[["input_text", "expected_output"]]

    return df


# ---------------------------------------------------------
# Convert to HuggingFace Dataset
# ---------------------------------------------------------

def create_dataset(file_path, sample_size=None):

    df = load_csv(file_path, sample_size)

    prompts = []

    for _, row in df.iterrows():

        prompts.append(
            format_prompt(
                row["input_text"],
                row["expected_output"]
            )
        )

    dataset = Dataset.from_dict(
        {
            "text": prompts
        }
    )

    return dataset





# ---------------------------------------------------------
# Final Dataset
# ---------------------------------------------------------

def get_dataset(file_path, sample_size=None):

    return create_dataset(
        file_path,
        sample_size
    )

