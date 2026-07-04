import pandas as pd

from rag import build_index, retrieve
from parse import parse_with_ollama
from evaluation import evaluate

print("Loading CNN DailyMail Dataset...")

train = pd.read_csv("dataset/train_clean.csv")

print(f"Total Samples: {len(train)}")

print("\nBuilding FAISS Vector Database...")

articles = train["input_text"].tolist()[:500]

build_index(articles)

print("✅ FAISS Index Built Successfully!")

# -----------------------------
# Ask Question
# -----------------------------

query = input("\nEnter your question: ")

# -----------------------------
# Retrieve
# -----------------------------

retrieved = retrieve(query)

context = "\n".join(retrieved)

print("\n============================")
print("Retrieved Context")
print("============================\n")

print(context[:1500])

# -----------------------------
# Generate Answer
# -----------------------------

print("\nGenerating Answer using Llama3...\n")

answer = parse_with_ollama([context], query)

print("============================")
print("Generated Answer")
print("============================\n")

print(answer)

# -----------------------------
# ROUGE Evaluation
# -----------------------------

reference = train.iloc[0]["expected_output"]

score = evaluate(reference, answer)

print("\n============================")
print("ROUGE Score")
print("============================\n")

print(score)