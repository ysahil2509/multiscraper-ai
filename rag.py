from __future__ import annotations

import os
import pickle
import re
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_FILE = "faiss_index.bin"
DOC_FILE = "documents.pkl"

model: SentenceTransformer | None = None
index = None
documents: list[str] = []


def get_embedding_model() -> SentenceTransformer | None:
    global model
    if model is not None:
        return model

    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
        return model
    except Exception as exc:
        print(f"Embedding model unavailable offline; using lexical retrieval fallback. Details: {exc}")
        return None


def save_documents(text_chunks: list[str]) -> None:
    with open(DOC_FILE, "wb") as file:
        pickle.dump(text_chunks, file)


def load_documents() -> bool:
    global documents
    if not Path(DOC_FILE).exists():
        return False
    with open(DOC_FILE, "rb") as file:
        documents = pickle.load(file)
    return True


def build_index(text_chunks):
    global index, documents

    documents = [str(chunk) for chunk in text_chunks if str(chunk).strip()]
    if not documents:
        print("No text provided.")
        return

    embedding_model = get_embedding_model()
    if embedding_model is None:
        save_documents(documents)
        print("Saved documents for lexical retrieval fallback.")
        return

    print(f"Building index using {len(documents)} chunks...")
    embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype("float32"))
    faiss.write_index(index, INDEX_FILE)
    save_documents(documents)
    print("FAISS index saved successfully.")


def load_index() -> bool:
    global index

    if not load_documents():
        return False

    embedding_model = get_embedding_model()
    if embedding_model is None or not Path(INDEX_FILE).exists():
        return False

    index = faiss.read_index(INDEX_FILE)
    print("FAISS index loaded successfully.")
    return True


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def lexical_retrieve(query: str, k: int = 3) -> list[str]:
    if not documents and not load_documents():
        return ["No document index found. Please build the index first."]

    query_counts = Counter(tokenize(query))
    if not query_counts:
        return documents[:k]

    scored: list[tuple[float, str]] = []
    for doc in documents:
        doc_counts = Counter(tokenize(doc))
        overlap = sum(min(count, doc_counts.get(term, 0)) for term, count in query_counts.items())
        norm = max(1, len(doc_counts))
        scored.append((overlap / norm, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for score, doc in scored[:k] if score > 0] or documents[:k]


def retrieve(query, k=3):
    global index

    embedding_model = get_embedding_model()
    if embedding_model is None:
        return lexical_retrieve(query, k=k)

    if index is None and not load_index():
        return lexical_retrieve(query, k=k)

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    _, indices = index.search(query_embedding.astype("float32"), k)
    results = []
    for idx in indices[0]:
        if 0 <= idx < len(documents):
            results.append(documents[idx])

    return results or lexical_retrieve(query, k=k)
