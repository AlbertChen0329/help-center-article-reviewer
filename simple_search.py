"""
Lightweight TF-IDF based search engine for the QA knowledge base.
Replaces ChromaDB + sentence-transformers with a pure-Python approach
that is deployment-friendly (no PyTorch, no heavy ML deps).
"""
import json
import math
import re
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Any, Optional


class SimpleSearchEngine:
    """TF-IDF based search engine for QA knowledge base."""

    def __init__(self, data_dir):
        # type: (Path) -> None
        self.data_dir = Path(data_dir) if not isinstance(data_dir, Path) else data_dir
        self._documents = None  # type: Optional[List[Dict[str, Any]]]
        self._tfidf_matrix = None  # type: Optional[List[Dict[str, float]]]
        self._idf = None  # type: Optional[Dict[str, float]]

    def _load_data(self):
        # type: () -> None
        if self._documents is not None:
            return

        json_path = self.data_dir / "qa_knowledge_base.json"
        if not json_path.exists():
            raise FileNotFoundError(
                "Knowledge base JSON not found: {}".format(json_path)
            )

        with open(str(json_path), "r", encoding="utf-8") as f:
            self._documents = json.load(f)

        # Build TF-IDF index
        self._build_index()

    def _tokenize(self, text):
        # type: (str) -> List[str]
        """Simple tokenization: lowercase, split on non-alphanumeric."""
        text = text.lower()
        tokens = re.findall(r'[a-z0-9]+', text)
        return tokens

    def _build_index(self):
        # type: () -> None
        """Build TF-IDF index for all documents."""
        if not self._documents:
            return

        # Compute document frequency
        doc_freq = Counter()  # type: Counter
        doc_tokens = []  # type: List[List[str]]

        for doc in self._documents:
            text = "{} {} {}".format(
                doc.get("question", ""),
                doc.get("answer", ""),
                doc.get("category", "")
            )
            tokens = self._tokenize(text)
            doc_tokens.append(tokens)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_freq[token] += 1

        n_docs = len(self._documents)
        self._idf = {}
        for token, freq in doc_freq.items():
            self._idf[token] = math.log((n_docs + 1) / (freq + 1)) + 1

        # Compute TF-IDF vectors for each document
        self._tfidf_matrix = []
        for tokens in doc_tokens:
            tf = Counter(tokens)
            total = len(tokens) if tokens else 1
            tfidf = {}  # type: Dict[str, float]
            for token, count in tf.items():
                tfidf[token] = (count / total) * self._idf.get(token, 1.0)
            self._tfidf_matrix.append(tfidf)

    def _cosine_similarity(self, vec_a, vec_b):
        # type: (Dict[str, float], Dict[str, float]) -> float
        """Compute cosine similarity between two sparse vectors."""
        common_keys = set(vec_a.keys()) & set(vec_b.keys())
        if not common_keys:
            return 0.0

        dot_product = sum(vec_a[k] * vec_b[k] for k in common_keys)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def search(self, query, top_k=5, min_score=0.1):
        # type: (str, int, float) -> List[Dict[str, Any]]
        """
        Search the knowledge base using TF-IDF similarity.

        Args:
            query: Search query text
            top_k: Number of results to return
            min_score: Minimum similarity threshold

        Returns:
            List of matching results sorted by score descending
        """
        self._load_data()

        if not self._documents or not self._tfidf_matrix or not self._idf:
            return []

        # Compute query TF-IDF vector
        query_tokens = self._tokenize(query)
        tf = Counter(query_tokens)
        total = len(query_tokens) if query_tokens else 1
        query_vec = {}  # type: Dict[str, float]
        for token, count in tf.items():
            query_vec[token] = (count / total) * self._idf.get(token, 1.0)

        # Compute similarities
        scored = []  # type: List[tuple]
        for idx, doc_vec in enumerate(self._tfidf_matrix):
            sim = self._cosine_similarity(query_vec, doc_vec)
            if sim >= min_score:
                scored.append((sim, idx))

        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        # Take top_k results
        results = []  # type: List[Dict[str, Any]]
        for score, idx in scored[:top_k]:
            doc = self._documents[idx]
            results.append({
                "id": doc.get("id", ""),
                "question": doc.get("question", ""),
                "answer": doc.get("answer", ""),
                "category": doc.get("category", ""),
                "tags": doc.get("tags", ""),
                "deeplink": doc.get("deeplink", ""),
                "sop_url": doc.get("sop_url", ""),
                "score": round(score, 4),
            })

        # If no results above threshold, return top-1
        if not results and self._documents:
            all_scores = []
            for idx, doc_vec in enumerate(self._tfidf_matrix):
                sim = self._cosine_similarity(query_vec, doc_vec)
                all_scores.append((sim, idx))
            all_scores.sort(key=lambda x: x[0], reverse=True)
            if all_scores:
                score, idx = all_scores[0]
                doc = self._documents[idx]
                results.append({
                    "id": doc.get("id", ""),
                    "question": doc.get("question", ""),
                    "answer": doc.get("answer", ""),
                    "category": doc.get("category", ""),
                    "tags": doc.get("tags", ""),
                    "deeplink": doc.get("deeplink", ""),
                    "sop_url": doc.get("sop_url", ""),
                    "score": round(score, 4),
                })

        return results
