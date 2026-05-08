"""
ClinsightAI — RAG Engine (Groq Version)
Free, no credit card needed. Uses Llama 3.1 via Groq + FAISS.

Setup:
  1. Go to console.groq.com → sign up free → create API key
  2. Add to .env: GROQ_API_KEY=gsk_xxxxxxxx
  3. pip install groq
"""

import json
import logging
import os
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
log = logging.getLogger(__name__)

SBERT_MODEL = "all-MiniLM-L6-v2"
TOP_K = 15
GROQ_MODEL = "llama-3.1-8b-instant"


class ClinsightRAG:
    def __init__(
        self,
        faiss_path: str = "outputs/review_index.faiss",
        reviews_csv: str = "data/processed/full_reviews.csv",
        report_path: str = "outputs/clinsightai_report.json",
    ):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found in .env\n"
                "Get a free key at: console.groq.com"
            )
        self.groq = Groq(api_key=api_key)

        log.info("Loading Sentence-BERT...")
        self.sbert = SentenceTransformer(SBERT_MODEL)

        log.info("Loading FAISS index...")
        self.index = faiss.read_index(faiss_path)

        log.info("Loading reviews...")
        self.reviews_df = pd.read_csv(reviews_csv)

        log.info("Loading report...")
        with open(report_path, encoding="utf-8") as f:
            self.report = json.load(f)

        log.info(f"RAG engine ready — {self.index.ntotal} vectors indexed")

    def retrieve(self, query: str, k: int = TOP_K) -> list:
        vec = self.sbert.encode([query], normalize_embeddings=True).astype(np.float32)
        distances, indices = self.index.search(vec, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            row = self.reviews_df.iloc[idx]
            results.append({
                "text": str(row.get("review_text", "")),
                "rating": int(row.get("rating", 0)),
                "facility": str(row.get("facility", "Unknown")),
                "source": str(row.get("source", "")),
                "similarity": float(dist),
            })
        return results

    def build_context(self, reviews: list) -> str:
        lines = []
        for i, r in enumerate(reviews, 1):
            stars = "★" * r["rating"] + "☆" * (5 - r["rating"])
            lines.append(
                f"{i}. [{stars} {r['rating']}/5 | {r['facility']}]\n"
                f'   "{r["text"]}"'
            )
        return "\n\n".join(lines)

    def answer(self, question: str, theme_context: str = "") -> str:
        retrieved = self.retrieve(question, k=TOP_K)
        context = self.build_context(retrieved)

        summary = self.report["clinic_summary"]
        total = summary.get("total_reviews_analyzed", 0)
        avg_rating = summary.get("overall_rating_mean", 0)

        prompt = f"""You are ClinsightAI, an expert healthcare operations analyst.
You have been given {total} real patient reviews. Overall average rating: {avg_rating}/5.
{f"Focus area: {theme_context}" if theme_context else ""}

STRICT RULES:
- Answer ONLY using the patient reviews provided below
- Cite specific review numbers (e.g. "Review #3 mentions...")
- Do NOT make up statistics not present in the reviews
- End with 1-2 specific, actionable recommendations for clinic management
- Be direct and executive-ready

QUESTION: {question}

RETRIEVED PATIENT REVIEWS (from {self.index.ntotal} total, selected by semantic similarity):

{context}

Analyze these reviews and answer the question with specific insights and action recommendations."""

        try:
            response = self.groq.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=800,
            )
            return response.choices[0].message.content
        except Exception as e:
            log.error(f"Groq API error: {e}")
            raise


# ── Singleton for Flask ───────────────────────────────────────────────────────
_rag_instance = None


def get_rag_engine() -> ClinsightRAG:
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = ClinsightRAG()
    return _rag_instance


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rag = ClinsightRAG()
    questions = [
        "Why are patients unhappy about wait times?",
        "What billing complaints do patients have?",
        "What do patients love most about their care?",
    ]
    for q in questions:
        print(f"\nQ: {q}")
        print(f"A: {rag.answer(q)}")
        print("-" * 60)
