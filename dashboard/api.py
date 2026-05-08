"""
ClinsightAI - Flask API (Gemini Version)
Connects the HTML dashboard to real RAG + report data.

Setup:
  1. Add GEMINI_API_KEY=AIzaxxxxxxxx to your .env file
  2. pip install flask flask-cors google-generativeai
  3. python dashboard/api.py
  4. Open http://localhost:5000
"""

import json
import logging
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

app = Flask(__name__, static_folder=str(ROOT / "dashboard"))
CORS(app)

# ── Lazy-load RAG (heavy, load once on first request) ─────────────────────────
_rag = None

def get_rag():
    global _rag
    if _rag is None:
        from pipeline.rag_engine import ClinsightRAG
        _rag = ClinsightRAG(
            faiss_path=str(ROOT / "outputs" / "review_index.faiss"),
            reviews_csv=str(ROOT / "data" / "processed" / "full_reviews.csv"),
            report_path=str(ROOT / "outputs" / "clinsightai_report.json"),
        )
        log.info("RAG engine loaded")
    return _rag


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the dashboard HTML."""
    return send_from_directory(str(ROOT / "dashboard"), "clinsightai_dashboard.html")


@app.route("/outputs/<path:filename>")
def outputs(filename):
    return send_from_directory(str(ROOT / "outputs"), filename)


@app.route("/api/report")
def get_report():
    """Return the pipeline report JSON to the dashboard."""
    path = ROOT / "outputs" / "clinsightai_report.json"
    if not path.exists():
        return jsonify({"error": "Run pipeline first: python run_pipeline.py --skip-scrape"}), 404
    with open(path, encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/ask", methods=["POST"])
def ask():
    """
    RAG endpoint — receives question, returns Gemini answer grounded in reviews.
    Body: { "question": "...", "theme": "optional" }
    """
    data = request.get_json()
    if not data or not data.get("question", "").strip():
        return jsonify({"error": "Missing question"}), 400

    if not os.getenv("GROQ_API_KEY"):
        return jsonify({
        "error": "GROQ_API_KEY not set in .env",
        "hint": "Get free key at console.groq.com → no credit card needed"
    }), 503

    try:
        rag = get_rag()
        question = data["question"].strip()
        theme = data.get("theme", "")

        log.info(f"RAG question: {question[:80]}")
        answer = rag.answer(question, theme_context=theme)
        retrieved = rag.retrieve(question, k=15)

        return jsonify({
            "answer": answer,
            "retrieved_count": len(retrieved),
            "model": "llama-3.1-8b-instant via Groq (free)",
            "top_reviews": [
                {
                    "text": r["text"][:200] + ("..." if len(r["text"]) > 200 else ""),
                    "rating": r["rating"],
                    "facility": r["facility"],
                    "similarity": round(r["similarity"], 4),
                }
                for r in retrieved[:3]
            ],
        })

    except FileNotFoundError as e:
        return jsonify({"error": f"Missing file: {e} — run pipeline first"}), 503
    except Exception as e:
        log.error(f"RAG error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/api/status")
def status():
    """Check what's ready."""
    files = {
        "report":       (ROOT / "outputs" / "clinsightai_report.json").exists(),
        "faiss_index":  (ROOT / "outputs" / "review_index.faiss").exists(),
        "reviews":      (ROOT / "data" / "processed" / "full_reviews.csv").exists(),
    }
    api_key = bool(os.getenv("GEMINI_API_KEY"))
    return jsonify({
        "status": "ready" if all(files.values()) and api_key else "incomplete",
        "files": files,
        "gemini_api_key_set": api_key,
        "rag_loaded": _rag is not None,
        "model": "gemini-1.5-flash (free)",
    })


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  ClinsightAI — Flask API (Gemini)")
    print("="*55)
    print(f"  Dashboard : http://localhost:5000")
    print(f"  Report    : http://localhost:5000/api/report")
    print(f"  Ask Claude: POST http://localhost:5000/api/ask")
    print(f"  Status    : http://localhost:5000/api/status")
    print("="*55)

    if not (ROOT / "outputs" / "clinsightai_report.json").exists():
        print("\n⚠  No report — run: python run_pipeline.py --skip-scrape")
    if not os.getenv("GROQ_API_KEY"):
        print("\n⚠  No GEMINI_API_KEY in .env")
        print("   Get free key: aistudio.google.com\n")

    app.run(debug=False, port=5000, host="0.0.0.0")
