# Healthcare NLP Pipeline
### Production-Grade Patient Review Intelligence System

> End-to-end NLP pipeline that transforms unstructured patient reviews into actionable clinical insights using semantic embeddings, unsupervised clustering, vector similarity search, ML risk scoring, and RAG-powered Q&A. Built for hospital and clinic managers to systematically identify operational risks from patient feedback at scale.
>
> Video Link Explaining : https://drive.google.com/file/d/1TWT6QEBVqpm2NxW7s-n394_p188Q4VQS/view?usp=sharing
> Live Website Link : https://healthcare-nlp-pipeline.onrender.com/



[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://python.org)
[![Docker](https://img.shields.io/badge/Docker-Containerized-blue.svg)](https://docker.com)
[![Flask](https://img.shields.io/badge/API-Flask-green.svg)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Solution Overview](#solution-overview)
3. [Architecture](#architecture)
4. [Tech Stack](#tech-stack)
5. [Pipeline Deep Dive](#pipeline-deep-dive)
6. [RAG Engine](#rag-engine)
7. [Risk Scoring](#risk-scoring)
8. [Dashboard & API](#dashboard--api)
9. [Results](#results)
10. [Project Structure](#project-structure)
11. [Quick Start](#quick-start)
12. [API Reference](#api-reference)
13. [Docker](#docker)
14. [Environment Variables](#environment-variables)
15. [Author](#author)

---

## Problem Statement

Hospital and clinic managers receive thousands of patient reviews across platforms like Healthgrades but have no systematic way to identify what is actually hurting their ratings. Manual review is:

- **Slow** — reading 2,900+ reviews manually takes weeks
- **Inconsistent** — different managers notice different things
- **Unscalable** — volume grows faster than human capacity
- **Reactive** — problems are identified after they damage ratings

This pipeline automates the entire process — from raw review ingestion to prioritized risk scoring and AI-powered Q&A — giving managers a data-driven action list in minutes.

---

## Solution Overview

```
INPUT:  2,900+ raw patient reviews from Healthgrades + Kaggle
OUTPUT: Ranked risk themes + AI Q&A grounded in real patient evidence
```

The system answers questions like:
- "What is hurting our ratings the most?"
- "Why are patients giving 1-star reviews?"
- "What specific changes would improve our score?"
- "What are patients saying about our billing process?"

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA COLLECTION                          │
│  Healthgrades Scraper (Selenium + BS4) + Kaggle Datasets   │
│                    2,900+ reviews                           │
└─────────────────────┬───────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────────┐
│                    PREPROCESSING                            │
│  VADER Sentiment · Deduplication · Noise Filtering          │
│  3-star separation · Label noise detection                  │
│                 1,720 clean reviews                         │
└─────────────────────┬───────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────────┐
│                SEMANTIC EMBEDDING                           │
│         Sentence-BERT (all-MiniLM-L6-v2)                   │
│              384-dimensional vectors                        │
└─────────────────────┬───────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────────┐
│             DIMENSIONALITY REDUCTION                        │
│                    UMAP                                     │
│              384-dim → 5-dim                                │
└─────────────────────┬───────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────────┐
│                   CLUSTERING                                │
│                   HDBSCAN                                   │
│         8 themes discovered automatically                   │
│    (no K required — density-based clustering)               │
└─────────────────────┬───────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────────┐
│                 VECTOR INDEXING                             │
│            FAISS (IndexFlatIP)                              │
│         L2-normalized cosine similarity                     │
│           1,720 vectors indexed                             │
└─────────────────────┬───────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────────┐
│                  RISK SCORING                               │
│        Random Forest + Permutation Importance               │
│   Risk = frequency × |rating_impact| × ml_importance       │
│              84.7% classification accuracy                  │
└─────────────────────┬───────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────────┐
│                  RAG Q&A ENGINE                             │
│   FAISS retrieval (top-15) + LLaMA 3.1 via Groq            │
│   Grounded answers from real patient reviews only           │
└─────────────────────┬───────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────────┐
│              FLASK REST API + DASHBOARD                     │
│      HTML/JS + Chart.js · Docker containerized             │
└─────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Technology | Why |
|---|---|---|
| Semantic Embeddings | Sentence-BERT `all-MiniLM-L6-v2` | Best speed/quality for short healthcare text |
| Dimensionality Reduction | UMAP | HDBSCAN degrades in 384-dim space |
| Clustering | HDBSCAN | No need to specify K, handles noise natively |
| Vector Search | FAISS `IndexFlatIP` | L2-normalized = cosine similarity, fast retrieval |
| ML Risk Scoring | Scikit-learn Random Forest | More reliable than standard RF for correlated features |
| Sentiment Analysis | VADER | Fast lexicon-based, works well for short reviews |
| RAG Engine | Custom-built (no LangChain) | Full control over retrieval logic and prompt engineering |
| LLM | LLaMA 3.1 8B via Groq API | Free, fast, no credit card required |
| REST API | Flask + Flask-CORS | Lightweight, production-ready |
| Frontend | Vanilla JS + Chart.js | No framework overhead, fast rendering |
| Containerization | Docker + Docker Compose | One-command deployment on any machine |
| Data Collection | Selenium + BeautifulSoup | Healthgrades physician pages render server-side |
| Language | Python 3.10 | |

---

## Pipeline Deep Dive

### Step 1 — Data Collection (`pipeline/final_scraper_v2.py`)

Scraped 33 verified Healthgrades physician pages using Selenium with `undetected_chromedriver`. Physician pages render reviews server-side in HTML — unlike group directory pages which use React/JSON.

- **Strategy**: Target `/physician/` URLs, not `/group-directory/` URLs
- **Extraction**: JSON blob (`renderPage.providerPageHydrate`) → fallback to HTML parsing
- **Anti-detection**: 4s page load wait + 2-3s random delay between requests
- **Sources**: Healthgrades scrape + Kaggle hospital reviews + Kaggle doctor reviews
- **Total collected**: 2,900+ raw reviews across diverse specialties and star ratings

### Step 2 — Preprocessing (`pipeline/cleaner.py`)

```
Raw: 4,231 rows
→ Smart length filter: 3,049 rows (removed 1,182 noise/UI text entries)
→ Deduplication: 1,838 rows (removed 1,211 exact duplicates)
→ Label noise detection (VADER): 99 reviews flagged (5.4%)
→ 3-star separation: 118 preserved separately (ambiguous sentiment)
→ Main pipeline: 1,720 clean reviews
```

Key decisions:
- **3-star separation**: 3-star reviews have mixed sentiment — keeping them distorts cluster boundaries. Preserved separately for reference
- **Label noise**: Used VADER to flag reviews where text sentiment contradicts the star rating (e.g. positive text with 1 star)
- **Noise patterns**: Removed UI text, navigation elements, credential text that got scraped alongside reviews

### Step 3 — Semantic Embedding (`pipeline/nlp_pipeline.py`)

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(reviews, normalize_embeddings=True)
# Output: (1720, 384) float32 array
```

Why `all-MiniLM-L6-v2`:
- 6-layer distilled BERT — 5x faster than full BERT
- 384-dim vs 768-dim — half the memory
- Trained on 1B+ sentence pairs including medical text
- Cosine similarity works directly with L2-normalized vectors

### Step 4 — Dimensionality Reduction (UMAP)

```python
import umap
reducer = umap.UMAP(n_components=5, n_neighbors=15, min_dist=0.1, metric="cosine")
embeddings_5d = reducer.fit_transform(embeddings_384d)
```

Why UMAP before HDBSCAN:
- HDBSCAN's density estimates degrade in high-dimensional space (curse of dimensionality)
- UMAP preserves local AND global structure better than PCA/t-SNE
- 5 components — enough to preserve semantic structure, low enough for HDBSCAN to work well

### Step 5 — Clustering (HDBSCAN)

```python
import hdbscan
clusterer = hdbscan.HDBSCAN(min_cluster_size=15, min_samples=5, metric="euclidean")
labels = clusterer.fit_predict(embeddings_5d)
# Output: 8 clusters + noise points labeled as -1
```

Why HDBSCAN over KMeans:
- **No K required** — discovers the natural number of themes in the data
- **Handles noise** — outlier reviews labeled -1 instead of forced into wrong clusters
- **Variable density** — works when some themes have 300 reviews and others have 50
- **Hierarchical** — can zoom in/out on cluster granularity

Discovered themes (automatically named by top TF-IDF keywords):
1. Long Wait Times
2. Staff Rudeness & Communication
3. Billing & Insurance Issues
4. Appointment Scheduling
5. Doctor Communication Quality
6. Office Environment
7. Excellent Care Quality
8. Follow-up & Continuity

### Step 6 — FAISS Vector Index

```python
import faiss
import numpy as np

dimension = 384
index = faiss.IndexFlatIP(dimension)  # Inner product = cosine sim for L2-normalized vectors
embeddings_f32 = embeddings.astype(np.float32)
index.add(embeddings_f32)
faiss.write_index(index, "outputs/review_index.faiss")
# 1,720 vectors indexed, ~2.6MB on disk
```

### Step 7 — Risk Scoring (`pipeline/scoring.py`)

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# Train RF to predict star rating from cluster assignment + theme features
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)  # 84.7% accuracy

# Permutation importance — more reliable than standard feature importance
perm_imp = permutation_importance(rf, X_val, y_val, n_repeats=10)

# Risk score formula
risk_score = frequency_pct × abs(rating_impact) × ml_importance
```

Why permutation importance over standard feature importance:
- Standard RF importance is biased toward high-cardinality features
- Permutation importance measures actual impact on model performance
- More reliable for correlated features (themes often co-occur)

---

## RAG Engine

Custom RAG implementation in `pipeline/rag_engine.py` — built from scratch without LangChain.

### How It Works

```
User Question: "Why are patients complaining about wait times?"
        ↓
Sentence-BERT encodes question → 384-dim vector
        ↓
FAISS searches 1,720 review vectors → top-15 most similar
        ↓
Retrieved reviews formatted as numbered context block
        ↓
LLaMA 3.1 receives: system prompt + question + 15 real reviews
        ↓
LLaMA answers ONLY from retrieved reviews, citing specific ones
        ↓
Response: Grounded answer + 1-2 specific action recommendations
```

### Why Custom Instead of LangChain

Building RAG from scratch means:
- Full control over retrieval logic (custom similarity threshold, filtering)
- Custom prompt engineering for healthcare operations context
- Explicit context injection — know exactly what the model sees
- No abstraction overhead — demonstrates understanding of how RAG actually works under the hood

### Prompt Design

```
STRICT RULES:
- Answer ONLY using the patient reviews provided below
- Cite specific review numbers (e.g. "Review #3 mentions...")
- Do NOT make up statistics not present in the reviews
- End with 1-2 specific, actionable recommendations for clinic management
- Be direct and executive-ready
```

This prevents hallucination — the model is explicitly constrained to only use retrieved evidence.

---

## Risk Scoring

Each discovered theme is scored on three dimensions:

| Dimension | Description | Source |
|---|---|---|
| `frequency_pct` | % of total reviews mentioning this theme | Cluster size / total reviews |
| `rating_impact` | How much this theme shifts the average rating | Mean rating of cluster - overall mean |
| `ml_importance` | Random Forest permutation importance score | Scikit-learn permutation_importance |

**Combined Risk Score:**
```
risk_score = frequency_pct × |rating_impact| × ml_importance
```

**Systemic Issue Definition:**
A theme is flagged as systemic if:
- `frequency_pct > 10%` AND
- `|rating_impact| > 0.4 stars`

Themes meeting both thresholds require immediate operational action.

**Improvement Roadmap Prioritization:**
- Quick win: High impact, low effort to fix (e.g. staff training)
- High-effort: High impact, significant operational change required (e.g. scheduling system)
- Reinforce & monitor: Positive themes to protect

---

## Dashboard & API

### Interactive Dashboard (`dashboard/clinsightai_dashboard.html`)

Built with vanilla JS + Chart.js. Four tabs:

1. **Overview** — KPI cards (total reviews, avg rating, themes found, systemic risks, RF accuracy) + top 3 risk theme cards + distribution charts
2. **Risk Themes** — Full sortable table of all themes with risk scores, frequency, rating impact, status
3. **Analytics** — Rating impact bar chart, improvement roadmap, ML feature importance doughnut
4. **Ask Claude** — RAG-powered Q&A interface with retrieved review transparency

### REST API (`dashboard/api.py`)

```python
# Flask API endpoints
GET  /              → Serves dashboard HTML
GET  /api/report    → Full pipeline analysis JSON
POST /api/ask       → RAG Q&A endpoint
GET  /api/status    → Pipeline health check
```

---

## Results

| Metric | Value |
|---|---|
| Total Reviews Processed | 2,900+ |
| Clean Reviews (post-processing) | 1,720 |
| Data Sources | Healthgrades (33 physicians) + 2 Kaggle datasets |
| Themes Discovered | 8 distinct operational themes |
| Random Forest Accuracy | 84.7% |
| Systemic Risk Themes | 3 identified |
| Top Risk: Wait Times | 28.4% of reviews, -1.2 star impact |
| Top Risk: Staff Communication | 21.7% of reviews, -0.95 star impact |
| Top Risk: Billing Issues | 18.2% of reviews, -0.72 star impact |
| Top Driver: Doctor Quality | 31.2% of reviews, +0.82 star impact |

---

## Project Structure

```
healthcare-nlp-pipeline/
├── pipeline/
│   ├── __init__.py
│   ├── cleaner.py              # Preprocessing, label noise, 3-star separation
│   ├── nlp_pipeline.py         # SBERT → UMAP → HDBSCAN → FAISS → scoring
│   ├── scoring.py              # Random Forest + permutation importance + risk scores
│   ├── rag_engine.py           # Custom RAG: FAISS retrieval + Groq LLaMA 3.1
│   ├── explainability.py       # LIME word-level explanations
│   └── final_scraper_v2.py     # Healthgrades physician page scraper
├── dashboard/
│   ├── __init__.py
│   ├── api.py                  # Flask REST API (serves dashboard + RAG endpoint)
│   ├── app.py                  # Streamlit dashboard (alternative UI)
│   └── clinsightai_dashboard.html  # Production HTML/JS dashboard
├── data/
│   ├── raw/                    # Scraped CSVs + Kaggle source files
│   └── processed/
│       ├── main_reviews.csv    # 1,720 clean pipeline-ready reviews
│       ├── full_reviews.csv    # Full dataset including 3-stars
│       └── clinsightai_dataset.csv  # Final merged dataset
├── outputs/
│   ├── clinsightai_report.json # Full pipeline output report
│   ├── review_index.faiss      # FAISS vector index
│   ├── embeddings.npy          # Sentence-BERT embeddings
│   ├── keywords_map.json       # Top TF-IDF keywords per cluster
│   └── executive_summary.txt  # AI-generated executive summary
├── .env.template               # Environment variable template
├── .gitignore
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── run_pipeline.py             # Master pipeline orchestrator
```

---

## Quick Start

### Option 1 — Docker (Recommended, one command)

```bash
# Clone the repository
git clone https://github.com/mokshith9500/healthcare-nlp-pipeline.git
cd healthcare-nlp-pipeline

# Set up environment variables
cp .env.template .env
# Edit .env and add your GROQ_API_KEY (free at console.groq.com)

# Build and run
docker compose up --build

# Open browser
# http://localhost:5000
```

### Option 2 — Local Python

```bash
# Clone the repository
git clone https://github.com/mokshith9500/healthcare-nlp-pipeline.git
cd healthcare-nlp-pipeline

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.template .env
# Edit .env and add your GROQ_API_KEY

# Run the full NLP pipeline
python run_pipeline.py --skip-scrape

# Start the Flask API
python dashboard/api.py

# Open browser
# http://localhost:5000
```

### Option 3 — Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

---

## API Reference

### GET /api/report

Returns the full pipeline analysis report.

```bash
curl http://localhost:5000/api/report
```

Response:
```json
{
  "clinic_summary": {
    "total_reviews_analyzed": 1720,
    "overall_rating_mean": 3.8,
    "themes_discovered": 8,
    "model_performance": {"accuracy": 0.847}
  },
  "theme_analysis": [...],
  "improvement_roadmap": [...]
}
```

### POST /api/ask

RAG-powered Q&A endpoint. Retrieves relevant reviews and generates a grounded answer.

```bash
curl -X POST http://localhost:5000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Why are patients giving low ratings for wait times?"}'
```

Response:
```json
{
  "answer": "Based on the retrieved reviews, patients consistently report...",
  "retrieved_count": 15,
  "model": "llama-3.1-8b-instant via Groq (free)",
  "top_reviews": [
    {
      "text": "Waited 2 hours past my appointment time...",
      "rating": 1,
      "facility": "Dr. Example - Family Medicine CO",
      "similarity": 0.8932
    }
  ]
}
```

### GET /api/status

Health check — returns pipeline status.

```bash
curl http://localhost:5000/api/status
```

Response:
```json
{
  "status": "ready",
  "files": {
    "report": true,
    "faiss_index": true,
    "reviews": true
  },
  "groq_api_key_set": true,
  "rag_loaded": false
}
```

---

## Docker

### Build and Run

```bash
docker compose up --build
```

### Run Without Rebuilding

```bash
docker compose up
```

### Stop

```bash
docker compose down
```

### View Logs

```bash
docker compose logs -f
```

### Rebuild After Code Changes

```bash
docker compose up --build
```

### What the Container Includes

- Python 3.10 slim base image
- All pip dependencies pre-installed
- Code copied into `/app`
- Flask API running on port 5000
- Data and outputs mounted as volumes (persists between runs)

### docker-compose.yml

```yaml
version: '3.8'
services:
  clinsightai:
    build: .
    container_name: clinsightai-app
    ports:
      - "5000:5000"
    env_file:
      - .env
    volumes:
      - ./data:/app/data
      - ./outputs:/app/outputs
      - ./pipeline:/app/pipeline
      - ./dashboard:/app/dashboard
    restart: unless-stopped
```

---

## Environment Variables

Create a `.env` file in the project root (use `.env.template` as reference):

```
GROQ_API_KEY=your_groq_api_key_here
```

| Variable | Required | Description | Where to get |
|---|---|---|---|
| `GROQ_API_KEY` | Yes (for RAG) | Groq API key for LLaMA 3.1 | console.groq.com — free, no credit card |

---

## Running the Full Pipeline

```bash
# Run everything including scraping (requires Chrome + undetected_chromedriver)
python run_pipeline.py

# Skip scraping (use existing data in data/raw/)
python run_pipeline.py --skip-scrape

# Skip both scraping and embedding (use existing outputs)
python run_pipeline.py --skip-scrape --skip-embed
```

Pipeline steps:
1. **Scrape** — collect reviews from Healthgrades + merge Kaggle datasets
2. **Clean** — preprocess, deduplicate, filter noise, separate 3-stars
3. **Embed** — Sentence-BERT embeddings → UMAP → HDBSCAN clustering → FAISS index
4. **Score** — Random Forest training → permutation importance → risk scoring
5. **Report** — Generate `outputs/clinsightai_report.json` + executive summary

---

## Author

**Mokshit Anjani Sreekar Palleboina**
MS Data Science — University of Colorado Boulder

---

## License

MIT License — free to use, modify, and distribute.
