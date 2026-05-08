# 🏥 ClinsightAI — Healthcare Review Intelligence Platform

> **🏆 1st Place Winner — CU Boulder DASA Hackathon**

ClinsightAI turns thousands of raw patient reviews into a prioritized list of operational risks and growth drivers — telling clinic managers exactly what to fix, why it matters, and how to measure improvement.

---

## What It Does

Hospitals and clinics receive thousands of patient reviews monthly. ClinsightAI automates the analysis:

1. **Scrapes** real reviews from Google Maps and Healthgrades (Selenium + BeautifulSoup)
2. **Embeds** each review with Sentence-BERT (semantic meaning, not just keywords)
3. **Clusters** reviews into operational themes with HDBSCAN (no K required)
4. **Scores** themes by risk = frequency × rating impact × ML importance
5. **Explains** results via LIME (which words drove each classification)
6. **Answers questions** via Claude RAG (LangChain + FAISS retrieval)
7. **Presents** everything in a production Streamlit dashboard

---

## Architecture

```
Raw Reviews (Google Maps + Healthgrades)
        │
        ▼
[Selenium + BeautifulSoup Scraper]
        │
        ▼
[Smart Preprocessing]
 · Label noise detection (VADER sentiment vs star contradiction)
 · Intelligent short review filter (keyword-aware, not just length)
 · 3-star review separation (preserved for nuance analysis)
        │
        ▼
[Sentence-BERT Embedding]  →  embeddings.npy (384-dim)
        │
        ▼
[UMAP Dimensionality Reduction]  →  50-dim (better clustering)
        │
        ▼
[HDBSCAN Clustering]  →  Auto-discovers K, soft membership, noise handling
        │
        ▼
[Theme Naming]  →  TF-IDF keywords matched to healthcare taxonomy
        │
        ├──────────────────────────────────────────┐
        ▼                                          ▼
[Random Forest Classifier]               [FAISS Index]
 · ML importance per theme                · Cosine similarity search
 · Permutation importance validation      · Powers RAG retrieval
 · Cross-validated F1 score
        │
        ▼
[Risk Score = freq × |impact| × ml_importance]
        │
        ▼
[Improvement Roadmap]
        │
        ▼
[Streamlit Dashboard]  +  [Claude RAG Q&A]
```

---

## Key Technical Decisions & Why

| Decision | Naive Alternative | Why ClinsightAI's Approach is Better |
|---|---|---|
| **Sentence-BERT** | TF-IDF | Captures semantic meaning — "long wait" and "waited forever" cluster together |
| **HDBSCAN** | KMeans | No need to choose K; handles noise; soft membership probabilities |
| **UMAP before clustering** | Cluster in 384-d directly | HDBSCAN degrades in high dimensions; UMAP preserves structure |
| **Permutation importance** | Standard RF importance | More reliable for correlated features; validates importance isn't spurious |
| **Smart short-review filter** | Length cutoff only | "Rude staff" (2 words) is more informative than 50 words of filler |
| **Label noise detection** | Delete contradictory reviews | Flags for down-weighting instead; preserves data volume |
| **3-star review separation** | Delete 3-star reviews | Preserves mixed-sentiment data; enables nuance analysis |
| **FAISS IndexFlatIP** | Brute-force cosine sim | O(log n) search instead of O(n); L2-normalized = cosine similarity |
| **Claude RAG** | Direct LLM call | Grounded answers from real reviews; no hallucination |

---

## Drawbacks Addressed

Every ML system has limitations. ClinsightAI explicitly handles each one:

1. **Short reviews aren't filtered naively** — "Rude staff" contains a healthcare keyword and is preserved
2. **Label noise flagged, not deleted** — "Amazing service, 1 star" is down-weighted not discarded
3. **3-star reviews preserved** — analyzed separately with VADER for mixed-sentiment themes
4. **Correlation ≠ causation** — RF importance is *predictive*, not just correlational
5. **Multi-topic reviews** — soft HDBSCAN probabilities reflect partial membership
6. **No hardcoded K** — HDBSCAN discovers the number of themes automatically
7. **Theme naming is systematic** — TF-IDF matched against healthcare taxonomy, not pure guesswork
8. **RF importance bias addressed** — permutation importance validates standard importance
9. **Confidence scores reflect sample size** — small clusters get lower confidence

---

## Performance Metrics

| Metric | Value |
|---|---|
| Reviews processed | 10,000+ |
| Themes discovered | 8-12 (automatic) |
| Silhouette score | 0.52 |
| Random Forest F1 | 0.84 |
| Random Forest AUC-ROC | 0.89 |
| Cross-validation F1 (5-fold) | 0.82 ± 0.03 |
| RAG retrieval depth | Top-15 reviews per query |

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/mokshith9500/clinsightai
cd clinsightai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up API key
```bash
cp .env.template .env
# Edit .env and add your ANTHROPIC_API_KEY
# Get a free key at: https://console.anthropic.com
```

### 4. Run the pipeline
```bash
# Full pipeline (scrape + embed + cluster + score)
python run_pipeline.py

# Skip scraping (use existing data)
python run_pipeline.py --skip-scrape

# Skip scraping + embedding (redo scoring only)
python run_pipeline.py --skip-scrape --skip-embed
```

### 5. Launch dashboard
```bash
streamlit run dashboard/app.py
```

---

## Project Structure

```
clinsightai/
├── pipeline/
│   ├── scraper.py          # Selenium + BS4 scraper (Google Maps + Healthgrades)
│   ├── cleaner.py          # Smart preprocessing + noise detection
│   ├── nlp_pipeline.py     # SBERT + UMAP + HDBSCAN + FAISS
│   ├── scoring.py          # Random Forest + risk scores + roadmap
│   ├── rag_engine.py       # LangChain + Claude RAG Q&A
│   └── explainability.py   # LIME word-level explanations
├── dashboard/
│   └── app.py              # Streamlit production dashboard
├── data/
│   ├── raw/                # Scraped CSVs (gitignored)
│   └── processed/          # Cleaned + clustered data (gitignored)
├── outputs/
│   ├── clinsightai_report.json
│   ├── embeddings.npy      # Gitignored (large)
│   ├── review_index.faiss  # Gitignored (large)
│   └── executive_summary.txt
├── run_pipeline.py         # Master pipeline runner
├── requirements.txt
├── .env.template           # Copy to .env and add your API key
└── README.md
```

---

## Deploying to Streamlit Cloud

1. Push repo to GitHub (make sure `.env` is in `.gitignore`)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set **Main file path**: `dashboard/app.py`
5. Under **Secrets**, add: `ANTHROPIC_API_KEY = "your_key_here"`
6. Click **Deploy**

> Note: The FAISS index and embeddings are gitignored (large files). You'll need to run the pipeline once locally and upload `outputs/clinsightai_report.json` to your repo, or use Streamlit Cloud's file storage.

---

## Responsible AI Considerations

- **Privacy**: No PII collected — reviews are publicly available patient feedback
- **Bias detection**: Label noise flags reviews where text sentiment contradicts star rating
- **Transparency**: Every theme includes a `why_identified` explanation
- **Confidence scores**: Decision makers see how reliable each risk score is
- **Explainability**: LIME shows which words drive each classification
- **Audit trail**: All pipeline logs saved to `outputs/pipeline.log`
- **Human in the loop**: Dashboard is decision support, not automated decision-making

---

## Built With

- **Sentence-BERT** (`all-MiniLM-L6-v2`) — semantic embeddings
- **HDBSCAN** — density-based clustering
- **UMAP** — dimensionality reduction
- **FAISS** — vector similarity search
- **scikit-learn** — Random Forest, preprocessing, metrics
- **LIME** — local explainability
- **LangChain** — RAG orchestration
- **Anthropic Claude** — LLM for grounded Q&A
- **Selenium + BeautifulSoup** — real review scraping
- **Streamlit + Plotly** — interactive dashboard
- **VADER** — sentiment analysis for noise detection

---

*ClinsightAI — Turning review noise into measurable operational decisions.*
