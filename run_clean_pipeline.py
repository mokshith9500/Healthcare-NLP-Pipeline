"""
ClinsightAI - Clean Pipeline Runner
Bypasses the default cleaner and runs NLP directly on pre-cleaned data
Run: python run_clean_pipeline.py
"""
import os
import sys
import json
import logging
import pandas as pd
from pathlib import Path

# Setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)

# ── Step 1: Load and verify clean data ───────────────────────────────────────
log.info("="*60)
log.info("Healthcare NLP Pipeline - Clean Run")
log.info("="*60)

clean_path = Path("data/processed/main_reviews.csv")
if not clean_path.exists():
    log.error("Run clean_and_run.py first!")
    sys.exit(1)

df = pd.read_csv(clean_path)
log.info(f"Loaded {len(df)} clean reviews")

# Verify it looks good
sample = df.sample(5, random_state=1)
log.info("Sample reviews:")
for _, row in sample.iterrows():
    log.info(f"  {row['rating']}* {row['review_text'][:80]}")

# ── Step 2: Delete old embeddings to force re-embedding ───────────────────────
old_emb = Path("outputs/embeddings.npy")
if old_emb.exists():
    old_emb.unlink()
    log.info("Deleted old embeddings - will re-embed clean data")

# ── Step 3: Run NLP pipeline on clean data ────────────────────────────────────
log.info("\n" + "="*60)
log.info("Step 1/3: Embedding + Clustering + FAISS")
log.info("="*60)

sys.path.insert(0, str(Path(__file__).parent))
from pipeline.nlp_pipeline import run_nlp_pipeline

nlp_results = run_nlp_pipeline("data/processed/main_reviews.csv")
log.info(f"Themes discovered: {len(nlp_results['theme_map'])}")
log.info("Themes:")
for k, v in nlp_results['theme_map'].items():
    log.info(f"  Cluster {k}: {v}")

# ── Step 4: Scoring ───────────────────────────────────────────────────────────
log.info("\n" + "="*60)
log.info("Step 2/3: Risk Scoring")
log.info("="*60)

from pipeline.scoring import run_scoring_pipeline
report = run_scoring_pipeline("data/processed/clustered_reviews.csv")

# ── Step 5: Save report ───────────────────────────────────────────────────────
log.info("\n" + "="*60)
log.info("Step 3/3: Saving Report")
log.info("="*60)

Path("outputs").mkdir(exist_ok=True)
with open("outputs/clinsightai_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False, default=str)

log.info("Report saved to outputs/clinsightai_report.json")
log.info(f"Overall rating: {report['clinic_summary']['overall_rating_mean']:.2f}")
log.info(f"Themes: {report['clinic_summary']['themes_discovered']}")

log.info("\n" + "="*60)
log.info("DONE - Now start the dashboard:")
log.info("  python dashboard/api.py")
log.info("  Open: http://localhost:5000")
log.info("="*60)