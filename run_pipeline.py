"""
ClinsightAI — Master Pipeline Runner
Runs the complete end-to-end pipeline:
  1. Scrape Google Maps + Healthgrades
  2. Clean + preprocess
  3. Embed + cluster + FAISS index
  4. Score + roadmap
  5. Generate executive summary via Claude RAG

Usage:
  python run_pipeline.py                    # Full pipeline
  python run_pipeline.py --skip-scrape      # Skip scraping (use existing data)
  python run_pipeline.py --skip-scrape --skip-embed  # Only redo scoring
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("outputs/pipeline.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)


def banner(text: str):
    log.info("\n" + "=" * 60)
    log.info(f"  {text}")
    log.info("=" * 60)


def run_pipeline(skip_scrape: bool = False, skip_embed: bool = False):
    Path("outputs").mkdir(exist_ok=True)
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    # ── Step 1: Scrape ───────────────────────────────────────────────────────
    if not skip_scrape:
        banner("Step 1/5: Scraping Reviews")
        from pipeline.scraper import scrape_all
        df = scrape_all(headless=True)
        if df.empty:
            log.error("Scraping returned no data. Check network/selectors.")
            sys.exit(1)
        log.info(f"Scraped {len(df)} raw reviews")
    else:
        banner("Step 1/5: Scraping SKIPPED (using existing data)")

    # ── Step 2: Clean ────────────────────────────────────────────────────────
    banner("Step 2/5: Cleaning & Preprocessing")
    from pipeline.cleaner import preprocess
    main_df, three_star_df, full_df = preprocess()
    log.info(f"Clean data: {len(main_df)} main reviews, {len(three_star_df)} three-star")

    if len(main_df) < 100:
        log.warning(
            f"Only {len(main_df)} reviews after cleaning — "
            "clustering may not work well. Need at least 200 reviews."
        )

    # ── Step 3: NLP Pipeline ─────────────────────────────────────────────────
    if not skip_embed:
        banner("Step 3/5: Embedding + Clustering + FAISS Index")
        from pipeline.nlp_pipeline import run_nlp_pipeline
        nlp_results = run_nlp_pipeline("data/processed/main_reviews.csv")
        log.info(
            f"Clustering done: {nlp_results['n_clusters']} themes | "
            f"Silhouette: {nlp_results['silhouette_score']:.3f}"
        )
    else:
        banner("Step 3/5: NLP Pipeline SKIPPED (using cached embeddings)")

    # ── Step 4: Scoring ──────────────────────────────────────────────────────
    banner("Step 4/5: ML Scoring + Risk Scores + Roadmap")
    from pipeline.scoring import run_scoring_pipeline
    report = run_scoring_pipeline("data/processed/clustered_reviews.csv")
    log.info(f"Report generated: {len(report['theme_analysis'])} themes scored")

    # ── Step 5: Executive Summary via Claude ─────────────────────────────────
    banner("Step 5/5: Generating Executive Summary via Claude RAG")
    try:
        from pipeline.rag_engine import ClinsightRAG
        rag = ClinsightRAG()
        exec_summary = rag.generate_executive_summary()
        log.info("Executive summary generated")
        print("\n" + "─" * 60)
        print("EXECUTIVE SUMMARY PREVIEW:")
        print("─" * 60)
        print(exec_summary[:500] + "...")
    except Exception as e:
        log.warning(f"Executive summary generation skipped: {e}")
        log.warning("Make sure ANTHROPIC_API_KEY is set in .env")

    # ── Done ─────────────────────────────────────────────────────────────────
    banner("Pipeline Complete!")
    log.info("Output files:")
    for f in Path("outputs").glob("*"):
        log.info(f"  {f}")
    log.info("\nRun: streamlit run dashboard/app.py")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ClinsightAI Pipeline")
    parser.add_argument("--skip-scrape", action="store_true",
                        help="Skip scraping, use existing raw data")
    parser.add_argument("--skip-embed", action="store_true",
                        help="Skip embedding/clustering, use cached")
    args = parser.parse_args()

    run_pipeline(skip_scrape=args.skip_scrape, skip_embed=args.skip_embed)
