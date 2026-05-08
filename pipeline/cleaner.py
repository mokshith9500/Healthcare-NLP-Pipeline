"""
ClinsightAI — Data Cleaner & Preprocessor
Handles label noise, short review filtering (intelligently),
3-star ambiguity, deduplication, and sentiment contradiction detection.

Overcomes drawbacks:
- Short review filtering uses keyword + sentiment context, not just length
- Label noise detected via VADER sentiment vs star rating contradiction
- 3-star reviews preserved separately with their own handling
"""

import re
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

log = logging.getLogger(__name__)

# ── Healthcare-specific short-but-meaningful keywords ───────────────────────
# These short reviews are clinically meaningful even if < 10 words
IMPORTANT_SHORT_KEYWORDS = {
    "wait", "waiting", "rude", "billing", "billing error", "long wait",
    "dirty", "clean", "parking", "helpful", "friendly", "rushed",
    "ignored", "excellent", "terrible", "amazing", "awful", "negligent",
    "malpractice", "infection", "misdiagnosis", "overcharged", "charged",
    "insurance", "pain", "emergency", "urgent", "slow", "fast", "professional",
    "unprofessional", "compassionate", "caring", "cold", "dismissive",
    "attentive", "knowledgeable", "incompetent", "thorough", "rushed"
}


def load_raw_data(data_dir: str = "data/raw") -> pd.DataFrame:
    """Load all raw CSV files from the data/raw directory."""
    raw_dir = Path(data_dir)
    csv_files = list(raw_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}. Run scraper.py first."
        )

    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        log.info(f"Loaded {len(df)} rows from {f.name}")
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    log.info(f"Total raw rows loaded: {len(combined)}")
    return combined


def is_meaningful_short_review(text: str, rating: int) -> bool:
    """
    Smart short review filter — overcomes the naive length-only cutoff.

    A short review is kept if:
    - It contains at least one high-signal healthcare keyword
    - OR it's a strong sentiment signal (1 or 5 stars with clear text)
    """
    text_lower = text.lower()
    word_count = len(text.split())

    # If it's long enough, always keep
    if word_count >= 10:
        return True

    # If it's extremely short (1-2 words) with no meaning, drop
    if word_count <= 2:
        return False

    # Check for meaningful healthcare keywords
    for kw in IMPORTANT_SHORT_KEYWORDS:
        if kw in text_lower:
            return True

    # Extreme ratings with some text are meaningful
    if rating in (1, 5) and word_count >= 4:
        return True

    return False


def detect_label_noise(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect label noise: reviews where the text sentiment strongly
    contradicts the star rating.

    Example: Rating=1, Text="Amazing doctor, truly wonderful care"
    → This is noisy — likely a rating mistake or cultural behavior.

    We don't delete these — we DOWN-WEIGHT them by flagging them.
    This is better than deletion because:
    1. The text is still real patient data
    2. We preserve the information but reduce its influence
    """
    analyzer = SentimentIntensityAnalyzer()
    noise_flags = []

    for _, row in df.iterrows():
        text = str(row["review_text"])
        rating = row["rating"]
        compound = analyzer.polarity_scores(text)["compound"]

        # Strong positive text + very low rating = noise
        if compound > 0.5 and rating <= 2:
            noise_flags.append(True)
        # Strong negative text + very high rating = noise
        elif compound < -0.5 and rating >= 4:
            noise_flags.append(True)
        else:
            noise_flags.append(False)

    df["is_label_noise"] = noise_flags
    noise_count = sum(noise_flags)
    log.info(f"Label noise detected: {noise_count} reviews ({noise_count/len(df)*100:.1f}%)")
    return df


def handle_three_star_reviews(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Handle 3-star reviews intelligently instead of just deleting them.

    Approach:
    - Preserve 3-star reviews in a separate DataFrame for nuance analysis
    - Use VADER to split them: positive compound → lean positive, negative → lean negative
    - Main pipeline uses 1-2 and 4-5 star reviews only (clean labels)
    - 3-star reviews are analyzed separately for mixed-sentiment themes
    """
    analyzer = SentimentIntensityAnalyzer()

    three_star = df[df["rating"] == 3].copy()
    main_df = df[df["rating"] != 3].copy()

    # Classify 3-star reviews by sentiment
    def classify_three_star(text):
        score = analyzer.polarity_scores(str(text))["compound"]
        if score > 0.1:
            return "mixed_positive"
        elif score < -0.1:
            return "mixed_negative"
        return "truly_neutral"

    three_star["three_star_class"] = three_star["review_text"].apply(classify_three_star)

    log.info(
        f"3-star reviews: {len(three_star)} preserved separately | "
        f"Main pipeline: {len(main_df)} reviews"
    )
    return main_df, three_star


def clean_text(text: str) -> str:
    """
    Clean individual review text.
    Removes: HTML artifacts, excessive punctuation, URLs, repeated chars.
    Preserves: Medical terms, all meaningful words.
    """
    if not isinstance(text, str):
        return ""

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Remove non-ASCII characters that are just encoding artifacts
    text = text.encode("ascii", "ignore").decode("ascii")

    # Remove repeated punctuation (!!!! → !)
    text = re.sub(r"([!?,.]){3,}", r"\1", text)

    return text


def preprocess(data_dir: str = "data/raw", output_dir: str = "data/processed") -> tuple:
    """
    Full preprocessing pipeline.

    Returns:
    - main_df: Clean 1-2 and 4-5 star reviews (for clustering + ML)
    - three_star_df: 3-star reviews with sentiment classification
    - full_df: All reviews (for FAISS index and RAG)
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Load
    raw_df = load_raw_data(data_dir)
    initial_count = len(raw_df)

    # 2. Standardize columns
    required_cols = ["review_text", "rating", "source", "facility"]
    for col in required_cols:
        if col not in raw_df.columns:
            if col == "source":
                raw_df["source"] = "unknown"
            elif col == "facility":
                raw_df["facility"] = "Unknown Facility"
            else:
                raise ValueError(f"Missing required column: {col}")

    # 3. Drop rows with null text or rating
    raw_df = raw_df.dropna(subset=["review_text", "rating"])

    # 4. Ensure rating is integer 1-5
    raw_df["rating"] = pd.to_numeric(raw_df["rating"], errors="coerce")
    raw_df = raw_df.dropna(subset=["rating"])
    raw_df["rating"] = raw_df["rating"].round().astype(int)
    raw_df = raw_df[raw_df["rating"].between(1, 5)]

    # 5. Clean review text
    raw_df["review_text"] = raw_df["review_text"].apply(clean_text)

    # 6. Smart short review filter (overcomes naive length cutoff)
    mask = raw_df.apply(
        lambda r: is_meaningful_short_review(r["review_text"], r["rating"]),
        axis=1
    )
    raw_df = raw_df[mask]
    log.info(f"After smart length filter: {len(raw_df)} (removed {initial_count - len(raw_df)})")

    # 7. Deduplicate (exact text duplicates)
    before_dedup = len(raw_df)
    raw_df = raw_df.drop_duplicates(subset=["review_text"])
    log.info(f"After dedup: {len(raw_df)} (removed {before_dedup - len(raw_df)} duplicates)")

    # 8. Detect label noise — don't delete, flag for down-weighting
    raw_df = detect_label_noise(raw_df)

    # 9. Handle 3-star reviews
    main_df, three_star_df = handle_three_star_reviews(raw_df)

    # 10. Add VADER sentiment scores to all reviews
    analyzer = SentimentIntensityAnalyzer()
    for df in [main_df, three_star_df]:
        df["vader_compound"] = df["review_text"].apply(
            lambda t: analyzer.polarity_scores(str(t))["compound"]
        )

    # 11. Create binary target for classifier (excluding noisy labels)
    # Use only non-noisy reviews for classification
    clean_main = main_df[~main_df["is_label_noise"]].copy()
    clean_main["is_negative"] = (clean_main["rating"] <= 2).astype(int)

    # Save processed data
    main_df.to_csv(f"{output_dir}/main_reviews.csv", index=False)
    three_star_df.to_csv(f"{output_dir}/three_star_reviews.csv", index=False)
    clean_main.to_csv(f"{output_dir}/clean_for_ml.csv", index=False)

    # Save full combined (for FAISS — we want all reviews indexed)
    full_df = pd.concat([raw_df], ignore_index=True)
    full_df.to_csv(f"{output_dir}/full_reviews.csv", index=False)

    log.info(f"""
    ╔══════════════════════════════════════╗
    ║     Preprocessing Complete           ║
    ╠══════════════════════════════════════╣
    ║ Raw input:        {initial_count:>6} reviews      ║
    ║ After cleaning:   {len(raw_df):>6} reviews      ║
    ║ Main pipeline:    {len(main_df):>6} reviews      ║
    ║ 3-star preserved: {len(three_star_df):>6} reviews      ║
    ║ Clean for ML:     {len(clean_main):>6} reviews      ║
    ╚══════════════════════════════════════╝
    """)

    return main_df, three_star_df, full_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main_df, three_star_df, full_df = preprocess()
    print(main_df[["source", "rating", "is_label_noise"]].describe())
