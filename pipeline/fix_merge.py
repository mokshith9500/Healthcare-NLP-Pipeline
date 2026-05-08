"""
ClinsightAI - Data Cleaner & Merger
Fixes noise in scraped data + properly merges Kaggle datasets
"""
import pandas as pd
import glob
import re
from pathlib import Path
from datetime import datetime

Path("data/processed").mkdir(parents=True, exist_ok=True)

NOISE_PATTERNS = [
    r"^(Book with|Powered by|Reply\s*Flag|See more|Load more|Show more|Read more)",
    r"Healthgrades Choice",
    r"Ophthalmologist|Rheumatologist|Cardiologist|Neurologist",  # standalone specialty labels
    r"^\s*(CO|CA|NY|MI|FL|TX|AZ|OR|NC|MA|IN|OH|TN)\s*$",
    r"nearby available",
    r"ratings?\s*N\.\.\.",
    r"^Dr\.\s+\w+.*MDRheum",  # navigation text
    r"Privacy Policy|Terms of Use|Cookie",
    r"^\d+\.\d+\s*ratings?",
]

def is_noise(text):
    if not isinstance(text, str):
        return True
    text = text.strip()
    if len(text.split()) < 8:
        return True
    for pat in NOISE_PATTERNS:
        if re.search(pat, text, re.I):
            return True
    return False

def clean_scraped():
    """Load and clean scraped healthgrades data."""
    files = glob.glob("data/raw/hg_final_*.csv") + glob.glob("data/raw/clinsightai_full_*.csv")
    if not files:
        print("No scraped files found")
        return pd.DataFrame()
    
    # Use most recent
    latest = sorted(files)[-1]
    df = pd.read_csv(latest)
    
    # Keep only scraped (not kaggle - we'll re-add properly)
    df = df[df["source"] == "healthgrades_scrape"].copy()
    print(f"Scraped before cleaning: {len(df)}")
    
    # Remove noise
    df = df[~df["review_text"].apply(is_noise)]
    
    # Remove reviews that are clearly navigation/UI text
    df = df[df["review_text"].str.len() > 50]
    df = df[df["review_text"].str.split().str.len() >= 10]
    
    # Keep only valid ratings
    df = df[df["rating"].between(1, 5)]
    
    # Deduplicate
    df = df.drop_duplicates(subset=["review_text"])
    
    print(f"Scraped after cleaning: {len(df)}")
    return df

def load_hospital_kaggle():
    """Load hospital reviews - columns: Feedback, Ratings"""
    for fname in ["hospital_reviews.csv", "Hospital_Reviews.csv"]:
        path = Path(f"data/raw/{fname}")
        if path.exists():
            df = pd.read_csv(path)
            print(f"Hospital Kaggle: {len(df)} rows | cols: {list(df.columns)}")
            
            # Map columns
            df2 = pd.DataFrame({
                "source": "kaggle_hospital",
                "facility": "Hospital (Kaggle Dataset)",
                "rating": pd.to_numeric(df["Ratings"], errors="coerce"),
                "review_text": df["Feedback"].astype(str),
                "date": "Unknown",
                "scraped_at": datetime.now().isoformat()
            })
            df2 = df2.dropna(subset=["rating", "review_text"])
            df2["rating"] = df2["rating"].clip(1, 5).round().astype(int)
            df2 = df2[~df2["review_text"].apply(is_noise)]
            df2 = df2.drop_duplicates(subset=["review_text"])
            print(f"Hospital Kaggle after clean: {len(df2)}")
            return df2  # Return first match only
    return pd.DataFrame()

def load_doctor_kaggle():
    """Load doctor reviews - columns: reviews, labels (1=positive, 0=negative)"""
    for fname in ["doctor_reviews.csv", "Doctor_Reviews.csv"]:
        path = Path(f"data/raw/{fname}")
        if path.exists():
            df = pd.read_csv(path)
            print(f"Doctor Kaggle: {len(df)} rows | cols: {list(df.columns)}")
            
            # labels: 1=positive→5stars, 0=negative→1star
            # Convert label to rating
            df2 = pd.DataFrame({
                "source": "kaggle_doctor",
                "facility": "Doctor (Kaggle Dataset)",
                "rating": df["labels"].map({1: 5, 0: 1}),
                "review_text": df["reviews"].astype(str),
                "date": "Unknown",
                "scraped_at": datetime.now().isoformat()
            })
            df2 = df2.dropna(subset=["rating", "review_text"])
            df2["rating"] = df2["rating"].astype(int)
            df2 = df2[~df2["review_text"].apply(is_noise)]
            df2 = df2.drop_duplicates(subset=["review_text"])
            print(f"Doctor Kaggle after clean: {len(df2)}")
            return df2
    return pd.DataFrame()

def run():
    print("="*60)
    print("ClinsightAI - Data Cleaner & Merger")
    print("="*60)
    
    dfs = []
    
    scraped = clean_scraped()
    if not scraped.empty:
        dfs.append(scraped)
    
    hosp = load_hospital_kaggle()
    if not hosp.empty:
        dfs.append(hosp)
    
    doc = load_doctor_kaggle()
    if not doc.empty:
        dfs.append(doc)
    
    if not dfs:
        print("No data!")
        return
    
    final = pd.concat(dfs, ignore_index=True)
    final = final.drop_duplicates(subset=["review_text"])
    final = final[final["rating"].between(1, 5)]
    
    # Save
    out = "data/processed/clinsightai_dataset.csv"
    final.to_csv(out, index=False)
    
    print(f"\n{'='*60}")
    print(f"FINAL DATASET: {len(final)} reviews → {out}")
    print(f"{'='*60}")
    print("\nBy source:")
    for src, grp in final.groupby("source"):
        print(f"  {src}: {len(grp)}")
    print("\nRating distribution:")
    for s in range(1, 6):
        n = len(final[final.rating == s])
        bar = "█" * max(1, n // 5)
        print(f"  {s}⭐: {n:4d}  {bar}")
    print("\nSample reviews (1 per star):")
    for s in range(1, 6):
        sub = final[final.rating == s]
        if not sub.empty:
            r = sub.sample(1).iloc[0]
            print(f"\n  ⭐{s} — {r['facility']}")
            print(f"  {r['review_text'][:120]}...")

if __name__ == "__main__":
    run()
