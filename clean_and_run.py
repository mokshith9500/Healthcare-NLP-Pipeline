"""
ClinsightAI - Data Cleaner
Aggressively filters UI noise, keeps only real patient reviews
Run: python clean_and_run.py
"""
import pandas as pd
import re
from pathlib import Path

Path("data/processed").mkdir(parents=True, exist_ok=True)

# ── Noise patterns — UI text, navigation, credentials, bios ──────────────────
NOISE_FRAGMENTS = [
    # Navigation / UI
    "view profile", "leave a review", "book with", "powered by",
    "show phone number", "driving directions", "make an appointment",
    "add to compare", "compare dr", "see more", "load more",
    "definitely not", "select rating", "post a response",
    "are you dr", "yes no", "reply flag", "more details",
    "how likely are you", "how was your experience",
    "soonest available", "view profile and book",
    "map marker", "leaflet", "openstreetmap",

    # Doctor bio text
    "years of experience", "he graduated from", "she graduated from",
    "he is affiliated with", "she is affiliated with",
    "accepting new patients", "telehealth appointments",
    "board certified", "medical school", "residency",
    "is a rheumatologist", "is a neurologist", "is a cardiologist",
    "is a pediatrician", "is a family medicine", "is an internist",
    "is a plastic surgeon", "is a dermatologist", "is an ophthalmologist",
    "is a urologist", "is a surgeon", "is an obstetrician",
    "specializes in the area", "based on treatment records",
    "performs arterial blood", "performs electrocardiogram",
    "treats most frequently", "as often as similar providers",
    "passionate about whole-person", "believes in meeting patients",
    "cares deeply about",

    # Credentials / awards
    "american board of medical", "american board of",
    "board of medical specialties",
    "healthgrades choice", "patient favorite",
    "america's 100 best", "america's 50 best",
    "outstanding patient experience",
    "top in the nation",
    "recipient of", "hospital awards",
    "2024top", "2025top", "2026top",

    # Article / content links
    "you may also like", "know before you go",
    "expand your knowledge", "related news",
    "tips for", "symptoms never to ignore",
    "everything to know about", "advances in",
    "how diabetes", "dangers of ignoring",
    "what might help",

    # Insurance / specialty navigation
    "blue cross", "blue shield", "united healthcare",
    "aetna", "cigna", "humana", "medicare", "medicaid",
    "rheumatology, denver", "neurology, denver",
    "family medicine, colorado", "internal medicine, colorado",
    "nursing (nurse practitioner)",
    "nearby related specialists",
    "explore more providers",
    "view all specialties",

    # Rating UI elements
    "star rating based on",
    "likelihood to recommend",
    "likelihood of recommending",
    "overall patient satisfaction",
    "5 star", "4 star", "3 star", "2 star", "1 star",
    "withawritten review",
    "1withwritten",
    "100 star0",

    # Practice info
    "show phone number",
    "fax driving directions",
    "suite", "ste ", "pkwy", "blvd",
    "arterial blood gas",
    "electrocardiogram (ekg)",
    "immunization administration",
    "care coordination",

    # Healthgrades boilerplate
    "healthgrades does not verify",
    "please verify your",
    "applicable medical board",
    "for detailed information",
    "federation of state medical",
    "privacy policy", "terms of use",
    "copyright", "all rights reserved",
    "we strive to keep reviews",
    "doctors can not pay",
    "community members have the ability",
    "reviews are confirmed and audited",
]

REAL_REVIEW_WORDS = [
    "doctor", "dr.", "nurse", "staff", "office", "appointment",
    "wait", "waiting", "waited", "minutes", "hours",
    "care", "treatment", "diagnosis", "prescription",
    "friendly", "rude", "helpful", "unhelpful", "kind",
    "listen", "listened", "explain", "explained",
    "recommend", "recommended", "experience", "visit",
    "patient", "hospital", "clinic", "insurance", "billing",
    "bill", "charged", "payment", "receptionist", "front desk",
    "schedule", "scheduled", "scheduling", "cancel", "cancelled",
    "compassionate", "professional", "knowledgeable", "thorough",
    "rushed", "attentive", "ignored", "dismissed",
    "excellent", "terrible", "amazing", "horrible", "great", "awful",
    "thank", "grateful", "disappointed", "satisfied", "frustrated",
    "surgery", "procedure", "test", "results", "medication",
    "follow up", "follow-up", "referral", "specialist",
    "clean", "dirty", "comfortable", "crowded",
    "good", "bad", "best", "worst", "love", "hate",
]

def is_noise(text):
    if not isinstance(text, str):
        return True
    text = text.strip()

    # Too short
    if len(text.split()) < 12:
        return True

    # Too long (likely a page dump)
    if len(text) > 1200:
        return True

    tl = text.lower()

    # Check noise fragments
    noise_count = sum(1 for n in NOISE_FRAGMENTS if n in tl)
    if noise_count >= 2:
        return True

    # Must contain at least one real review word
    has_review_word = any(w in tl for w in REAL_REVIEW_WORDS)
    if not has_review_word:
        return True

    # Looks like a list of specialties/locations
    if tl.count(",") > 8 and ("co " in tl or "ca " in tl or "ny " in tl):
        return True

    # Looks like navigation links
    if tl.count("\n") > 5:
        return True

    return False

def clean():
    print("="*60)
    print("ClinsightAI - Aggressive Data Cleaner")
    print("="*60)

    df = pd.read_csv("data/processed/clinsightai_dataset.csv")
    print(f"Raw: {len(df)} reviews")

    # Apply noise filter
    mask = ~df["review_text"].apply(is_noise)
    df_clean = df[mask].copy()
    print(f"After noise filter: {len(df_clean)} reviews (removed {len(df)-len(df_clean)})")

    # Keep only valid ratings
    df_clean = df_clean[df_clean["rating"].between(1, 5)]

    # Deduplicate
    df_clean = df_clean.drop_duplicates(subset=["review_text"])
    print(f"After dedup: {len(df_clean)} reviews")

    # Rating distribution
    print("\nRating distribution:")
    for s in range(1, 6):
        n = len(df_clean[df_clean.rating == s])
        bar = "█" * max(1, n // 5)
        print(f"  {s}⭐: {n:4d}  {bar}")

    # Show 10 sample real reviews
    print("\nSample real reviews after cleaning:")
    for _, row in df_clean.sample(min(10, len(df_clean)), random_state=42).iterrows():
        print(f"\n  ⭐{row['rating']} — {row['review_text'][:150]}")

    # Save
    df_clean.to_csv("data/processed/main_reviews.csv", index=False)
    df_clean.to_csv("data/processed/full_reviews.csv", index=False)
    print(f"\nSaved {len(df_clean)} clean reviews to data/processed/main_reviews.csv")
    print("\nNow run: python run_pipeline.py --skip-scrape")
    return df_clean

if __name__ == "__main__":
    clean()