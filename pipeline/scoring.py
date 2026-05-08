"""
ClinsightAI — ML Scoring Engine
Random Forest for ML importance → Risk scores → Improvement roadmap

Overcomes drawbacks:
- Correlation ≠ causation: RF importance is predictive not just correlational
- Multi-topic reviews: cluster_probability used as soft feature weight
- RF importance bias: uses permutation importance to validate
- Confidence scores reflect sample size and cluster cohesion
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, classification_report,
    f1_score, roc_auc_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

OUTPUTS_DIR = Path("outputs")


def compute_theme_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-theme statistics: frequency, avg rating, rating impact.

    Uses cluster_probability as a weight — reviews with higher
    confidence of belonging to a theme are weighted more heavily.
    This addresses the "forced cluster assignment" drawback.
    """
    overall_avg = df["rating"].mean()
    total_reviews = len(df)

    metrics = []

    for cid in sorted(df["cluster_id"].unique()):
        if cid == -1:
            continue  # Skip noise cluster

        cluster_df = df[df["cluster_id"] == cid].copy()

        # Weighted statistics using cluster_probability
        weights = cluster_df.get("cluster_probability", pd.Series(np.ones(len(cluster_df))))
        weights = weights.fillna(1.0)

        weighted_rating = np.average(cluster_df["rating"], weights=weights)
        freq_pct = (len(cluster_df) / total_reviews) * 100

        rating_impact = weighted_rating - overall_avg

        # Evidence samples: pick 3 most representative reviews
        # (highest cluster probability = most central to the theme)
        top_samples = (
            cluster_df.nlargest(3, "cluster_probability")["review_text"].tolist()
            if "cluster_probability" in cluster_df.columns
            else cluster_df["review_text"].head(3).tolist()
        )

        # Why identified: build an explanation string
        why = (
            f"This theme was identified because {len(cluster_df)} reviews "
            f"({freq_pct:.1f}% of all reviews) clustered together semantically. "
            f"Reviews in this group average {weighted_rating:.1f} stars vs "
            f"the overall average of {overall_avg:.1f} stars "
            f"({'below' if rating_impact < 0 else 'above'} average by "
            f"{abs(rating_impact):.2f} stars)."
        )

        metrics.append({
            "cluster_id": int(cid),
            "theme": cluster_df["theme"].iloc[0] if "theme" in cluster_df.columns else f"Theme {cid}",
            "review_count": len(cluster_df),
            "frequency_percentage": round(freq_pct, 2),
            "average_rating": round(weighted_rating, 3),
            "rating_impact": round(rating_impact, 3),
            "evidence_samples": top_samples,
            "why_identified": why,
        })

    return pd.DataFrame(metrics)


def train_random_forest(df: pd.DataFrame, theme_metrics_df: pd.DataFrame) -> tuple:
    """
    Train Random Forest to predict negative reviews.

    Features:
    - One-hot encoded cluster membership (weighted by probability)
    - Review length (longer reviews tend to be more extreme)
    - VADER sentiment compound score
    - Source (Google vs Healthgrades)

    Target: binary — 1=negative (1-2 stars), 0=positive (4-5 stars)

    Uses cross-validation to get robust accuracy estimates.
    Uses permutation importance to validate feature importance
    (overcomes standard RF importance bias for correlated features).
    """
    log.info("Training Random Forest classifier...")

    # Use only non-noisy, non-3-star reviews
    clean_df = df[
        (~df.get("is_label_noise", pd.Series(False, index=df.index))) &
        (df["rating"] != 3)
    ].copy()

    clean_df["is_negative"] = (clean_df["rating"] <= 2).astype(int)

    # Feature engineering
    n_clusters = df["cluster_id"].nunique()

    feature_rows = []
    for _, row in clean_df.iterrows():
        feat = {}
        cid = int(row["cluster_id"])
        prob = float(row.get("cluster_probability", 1.0))

        # Soft cluster features: probability-weighted one-hot
        for c in sorted(df["cluster_id"].unique()):
            if c == -1:
                continue
            feat[f"cluster_{c}"] = prob if c == cid else 0.0

        feat["review_length"] = len(str(row["review_text"]).split())
        feat["vader_compound"] = float(row.get("vader_compound", 0.0))
        feat["source_google"] = 1 if str(row.get("source", "")).lower() == "google_maps" else 0

        feature_rows.append(feat)

    X = pd.DataFrame(feature_rows).fillna(0)
    y = clean_df["is_negative"].values

    # Stratified cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        X, y, cv=skf, scoring="f1"
    )
    log.info(f"CV F1 scores: {cv_scores.round(3)} | Mean: {cv_scores.mean():.3f}")

    # Final model on full data
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"  # Handle class imbalance
    )
    rf.fit(X, y)

    y_pred = rf.predict(X)
    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    auc = roc_auc_score(y, rf.predict_proba(X)[:, 1])

    log.info(f"Training accuracy: {acc:.3f} | F1: {f1:.3f} | AUC: {auc:.3f}")
    log.info(f"\n{classification_report(y, y_pred, target_names=['positive','negative'])}")

    # Standard feature importances
    std_importance = dict(zip(X.columns, rf.feature_importances_))

    # Permutation importance (more reliable for correlated features)
    perm_result = permutation_importance(rf, X, y, n_repeats=10, random_state=42, n_jobs=-1)
    perm_importance = dict(zip(X.columns, perm_result.importances_mean))

    # Average both importance measures for robustness
    combined_importance = {}
    for feat in X.columns:
        combined_importance[feat] = (
            0.5 * std_importance.get(feat, 0) +
            0.5 * max(0, perm_importance.get(feat, 0))  # perm can be negative (noise features)
        )

    metrics = {
        "accuracy": round(acc, 3),
        "f1_score": round(f1, 3),
        "auc_roc": round(auc, 3),
        "cv_f1_mean": round(float(cv_scores.mean()), 3),
        "cv_f1_std": round(float(cv_scores.std()), 3),
    }

    return rf, combined_importance, metrics


def compute_risk_scores(theme_metrics_df: pd.DataFrame, combined_importance: dict) -> pd.DataFrame:
    """
    Compute final risk score per theme.

    Risk Score = frequency_normalized × |rating_impact| × ml_importance

    All three dimensions must be elevated for a theme to be truly high-risk:
    - Frequent but low-impact → visible but not dangerous
    - High impact but rare → important but isolated
    - High ML importance but infrequent → predictive but not widespread

    Only high on all three = systemic operational risk.
    """
    df = theme_metrics_df.copy()

    # Extract ML importance for each cluster
    ml_importances = []
    for _, row in df.iterrows():
        cid = int(row["cluster_id"])
        feat_key = f"cluster_{cid}"
        importance = combined_importance.get(feat_key, 0.0)
        ml_importances.append(max(0, importance))

    df["ml_importance"] = ml_importances

    # Normalize frequency to 0-1
    freq_norm = df["frequency_percentage"] / 100
    impact_magnitude = df["rating_impact"].abs()

    # Risk score
    df["risk_score"] = (freq_norm * impact_magnitude * df["ml_importance"] * 100).round(4)

    # Confidence score: based on sample size + cluster cohesion
    # More reviews + consistent rating = more confident
    max_reviews = df["review_count"].max()
    df["confidence_score"] = (
        0.6 * (df["review_count"] / max_reviews) +  # Sample size contribution
        0.4 * (1 - df["rating_impact"].abs() / 5)   # Consistency (stable vs volatile)
    ).round(3)

    # Suggested KPIs per theme
    kpi_map = {
        "Wait Times & Scheduling": [
            "Average patient wait time (minutes)",
            "% appointments starting on time",
            "No-show rate (%)",
            "Patient satisfaction: wait time (1-10 scale)"
        ],
        "Staff Attitude & Communication": [
            "Staff communication satisfaction score",
            "Patient complaint rate per 1000 visits",
            "Employee NPS (internal survey)",
            "Mystery shopper rating: front desk"
        ],
        "Doctor Competence & Diagnosis": [
            "Patient trust in physician score",
            "Diagnostic accuracy rate (QA audits)",
            "30-day readmission rate",
            "Patient satisfaction: physician (HCAHPS)"
        ],
        "Billing & Insurance": [
            "Billing dispute rate (%)",
            "Average time to resolve billing inquiry (days)",
            "Insurance denial rate (%)",
            "Patient billing satisfaction score"
        ],
        "Facility & Cleanliness": [
            "Facility cleanliness HCAHPS score",
            "Housekeeping compliance rate (%)",
            "Patient-reported environmental rating",
            "Infection control audit score"
        ],
        "Appointment Availability": [
            "Average days to next available appointment",
            "New patient acceptance rate (%)",
            "Same-day appointment availability (%)",
            "Call abandonment rate (%)"
        ],
        "Emergency & Urgent Care": [
            "ER door-to-doctor time (minutes)",
            "Left without being seen (LWBS) rate",
            "ER patient satisfaction score",
            "Triage accuracy rate (%)"
        ],
        "Follow-up & Continuity": [
            "Follow-up completion rate (%)",
            "Time to return test results (hours)",
            "Patient portal engagement rate",
            "Care continuity score"
        ],
    }

    default_kpis = [
        "Patient satisfaction score (1-10)",
        "Complaint volume (monthly)",
        "Net Promoter Score (NPS)"
    ]

    df["suggested_kpis"] = df["theme"].apply(
        lambda t: kpi_map.get(t, default_kpis)
    )

    return df


def build_roadmap(theme_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build prioritized improvement roadmap.

    Effort buckets:
    - Quick win: High risk score but addressable through operations (scheduling, training)
    - High-effort improvement: High risk score requiring structural/systemic change
    - Reinforce & monitor: Positive themes (growth drivers) — protect these

    Expected rating lift = weighted improvement if theme's avg rating → overall avg
    """
    df = theme_metrics_df.copy()

    # Only themes with negative impact need fixing
    negative_themes = df[df["rating_impact"] < 0].sort_values("risk_score", ascending=False)
    positive_themes = df[df["rating_impact"] >= 0].sort_values("rating_impact", ascending=False)

    # Effort classification
    quick_win_themes = {
        "Wait Times & Scheduling",
        "Staff Attitude & Communication",
        "Follow-up & Continuity",
        "Appointment Availability",
    }
    high_effort_themes = {
        "Doctor Competence & Diagnosis",
        "Emergency & Urgent Care",
        "Facility & Cleanliness",
    }

    roadmap_rows = []
    priority = 1

    # Negative themes first (by risk score)
    for _, row in negative_themes.iterrows():
        theme = row["theme"]
        freq_norm = row["frequency_percentage"] / 100
        impact = abs(row["rating_impact"])

        # Expected rating lift if this theme improves to average
        # = proportion of reviews in this cluster × impact
        expected_lift = round(freq_norm * impact, 3)

        if theme in quick_win_themes:
            effort = "Quick win"
            confidence = "High"
            rec = f"Prioritize immediate operational improvements for '{theme}'. " \
                  f"This affects {row['frequency_percentage']:.1f}% of patients and " \
                  f"drags ratings down by {abs(row['rating_impact']):.2f} stars. " \
                  f"Expected rating lift if resolved: +{expected_lift:.2f} stars."
        elif theme in high_effort_themes:
            effort = "High-effort improvement"
            confidence = "Medium"
            rec = f"Invest in structural improvement for '{theme}'. " \
                  f"Requires process redesign or capital investment. " \
                  f"High impact when resolved: potential +{expected_lift:.2f} star lift."
        else:
            effort = "Quick win"
            confidence = "Medium"
            rec = f"Address '{theme}' through targeted training and process review. " \
                  f"Affects {row['frequency_percentage']:.1f}% of patients."

        roadmap_rows.append({
            "priority": priority,
            "theme": theme,
            "effort_bucket": effort,
            "expected_rating_lift": expected_lift,
            "confidence": confidence,
            "recommendation": rec,
            "kpis_to_track": row.get("suggested_kpis", []),
        })
        priority += 1

    # Positive themes (reinforce)
    for _, row in positive_themes.iterrows():
        roadmap_rows.append({
            "priority": priority,
            "theme": row["theme"],
            "effort_bucket": "Reinforce & monitor",
            "expected_rating_lift": 0.0,
            "confidence": "High",
            "recommendation": f"'{row['theme']}' is a growth driver averaging "
                              f"{row['average_rating']:.1f} stars. Protect and amplify "
                              f"this strength in marketing and operations.",
            "kpis_to_track": row.get("suggested_kpis", []),
        })
        priority += 1

    return pd.DataFrame(roadmap_rows)


def run_scoring_pipeline(
    clustered_csv: str = "data/processed/clustered_reviews.csv"
) -> dict:
    """Full scoring pipeline: metrics → RF → risk scores → roadmap → save report."""

    log.info("=" * 60)
    log.info("Starting Scoring Pipeline")
    log.info("=" * 60)

    df = pd.read_csv(clustered_csv)
    log.info(f"Loaded {len(df)} clustered reviews")

    # 1. Theme metrics
    theme_metrics = compute_theme_metrics(df)
    log.info(f"Computed metrics for {len(theme_metrics)} themes")

    # 2. Random Forest
    rf, importance, rf_metrics = train_random_forest(df, theme_metrics)
    log.info(f"RF Metrics: {rf_metrics}")

    # 3. Risk scores
    theme_metrics = compute_risk_scores(theme_metrics, importance)

    # 4. Roadmap
    roadmap = build_roadmap(theme_metrics)

    # 5. Summary
    overall_rating = round(df["rating"].mean(), 2)
    risk_themes = theme_metrics[theme_metrics["rating_impact"] < 0]["theme"].tolist()
    growth_drivers = theme_metrics[theme_metrics["rating_impact"] >= 0]["theme"].tolist()

    clinic_summary = {
        "overall_rating_mean": overall_rating,
        "total_reviews_analyzed": len(df),
        "themes_discovered": len(theme_metrics),
        "primary_risk_themes": risk_themes[:5],
        "primary_growth_drivers": growth_drivers[:3],
        "model_performance": rf_metrics,
    }

    # 6. Build final report
    # Convert DataFrames to JSON-serializable format
    def df_to_records(d):
        records = d.to_dict(orient="records")
        # Convert numpy types to Python native
        for rec in records:
            for k, v in rec.items():
                if isinstance(v, (np.integer,)):
                    rec[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    rec[k] = float(v)
                elif isinstance(v, (np.bool_,)):
                    rec[k] = bool(v)
        return records

    report = {
        "clinic_summary": clinic_summary,
        "theme_analysis": df_to_records(theme_metrics),
        "improvement_roadmap": df_to_records(roadmap),
        "generated_at": pd.Timestamp.now().isoformat(),
    }

    # Save report
    import json
    with open("outputs/clinsightai_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    # Save theme keywords CSV for dashboard
    theme_kw = pd.read_json("outputs/keywords_map.json", orient="index")
    theme_kw.columns = ["top_keywords"]
    theme_kw.index.name = "cluster_id"
    theme_kw.index = theme_kw.index.astype(int)
    theme_metrics_kw = theme_metrics.merge(
        theme_kw.reset_index(), on="cluster_id", how="left"
    )
    theme_metrics_kw[["cluster_id", "top_keywords"]].to_csv(
        "outputs/theme_keywords.csv", index=False
    )

    log.info(f"\nReport saved to outputs/clinsightai_report.json")
    log.info(f"Overall rating: {overall_rating}")
    log.info(f"Risk themes: {len(risk_themes)}")
    log.info(f"Growth drivers: {len(growth_drivers)}")

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    report = run_scoring_pipeline()
    print(f"\nThemes analyzed: {report['clinic_summary']['themes_discovered']}")
