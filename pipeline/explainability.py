"""
ClinsightAI — LIME Explainability Module
Shows WHICH WORDS in a review drive its classification.

Overcomes the "black box" problem: instead of just saying
"this review is about Wait Times," we show the model's reasoning:
  "waited" (+0.34), "90 minutes" (+0.28), "appointment" (+0.15)
"""

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

SBERT_MODEL = "all-MiniLM-L6-v2"


class ClinsightExplainer:
    """
    LIME-based explainer for review theme classification.
    Loads the trained clustering model and explains individual predictions.
    """

    def __init__(
        self,
        umap_path: str = "outputs/umap_reducer.pkl",
        clusterer_path: str = "outputs/clusterer.pkl",
        theme_map_path: str = "outputs/theme_map.json",
    ):
        import json

        self.sbert = SentenceTransformer(SBERT_MODEL)

        log.info("Loading UMAP and HDBSCAN models...")
        with open(umap_path, "rb") as f:
            self.umap_reducer = pickle.load(f)
        with open(clusterer_path, "rb") as f:
            self.clusterer = pickle.load(f)

        with open(theme_map_path) as f:
            raw_map = json.load(f)
        self.theme_map = {int(k): v for k, v in raw_map.items()}

        # Class names for LIME (one per cluster + noise)
        self.class_names = list(self.theme_map.values())

        log.info(f"Explainer ready. {len(self.class_names)} themes.")

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """
        Predict probability of each theme for a list of texts.
        Used by LIME to understand the model's behavior.

        Returns: array of shape (n_texts, n_themes)
        """
        # Embed texts
        embeddings = self.sbert.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )

        # Reduce dimensions with the same UMAP fitted on training data
        reduced = self.umap_reducer.transform(embeddings)

        # Get soft cluster memberships from HDBSCAN
        soft_clusters, strengths = hdbscan.approximate_predict(
            self.clusterer, reduced
        )

        # Build probability matrix
        n_classes = len(self.class_names)
        proba = np.zeros((len(texts), n_classes))

        for i, (label, strength) in enumerate(zip(soft_clusters, strengths)):
            # Map cluster label to class index
            valid_labels = [l for l in self.theme_map.keys() if l != -1]
            if label in valid_labels:
                class_idx = valid_labels.index(label)
                if class_idx < n_classes:
                    proba[i, class_idx] = strength
                    # Distribute remaining probability
                    remaining = 1.0 - strength
                    for j in range(n_classes):
                        if j != class_idx:
                            proba[i, j] = remaining / max(1, n_classes - 1)
            else:
                # Noise point — uniform distribution
                proba[i, :] = 1.0 / n_classes

        return proba

    def explain_review(
        self,
        review_text: str,
        theme_name: str,
        num_features: int = 8,
        num_samples: int = 500
    ) -> dict:
        """
        Generate LIME explanation for a single review.

        Returns dict with:
        - theme: predicted theme name
        - word_importances: list of (word, importance_score) tuples
        - explanation_html: HTML visualization of important words
        """
        try:
            explainer = LimeTextExplainer(
                class_names=self.class_names,
                random_state=42
            )

            # Find which class index corresponds to the theme
            theme_idx = 0
            for i, name in enumerate(self.class_names):
                if name == theme_name:
                    theme_idx = i
                    break

            explanation = explainer.explain_instance(
                review_text,
                self.predict_proba,
                labels=[theme_idx],
                num_features=num_features,
                num_samples=num_samples
            )

            word_importances = explanation.as_list(label=theme_idx)

            # Sort by absolute importance
            word_importances.sort(key=lambda x: abs(x[1]), reverse=True)

            return {
                "theme": theme_name,
                "word_importances": word_importances,
                "review_text": review_text,
            }

        except Exception as e:
            log.warning(f"LIME explanation failed: {e}")
            return {
                "theme": theme_name,
                "word_importances": [],
                "review_text": review_text,
            }

    def format_explanation_for_display(self, explanation: dict) -> str:
        """Format LIME output as a readable string for the dashboard."""
        if not explanation["word_importances"]:
            return "Explanation unavailable for this review."

        lines = [f"**Why this review is classified as '{explanation['theme']}':**\n"]
        for word, score in explanation["word_importances"][:6]:
            direction = "↑ pushes toward" if score > 0 else "↓ pushes away from"
            bar = "█" * min(10, int(abs(score) * 20))
            lines.append(f"  `{word}` {bar} {direction} this theme (score: {score:+.3f})")

        return "\n".join(lines)


# Import guard for hdbscan in predict_proba
try:
    import hdbscan
except ImportError:
    pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    explainer = ClinsightExplainer()

    test_review = (
        "I waited over 90 minutes past my scheduled appointment time. "
        "Nobody at the front desk told me what was happening. "
        "When I finally saw the doctor, she was great, but the wait was unacceptable."
    )

    result = explainer.explain_review(
        test_review,
        theme_name="Wait Times & Scheduling"
    )

    print("\nLIME Explanation:")
    print(explainer.format_explanation_for_display(result))
