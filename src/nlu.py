"""IndoBERT emotion classifier NLU module."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CONFIDENCE_THRESHOLD: float = 0.70

DEFAULT_LABELS: list[str] = ["anger", "fear", "happy", "love", "sadness"]

CLINICAL_CATEGORY_MAP: dict[str, str] = {
    "fear": "Indikasi Kecemasan (Fear / Anxiety)",
    "sadness": "Indikasi Suasana Hati Rendah (Sadness / Depressive)",
    "anger": "Indikasi Iritabilitas / Emosi Marah (Anger / Irritability)",
    "happy": "Kondisi Positif / Stabil (Positive / Stable)",
    "love": "Kondisi Positif / Stabil (Positive / Stable)",
    "uncertain": "Netral / Perlu Klarifikasi",
}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Apply lightweight text cleaning consistent with IndoBERT fine-tuning.

    Removes URLs and normalizes whitespace without stemming or stopword removal.
    """
    if not text:
        return ""
    cleaned = URL_PATTERN.sub(" ", text)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def map_clinical_category(raw_label: str, is_uncertain: bool) -> str:
    """Map raw emotion label and uncertainty flag to a clinical intake category."""
    if is_uncertain:
        return CLINICAL_CATEGORY_MAP["uncertain"]
    return CLINICAL_CATEGORY_MAP.get(
        raw_label.lower(), CLINICAL_CATEGORY_MAP["uncertain"]
    )


class EmotionNLU:
    """Wrapper around fine-tuned IndoBERT sequence classification model."""

    CONFIDENCE_THRESHOLD: float = CONFIDENCE_THRESHOLD

    def __init__(
        self,
        model_dir: str | os.PathLike[str] = "models/indobert-emotion-intake",
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        max_length: int = 128,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.confidence_threshold = confidence_threshold
        self.max_length = max_length

        if not self.model_dir.exists() or not any(self.model_dir.iterdir()):
            raise FileNotFoundError(
                f"Direktori model fine-tuned tidak ditemukan atau masih kosong: '{self.model_dir}'. "
                "Pastikan file model IndoBERT (config.json, model.safetensors/pytorch_model.bin, tokenizer) sudah tersedia."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_dir)
        )
        self.model.to(self.device)
        self.model.eval()

        # Resolve id2label mapping safely from model config
        raw_id2label = getattr(self.model.config, "id2label", None) or {}
        num_labels = getattr(self.model.config, "num_labels", len(DEFAULT_LABELS))
        self.id2label: dict[int, str] = {}
        for idx in range(num_labels):
            label = raw_id2label.get(idx, raw_id2label.get(str(idx)))
            if label is None or str(label).upper().startswith("LABEL_"):
                fallback = (
                    DEFAULT_LABELS[idx] if idx < len(DEFAULT_LABELS) else f"label_{idx}"
                )
                self.id2label[idx] = fallback
            else:
                self.id2label[idx] = str(label).strip().lower()

    def predict(self, text: str) -> dict[str, Any]:
        """Predict emotion distribution and clinical intake category for input text.

        Args:
            text: User input text in Indonesian.

        Returns:
            Dict containing `raw_label`, `confidence`, `probabilities`,
            `is_uncertain`, `clinical_category`, and `cleaned_text`.
        """
        cleaned = clean_text(text)
        if not cleaned:
            empty_probs = {label: 0.0 for label in self.id2label.values()}
            return {
                "raw_label": "uncertain",
                "confidence": 0.0,
                "probabilities": empty_probs,
                "is_uncertain": True,
                "clinical_category": CLINICAL_CATEGORY_MAP["uncertain"],
                "cleaned_text": cleaned,
            }

        encoded = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)
            probs_tensor = torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu()

        probabilities: dict[str, float] = {}
        for idx, prob in enumerate(probs_tensor.tolist()):
            label_name = self.id2label.get(idx, f"label_{idx}")
            probabilities[label_name] = round(float(prob), 4)

        best_label = max(probabilities, key=probabilities.get)
        best_confidence = float(probabilities[best_label])
        is_uncertain = best_confidence < self.confidence_threshold
        clinical_category = map_clinical_category(best_label, is_uncertain)

        return {
            "raw_label": best_label,
            "confidence": round(best_confidence, 4),
            "probabilities": probabilities,
            "is_uncertain": is_uncertain,
            "clinical_category": clinical_category,
            "cleaned_text": cleaned,
        }
