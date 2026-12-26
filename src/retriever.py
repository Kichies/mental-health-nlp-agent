"""Lightweight TF-IDF psychoeducation retriever (no external LLM/vector DB)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EMOTION_TAG_NORMALIZATION: dict[str, str] = {
    "happy": "positive",
    "love": "positive",
    "positive": "positive",
    "fear": "fear",
    "sadness": "sadness",
    "anger": "anger",
    "general": "general",
}


class PsychoeducationRetriever:
    """TF-IDF (1,2-gram) cosine similarity retriever with emotion & topic boosting."""

    EMOTION_BOOST: float = 0.15
    TOPIC_BOOST: float = 0.35
    SLEEP_ONLY_PENALTY: float = -0.25

    def __init__(
        self,
        kb_path: str | os.PathLike[str] = "data/knowledge_base.json",
        emotion_boost: float = EMOTION_BOOST,
        topic_boost: float = TOPIC_BOOST,
        sleep_only_penalty: float = SLEEP_ONLY_PENALTY,
    ) -> None:
        self.kb_path = Path(kb_path)
        self.emotion_boost = emotion_boost
        self.topic_boost = topic_boost
        self.sleep_only_penalty = sleep_only_penalty

        if not self.kb_path.exists():
            raise FileNotFoundError(
                f"File knowledge base tidak ditemukan: '{self.kb_path}'."
            )

        with self.kb_path.open("r", encoding="utf-8") as f:
            self.documents: list[dict[str, Any]] = json.load(f)

        self.corpus: list[str] = [self._build_doc_text(doc) for doc in self.documents]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self.doc_matrix = self.vectorizer.fit_transform(self.corpus)

    @staticmethod
    def _build_doc_text(doc: dict[str, Any]) -> str:
        """Combine title, keywords, and summary for TF-IDF indexing."""
        title = str(doc.get("title", ""))
        keywords = doc.get("keywords", "")
        if isinstance(keywords, list):
            keywords = " ".join(str(k) for k in keywords)
        summary = str(doc.get("summary", ""))
        return f"{title} {keywords} {summary}".strip()

    def retrieve(
        self,
        query: str,
        emotion_tag: str | None = None,
        topics: list[str] | None = None,
        top_k: int = 2,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k psychoeducation documents relevant to query, emotion, and topics.

        Args:
            query: User complaint or combined intake text.
            emotion_tag: Optional emotion tag (anger/fear/sadness/happy/love/positive/general).
            topics: Optional list of detected user topics (e.g., ["hubungan"]).
            top_k: Number of documents to return.

        Returns:
            List of document dicts enriched with `score`, `text_similarity`,
            `emotion_boost`, and `topic_boost`.
        """
        if not self.documents or top_k <= 0:
            return []

        normalized_tag: str | None = None
        if emotion_tag:
            normalized_tag = EMOTION_TAG_NORMALIZATION.get(
                emotion_tag.strip().lower(), emotion_tag.strip().lower()
            )

        user_topics: set[str] = {
            str(t).strip().lower() for t in (topics or []) if str(t).strip()
        }

        query_text = (query or "").strip()
        if query_text:
            query_vec = self.vectorizer.transform([query_text])
            similarities = cosine_similarity(query_vec, self.doc_matrix).flatten()
        else:
            similarities = [0.0] * len(self.documents)

        scored_docs: list[dict[str, Any]] = []
        for idx, doc in enumerate(self.documents):
            text_sim = float(similarities[idx])
            target_emotions = [
                str(e).strip().lower() for e in doc.get("target_emotions", [])
            ]
            e_boost = (
                self.emotion_boost
                if normalized_tag and normalized_tag in target_emotions
                else 0.0
            )

            doc_topics = [
                str(t).strip().lower() for t in doc.get("topics", []) if str(t).strip()
            ]
            t_boost = 0.0
            if user_topics and any(t in user_topics for t in doc_topics):
                t_boost = self.topic_boost
            elif doc_topics == ["tidur_fisik"] and "tidur_fisik" not in user_topics:
                t_boost = self.sleep_only_penalty

            final_score = text_sim + e_boost + t_boost

            enriched_doc = dict(doc)
            enriched_doc["text_similarity"] = round(text_sim, 4)
            enriched_doc["emotion_boost"] = round(e_boost, 4)
            enriched_doc["topic_boost"] = round(t_boost, 4)
            enriched_doc["score"] = round(final_score, 4)
            scored_docs.append(enriched_doc)

        scored_docs.sort(
            key=lambda item: (item["score"], item["text_similarity"]),
            reverse=True,
        )
        return scored_docs[:top_k]
