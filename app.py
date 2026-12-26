"""Streamlit UI for the Automated Mental Health Intake & Screening Agent."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.agent import TOPIC_LABELS_ID, MentalHealthIntakeAgent
from src.nlu import CONFIDENCE_THRESHOLD, EmotionNLU
from src.retriever import PsychoeducationRetriever

MODEL_DIR = Path("models/indobert-emotion-intake")
EVAL_REPORT_PATH = MODEL_DIR / "eval_report.json"
CONFUSION_MATRIX_PATH = Path("assets/confusion_matrix.png")
KB_PATH = Path("data/knowledge_base.json")
INTENTS_PATH = Path("data/intents.json")

QUICK_EXAMPLES: list[dict[str, str]] = [
    {
        "icon": "🌊",
        "title": "Cemas & Susah Tidur",
        "subtitle": "Jantung berdebar dan pikiran gelisah menjelang deadline.",
        "prompt": (
            "Belakangan ini saya sering merasa cemas berlebihan, jantung berdebar, "
            "dan susah tidur setiap memikirkan tugas kuliah."
        ),
    },
    {
        "icon": "🌧️",
        "title": "Sedih & Lelah Mental",
        "subtitle": "Merasa hampa dan kehilangan semangat beraktivitas.",
        "prompt": (
            "Saya merasa sangat sedih, hampa, dan kehilangan semangat melakukan "
            "aktivitas apa pun sejak beberapa hari terakhir."
        ),
    },
    {
        "icon": "🔥",
        "title": "Mudah Marah / Kesal",
        "subtitle": "Cepat tersinggung karena tekanan pekerjaan menumpuk.",
        "prompt": (
            "Akhir-akhir ini saya gampang sekali marah dan tersinggung, rasanya "
            "kesal terus karena tekanan kerjaan yang menumpuk."
        ),
    },
    {
        "icon": "🌿",
        "title": "Kondisi Positif",
        "subtitle": "Merasa lebih tenang, bersyukur, dan stabil hari ini.",
        "prompt": (
            "Hari ini saya merasa jauh lebih tenang, bersyukur, dan senang karena "
            "bisa menyelesaikan target dengan baik."
        ),
    },
]

GEMINI_CSS = """
<style>
/* --- Global Gemini-inspired minimalist dark-friendly styling --- */
.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.2rem !important;
}

/* Header minimalis dengan judul bergradasi biru-ungu lembut */
.gemini-header {
    max-width: 820px;
    margin: 0 auto 0.75rem auto;
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
}

.gemini-header-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.gemini-title {
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    background: linear-gradient(90deg, #4F9CF9 0%, #9B72CB 55%, #C084FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.gemini-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.75rem;
    font-weight: 500;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    background: rgba(139, 92, 246, 0.14);
    border: 1px solid rgba(155, 114, 203, 0.35);
    color: #C4B5FD;
    letter-spacing: 0.01em;
}

.gemini-subtitle {
    font-size: 0.9rem;
    color: rgba(156, 163, 175, 0.92);
    margin: 0;
}

/* Centered tabs bar */
div[data-testid="stTabs"] {
    max-width: 960px;
    margin: 0 auto;
}

/* Centered chat container (max-width: 820px) */
.gemini-chat-center,
div[data-testid="stChatMessage"],
div[data-testid="stChatInput"],
div[data-testid="stBottomBlockContainer"] > div {
    max-width: 820px !important;
    margin-left: auto !important;
    margin-right: auto !important;
}

/* Welcome Hero */
.gemini-hero {
    max-width: 820px;
    margin: 2.2rem auto 1.6rem auto;
    text-align: center;
    padding: 0 0.75rem;
}

.gemini-hero-title {
    font-size: 2.15rem;
    font-weight: 700;
    line-height: 1.25;
    letter-spacing: -0.025em;
    margin-bottom: 0.6rem;
    background: linear-gradient(95deg, #60A5FA 0%, #A78BFA 52%, #E879F9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.gemini-hero-sub {
    font-size: 0.98rem;
    color: rgba(156, 163, 175, 0.92);
    max-width: 600px;
    margin: 0 auto 0.2rem auto;
    line-height: 1.6;
}

/* Prompt suggestion cards (2x2 grid) */
.gemini-prompt-grid {
    max-width: 820px;
    margin: 0 auto 1.4rem auto;
}

div[data-testid="stVerticalBlock"] div.stButton > button[kind="secondary"] {
    border-radius: 16px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(30, 34, 44, 0.55);
    padding: 0.85rem 1rem;
    text-align: left;
    transition: all 0.2s ease;
    min-height: 76px;
}

div[data-testid="stVerticalBlock"] div.stButton > button[kind="secondary"]:hover {
    border-color: rgba(139, 92, 246, 0.55);
    background: rgba(45, 50, 68, 0.72);
    transform: translateY(-1px);
}

/* Chat message bubbles */
div[data-testid="stChatMessage"] {
    padding: 0.65rem 0.25rem;
    background: transparent !important;
    border: none !important;
}

/* User message: rata kanan, pill abu-abu gelap, border-radius 18px */
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
    justify-content: flex-start;
}

div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    div[data-testid="stChatMessageContent"] {
    background: rgba(55, 60, 72, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 0.72rem 1.1rem;
    max-width: 76%;
    width: fit-content;
    margin-left: auto;
    margin-right: 0.5rem;
}

div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    div[data-testid="stChatMessageContent"] p {
    margin-bottom: 0 !important;
    line-height: 1.55;
}

/* Assistant message: bersih di kiri tanpa kotak kaku, tipografi lega */
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    div[data-testid="stChatMessageContent"] {
    background: transparent !important;
    border: none !important;
    padding: 0.15rem 0.4rem;
    line-height: 1.65;
    font-size: 0.98rem;
}

div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    div[data-testid="stChatMessageContent"] p,
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    div[data-testid="stChatMessageContent"] li {
    line-height: 1.65;
}

/* Status / Thinking Process expander styling */
div[data-testid="stStatusWidget"] {
    border-radius: 14px !important;
    border: 1px solid rgba(148, 163, 184, 0.2) !important;
    background: rgba(30, 34, 46, 0.45) !important;
    margin-bottom: 0.75rem;
}

/* Subtle disclaimer below chat input */
.gemini-disclaimer {
    max-width: 820px;
    margin: 0.45rem auto 0 auto;
    text-align: center;
    font-size: 0.76rem;
    color: rgba(156, 163, 175, 0.78);
    line-height: 1.45;
}

/* Metric cards in Evaluation tab */
div[data-testid="stMetric"] {
    background: rgba(30, 34, 46, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
}

/* Sidebar polish */
section[data-testid="stSidebar"] div[data-testid="stMetric"] {
    padding: 0.65rem 0.8rem;
    border-radius: 12px;
}
/* Sidebar topic pills */
.intake-topic-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin: 0.35rem 0 0.6rem 0;
}

.intake-topic-pill {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 500;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    background: rgba(96, 165, 250, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.35);
    color: #BFDBFE;
}

.intake-timeline-item {
    font-size: 0.8rem;
    padding: 0.4rem 0.55rem;
    border-radius: 10px;
    background: rgba(30, 34, 46, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.16);
    margin-bottom: 0.4rem;
    line-height: 1.45;
}

.intake-checklist-box {
    padding: 0.6rem 0.75rem;
    border-radius: 12px;
    background: rgba(30, 34, 46, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.2);
    margin: 0.45rem 0 0.65rem 0;
}

.intake-check-item {
    font-size: 0.82rem;
    line-height: 1.5;
    margin-bottom: 0.25rem;
}

.intake-check-item:last-child {
    margin-bottom: 0;
}
</style>
"""


@st.cache_resource(show_spinner="Memuat model fine-tuned IndoBERT...")
def load_nlu() -> EmotionNLU:
    return EmotionNLU(model_dir=MODEL_DIR)


@st.cache_resource(show_spinner="Membangun indeks TF-IDF Knowledge Base...")
def load_retriever() -> PsychoeducationRetriever:
    return PsychoeducationRetriever(kb_path=KB_PATH)


def parse_eval_report(report: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    """Parse eval_report.json flexibly (supports sklearn classification_report and custom schemas)."""
    clf_report = report.get("classification_report", report)
    if not isinstance(clf_report, dict):
        clf_report = report

    accuracy = report.get("accuracy", clf_report.get("accuracy"))
    macro_avg = clf_report.get("macro avg", {}) if isinstance(clf_report, dict) else {}
    weighted_avg = (
        clf_report.get("weighted avg", {}) if isinstance(clf_report, dict) else {}
    )

    macro_f1 = report.get(
        "macro_f1",
        report.get("f1_macro", macro_avg.get("f1-score")),
    )
    weighted_f1 = report.get(
        "weighted_f1",
        report.get("f1_weighted", weighted_avg.get("f1-score")),
    )
    total_samples = report.get(
        "total_test_samples",
        report.get(
            "test_samples",
            report.get(
                "total_samples",
                weighted_avg.get("support", macro_avg.get("support")),
            ),
        ),
    )

    per_class_source = report.get("per_class", clf_report)
    skip_keys = {
        "accuracy",
        "macro avg",
        "weighted avg",
        "micro avg",
        "macro_f1",
        "weighted_f1",
        "total_samples",
        "total_test_samples",
        "test_samples",
        "classification_report",
        "per_class",
    }

    rows: list[dict[str, Any]] = []
    if isinstance(per_class_source, dict):
        for label, metrics in per_class_source.items():
            if label in skip_keys or not isinstance(metrics, dict):
                continue
            rows.append(
                {
                    "Kelas Emosi": str(label),
                    "Precision": round(float(metrics.get("precision", 0.0)), 4),
                    "Recall": round(float(metrics.get("recall", 0.0)), 4),
                    "F1-Score": round(
                        float(metrics.get("f1-score", metrics.get("f1", 0.0))), 4
                    ),
                    "Support": int(metrics.get("support", 0)),
                }
            )

    if total_samples is None and rows:
        total_samples = sum(r["Support"] for r in rows)

    summary_metrics = {
        "accuracy": float(accuracy) if accuracy is not None else None,
        "macro_f1": float(macro_f1) if macro_f1 is not None else None,
        "weighted_f1": float(weighted_f1) if weighted_f1 is not None else None,
        "total_samples": int(total_samples) if total_samples is not None else None,
    }
    return summary_metrics, pd.DataFrame(rows)


def init_session_state(
    nlu: EmotionNLU | None,
    retriever: PsychoeducationRetriever | None,
) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "last_nlu" not in st.session_state:
        st.session_state.last_nlu = None
    if "last_docs" not in st.session_state:
        st.session_state.last_docs = []
    if "last_crisis" not in st.session_state:
        st.session_state.last_crisis = False
    if "agent" not in st.session_state and nlu is not None and retriever is not None:
        st.session_state.agent = MentalHealthIntakeAgent(
            nlu=nlu,
            retriever=retriever,
            intents_path=INTENTS_PATH,
        )


def reset_session() -> None:
    if "agent" in st.session_state and st.session_state.agent is not None:
        st.session_state.agent.reset()
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    st.session_state.last_nlu = None
    st.session_state.last_docs = []
    st.session_state.last_crisis = False


def build_thinking_steps(result: dict[str, Any]) -> list[str]:
    """Build ordered, human-readable NLP pipeline steps from an agent result."""
    steps: list[str] = []
    is_crisis = bool(result.get("is_crisis", False))
    intent = result.get("intent")
    nlu_result: dict[str, Any] | None = result.get("nlu_result")
    retrieved_docs: list[dict[str, Any]] = result.get("retrieved_docs") or []
    bg_docs: list[dict[str, Any]] = result.get("background_rag_docs") or []
    rag_shown_in_chat = bool(result.get("rag_shown_in_chat", False))

    # Step 1: Crisis Guardrail
    if is_crisis:
        steps.append(
            "🚨 **Langkah 1 — Crisis Guardrail:** **Sinyal Krisis Terdeteksi!** "
            "Mengaktifkan protokol respons darurat (bypass IndoBERT & RAG)."
        )
        return steps

    steps.append(
        "✅ **Langkah 1 — Crisis Guardrail:** **Aman** "
        "(tidak terdeteksi sinyal bahaya diri atau krisis darurat)."
    )

    # Step 2: Fine-tuned IndoBERT / Intent Matcher
    if intent == "advice_request":
        if nlu_result is not None:
            raw_label = nlu_result.get("raw_label", "-")
            confidence = float(nlu_result.get("confidence", 0.0))
            steps.append(
                f"💡 **Langkah 2 — Deteksi Permintaan Saran (`advice_request`) + IndoBERT:** "
                f"Emosi **`{raw_label}`** (`{confidence:.1%}`) — user meminta saran/tips secara eksplisit."
            )
        else:
            steps.append(
                "💡 **Langkah 2 — Deteksi Permintaan Saran (`advice_request`):** "
                "User secara eksplisit meminta saran/tips berdasarkan konteks obrolan."
            )
    elif nlu_result is not None:
        raw_label = nlu_result.get("raw_label", "-")
        confidence = float(nlu_result.get("confidence", 0.0))
        is_uncertain = bool(nlu_result.get("is_uncertain", False))
        clinical_cat = nlu_result.get("clinical_category", "-")
        threshold_status = (
            f"Di bawah threshold {CONFIDENCE_THRESHOLD:.2f} (Perlu Klarifikasi)"
            if is_uncertain
            else f"Di atas threshold {CONFIDENCE_THRESHOLD:.2f} (Terklasifikasi)"
        )
        steps.append(
            f"🧠 **Langkah 2 — Inferensi Fine-tuned IndoBERT:** "
            f"Emosi **`{raw_label}`** (`{confidence:.1%}`) • {threshold_status} • "
            f"Kategori Klinis: **{clinical_cat}**."
        )
    elif intent:
        steps.append(
            f"⚡ **Langkah 2 — Intent Dasar (`intents.json`):** "
            f"Cocok Intent Dasar **`{intent}`** (bypass inferensi IndoBERT)."
        )
    else:
        steps.append(
            "ℹ️ **Langkah 2 — Inferensi IndoBERT:** Tidak dijalankan pada giliran ini."
        )

    # Step 3: TF-IDF RAG Retrieval (foreground on advice_request, silent in background otherwise)
    if rag_shown_in_chat and retrieved_docs:
        doc_lines = "\n".join(
            f"  - **{doc.get('title', '-')}** "
            f"(cosine: `{float(doc.get('text_similarity', 0.0)):.4f}`, "
            f"skor total: `{float(doc.get('score', 0.0)):.4f}`)"
            for doc in retrieved_docs
        )
        steps.append(
            f"📚 **Langkah 3 — TF-IDF RAG Retrieval (Ditampilkan di Chat):** "
            f"Menampilkan panduan paling relevan sesuai permintaan user:\n{doc_lines}"
        )
    elif bg_docs:
        doc_lines = "\n".join(
            f"  - **{doc.get('title', '-')}** "
            f"(cosine: `{float(doc.get('text_similarity', 0.0)):.4f}`, "
            f"skor total: `{float(doc.get('score', 0.0)):.4f}`)"
            for doc in bg_docs
        )
        steps.append(
            f"📝 **Langkah 3 — Background TF-IDF RAG (Silent Note-Taker):** "
            f"Diam-diam menyiapkan **{len(bg_docs)}** panduan di panel *Catatan Intake Otomatis* "
            f"(tidak dicetak di chat agar obrolan tetap natural):\n{doc_lines}"
        )
    else:
        steps.append(
            "📚 **Langkah 3 — TF-IDF RAG Retrieval:** "
            "Tidak dipanggil pada giliran ini."
        )

    return steps


def stream_text(text: str, delay: float = 0.018) -> Iterator[str]:
    """Yield text word-by-word while preserving Markdown newlines and spacing."""
    for token in re.findall(r"\S+\s*|\n", text):
        yield token
        time.sleep(delay)


def sync_sidebar_state(result: dict[str, Any]) -> None:
    """Update session state metrics used by the Catatan Intake Otomatis Sidebar."""
    if result.get("intent") == "reset":
        st.session_state.last_nlu = None
        st.session_state.last_docs = []
        st.session_state.last_crisis = False
        return

    st.session_state.last_crisis = bool(result.get("is_crisis", False))
    if result.get("nlu_result") is not None:
        st.session_state.last_nlu = result["nlu_result"]
    bg_docs = result.get("background_rag_docs")
    if bg_docs:
        st.session_state.last_docs = bg_docs
    elif result.get("retrieved_docs"):
        st.session_state.last_docs = result["retrieved_docs"]


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### 📝 Catatan Intake Otomatis")
        st.caption(
            "Dicatat diam-diam di latar belakang selama kamu bercerita (Fine-tuned IndoBERT + TF-IDF RAG)."
        )

        agent: MentalHealthIntakeAgent | None = st.session_state.get("agent")
        rec: dict[str, Any] = agent.intake_record if agent is not None else {}

        if agent is not None:
            st.markdown(
                f"**Status Sesi:** `{agent.state}` • **Giliran Tercatat:** `{rec.get('turn_count', 0)}`"
            )

        if st.session_state.get("last_crisis") or rec.get("crisis_flagged"):
            st.error(
                "🚨 Guardrail Krisis Terpicu — Respons Darurat Diaktifkan (Bypass NLU)"
            )

        # Progres Kelengkapan Intake (4 indikator otomatis)
        check_items = [
            (
                bool(rec.get("primary_complaint") and rec.get("dominant_emotion")),
                "Keluhan & Emosi Teridentifikasi (IndoBERT)",
            ),
            (
                bool(rec.get("detected_topics")),
                "Konteks / Topik Pemicu Tertangkap",
            ),
            (
                bool(rec.get("duration_impact_notes")),
                "Durasi / Dampak Tercatat",
            ),
            (
                bool(rec.get("background_rag_recommendations")),
                "Rekomendasi Psikoedukasi (RAG) Siap",
            ),
        ]
        completed_count = sum(1 for done, _ in check_items if done)
        st.markdown(f"**Progres Kelengkapan Intake** (`{completed_count}/4`)")
        checklist_html = "".join(
            f'<div class="intake-check-item">{"✅" if done else "⬜"} {label}</div>'
            for done, label in check_items
        )
        st.markdown(
            f'<div class="intake-checklist-box">{checklist_html}</div>',
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("#### 1. Emosi Dominan & Tren Emosi")
        dom_emotion = rec.get("dominant_emotion")
        dom_cat = rec.get("dominant_clinical_category")
        last_nlu: dict[str, Any] | None = st.session_state.get("last_nlu")

        if dom_emotion or last_nlu:
            if dom_emotion:
                st.markdown(f"**Kategori Klinis Dominan:**\n{dom_cat or '-'}")

            col1, col2 = st.columns(2)
            col1.metric("Emosi Dominan", str(dom_emotion or "-"))
            if last_nlu:
                col2.metric("Conf. Terakhir", f"{float(last_nlu.get('confidence', 0.0)):.1%}")
            else:
                col2.metric("Giliran", str(rec.get("turn_count", 0)))

            if last_nlu:
                is_uncertain = bool(last_nlu.get("is_uncertain", False))
                if is_uncertain:
                    st.warning(
                        f"Pesan terakhir di bawah threshold ({CONFIDENCE_THRESHOLD:.2f}) — Perlu Klarifikasi"
                    )
                else:
                    st.success(
                        f"Pesan terakhir di atas threshold ({CONFIDENCE_THRESHOLD:.2f}) — `{last_nlu.get('raw_label', '-')}`"
                    )

                probs: dict[str, float] = last_nlu.get("probabilities", {})
                if probs:
                    prob_df = pd.DataFrame(
                        {
                            "Emosi": list(probs.keys()),
                            "Probabilitas": list(probs.values()),
                        }
                    ).set_index("Emosi")
                    st.caption("Distribusi Probabilitas Terakhir (5 Emosi)")
                    st.bar_chart(prob_df, height=190)

            timeline: list[dict[str, Any]] = rec.get("emotion_timeline") or []
            if timeline:
                st.caption("Riwayat Singkat Emosi per Pesan")
                for item in timeline[-5:]:
                    lbl = (
                        "uncertain"
                        if item.get("is_uncertain")
                        else item.get("raw_label", "-")
                    )
                    conf = float(item.get("confidence", 0.0))
                    summary = item.get("summary", item.get("text", ""))
                    st.markdown(
                        f'<div class="intake-timeline-item">'
                        f"<b>#{item.get('turn', '-')}</b> · <code>{lbl}</code> ({conf:.0%})<br>"
                        f'<span style="opacity:0.86;">"{summary}"</span>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.info("Belum ada catatan emosi pada sesi ini. Mulai cerita di kolom chat.")

        st.divider()
        st.markdown("#### 2. Topik Pemicu & Catatan Konteks")
        topics: list[str] = rec.get("detected_topics") or []
        if topics:
            pills_html = "".join(
                f'<span class="intake-topic-pill">{TOPIC_LABELS_ID.get(t, t)}</span>'
                for t in topics
            )
            st.markdown(
                f'<div class="intake-topic-wrap">{pills_html}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("Belum ada topik pemicu spesifik yang terdeteksi.")

        duration_notes: list[str] = rec.get("duration_impact_notes") or []
        if duration_notes:
            st.caption("Catatan Durasi & Dampak (Otomatis):")
            for note in duration_notes[-3:]:
                st.markdown(f'- *"{note}"*')
        else:
            st.caption("Sinyal durasi/dampak akan tercatat otomatis saat kamu menyebutkannya.")

        st.divider()
        st.markdown("#### 3. Rekomendasi Psikoedukasi (RAG)")
        bg_docs: list[dict[str, Any]] = (
            rec.get("background_rag_recommendations")
            or st.session_state.get("last_docs")
            or []
        )
        if bg_docs:
            st.caption(
                "Disiapkan diam-diam di balik layar. Ketik *\"ada saran?\"* di chat untuk menampilkannya."
            )
            for idx, doc in enumerate(bg_docs, start=1):
                title = doc.get("title", f"Panduan #{idx}")
                score = float(doc.get("score", 0.0))
                with st.expander(f"{idx}. {title} ({score:.2f})", expanded=False):
                    t_boost = float(doc.get("topic_boost", 0.0))
                    t_boost_str = f"{t_boost:+.2f}"
                    st.caption(
                        f"ID: `{doc.get('id', '-')}` • Cosine: `{float(doc.get('text_similarity', 0.0)):.4f}` • "
                        f"Emosi: `+{float(doc.get('emotion_boost', 0.0)):.2f}` • Topik: `{t_boost_str}`"
                    )
                    if doc.get("summary"):
                        st.markdown(doc["summary"])
                    steps = list(doc.get("steps", []))[:3]
                    for s_idx, step in enumerate(steps, start=1):
                        st.markdown(f"{s_idx}. {step}")
                    if doc.get("source"):
                        st.caption(f"Sumber: {doc['source']}")
        else:
            st.info("Rekomendasi psikoedukasi akan otomatis disiapkan setelah kamu mulai bercerita.")

        st.divider()
        st.markdown("#### 4. Kontrol Sesi & Ringkasan")
        has_data = agent is not None and agent.has_intake_data()

        if st.button(
            "💡 Tampilkan Saran Psikoedukasi di Chat",
            use_container_width=True,
            key="sidebar_advice_btn",
            disabled=not has_data,
        ):
            st.session_state.pending_prompt = "Ada saran psikoedukasi yang paling relevan buat aku?"
            st.rerun()

        if st.button(
            "📋 Tampilkan Ringkasan Intake di Chat",
            use_container_width=True,
            key="sidebar_summary_btn",
            disabled=not has_data,
        ):
            st.session_state.pending_prompt = "Tampilkan ringkasan intake"
            st.rerun()

        if has_data and agent is not None:
            summary_md = agent.generate_intake_summary()
            filename = f"ringkasan_intake_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            st.download_button(
                label="Download Ringkasan Intake (.md)",
                data=summary_md,
                file_name=filename,
                mime="text/markdown",
                use_container_width=True,
                type="primary",
            )
        else:
            st.caption(
                "Tombol aksi cepat & unduh Ringkasan Intake (.md) akan aktif setelah ada catatan cerita dalam sesi."
            )

        if st.button("Reset Sesi", use_container_width=True, key="sidebar_reset_btn"):
            reset_session()
            st.rerun()


def render_welcome_hero() -> None:
    st.markdown(
        """
        <div class="gemini-hero">
            <div class="gemini-hero-title">Skrining Awal &amp; Catatan Intake Kesehatan Mental</div>
            <p class="gemini-hero-sub">
                Agen ini memandu sesi skrining awal singkat (2–3 pesan) sambil menyusun
                <strong>Catatan Intake Otomatis</strong> (emosi IndoBERT, pemicu, durasi/dampak, dan panduan
                psikoedukasi) yang dapat kamu unduh sebagai bahan awal saat berkonsultasi ke psikolog atau konselor.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([0.04, 0.92, 0.04])
    with center_col:
        for row_start in range(0, len(QUICK_EXAMPLES), 2):
            row_items = QUICK_EXAMPLES[row_start : row_start + 2]
            cols = st.columns(2, gap="medium")
            for idx, item in enumerate(row_items):
                btn_label = f"{item['icon']}  **{item['title']}**\n\n{item['subtitle']}"
                if cols[idx].button(
                    btn_label,
                    key=f"hero_example_{row_start + idx}",
                    use_container_width=True,
                ):
                    st.session_state.pending_prompt = item["prompt"]
                    st.rerun()


def process_and_render_turn(user_text: str) -> None:
    """Process a new user turn with real-time Thinking Process and streamed response."""
    agent: MentalHealthIntakeAgent = st.session_state.agent

    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        with st.status(
            "Menganalisis pesan dengan pipeline NLP...",
            expanded=True,
        ) as status:
            result = agent.process_message(user_text)
            thinking_steps = build_thinking_steps(result)
            for step_md in thinking_steps:
                st.markdown(step_md)
                time.sleep(0.25)

            status.update(
                label="Proses Analisis NLP (IndoBERT + RAG)",
                state="complete",
                expanded=False,
            )

        response_text = str(result.get("response", ""))
        st.write_stream(stream_text(response_text, delay=0.018))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response_text,
            "thinking_steps": thinking_steps,
        }
    )
    sync_sidebar_state(result)
    st.rerun()


def render_tab_agent(nlu_error: str | None) -> None:
    if nlu_error:
        st.error(
            f"Model IndoBERT belum dapat dimuat:\n\n{nlu_error}\n\n"
            f"Pastikan file model fine-tuned sudah ditempatkan di `{MODEL_DIR}`."
        )
        return

    pending_prompt: str | None = st.session_state.pending_prompt
    if pending_prompt is not None:
        st.session_state.pending_prompt = None

    # Tampilkan Welcome Hero hanya jika belum ada riwayat chat dan belum ada prompt aktif
    if not st.session_state.messages and not pending_prompt:
        render_welcome_hero()
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and msg.get("thinking_steps"):
                    with st.expander(
                        "Proses Analisis NLP (IndoBERT + RAG)",
                        expanded=False,
                    ):
                        for step_md in msg["thinking_steps"]:
                            st.markdown(step_md)
                st.markdown(msg["content"])

    if pending_prompt:
        process_and_render_turn(pending_prompt)

    user_prompt = st.chat_input(
        "Ceritakan perasaan atau keluhan yang sedang kamu alami..."
    )
    st.markdown(
        '<div class="gemini-disclaimer">'
        "Non-Diagnostik • Pure NLP — Alat skrining &amp; psikoedukasi awal berbasis IndoBERT + TF-IDF RAG, "
        "bukan pengganti diagnosis psikolog klinis atau psikiater."
        "</div>",
        unsafe_allow_html=True,
    )

    if user_prompt:
        if not st.session_state.messages:
            st.session_state.pending_prompt = user_prompt
            st.rerun()
        else:
            process_and_render_turn(user_prompt)


def render_tab_evaluation() -> None:
    st.markdown("#### Evaluasi Model Fine-Tuned IndoBERT (UAS)")
    st.caption(
        "Ringkasan performa klasifikasi 5 kelas emosi (`anger`, `fear`, `happy`, `love`, `sadness`) pada data uji."
    )

    if EVAL_REPORT_PATH.exists() and EVAL_REPORT_PATH.stat().st_size > 0:
        try:
            with EVAL_REPORT_PATH.open("r", encoding="utf-8") as f:
                eval_data = json.load(f)
            metrics, per_class_df = parse_eval_report(eval_data)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Accuracy",
                f"{metrics['accuracy']:.4f}" if metrics["accuracy"] is not None else "-",
            )
            m2.metric(
                "Macro F1",
                f"{metrics['macro_f1']:.4f}" if metrics["macro_f1"] is not None else "-",
            )
            m3.metric(
                "Weighted F1",
                f"{metrics['weighted_f1']:.4f}"
                if metrics["weighted_f1"] is not None
                else "-",
            )
            m4.metric(
                "Total Test Samples",
                f"{metrics['total_samples']:,}"
                if metrics["total_samples"] is not None
                else "-",
            )

            st.markdown("##### Metrik per Kelas Emosi")
            if not per_class_df.empty:
                st.dataframe(per_class_df, use_container_width=True, hide_index=True)
            else:
                st.json(eval_data)
        except Exception as exc:
            st.error(f"Gagal membaca `{EVAL_REPORT_PATH}`: {exc}")
    else:
        st.warning(
            f"File `{EVAL_REPORT_PATH}` belum ditemukan atau masih kosong. "
            "Letakkan hasil evaluasi model (`eval_report.json`) di direktori tersebut untuk menampilkan metrik."
        )

    st.divider()
    st.markdown("##### Confusion Matrix")
    if CONFUSION_MATRIX_PATH.exists() and CONFUSION_MATRIX_PATH.stat().st_size > 0:
        st.image(
            str(CONFUSION_MATRIX_PATH),
            caption="Confusion Matrix — Fine-Tuned IndoBERT 5 Kelas Emosi",
            use_container_width=True,
        )
    else:
        st.warning(
            f"Gambar `{CONFUSION_MATRIX_PATH}` belum tersedia atau masih kosong (0 byte)."
        )

    st.divider()
    st.markdown("##### Arsitektur Sistem (Pure NLP — Tanpa LLM API)")
    st.markdown(
        """
        1. **Crisis Guardrail (Regex Deterministik):** Lapisan keamanan pertama yang selalu memeriksa sinyal bahaya diri/krisis sebelum inferensi model dan langsung menampilkan kontak darurat Indonesia (119 / 112 / IGD / Kemenkes RI).
        2. **Fine-Tuned IndoBERT NLU (5 Kelas Emosi):** Mengklasifikasikan teks keluhan bahasa Indonesia ke 5 kelas (`anger`, `fear`, `happy`, `love`, `sadness`) lalu memetakannya ke kategori skrining klinis awal.
        3. **Confidence Threshold (`0.70`):** Prediksi dengan confidence `< 0.70` ditandai sebagai *Netral / Perlu Klarifikasi* sehingga agen tidak melabeli emosi secara keliru dan meminta klarifikasi hangat.
        4. **Topic-Aware TF-IDF RAG (1,2-gram + Emotion Boost `+0.15` + Topic Boost `+0.35`):** Mengambil panduan psikoedukasi terkurasi dari 15 dokumen lokal (`data/knowledge_base.json`) berbasis kemiripan kosinus, kecocokan emosi, dan kesesuaian topik pemicu (dengan penalti `-0.25` untuk dokumen khusus tidur jika konteks tidur/fisik tidak terdeteksi).
        5. **Active Listener + Silent Background Intake Note-Taker:** Merespons curhat secara hangat, ringkas (2–4 kalimat), dan tidak menggurui, sambil diam-diam mencatat timeline emosi, topik pemicu, sinyal durasi/dampak, serta menyiapkan rekomendasi RAG di panel *Catatan Intake Otomatis* (baru menampilkan 1 saran ringkas di chat jika user memintanya).
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Mental Health Intake & Screening Agent",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(GEMINI_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="gemini-header">
            <div class="gemini-header-top">
                <h1 class="gemini-title">Mental Health Intake &amp; Screening Agent</h1>
                <span class="gemini-badge">✦ Non-Diagnostik • Pure NLP</span>
            </div>
            <p class="gemini-subtitle">
                Asisten skrining emosi &amp; psikoedukasi awal berbasis Fine-tuned IndoBERT dan TF-IDF RAG.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    retriever: PsychoeducationRetriever | None = None
    nlu: EmotionNLU | None = None
    nlu_error: str | None = None

    try:
        retriever = load_retriever()
    except Exception as exc:
        nlu_error = f"Gagal memuat Knowledge Base: {exc}"

    if nlu_error is None:
        try:
            nlu = load_nlu()
        except Exception as exc:
            nlu_error = str(exc)

    init_session_state(nlu=nlu, retriever=retriever)
    render_sidebar()

    tab1, tab2 = st.tabs(["💬 Intake & Screening Agent", "📊 Evaluasi Model (UAS)"])
    with tab1:
        render_tab_agent(nlu_error=nlu_error)
    with tab2:
        render_tab_evaluation()


if __name__ == "__main__":
    main()
