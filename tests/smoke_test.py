"""End-to-end smoke test for the Automated Mental Health Intake & Screening Agent."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent import MentalHealthIntakeAgent
from src.nlu import EmotionNLU
from src.retriever import PsychoeducationRetriever


def run_smoke_test() -> None:
    print("=== 1. Initializing NLU, Retriever, and Agent ===")
    nlu = EmotionNLU(model_dir=ROOT_DIR / "models" / "indobert-emotion-intake")
    retriever = PsychoeducationRetriever(kb_path=ROOT_DIR / "data" / "knowledge_base.json")
    agent = MentalHealthIntakeAgent(
        nlu=nlu,
        retriever=retriever,
        intents_path=ROOT_DIR / "data" / "intents.json",
    )

    # Direct check of sleep-only penalty when tidur_fisik is NOT in topics
    non_sleep_docs = retriever.retrieve(
        query="aku sedih karena pacarku cuek dan tidak balas chat",
        emotion_tag="sadness",
        topics=["hubungan"],
        top_k=15,
    )
    kb07_list = [d for d in non_sleep_docs if d["id"] == "KB-07"]
    assert kb07_list and kb07_list[0]["topic_boost"] == -0.25, (
        f"Expected KB-07 topic_boost=-0.25 when tidur_fisik absent, got {kb07_list}"
    )
    print(f"[OK] Sleep-only penalty verified: KB-07 topic_boost={kb07_list[0]['topic_boost']}")

    print("\n=== 2. Running Multi-Turn Scenario ===")
    turns = [
        "aku cape karena pacarku cuek",
        "dia baru cek pesan saat aku marah",
        "hampir sebulan",
        "aku harus gimana yah",
    ]

    last_result = None
    for idx, msg in enumerate(turns, start=1):
        res = agent.process_message(msg)
        last_result = res
        print(f"\n--- Turn {idx} ---")
        print(f"User    : {msg}")
        print(f"Intent  : {res['intent']} | State: {res['state']}")
        if res["nlu_result"]:
            print(
                f"IndoBERT: {res['nlu_result']['raw_label']} "
                f"({res['nlu_result']['confidence']:.2%}) "
                f"uncertain={res['nlu_result']['is_uncertain']}"
            )
        print(f"Bot     : {res['response']}")
        if res["background_rag_docs"]:
            top_bg = [
                f"{d['id']} {d['title']} (score={d['score']}, cos={d['text_similarity']}, "
                f"emo={d['emotion_boost']}, top={d['topic_boost']})"
                for d in res["background_rag_docs"]
            ]
            print(f"BG RAG  : {top_bg}")

    assert last_result is not None
    assert last_result["intent"] == "advice_request", (
        f"Expected turn 4 intent='advice_request', got {last_result['intent']}"
    )
    assert last_result["rag_shown_in_chat"] and last_result["retrieved_docs"], (
        "Expected RAG guide to be shown in chat on turn 4"
    )

    top_doc = last_result["retrieved_docs"][0]
    assert top_doc["id"] in {"KB-08", "KB-15"}, (
        f"Expected top RAG doc to be KB-08 (Boundaries) or KB-15 (Dukungan Sosial), "
        f"got {top_doc['id']} ({top_doc['title']})"
    )
    assert top_doc["id"] != "KB-07", "Sleep Hygiene (KB-07) must NOT be selected!"
    print(f"\n[OK] Top RAG guide verified: {top_doc['id']} - {top_doc['title']} (score={top_doc['score']})")

    print("\n=== 3. Checking 4 Intake Completeness Indicators ===")
    rec = agent.intake_record
    indicators = {
        "1_emotion": bool(rec.get("primary_complaint") and rec.get("dominant_emotion")),
        "2_topics": bool(rec.get("detected_topics")),
        "3_duration_impact": bool(rec.get("duration_impact_notes")),
        "4_rag_ready": bool(rec.get("background_rag_recommendations")),
    }
    print("Indicators:", indicators)
    assert all(indicators.values()), f"Not all 4 intake indicators satisfied: {indicators}"
    print("[OK] All 4 intake completeness indicators satisfied.")

    print("\n=== 4. Checking Sidebar Quick Action Triggers & Summary ===")
    summary_res = agent.process_message("Tampilkan ringkasan intake")
    assert summary_res["intent"] == "summary_request", (
        f"Expected summary_request, got {summary_res['intent']}"
    )
    summary_md = agent.generate_intake_summary()
    for required_section in (
        "# Ringkasan Intake & Skrining Awal Kesehatan Mental",
        "## 1. Ringkasan Emosi Dominan & Konteks Pemicu",
        "## 2. Timeline Emosi per Pesan (IndoBERT)",
        "## 3. Rekomendasi Psikoedukasi Terkurasi (Background TF-IDF RAG)",
        "## 4. Saran Tindak Lanjut",
    ):
        assert required_section in summary_md, f"Missing section in summary: {required_section}"
    print("[OK] generate_intake_summary() complete and verified.")

    advice_btn_res = agent.process_message("Ada saran psikoedukasi yang paling relevan buat aku?")
    assert advice_btn_res["intent"] == "advice_request", (
        f"Expected advice_request for sidebar button, got {advice_btn_res['intent']}"
    )
    print("[OK] Sidebar quick action triggers verified.")
    print("\nALL CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_smoke_test()
