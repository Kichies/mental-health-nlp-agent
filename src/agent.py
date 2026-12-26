"""Active Listener + Silent Background Intake Note-Taker Dialogue Manager (Pure NLP)."""

from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.guardrail import check_crisis
from src.nlu import CLINICAL_CATEGORY_MAP
from src.retriever import PsychoeducationRetriever

if TYPE_CHECKING:
    from src.nlu import EmotionNLU


# Regex for detecting whether a user message mentions duration, frequency, or daily impact
DURATION_IMPACT_PATTERN = re.compile(
    r"(?:\b\d+\s*(?:hari|minggu|pekan|bulan|tahun|jam)\b|"
    r"\b(?:sehari|berhari|seminggu|berminggu|sepekan|sebulan|berbulan|setahun|"
    r"sejak|kemarin|belakangan|akhir[- ]akhir|berhari-hari|berminggu-minggu|"
    r"lama|sering|terus-terusan|tiap|setiap|"
    r"ganggu|mengganggu|terganggu|keganggu|susah tidur|sulit tidur|nggak bisa tidur|"
    r"gak bisa tidur|nggak nafsu|gak nafsu|susah fokus|sulit fokus|parah|berat)\w*\b)",
    re.IGNORECASE,
)

# Lightweight Topic / Trigger Extractor definitions
TOPIC_TRIGGERS: dict[str, tuple[str, ...]] = {
    "hubungan": (
        "pacar",
        "pasangan",
        "cuek",
        "dicuekin",
        "putus",
        "doi",
        "gebetan",
        "mantan",
        "hubungan",
        "relasi",
        "selingkuh",
        "ldr",
        "suami",
        "istri",
        "sahabat",
        "teman",
    ),
    "akademik": (
        "kuliah",
        "tugas",
        "skripsi",
        "ujian",
        "dosen",
        "nilai",
        "kampus",
        "semester",
        "sidang",
        "matkul",
        "sekolah",
        "ipk",
    ),
    "pekerjaan": (
        "kerja",
        "kerjaan",
        "kantor",
        "magang",
        "bos",
        "deadline",
        "lembur",
        "atasan",
        "rekan kerja",
        "burnout",
        "proyek",
        "karier",
        "karir",
    ),
    "keluarga": (
        "keluarga",
        "rumah",
        "orang tua",
        "ortu",
        "ibu",
        "mama",
        "bunda",
        "ayah",
        "papa",
        "bapak",
        "kakak",
        "adik",
        "saudara",
    ),
    "tidur_fisik": (
        "tidur",
        "insomnia",
        "begadang",
        "capek fisik",
        "lelah fisik",
        "berdebar",
        "deg-degan",
        "sesak",
        "ngantuk",
        "pusing",
        "lemas",
        "lemes",
        "makan",
    ),
}

# Situational topics take priority over physical/fatigue words when picking the main chat opener
SITUATIONAL_TOPICS: tuple[str, ...] = (
    "hubungan",
    "akademik",
    "pekerjaan",
    "keluarga",
)

TOPIC_OPENERS: dict[str, list[str]] = {
    "hubungan": [
        "Urusan hati dan hubungan sama orang terdekat emang paling gampang bikin energi terkuras ya.",
        "Berat banget rasanya pas orang yang kita peduliin terasa jauh atau nggak sehangat biasanya.",
        "Wajar banget kamu ngerasa capek secara emosional kalau dinamika hubungan lagi bikin hati nggak tenang.",
    ],
    "akademik": [
        "Tekanan kuliah dan tumpukan tugas emang sering bikin kepala penuh banget ya.",
        "Urusan kampus dan target akademik yang datang barengan emang gampang bikin mental kewalahan.",
        "Berat banget rasanya kalau pikiran terus dikejar tugas, ujian, atau skripsi.",
    ],
    "pekerjaan": [
        "Beban kerja dan tekanan deadline emang sering bikin fisik sama pikiran sama-sama habis tenaganya ya.",
        "Capek banget pasti rasanya saat urusan kantor atau kerjaan terus kebawa kepikiran.",
        "Wajar banget kamu ngerasa terkuras kalau tekanan di tempat kerja lagi numpuk kayak gini.",
    ],
    "keluarga": [
        "Situasi yang lagi nggak nyaman di rumah atau keluarga emang terasa berat banget ya.",
        "Urusan keluarga sering kali paling menguras emosi karena melibatkan orang-orang terdekat kita.",
        "Berat banget ya rasanya pas ada ketegangan di lingkungan rumah sendiri.",
    ],
    "tidur_fisik": [
        "Kalau badan ikut lelah atau tidur mulai keganggu, beban pikiran emang jadi kerasa berkali lipat lebih berat ya.",
        "Nggak nyaman banget rasanya pas badan udah capek tapi pikiran masih susah diajak istirahat.",
        "Capek fisik atau susah tidur sering jadi tanda kalau tubuh sama pikiranmu lagi butuh ruang napas.",
    ],
}

# Topic-specific keywords appended to TF-IDF RAG queries so background docs match the trigger context
TOPIC_RAG_KEYWORDS: dict[str, str] = {
    "hubungan": "batasan boundaries komunikasi pasangan hubungan konflik relasi dukungan sosial curhat",
    "akademik": "overthinking susah fokus pikiran negatif stres worry time reframing",
    "pekerjaan": "burnout batasan boundaries kerjaan lelah sosial stres relaksasi otot",
    "keluarga": "keluarga konflik batasan boundaries dukungan sosial curhat menulis jurnal",
    "tidur_fisik": "tidur insomnia susah tidur istirahat kualitas tidur napas jantung berdebar relaksasi",
}

TOPIC_LABELS_ID: dict[str, str] = {
    "hubungan": "Hubungan & Relasi",
    "akademik": "Akademik / Kuliah",
    "pekerjaan": "Pekerjaan & Karier",
    "keluarga": "Keluarga / Rumah",
    "tidur_fisik": "Tidur & Kondisi Fisik",
}


class MentalHealthIntakeAgent:
    """Active Listener + Silent Background Intake Note-Taker (Pure NLP: IndoBERT + TF-IDF RAG)."""

    STATE_IDLE = "IDLE"
    STATE_LISTENING = "LISTENING"
    STATE_ADVICE_SHARED = "ADVICE_SHARED"
    STATE_CRISIS = "CRISIS"

    def __init__(
        self,
        nlu: EmotionNLU,
        retriever: PsychoeducationRetriever,
        intents_path: str | os.PathLike[str] = "data/intents.json",
    ) -> None:
        self.nlu = nlu
        self.retriever = retriever
        self.intents_path = Path(intents_path)

        with self.intents_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        self.intents: dict[str, dict[str, Any]] = data.get("intents", {})
        self.emotion_templates: dict[str, dict[str, Any]] = data.get(
            "emotion_templates", {}
        )

        self.state: str = self.STATE_IDLE
        self.intake_record: dict[str, Any] = self._new_intake_record()
        self._used_openers: set[str] = set()
        self._used_validations: set[str] = set()
        self._used_questions: set[str] = set()
        self._last_chat_topic: str | None = None

    @staticmethod
    def _new_intake_record() -> dict[str, Any]:
        return {
            "session_started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "turn_count": 0,
            "primary_complaint": None,
            "emotion_timeline": [],
            "dominant_emotion": None,
            "dominant_clinical_category": None,
            "detected_topics": [],
            "duration_impact_notes": [],
            "background_rag_recommendations": [],
            "crisis_flagged": False,
        }

    def reset(self) -> None:
        """Reset conversation state, anti-repetition trackers, and intake record."""
        self.state = self.STATE_IDLE
        self.intake_record = self._new_intake_record()
        self._used_openers.clear()
        self._used_validations.clear()
        self._used_questions.clear()
        self._last_chat_topic = None

    @staticmethod
    def _summarize_utterance(text: str, max_len: int = 95) -> str:
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if len(clean) <= max_len:
            return clean
        return clean[: max_len - 1].rstrip() + "…"

    @staticmethod
    def _is_duration_or_impact_answer(user_text: str) -> bool:
        """Return True if the message contains duration, frequency, or daily-impact signals."""
        if not user_text:
            return False
        return bool(DURATION_IMPACT_PATTERN.search(user_text))

    @staticmethod
    def _extract_topics(user_text: str) -> tuple[str | None, list[str]]:
        """Extract all matching trigger topics and the prioritized primary topic."""
        if not user_text:
            return None, []

        text_lower = user_text.lower()
        scores: dict[str, int] = {}

        for topic, keywords in TOPIC_TRIGGERS.items():
            hits = 0
            for kw in keywords:
                if " " in kw or "-" in kw:
                    if kw in text_lower:
                        hits += 1
                else:
                    if re.search(
                        rf"\b{re.escape(kw)}(?:ku|mu|nya|an|in|kan)?\b", text_lower
                    ):
                        hits += 1
            if hits > 0:
                scores[topic] = hits

        if not scores:
            return None, []

        ordered_topics = sorted(
            scores.keys(),
            key=lambda t: (
                0 if t in SITUATIONAL_TOPICS else 1,
                -scores[t],
                SITUATIONAL_TOPICS.index(t) if t in SITUATIONAL_TOPICS else 99,
            ),
        )
        return ordered_topics[0], ordered_topics

    @staticmethod
    def _pick_non_repeating(options: list[str], used_set: set[str]) -> str:
        if not options:
            return ""
        unused = [opt for opt in options if opt not in used_set]
        if unused:
            choice = random.choice(unused)
        else:
            choice = random.choice(options)
        used_set.add(choice)
        return choice

    def _pick_topic_opener(self, topic: str | None) -> str:
        if not topic or topic not in TOPIC_OPENERS:
            return ""
        # Avoid repeating a topic opener on consecutive turns for the same topic
        if topic == self._last_chat_topic:
            return ""
        self._last_chat_topic = topic
        return self._pick_non_repeating(TOPIC_OPENERS[topic], self._used_openers)

    def _pick_validation(self, emotion_key: str) -> str:
        tpl = self.emotion_templates.get(emotion_key, {})
        options = tpl.get("validations") or []
        if isinstance(options, list) and options:
            return self._pick_non_repeating(options, self._used_validations)
        return "Makasih ya sudah mau cerita ke aku. Perasaanmu itu valid banget kok."

    def _pick_open_question(self, emotion_key: str, turn_count: int) -> str:
        """Pick a gentle open-ended question rotated by turn_count without repeating."""
        tpl = self.emotion_templates.get(emotion_key, {})
        questions: list[str] = list(tpl.get("open_questions") or [])
        if not questions:
            return "Kalau boleh cerita, hal apa yang paling kerasa berat buat kamu sekarang?"

        has_duration_note = bool(self.intake_record.get("duration_impact_notes"))

        def is_duration_question(q: str) -> bool:
            q_low = q.lower()
            return any(
                kw in q_low
                for kw in ("cukup lama", "berapa lama", "sering berulang", "sejak kapan")
            )

        # Rotate starting index based on turn_count (1-indexed)
        start_idx = (max(turn_count, 1) - 1) % len(questions)
        rotated = questions[start_idx:] + questions[:start_idx]

        # Prefer questions that haven't been used AND don't redundantly ask duration if already known
        for q in rotated:
            if q not in self._used_questions and not (
                has_duration_note and is_duration_question(q)
            ):
                self._used_questions.add(q)
                return q

        # Fallback: any unused question
        for q in rotated:
            if q not in self._used_questions:
                self._used_questions.add(q)
                return q

        # Final fallback: rotated turn question
        chosen = rotated[0]
        self._used_questions.add(chosen)
        return chosen

    def _is_advice_request(self, user_text: str) -> bool:
        """Detect explicit user requests for advice, tips, or coping strategies (case-insensitive substring/phrase matching)."""
        normalized = re.sub(r"[^\w\s]", " ", (user_text or "").lower())
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if not normalized:
            return False

        patterns = self.intents.get("advice_request", {}).get("patterns", [])
        for pattern in patterns:
            pat_norm = re.sub(r"[^\w\s]", " ", pattern.lower())
            pat_norm = re.sub(r"\s+", " ", pat_norm).strip()
            if not pat_norm:
                continue
            if " " in pat_norm:
                if pat_norm in normalized:
                    return True
            else:
                if re.search(rf"\b{re.escape(pat_norm)}\b", normalized):
                    return True
        return False

    def _match_short_intent(self, user_text: str) -> str | None:
        """Match short utterances against non-curhat intents (reset/summary/help/goodbye/thanks/greeting)."""
        normalized = re.sub(r"[^\w\s]", " ", user_text.lower())
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if not normalized:
            return None

        if len(normalized.split()) > 6:
            return None

        priority_order = [
            "reset",
            "summary_request",
            "help",
            "goodbye",
            "thanks",
            "greeting",
        ]
        for intent_name in priority_order:
            intent_data = self.intents.get(intent_name, {})
            patterns = intent_data.get("patterns", [])
            for pattern in patterns:
                pat_norm = re.sub(r"\s+", " ", pattern.lower()).strip()
                if not pat_norm:
                    continue
                if normalized == pat_norm:
                    return intent_name
                if len(pat_norm) >= 3 and re.search(
                    rf"\b{re.escape(pat_norm)}\b", normalized
                ):
                    return intent_name
        return None

    def _pick_intent_response(self, intent_name: str) -> str:
        responses = self.intents.get(intent_name, {}).get("responses", [])
        if not responses:
            return "Aku di sini kok. Ada lagi yang mau kamu ceritain hari ini?"
        return random.choice(responses)

    def _compute_dominant_emotion(self) -> tuple[str | None, str | None]:
        """Compute the dominant emotion across the session timeline (frequency + confidence)."""
        timeline: list[dict[str, Any]] = self.intake_record.get("emotion_timeline", [])
        if not timeline:
            return None, None

        confident_entries = [e for e in timeline if not e.get("is_uncertain", False)]
        pool = confident_entries if confident_entries else timeline

        counts: dict[str, int] = defaultdict(int)
        conf_sums: dict[str, float] = defaultdict(float)
        last_seen: dict[str, int] = {}

        for idx, entry in enumerate(pool):
            label = str(entry.get("raw_label", "uncertain")).lower()
            counts[label] += 1
            conf_sums[label] += float(entry.get("confidence", 0.0))
            last_seen[label] = idx

        dominant_label = max(
            counts.keys(),
            key=lambda lbl: (counts[lbl], conf_sums[lbl], last_seen[lbl]),
        )
        is_all_uncertain = not bool(confident_entries)
        clinical_cat = (
            CLINICAL_CATEGORY_MAP["uncertain"]
            if is_all_uncertain
            else CLINICAL_CATEGORY_MAP.get(
                dominant_label, CLINICAL_CATEGORY_MAP["uncertain"]
            )
        )
        return dominant_label, clinical_cat

    def _run_background_rag(self, extra_query: str = "") -> list[dict[str, Any]]:
        """Silently retrieve top-2 psychoeducation guides based on accumulated context + dominant emotion."""
        timeline: list[dict[str, Any]] = self.intake_record.get("emotion_timeline", [])
        utterances = [str(item.get("text", "")) for item in timeline if item.get("text")]
        if extra_query and extra_query not in utterances:
            utterances.append(extra_query)

        topics: list[str] = self.intake_record.get("detected_topics", [])
        topic_boost = " ".join(
            TOPIC_RAG_KEYWORDS.get(t, "") for t in topics if t in TOPIC_RAG_KEYWORDS
        )

        combined_query = " ".join(utterances + [topic_boost]).strip()
        dominant_emotion = self.intake_record.get("dominant_emotion") or "general"

        docs = self.retriever.retrieve(
            query=combined_query,
            emotion_tag=dominant_emotion,
            topics=self.intake_record["detected_topics"],
            top_k=2,
        )
        self.intake_record["background_rag_recommendations"] = docs
        return docs

    def _record_silent_intake(
        self,
        user_text: str,
        nlu_result: dict[str, Any],
        detected_topics: list[str],
    ) -> list[dict[str, Any]]:
        """Silently update intake_record in the background without mentioning it in chat."""
        self.intake_record["turn_count"] = int(self.intake_record.get("turn_count", 0)) + 1
        turn_idx = self.intake_record["turn_count"]

        if not self.intake_record.get("primary_complaint"):
            self.intake_record["primary_complaint"] = user_text

        self.intake_record["emotion_timeline"].append(
            {
                "turn": turn_idx,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "text": user_text,
                "summary": self._summarize_utterance(user_text),
                "raw_label": nlu_result["raw_label"],
                "confidence": nlu_result["confidence"],
                "clinical_category": nlu_result["clinical_category"],
                "is_uncertain": nlu_result["is_uncertain"],
                "detected_topics": detected_topics,
            }
        )

        existing_topics: list[str] = self.intake_record["detected_topics"]
        for topic in detected_topics:
            if topic not in existing_topics:
                existing_topics.append(topic)

        if self._is_duration_or_impact_answer(user_text):
            notes: list[str] = self.intake_record["duration_impact_notes"]
            if user_text not in notes:
                notes.append(user_text)

        dom_label, dom_cat = self._compute_dominant_emotion()
        self.intake_record["dominant_emotion"] = dom_label
        self.intake_record["dominant_clinical_category"] = dom_cat

        return self._run_background_rag()

    @staticmethod
    def _format_concise_advice(doc: dict[str, Any], intro: str) -> str:
        """Format 1 single RAG guide warmly and concisely (max 3 short points)."""
        title = doc.get("title", "Panduan Ringkas")
        steps = list(doc.get("steps", []))[:3]
        points_md = "\n".join(f"{idx}. {step}" for idx, step in enumerate(steps, start=1))

        return (
            f"{intro}\n\n"
            f"**{title}**\n"
            f"{points_md}\n\n"
            "Nggak perlu langsung sempurna kok, coba pelan-pelan aja satu yang paling kerasa mungkin buat kamu sekarang. "
            "Gimana menurutmu, kira-kira cocok nggak?"
        )

    def process_message(self, user_text: str) -> dict[str, Any]:
        """Process a user turn: Guardrail -> Short Commands -> Advice Request -> Active Listening + Silent Intake."""
        cleaned_input = (user_text or "").strip()
        if not cleaned_input:
            return {
                "response": "Tulis aja pelan-pelan apa yang lagi kamu rasain hari ini, aku siap dengerin.",
                "state": self.state,
                "is_crisis": False,
                "intent": None,
                "nlu_result": None,
                "retrieved_docs": [],
                "background_rag_docs": [],
                "rag_shown_in_chat": False,
                "intake_record": self.intake_record,
            }

        # 1) Crisis Guardrail FIRST (always bypasses everything else immediately)
        crisis_check = check_crisis(cleaned_input)
        if crisis_check["is_crisis"]:
            self.intake_record["crisis_flagged"] = True
            self.state = self.STATE_CRISIS
            return {
                "response": crisis_check["response"],
                "state": self.state,
                "is_crisis": True,
                "intent": "crisis_guardrail",
                "nlu_result": None,
                "retrieved_docs": [],
                "background_rag_docs": [],
                "rag_shown_in_chat": False,
                "intake_record": self.intake_record,
            }

        # 2) Explicit short intents (reset, summary, help, goodbye, thanks, greeting)
        #    Note: advice_request is checked separately below so longer advice sentences are caught too.
        matched_short = self._match_short_intent(cleaned_input)
        if matched_short and not self._is_advice_request(cleaned_input):
            if matched_short == "reset":
                self.reset()
                resp = self._pick_intent_response("reset")
            elif matched_short == "summary_request":
                intro = self._pick_intent_response("summary_request")
                resp = f"{intro}\n\n{self.generate_intake_summary()}"
            else:
                resp = self._pick_intent_response(matched_short)

            return {
                "response": resp,
                "state": self.state,
                "is_crisis": False,
                "intent": matched_short,
                "nlu_result": None,
                "retrieved_docs": [],
                "background_rag_docs": [],
                "rag_shown_in_chat": False,
                "intake_record": self.intake_record,
            }

        # 3) Explicit Advice / Tips Request -> Reveal 1 concise RAG guide in chat
        if self._is_advice_request(cleaned_input):
            _, msg_topics = self._extract_topics(cleaned_input)
            nlu_result: dict[str, Any] | None = None

            # If user includes fresh context or hasn't shared anything yet, also record silently
            if not self.intake_record.get("emotion_timeline") or msg_topics:
                nlu_result = self.nlu.predict(cleaned_input)
                bg_docs = self._record_silent_intake(
                    user_text=cleaned_input,
                    nlu_result=nlu_result,
                    detected_topics=msg_topics,
                )
            else:
                bg_docs = self._run_background_rag(extra_query=cleaned_input)

            self.state = self.STATE_ADVICE_SHARED
            if bg_docs:
                top_doc = bg_docs[0]
                intro = self._pick_intent_response("advice_request")
                resp = self._format_concise_advice(top_doc, intro)
                shown_docs = [top_doc]
            else:
                resp = (
                    "Boleh banget! Ceritain sedikit dulu ya apa yang lagi paling bikin pikiranmu penuh, "
                    "biar aku bisa pilihin satu langkah ringan yang paling pas buat kamu."
                )
                shown_docs = []

            return {
                "response": resp,
                "state": self.state,
                "is_crisis": False,
                "intent": "advice_request",
                "nlu_result": nlu_result,
                "retrieved_docs": shown_docs,
                "background_rag_docs": bg_docs,
                "rag_shown_in_chat": bool(shown_docs),
                "intake_record": self.intake_record,
            }

        # 4) Active Listening + Silent Background Intake Note-Taking
        primary_topic, all_topics = self._extract_topics(cleaned_input)
        nlu_result = self.nlu.predict(cleaned_input)
        raw_label = nlu_result["raw_label"]
        is_uncertain = nlu_result["is_uncertain"]

        bg_docs = self._record_silent_intake(
            user_text=cleaned_input,
            nlu_result=nlu_result,
            detected_topics=all_topics,
        )
        self.state = self.STATE_LISTENING
        turn_count = int(self.intake_record["turn_count"])

        # Select template bucket
        if is_uncertain:
            template_key = "uncertain"
            intent_name = "nlu_uncertain"
        elif raw_label in {"happy", "love"}:
            template_key = "positive"
            intent_name = "nlu_positive"
        else:
            template_key = raw_label
            intent_name = f"nlu_{raw_label}"

        # Build concise, warm 2-4 sentence reply: validation (+ optional topic opener) + 1 gentle open question
        topic_opener = (
            self._pick_topic_opener(primary_topic)
            if template_key != "positive"
            else ""
        )
        validation = self._pick_validation(template_key)
        open_question = self._pick_open_question(template_key, turn_count)

        if topic_opener:
            response = f"{topic_opener} {validation}\n\n{open_question}"
        else:
            response = f"{validation}\n\n{open_question}"

        return {
            "response": response,
            "state": self.state,
            "is_crisis": False,
            "intent": intent_name,
            "nlu_result": nlu_result,
            "retrieved_docs": [],
            "background_rag_docs": bg_docs,
            "rag_shown_in_chat": False,
            "intake_record": self.intake_record,
        }

    def has_intake_data(self) -> bool:
        """Return True if at least one meaningful intake record or crisis flag exists."""
        return bool(
            self.intake_record.get("emotion_timeline")
            or self.intake_record.get("primary_complaint")
            or self.intake_record.get("crisis_flagged")
        )

    def generate_intake_summary(self) -> str:
        """Generate a clean Markdown intake summary from the silent background notes."""
        rec = self.intake_record
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        topics = rec.get("detected_topics") or []
        topics_str = (
            ", ".join(TOPIC_LABELS_ID.get(t, t) for t in topics)
            if topics
            else "Umum / belum terdeteksi topik spesifik"
        )

        duration_notes = rec.get("duration_impact_notes") or []
        bg_docs = rec.get("background_rag_recommendations") or []
        timeline = rec.get("emotion_timeline") or []

        lines: list[str] = [
            "# Ringkasan Intake & Skrining Awal Kesehatan Mental",
            "",
            "> **Disclaimer Non-Diagnostik:** Dokumen ini disusun secara otomatis di latar belakang "
            "oleh sistem Active Listener berbasis Pure NLP (fine-tuned IndoBERT + TF-IDF RAG). "
            "Hasil ini **bukan merupakan diagnosis medis atau psikologis** dan tidak menggantikan "
            "evaluasi langsung oleh psikolog klinis maupun psikiater.",
            "",
            f"- **Waktu Sesi Dimulai:** {rec.get('session_started_at', '-')}",
            f"- **Waktu Ringkasan Dibuat:** {generated_at}",
            f"- **Status Sesi:** `{self.state}`",
            f"- **Jumlah Giliran Curhat Tercatat:** {rec.get('turn_count', 0)}",
            f"- **Indikasi Krisis Terdeteksi:** {'Ya (Disarankan segera menghubungi layanan darurat 119/112 atau IGD)' if rec.get('crisis_flagged') else 'Tidak'}",
            "",
            "## 1. Ringkasan Emosi Dominan & Konteks Pemicu",
            f"- **Keluhan Awal:** {rec.get('primary_complaint') or 'Belum tercatat'}",
            f"- **Emosi Dominan Sesi:** `{rec.get('dominant_emotion') or '-'}` — {rec.get('dominant_clinical_category') or 'Belum terklasifikasi'}",
            f"- **Topik / Pemicu Terdeteksi:** {topics_str}",
            "",
            "### Catatan Durasi & Dampak (Tertangkap Otomatis)",
        ]

        if duration_notes:
            for note in duration_notes:
                lines.append(f'- "{note}"')
        else:
            lines.append("- Belum ada sinyal durasi atau dampak aktivitas yang disebutkan.")
        lines.append("")

        lines.append("## 2. Timeline Emosi per Pesan (IndoBERT)")
        if timeline:
            for item in timeline:
                status = (
                    "Perlu Klarifikasi (<0.70)"
                    if item.get("is_uncertain")
                    else item.get("clinical_category", "-")
                )
                item_topics = item.get("detected_topics") or []
                topic_tag = f" | topik: `{', '.join(item_topics)}`" if item_topics else ""
                lines.append(
                    f"{item.get('turn', '-')}. `[{item.get('timestamp', '-')}]` "
                    f"\"{item.get('summary', item.get('text', ''))}\" — "
                    f"**{status}** (raw: `{item.get('raw_label', '-')}`, "
                    f"conf: {item.get('confidence', 0.0):.2%}{topic_tag})"
                )
        else:
            lines.append("- Belum ada riwayat deteksi emosi pada sesi ini.")
        lines.append("")

        lines.append("## 3. Rekomendasi Psikoedukasi Terkurasi (Background TF-IDF RAG)")
        if bg_docs:
            for idx, doc in enumerate(bg_docs, start=1):
                lines.append(
                    f"### {idx}. {doc.get('title', '-')} (`{doc.get('id', '-')}`, skor: {doc.get('score', 0.0):.4f})"
                )
                if doc.get("summary"):
                    lines.append(f"{doc['summary']}")
                for s_idx, step in enumerate(list(doc.get("steps", []))[:3], start=1):
                    lines.append(f"{s_idx}. {step}")
                lines.append(f"*Sumber: {doc.get('source', '-')}*")
                lines.append("")
        else:
            lines.append("- Belum ada dokumen psikoedukasi yang disiapkan.")
            lines.append("")

        lines.extend(
            [
                "## 4. Saran Tindak Lanjut",
                "- Apabila keluhan menetap lebih dari 2 minggu atau mengganggu tidur, makan, dan aktivitas harian, "
                "pertimbangkan untuk berkonsultasi dengan **Psikolog Klinis di Puskesmas** atau fasilitas kesehatan terdekat.",
                "- Dalam situasi darurat atau muncul pikiran membahayakan diri, segera hubungi **119 / 112** atau kunjungi **IGD terdekat**.",
            ]
        )

        return "\n".join(lines)
