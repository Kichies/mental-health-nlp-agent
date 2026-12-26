"""Crisis and self-harm guardrail based on deterministic regex rules."""

from __future__ import annotations

import re
from typing import Any

CRISIS_PATTERNS: list[str] = [
    r"\bbunuh\s+diri\b",
    r"\bmengakhiri\s+hidup\b",
    r"\bakhiri\s+hidup\b",
    r"\bmenyakiti\s+diri\b",
    r"\bnyakitin\s+diri\b",
    r"\bsakiti\s+diri\b",
    r"\bself[\s\-]?harm\b",
    r"\bpengen\s+mati\b",
    r"\bingin\s+mati\b",
    r"\bmau\s+mati\b",
    r"\blebih\s+baik\s+mati\b",
    r"\bharap\s+mati\b",
    r"\btidak\s+ingin\s+hidup\b",
    r"\btidak\s+mau\s+hidup\b",
    r"\bgak\s+mau\s+hidup\b",
    r"\bnggak\s+mau\s+hidup\b",
    r"\bga\s+mau\s+hidup\b",
    r"\bpotong\s+nadi\b",
    r"\bsayat\s+(tangan|nadi|pergelangan|diri)\b",
    r"\bgantung\s+diri\b",
    r"\blompat\s+dari\s+(gedung|jembatan|lantai|atap)\b",
    r"\bminum\s+racun\b",
    r"\boverdosis\b",
    r"\bsuicide\b",
    r"\bkill\s+myself\b",
    r"\bend\s+my\s+life\b",
]

_COMPILED_CRISIS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (pattern, re.compile(pattern, flags=re.IGNORECASE))
    for pattern in CRISIS_PATTERNS
]

CRISIS_RESPONSE_MESSAGE: str = """Saya sangat peduli dengan keselamatanmu, dan terdengar bahwa kamu sedang berada dalam situasi yang sangat berat saat ini. Kamu tidak harus melewati ini sendirian, dan bantuan profesional tersedia sekarang juga.

**Langkah darurat yang dapat segera dilakukan:**
- **Layanan Darurat Nasional:** Hubungi **119** (Layanan Kegawatdaruratan Medis) atau **112** (Nomor Tunggal Panggilan Darurat).
- **Fasilitas Kesehatan Terdekat:** Segera datangi **IGD rumah sakit terdekat** atau minta orang terdekat (keluarga/teman) untuk menemanimu ke sana.
- **Layanan Konseling Resmi Kemenkes RI:** Akses layanan kesehatan jiwa Kementerian Kesehatan RI di **healing119.id** atau hubungi **Psikolog Klinis di Puskesmas** terdekat.
- **Hubungi Orang Terpercaya:** Jika memungkinkan, beri tahu satu orang yang kamu percaya bahwa kamu sedang membutuhkan pendampingan saat ini.

> **Disclaimer Non-Medis:** Sistem ini adalah alat skrining dan psikoedukasi awal berbasis NLP, bukan layanan medis maupun penanganan krisis darurat. Jika kamu merasa tidak aman saat ini, mohon segera hubungi layanan darurat **119 / 112** atau kunjungi IGD terdekat."""


def check_crisis(text: str) -> dict[str, Any]:
    """Check user input for crisis or self-harm indicators.

    Args:
        text: Raw user message.

    Returns:
        Dictionary with `is_crisis`, `matched_patterns`, and `response`.
    """
    if not text or not isinstance(text, str):
        return {
            "is_crisis": False,
            "matched_patterns": [],
            "response": None,
        }

    matched: list[str] = []
    for raw_pattern, compiled in _COMPILED_CRISIS_PATTERNS:
        if compiled.search(text):
            matched.append(raw_pattern)

    if matched:
        return {
            "is_crisis": True,
            "matched_patterns": matched,
            "response": CRISIS_RESPONSE_MESSAGE,
        }

    return {
        "is_crisis": False,
        "matched_patterns": [],
        "response": None,
    }
