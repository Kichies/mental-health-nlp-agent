# Automated Mental Health Intake & Screening Agent (Pure NLP)

Agen percakapan otomatis berbahasa Indonesia untuk *intake* awal dan skrining emosional kesehatan mental yang dibangun sepenuhnya menggunakan pendekatan **Pure NLP**—**tanpa menggunakan API LLM eksternal**. Aplikasi ini membantu mendengarkan keluhan pengguna secara empatik, memberikan materi psikoedukasi yang relevan, serta menyusun catatan *intake* secara otomatis di latar belakang.

> **Disclaimer Non-Diagnostik:** Aplikasi ini **bukan** alat diagnosis medis atau psikologis dan tidak menggantikan peran psikolog, psikiater, maupun tenaga profesional kesehatan mental. Jika Anda atau orang terdekat sedang berada dalam kondisi krisis atau darurat, segera hubungi layanan darurat atau profesional kesehatan mental terdekat.

---

## Arsitektur NLP Agent (Perceive → Decide → Act)

Alur pemrosesan agen mengikuti siklus **Perceive → Decide → Act** yang terdiri dari empat komponen utama:

1. **Crisis Guardrail (`src/guardrail.py`)**  
   Tahap *Perceive* awal berbasis aturan dan kata kunci krisis untuk mendeteksi indikasi bahaya diri (*self-harm*) atau kondisi darurat secara instan. Jika terdeteksi, agen langsung memprioritaskan respons keselamatan dan informasi kontak darurat.
2. **Fine-Tuned Emotion NLU (`src/nlu.py`)**  
   Klasifikasi emosi menggunakan model `indobenchmark/indobert-base-p1` yang telah di-*fine-tune* dengan *confidence threshold* **`0.70`**. Prediksi di bawah ambang batas ditangani secara hati-hati agar agen tidak salah menyimpulkan kondisi pengguna.
3. **Topic-Aware TF-IDF RAG (`src/retriever.py`)**  
   Pencarian informasi (*retrieval*) berbasis **TF-IDF** yang peka terhadap topik terhadap **15 dokumen psikoedukasi** pada `data/knowledge_base.json` untuk menyajikan saran dan edukasi yang kontekstual serta terverifikasi.
4. **Active Listener + Background Intake Note-Taker (`src/agent.py`)**  
   Pada tahap *Act*, agen merespons pengguna layaknya pendengar aktif (*active listener*) yang suportif sembari mencatat poin-poin penting *intake* (keluhan, konteks emosi, durasi/pemicu) secara otomatis di latar belakang.

---

## Ringkasan Hasil Evaluasi

Model klasifikasi emosi (`indobenchmark/indobert-base-p1`) dilatih dan dievaluasi dengan konfigurasi berikut:

| Metrik / Konfigurasi | Nilai |
| --- | --- |
| **Dataset** | `Twitter_Emotion_Dataset.csv` (4.401 data, 5 kelas emosi) |
| **Skema Pembagian Data** | Stratified Split 80% Train / 10% Validation / 10% Test |
| **Test Accuracy** | **72,34%** |
| **Macro F1-Score** | **73,30%** |

![Confusion Matrix](assets/confusion_matrix.png)

---

## Struktur Folder Proyek

```text
mental-health-nlp-agent/
├── app.py                              # Antarmuka web Streamlit
├── requirements.txt                    # Daftar dependensi Python
├── assets/
│   └── confusion_matrix.png            # Visualisasi confusion matrix evaluasi model
├── data/
│   ├── intents.json                    # Pola intent & template respons agen
│   └── knowledge_base.json             # 15 dokumen psikoedukasi untuk TF-IDF RAG
├── models/
│   └── indobert-emotion-intake/        # Direktori konfigurasi, tokenizer & bobot fine-tuned IndoBERT
│       ├── config.json
│       ├── eval_report.json
│       ├── tokenizer.json
│       └── tokenizer_config.json       # (Letakkan model.safetensors / pytorch_model.bin di sini)
├── src/
│   ├── __init__.py
│   ├── agent.py                        # Orkestrasi Perceive -> Decide -> Act & Intake Note-Taker
│   ├── guardrail.py                    # Deteksi krisis & respons darurat
│   ├── nlu.py                          # Inferensi fine-tuned IndoBERT (threshold 0.70)
│   └── retriever.py                    # Topic-Aware TF-IDF RAG retriever
└── tests/
    └── smoke_test.py                   # Pengujian dasar alur agen
```

---

## Cara Menjalankan Secara Lokal

1. **Clone repositori dan masuk ke direktori proyek:**
   ```bash
   git clone <url-repositori-anda>
   cd mental-health-nlp-agent
   ```

2. **Buat virtual environment (disarankan) dan pasang dependensi:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Siapkan bobot model hasil fine-tuning:**
   > **Catatan:** File bobot model (`*.safetensors`, `*.bin`, `*.pt`) tidak disertakan di repositori GitHub karena melebihi batas ukuran file 100 MB. Letakkan file bobot hasil *fine-tuning* Anda (misalnya `model.safetensors`) ke dalam folder:
   > ```text
   > models/indobert-emotion-intake/
   > ```

4. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```
