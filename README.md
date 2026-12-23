# Emotion Analytics Dashboard — PRDECT-ID

Dashboard interaktif berbasis **Streamlit** untuk menganalisis dan membandingkan hasil klasifikasi emosi pada ulasan produk berbahasa Indonesia menggunakan Large Language Models (LLMs).

## Models

Eksperimen menggunakan tiga model bahasa:

- Qwen2.5-7B
- Mistral-7B-v0.3
- DeepSeek-LLM-7B-Chat

## Prompting Scenarios

Terdapat tiga skenario prompting yang dibandingkan:

1. **Zero-shot**
2. **Few-shot**
3. **Dynamic Retrieval + Constrained Label Scoring**

## Emotion Categories

Klasifikasi mencakup lima kategori emosi:

- Anger
- Fear
- Happy
- Love
- Sadness

## Evaluation

Evaluasi performa model menggunakan:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Inference Time
- Confusion Matrix
- Classification Report

## Dashboard Features

Dashboard menyediakan lima halaman utama:

- **Overview** — Gambaran umum penelitian dan eksperimen.
- **Perbandingan Model** — Perbandingan performa model berdasarkan skenario dan metrik.
- **Evaluasi Detail** — Confusion matrix dan classification report.
- **Hasil Prediksi** — Contoh hasil klasifikasi emosi.
- **Ringkasan** — Rangkuman hasil eksperimen dalam tabel dan grafik.

## Technologies

Python, Streamlit, Pandas, NumPy, Plotly, and Scikit-learn.

## Run Locally

Clone repository:

```bash
git clone https://github.com/dhifasalsa/emotion-analytics.git
cd emotion-analytics
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run dashboard:

```bash
streamlit run app.py
```

## Live Dashboard

[Open Emotion Analytics Dashboard](https://emotion-analytics-prdect.streamlit.app/)

---
**Author:** [Nadhifa Fairuz S - 2023_003](https://github.com/dhifasalsa)
[Elsa Dewi R.s - _2023-011](https://github.com/Soncielblue).

**Repository:** https://github.com/dhifasalsa/emotion-analytics
