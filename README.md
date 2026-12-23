# Dashboard Analisis Klasifikasi Emosi PRDECT-ID

Dashboard Streamlit untuk visualisasi dan evaluasi hasil eksperimen klasifikasi emosi.

## Struktur folder

```text
streamlit_prdect_dashboard_pink/
├── app.py
├── requirements.txt
└── data/
    └── llm_emotion_predictions.csv
```

Letakkan file `llm_emotion_predictions.csv` yang benar ke dalam folder `data`.
Dashboard membaca file tersebut secara otomatis. Tidak ada fitur upload CSV dan dashboard tidak menjalankan training maupun inferensi ulang.

## Menjalankan dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Catatan

CSV harus memuat kolom `model`, `model_id`, `prompting`, `text`, `true_label`, `predicted_label`, dan `seconds`.
