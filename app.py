
from pathlib import Path
import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


# =============================================================================
# 1. KONFIGURASI
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "llm_emotion_predictions.csv"

st.set_page_config(
    page_title="Emotion Analytics | PRDECT-ID",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXPECTED_MODELS = [
    "Qwen2.5-7B",
    "Mistral-7B-v0.3",
    "DeepSeek-LLM-7B-Chat",
]

MODEL_IDS = {
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral-7B-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
    "DeepSeek-LLM-7B-Chat": "deepseek-ai/deepseek-llm-7b-chat",
}

SCENARIOS = {
    "zero": "Skenario 1 — Zero-shot",
    "few": "Skenario 2 — Few-shot",
    "s3": "Skenario 3 — Dynamic Retrieval + Constrained Label Scoring",
}

LABEL_ORDER = [
    "Anger",
    "Fear",
    "Happy",
    "Love",
    "Sadness",
]

PALETTE = {
    "pink": "#C45D8B",
    "blue": "#477DAF",
    "purple": "#7865AC",
    "green": "#548C76",
    "orange": "#BD804C",
    "ink": "#26384D",
    "muted": "#526278",
}

MODEL_COLORS = {
    "Qwen2.5-7B": PALETTE["pink"],
    "Mistral-7B-v0.3": PALETTE["blue"],
    "DeepSeek-LLM-7B-Chat": PALETTE["purple"],
}

SCENARIO_COLORS = {
    SCENARIOS["zero"]: PALETTE["pink"],
    SCENARIOS["few"]: PALETTE["blue"],
    SCENARIOS["s3"]: PALETTE["purple"],
}

EMOTION_COLORS = {
    "Anger": PALETTE["pink"],
    "Fear": PALETTE["blue"],
    "Happy": PALETTE["orange"],
    "Love": PALETTE["purple"],
    "Sadness": PALETTE["green"],
}


# =============================================================================
# 2. CSS / DESAIN DASHBOARD
# =============================================================================

st.markdown(
    """
    <style>

    :root {
        --page: #DCE3EC;
        --surface: #FFFFFF;
        --surface-alt: #F1F4F8;
        --ink: #26384D;
        --muted: #526278;
        --line: #C5CFDC;
        --blue: #315F8C;
        --blue-dark: #244B72;
        --radius: 14px;
    }

    /* BACKGROUND */

    .stApp {
        background: var(--page);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: var(--page);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1500px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    html, body, [class*="css"] {
        font-family: Arial, Helvetica, sans-serif !important;
    }

    h1, h2, h3, h4 {
        color: var(--ink) !important;
        font-weight: 600 !important;
        letter-spacing: -0.2px !important;
    }

    p, label, li {
        color: #35475D;
        font-size: 0.96rem;
        line-height: 1.7;
    }

    [data-testid="stMarkdownContainer"] p {
        color: #35475D;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: var(--muted) !important;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background: linear-gradient(
            160deg,
            #243B56 0%,
            #304F70 52%,
            #3B5878 100%
        ) !important;
        border-right: 1px solid #1E344C;
    }

    [data-testid="stSidebar"] > div:first-child {
        background: transparent !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #F4F7FB !important;
    }

    [data-testid="stSidebar"] h2 {
        color: #FFFFFF !important;
        font-size: 1.38rem !important;
        font-weight: 650 !important;
    }

    [data-testid="stSidebar"] p {
        color: #D6E1ED !important;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #C1D0E0 !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(220, 232, 245, 0.22) !important;
    }

    /* SIDEBAR MENU */

    [data-testid="stSidebar"] [data-testid="stRadio"] {
        margin-top: 14px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #DCE7F2 !important;
        font-size: 0.76rem !important;
        font-weight: 600 !important;
        letter-spacing: 1px;
        margin-bottom: 13px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 10px;
    }

    [data-testid="stSidebar"] [role="radio"] {
        background: rgba(240, 246, 252, 0.10) !important;
        border: 1px solid rgba(220, 232, 245, 0.20) !important;
        border-radius: 14px !important;
        padding: 13px 15px !important;
        min-height: 49px !important;
        width: 100%;
        cursor: pointer !important;
        box-shadow: none !important;
        transition: all 0.18s ease;
    }

    [data-testid="stSidebar"] [role="radio"] > div:first-child {
        display: none !important;
    }

    [data-testid="stSidebar"] [role="radio"]:hover {
        background: rgba(220, 235, 250, 0.19) !important;
        border-color: #A9C4E0 !important;
        transform: translateX(3px);
    }

    [data-testid="stSidebar"] [role="radio"][aria-checked="true"] {
        background: #E6EEF7 !important;
        border: 1px solid #D2E2F3 !important;
        box-shadow:
            inset 4px 0 0 #C45D8B,
            0 4px 10px rgba(10, 25, 42, 0.18) !important;
    }

    [data-testid="stSidebar"] [role="radio"] p {
        color: #EDF3F9 !important;
        font-size: 0.94rem !important;
        font-weight: 500 !important;
        margin: 0 !important;
    }

    [data-testid="stSidebar"] [role="radio"][aria-checked="true"] p {
        color: #29435F !important;
        font-weight: 650 !important;
    }

    /* HEADER */

    .page-header {
        position: relative;
        overflow: hidden;
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 27px 31px;
        margin-bottom: 30px;
        box-shadow: 0 3px 12px rgba(27, 45, 68, 0.045);
        box-sizing: border-box;
    }

    .page-header::after {
        content: "";
        position: absolute;
        right: -40px;
        top: -70px;
        width: 190px;
        height: 190px;
        border-radius: 50%;
        background: #E9EFF6;
        opacity: 0.8;
    }

    .page-kicker {
        color: #315F8C;
        font-size: 0.73rem;
        font-weight: 650;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        margin-bottom: 9px;
        position: relative;
        z-index: 1;
    }

    .page-title {
        color: var(--ink);
        font-size: 1.85rem;
        font-weight: 600;
        line-height: 1.35;
        margin: 0;
        position: relative;
        z-index: 1;
    }

    .page-subtitle {
        color: var(--muted);
        font-size: 0.97rem;
        line-height: 1.65;
        margin-top: 8px;
        max-width: 850px;
        position: relative;
        z-index: 1;
    }

    /* OVERVIEW CARDS */

    .info-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px !important;

        padding: 19px;

        min-height: 195px;
        height: 195px;

        width: 100%;
        box-sizing: border-box;

        display: flex;
        flex-direction: column;
        justify-content: flex-start;

        overflow: hidden;
        overflow-wrap: anywhere;

        box-shadow: 0 3px 10px rgba(27, 45, 68, 0.045);

        transition:
            transform 0.18s ease,
            box-shadow 0.18s ease;
    }

    .info-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(27, 45, 68, 0.09);
    }

    .info-card h3 {
        color: #315F8C !important;
        font-size: 0.98rem !important;
        font-weight: 600 !important;
        line-height: 1.4 !important;
        margin: 0 0 9px 0 !important;
        overflow-wrap: anywhere;
    }

    .info-card p {
        color: #35475D !important;
        font-size: 0.87rem !important;
        font-weight: 400 !important;
        line-height: 1.55 !important;
        margin: 0 !important;
        overflow-wrap: anywhere;
    }

    /* METRIC CARD */

    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-radius: 14px !important;
        padding: 18px 20px !important;
        min-height: 115px;
        box-shadow: 0 3px 10px rgba(27, 45, 68, 0.045);
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: var(--muted) !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }

    [data-testid="stMetricValue"] {
        color: #29435F !important;
        font-size: 1.7rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.4px !important;
    }

    [data-testid="stMetricDelta"] {
        color: #526278 !important;
        font-weight: 400 !important;
    }

    /* TABLE */

    .table-wrap {
        width: 100%;
        overflow-x: auto;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: #FFFFFF;
        margin-top: 9px;
        margin-bottom: 18px;
        box-shadow: 0 2px 8px rgba(27, 45, 68, 0.035);
    }

    table.data-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        background: #FFFFFF;
        color: var(--ink);
        font-family: Arial, Helvetica, sans-serif;
        font-size: 0.87rem;
    }

    table.data-table thead th {
        background: #E3EAF2;
        color: #29435F !important;
        font-weight: 600;
        text-align: left;
        padding: 14px;
        border-bottom: 1px solid #C5CFDC;
        white-space: nowrap;
    }

    table.data-table tbody td {
        padding: 13px 14px;
        color: #35475D !important;
        border-bottom: 1px solid #E4E9F0;
        vertical-align: top;
        line-height: 1.65;
    }

    table.data-table tbody tr:nth-child(even) {
        background: #F5F7FA;
    }

    table.data-table tbody tr:nth-child(odd) {
        background: #FFFFFF;
    }

    table.data-table tbody tr:hover {
        background: #EAF0F6;
    }

    table.data-table tbody tr:last-child td {
        border-bottom: none;
    }

    /* KETERANGAN GRAFIK */

    .chart-description {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 15px 18px;
        color: #35475D !important;
        font-size: 0.92rem;
        font-weight: 400;
        line-height: 1.75;
        margin-top: 0;
        margin-bottom: 20px;
        box-shadow: 0 2px 7px rgba(27, 45, 68, 0.03);
    }

    .chart-description b {
        color: #315F8C !important;
        font-weight: 600;
    }

    /* LABEL PREDIKSI */

    .label-heading {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 15px 18px;
        color: #315F8C !important;
        font-weight: 600;
        font-size: 1.02rem;
        line-height: 1.6;
        margin-top: 20px;
        margin-bottom: 12px;
        box-shadow: 0 2px 7px rgba(27, 45, 68, 0.035);
    }

    /* HASIL TERBAIK */

    .result-note {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 17px 19px;
        color: #35475D !important;
        font-size: 0.94rem;
        line-height: 1.75;
        margin-top: 15px;
        margin-bottom: 12px;
        box-shadow: 0 2px 7px rgba(27, 45, 68, 0.03);
    }

    .result-note strong {
        color: #315F8C !important;
        font-weight: 600 !important;
    }

    /* INPUT */

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] {
        background: #FFFFFF !important;
        border: 1px solid #B8C6D6 !important;
        color: var(--ink) !important;
    }

    [data-baseweb="select"] *,
    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        color: var(--ink) !important;
    }

    /* BUTTON */

    div.stButton > button,
    div.stDownloadButton > button {
        background: #315F8C !important;
        color: #FFFFFF !important;
        border: 1px solid #244B72 !important;
        border-radius: 14px !important;
        font-weight: 600 !important;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background: #244B72 !important;
        color: #FFFFFF !important;
    }

    /* ALERT UTAMA */

    [data-testid="stAlert"] {
        background: #315F8C !important;
        border: 1px solid #244B72 !important;
        border-radius: 14px !important;
        color: #FFFFFF !important;
        padding: 15px 17px !important;
        box-shadow: 0 3px 9px rgba(27, 45, 68, 0.07);
    }

    /* HILANGKAN KOTAK GELAP TAMBAHAN */

    [data-testid="stAlert"] [data-testid="stAlertContent"],
    [data-testid="stAlert"] > div,
    [data-testid="stAlert"] > div > div {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] li,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div,
    [data-testid="stAlert"] strong,
    [data-testid="stAlert"] b {
        color: #FFFFFF !important;
        line-height: 1.75 !important;
    }

    [data-testid="stAlert"] strong,
    [data-testid="stAlert"] b {
        font-weight: 600 !important;
    }

    [data-testid="stAlert"] svg {
        background: transparent !important;
    }

    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background: rgba(240, 246, 252, 0.12) !important;
        border: 1px solid rgba(220, 232, 245, 0.22) !important;
    }

    /* PEMBATAS DAN FOOTER */

    hr {
        border-color: #C5CFDC !important;
        margin-top: 23px !important;
        margin-bottom: 23px !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(220, 232, 245, 0.22) !important;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 3. FUNGSI
# =============================================================================

def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def render_table(dataframe, formats=None):
    display_df = dataframe.copy()

    if formats:
        for column, formatter in formats.items():
            if column in display_df.columns:
                display_df[column] = display_df[column].map(
                    lambda value: (
                        formatter.format(value)
                        if pd.notna(value) and value != ""
                        else ""
                    )
                )

    headers = "".join(
        f"<th>{html.escape(str(column))}</th>"
        for column in display_df.columns
    )

    body_rows = []

    for _, row in display_df.iterrows():
        cells = []

        for value in row:
            if pd.isna(value):
                value = ""

            cell_value = html.escape(str(value))
            cells.append(f"<td>{cell_value}</td>")

        body_rows.append(
            "<tr>" + "".join(cells) + "</tr>"
        )

    table_html = f"""
    <div class="table-wrap">
        <table class="data-table">
            <thead>
                <tr>{headers}</tr>
            </thead>
            <tbody>
                {''.join(body_rows)}
            </tbody>
        </table>
    </div>
    """

    st.markdown(
        table_html,
        unsafe_allow_html=True,
    )


def chart_layout(fig, height=360):
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial, sans-serif",
            color="#26384D",
            size=13,
        ),
        title=dict(
            font=dict(
                size=17,
                color="#26384D",
            ),
            x=0.02,
            xanchor="left",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            x=0,
            title=None,
            font=dict(
                color="#26384D",
                size=13,
            ),
            bgcolor="#FFFFFF",
        ),
        margin=dict(
            l=35,
            r=35,
            t=105,
            b=55,
        ),
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#C5CFDC",
        tickfont=dict(
            color="#26384D",
            size=12,
        ),
        title_font=dict(
            color="#26384D",
            size=13,
        ),
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E5EAF0",
        zeroline=False,
        tickfont=dict(
            color="#26384D",
            size=12,
        ),
        title_font=dict(
            color="#26384D",
            size=13,
        ),
    )

    return fig


def calculate_metrics(frame: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    rows = []

    for (model, mode), group in frame.groupby(
        ["model", "prompting"],
        sort=False,
    ):
        y_true = group["true_label"].astype(str).tolist()

        y_pred_series = group["predicted_label"].astype(str)

        y_pred = y_pred_series.where(
            y_pred_series.isin(labels),
            "__INVALID__",
        ).tolist()

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        )

        rows.append({
            "Model": model,
            "Skenario": SCENARIOS.get(mode, mode),
            "prompting": mode,
            "Jumlah Data": len(group),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Macro Precision": precision,
            "Macro Recall": recall,
            "Macro-F1": f1,
            "Invalid": int((~y_pred_series.isin(labels)).sum()),
            "Rata-rata Waktu (detik)": group["seconds"].mean(),
        })

    return pd.DataFrame(rows)


def make_confusion_figure(cm, labels, model_name):
    max_value = max(int(cm.max()), 1)

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[
                [0.0, "#F1F5F9"],
                [0.25, "#C7D8E9"],
                [0.55, "#7198BD"],
                [1.0, "#315F8C"],
            ],
            zmin=0,
            zmax=max_value,
            showscale=True,
            colorbar=dict(
                title=dict(
                    text="Jumlah Data",
                    side="right",
                    font=dict(
                        color="#35475D",
                        size=12,
                    ),
                ),
                tickfont=dict(
                    color="#526278",
                    size=11,
                ),
                outlinecolor="#C5CFDC",
                outlinewidth=1,
                thickness=16,
                len=0.82,
            ),
            hovertemplate=(
                "Label Aktual: %{y}<br>"
                "Label Prediksi: %{x}<br>"
                "Jumlah: %{z}<extra></extra>"
            ),
        )
    )

    for row_index in range(len(labels)):
        for col_index in range(len(labels)):
            value = int(cm[row_index, col_index])
            ratio = value / max_value if max_value else 0

            number_color = (
                "#FFFFFF" if ratio >= 0.55 else "#26384D"
            )

            fig.add_annotation(
                x=labels[col_index],
                y=labels[row_index],
                text=str(value),
                showarrow=False,
                font=dict(
                    color=number_color,
                    size=14,
                    family="Arial, sans-serif",
                ),
            )

    fig.update_layout(
        title=dict(
            text=f"Confusion Matrix — {model_name}",
            font=dict(
                color="#26384D",
                size=16,
            ),
            x=0.03,
        ),
        xaxis=dict(
            title=dict(
                text="Label Prediksi",
                font=dict(
                    color="#35475D",
                    size=12,
                ),
                standoff=18,
            ),
            tickfont=dict(
                color="#526278",
                size=11,
            ),
            side="bottom",
            showgrid=False,
            zeroline=False,
            automargin=True,
        ),
        yaxis=dict(
            title=dict(
                text="Label Aktual",
                font=dict(
                    color="#35475D",
                    size=12,
                ),
                standoff=18,
            ),
            tickfont=dict(
                color="#526278",
                size=11,
            ),
            autorange="reversed",
            showgrid=False,
            zeroline=False,
            automargin=True,
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial, sans-serif",
            color="#35475D",
        ),
        height=520,
        margin=dict(
            l=95,
            r=90,
            t=75,
            b=85,
        ),
    )

    return fig


# =============================================================================
# 4. MEMUAT DATA
# =============================================================================

if not DATA_PATH.exists():
    st.error("File data penelitian tidak ditemukan.")

    st.markdown(
        "Pastikan file **llm_emotion_predictions.csv** berada di dalam "
        "folder **data**, sejajar dengan file app.py."
    )

    st.code(
        "streamlit_prdect_dashboard/\n"
        "├── app.py\n"
        "└── data/\n"
        "    └── llm_emotion_predictions.csv"
    )

    st.stop()


try:
    raw = load_data(DATA_PATH)

except Exception as exc:
    st.error(f"File CSV tidak dapat dibaca: {exc}")
    st.stop()


required = {
    "model",
    "model_id",
    "prompting",
    "text",
    "true_label",
    "predicted_label",
    "seconds",
}

missing = required - set(raw.columns)

if missing:
    st.error(
        "Format CSV belum sesuai. Kolom yang belum ditemukan: "
        + ", ".join(sorted(missing))
    )
    st.stop()


for col in [
    "model",
    "model_id",
    "prompting",
    "text",
    "true_label",
    "predicted_label",
]:
    raw[col] = raw[col].astype(str).str.strip()


raw["seconds"] = pd.to_numeric(
    raw["seconds"],
    errors="coerce",
).fillna(0)


found_models = set(raw["model"].unique())

if found_models != set(EXPECTED_MODELS):
    st.error(
        "Daftar model pada CSV tidak sesuai dengan konfigurasi penelitian."
    )

    st.write("Model yang ditemukan:", sorted(found_models))
    st.write("Model yang diharapkan:", EXPECTED_MODELS)

    st.stop()


found_ids = raw.groupby("model")["model_id"].agg(
    lambda values: set(values)
).to_dict()

wrong_ids = {
    model: sorted(ids)
    for model, ids in found_ids.items()
    if MODEL_IDS[model] not in ids
}

if wrong_ids:
    st.error(
        "Model ID pada CSV tidak cocok dengan konfigurasi penelitian."
    )

    st.write(wrong_ids)
    st.stop()


unknown_scenarios = set(raw["prompting"].unique()) - set(SCENARIOS)

if unknown_scenarios:
    st.warning(
        "Ada kode skenario yang tidak dikenali: "
        + ", ".join(sorted(unknown_scenarios))
    )


labels = [
    label
    for label in LABEL_ORDER
    if label in set(raw["true_label"].unique())
]

if set(raw["true_label"].unique()) != set(LABEL_ORDER):
    st.warning(
        "Label aktual pada CSV tidak sama persis dengan lima label emosi."
    )


raw["scenario_name"] = (
    raw["prompting"].map(SCENARIOS).fillna(raw["prompting"])
)

raw["is_invalid"] = ~raw["predicted_label"].isin(labels)
raw["is_correct"] = raw["predicted_label"] == raw["true_label"]

metrics = calculate_metrics(raw, labels)


# =============================================================================
# 5. SIDEBAR
# =============================================================================

with st.sidebar:

    st.markdown("## Emotion Analytics")

    st.caption("PRDECT-ID | Emotion Classification")

    st.divider()

    page = st.radio(
        "PILIH MENU DASHBOARD",
        [
            "Overview",
            "Perbandingan Model",
            "Evaluasi Detail",
            "Hasil Prediksi",
            "Ringkasan",
        ],
        index=0,
    )

    st.divider()

    st.markdown("**SUMBER DATA**")

    st.caption("data/llm_emotion_predictions.csv")
    st.caption(f"{len(raw):,} baris hasil eksperimen")

    st.divider()

    st.caption(
        "Pilih menu di atas untuk berpindah halaman dashboard."
    )


# =============================================================================
# 6. HEADER HALAMAN
# =============================================================================

page_titles = {
    "Overview": (
        "Overview Penelitian",
        "Gambaran umum sistem klasifikasi emosi pada dataset PRDECT-ID.",
    ),

    "Perbandingan Model": (
        "Perbandingan Model",
        "Analisis performa tiga model bahasa pada berbagai pendekatan prompting.",
    ),

    "Evaluasi Detail": (
        "Evaluasi Detail",
        "Analisis hasil klasifikasi menggunakan confusion matrix dan classification report.",
    ),

    "Hasil Prediksi": (
        "Hasil Prediksi",
        "Contoh hasil klasifikasi berdasarkan lima kategori emosi.",
    ),

    "Ringkasan": (
        "Ringkasan Eksperimen",
        "Ikhtisar hasil pengujian model dan skenario prompting.",
    ),
}

page_title, page_subtitle = page_titles[page]

st.markdown(
    f"""
    <div class="page-header">
        <div class="page-kicker">PRDECT-ID / MACHINE LEARNING</div>
        <div class="page-title">{page_title}</div>
        <div class="page-subtitle">{page_subtitle}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 7. OVERVIEW
# =============================================================================

if page == "Overview":

    st.subheader("Tentang Penelitian")

    st.write(
        "Dashboard Emotion Analytics merupakan media visualisasi dan "
        "evaluasi hasil eksperimen klasifikasi emosi pada ulasan produk "
        "berbahasa Indonesia menggunakan dataset PRDECT-ID. Penelitian "
        "ini membandingkan kemampuan tiga Large Language Model (LLM), "
        "yaitu Qwen2.5-7B, Mistral-7B-v0.3, dan DeepSeek-LLM-7B-Chat, "
        "dalam mengenali kategori emosi melalui beberapa pendekatan prompting."
    )

    st.write(
        "Evaluasi dilakukan dengan membandingkan label prediksi model "
        "terhadap label aktual menggunakan Accuracy, Macro Precision, "
        "Macro Recall, dan Macro-F1. Hasil eksperimen disajikan melalui "
        "tabel, grafik, confusion matrix, dan contoh hasil prediksi."
    )

    st.markdown("### Cakupan Penelitian")

    a, b, c = st.columns(3, gap="medium")

    with a:
        st.markdown(
            """
            <div class="info-card">
                <h3>Dataset</h3>
                <p>PRDECT-ID, berisi ulasan produk berbahasa Indonesia yang digunakan untuk klasifikasi emosi.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with b:
        st.markdown(
            """
            <div class="info-card">
                <h3>Model Bahasa</h3>
                <p>Qwen2.5-7B, Mistral-7B-v0.3, dan DeepSeek-LLM-7B-Chat.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c:
        st.markdown(
            """
            <div class="info-card">
                <h3>Kategori Emosi</h3>
                <p>Anger, Fear, Happy, Love, dan Sadness sebagai lima label klasifikasi.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Pendekatan Prompting")

    x, y, z = st.columns(3, gap="medium")

    with x:
        st.markdown(
            """
            <div class="info-card">
                <h3>Skenario 1 — Zero-shot</h3>
                <p>Model melakukan klasifikasi tanpa diberikan contoh berlabel di dalam prompt.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with y:
        st.markdown(
            """
            <div class="info-card">
                <h3>Skenario 2 — Few-shot</h3>
                <p>Model memperoleh beberapa contoh berlabel sebagai panduan klasifikasi.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with z:
        st.markdown(
            """
            <div class="info-card">
                <h3>Skenario 3 — Dynamic Retrieval</h3>
                <p>Menggunakan retrieval dinamis dan constrained label scoring untuk membantu pemilihan label.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Ruang Lingkup Analisis")

    st.write(
        "Dashboard ini menyajikan tiga bagian utama analisis, yaitu "
        "perbandingan performa model berdasarkan skenario prompting, "
        "evaluasi hasil klasifikasi pada setiap kategori emosi, serta "
        "pemeriksaan contoh ulasan dan hasil prediksi. Selain itu, "
        "ringkasan eksperimen digunakan untuk melihat gambaran performa "
        "dan waktu inferensi secara keseluruhan."
    )

    st.info(
        f"Dataset yang ditampilkan terdiri dari {len(raw):,} baris hasil prediksi. "
        "Dashboard ini digunakan untuk visualisasi dan evaluasi hasil eksperimen, "
        "bukan untuk melatih atau menjalankan prediksi ulang model."
    )


# =============================================================================
# 8. PERBANDINGAN MODEL
# =============================================================================

elif page == "Perbandingan Model":

    st.subheader("Analisis Perbandingan Model")

    st.write(
        "Halaman ini membandingkan hasil evaluasi Qwen2.5-7B, "
        "Mistral-7B-v0.3, dan DeepSeek-LLM-7B-Chat pada ketiga "
        "skenario prompting."
    )

    metric = st.selectbox(
        "Pilih Metrik Evaluasi",
        [
            "Macro-F1",
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Rata-rata Waktu (detik)",
        ],
        key="comparison_metric",
    )

    st.markdown("### Grafik Perbandingan")

    fig = px.bar(
        metrics,
        x="Skenario",
        y=metric,
        color="Model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        text=metric,
        category_orders={
            "Model": EXPECTED_MODELS,
            "Skenario": [
                SCENARIOS["zero"],
                SCENARIOS["few"],
                SCENARIOS["s3"],
            ],
        },
        title=f"Perbandingan {metric} antar-model",
    )

    fig.update_traces(
        texttemplate=(
            "%{y:.2f}"
            if metric == "Rata-rata Waktu (detik)"
            else "%{y:.3f}"
        ),
        textposition="outside",
        textfont=dict(
            size=12,
            color="#26384D",
            family="Arial",
        ),
        cliponaxis=False,
    )

    if metric in [
        "Macro-F1",
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
    ]:
        fig.update_yaxes(
            range=[0, 1.15],
            title=metric,
            tickformat=".2f",
        )
    else:
        fig.update_yaxes(
            rangemode="tozero",
            title=metric,
        )

    fig.update_layout(
        uniformtext_minsize=10,
        uniformtext_mode="show",
        margin=dict(
            l=25,
            r=30,
            t=110,
            b=55,
        ),
    )

    st.plotly_chart(
        chart_layout(fig, 450),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.markdown(
        f"""
        <div class="chart-description">
            <b>Keterangan:</b> Grafik menunjukkan perbandingan
            {html.escape(metric)} dari ketiga model pada setiap
            skenario prompting. Angka di atas batang menunjukkan
            nilai hasil evaluasi. Untuk metrik performa,
            nilai lebih tinggi menunjukkan hasil lebih baik.
            Khusus waktu inferensi, nilai lebih rendah menunjukkan
            proses yang lebih cepat.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.subheader(f"Peringkat Berdasarkan {metric}")

    ascending_order = metric == "Rata-rata Waktu (detik)"

    ranking = metrics.sort_values(
        by=metric,
        ascending=ascending_order,
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "Peringkat",
        np.arange(1, len(ranking) + 1),
    )

    ranking_display = ranking[
        [
            "Peringkat",
            "Model",
            "Skenario",
            metric,
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro-F1",
        ]
    ].copy()

    ranking_display = ranking_display.loc[
        :,
        ~ranking_display.columns.duplicated()
    ]

    render_table(
        ranking_display,
        {
            "Accuracy": "{:.2%}",
            "Macro Precision": "{:.4f}",
            "Macro Recall": "{:.4f}",
            "Macro-F1": "{:.4f}",
            "Rata-rata Waktu (detik)": "{:.2f}",
        },
    )

    if not ranking.empty:

        best = ranking.iloc[0]

        if metric == "Rata-rata Waktu (detik)":
            best_value = f"{best[metric]:.2f} detik"
            interpretation = "waktu inferensi paling rendah"
        else:
            best_value = f"{best[metric]:.4f}"
            interpretation = "nilai evaluasi tertinggi"

        st.markdown(
            f"""
            <div class="result-note">
                <strong>Hasil terbaik berdasarkan {html.escape(metric)}</strong>
                <br>
                Model: {html.escape(str(best['Model']))}
                <br>
                Skenario: {html.escape(str(best['Skenario']))}
                <br>
                Nilai: <strong>{best_value}</strong>
                <br>
                Mendapatkan {interpretation} dibandingkan
                kombinasi model dan skenario lainnya.
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================================
# 9. EVALUASI DETAIL
# =============================================================================

elif page == "Evaluasi Detail":

    st.subheader("Evaluasi Berdasarkan Model dan Skenario")

    st.write(
        "Pilih satu model dan skenario untuk melihat hasil klasifikasi "
        "secara lebih terperinci. Confusion matrix dan classification "
        "report menggunakan lima label emosi yang valid."
    )

    col_model, col_scenario = st.columns(2)

    with col_model:
        chosen_model = st.selectbox(
            "Pilih Model",
            EXPECTED_MODELS,
        )

    with col_scenario:

        available_modes = [
            mode
            for mode in ["zero", "few", "s3"]
            if mode in raw["prompting"].unique()
        ]

        chosen_mode = st.selectbox(
            "Pilih Skenario",
            available_modes,
            format_func=lambda mode: SCENARIOS[mode],
        )

    subset = raw[
        (raw["model"] == chosen_model)
        & (raw["prompting"] == chosen_mode)
    ].copy()

    valid_subset = subset[
        subset["true_label"].isin(LABEL_ORDER)
        & subset["predicted_label"].isin(LABEL_ORDER)
    ].copy()

    invalid_count = int(
        (~subset["predicted_label"].isin(LABEL_ORDER)).sum()
    )

    st.markdown("### Ringkasan Data Evaluasi")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Data", f"{len(subset):,}")
    c2.metric("Data Valid", f"{len(valid_subset):,}")
    c3.metric("Prediksi INVALID", f"{invalid_count:,}")

    if invalid_count > 0:
        st.markdown(
            f"""
            <div class="chart-description">
                <b>Perhatian:</b> Terdapat {invalid_count:,} prediksi INVALID.
                Data tersebut tidak disertakan dalam confusion matrix
                dan classification report.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if valid_subset.empty:

        st.warning(
            "Tidak ada prediksi valid untuk kombinasi model dan skenario ini."
        )

    else:

        yt = valid_subset["true_label"].tolist()
        yp = valid_subset["predicted_label"].tolist()

        st.markdown("### Confusion Matrix")

        cm = confusion_matrix(
            yt,
            yp,
            labels=LABEL_ORDER,
        )

        fig = make_confusion_figure(
            cm,
            LABEL_ORDER,
            chosen_model,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )

        st.divider()

        st.markdown("### Classification Report")

        st.write(
            "Classification report menampilkan Precision, Recall, "
            "F1-score, dan Support untuk masing-masing kategori emosi."
        )

        report = classification_report(
            yt,
            yp,
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        )

        report_df = (
            pd.DataFrame(report)
            .T
            .rename_axis("Kelas")
            .reset_index()
        )

        render_table(
            report_df,
            {
                "precision": "{:.3f}",
                "recall": "{:.3f}",
                "f1-score": "{:.3f}",
                "support": "{:.0f}",
            },
        )

        st.markdown(
            """
            <div class="chart-description">
                <b>Keterangan metrik:</b><br>
                <b>Precision:</b> Ketepatan model ketika memprediksi suatu kelas.<br>
                <b>Recall:</b> Kemampuan model menemukan data yang benar-benar
                termasuk dalam kelas tersebut.<br>
                <b>F1-score:</b> Nilai keseimbangan antara Precision dan Recall.<br>
                <b>Support:</b> Jumlah data aktual pada setiap kelas.
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================================
# 10. HASIL PREDIKSI
# =============================================================================

elif page == "Hasil Prediksi":

    st.subheader("Contoh Hasil Klasifikasi Emosi")

    st.write(
        "Bagian ini menampilkan contoh hasil prediksi berdasarkan lima "
        "kategori emosi. Setiap kategori menampilkan maksimal lima "
        "ulasan beserta model, skenario prompting, label prediksi, "
        "label aktual, dan waktu inferensi."
    )

    st.info(
        "Contoh dikelompokkan berdasarkan predicted_label. "
        "Dengan demikian, setiap bagian memperlihatkan ulasan yang "
        "diprediksi masuk ke kategori emosi tersebut."
    )

    prediction_data = raw.copy().reset_index(drop=True)

    prediction_data["Skenario"] = (
        prediction_data["prompting"]
        .map(SCENARIOS)
        .fillna(prediction_data["prompting"])
    )

    for emotion in LABEL_ORDER:

        emotion_data = prediction_data[
            prediction_data["predicted_label"] == emotion
        ].head(5).copy()

        emotion_count = int(
            (prediction_data["predicted_label"] == emotion).sum()
        )

        st.markdown(
            f"""
            <div class="label-heading">
                {emotion} &nbsp; | &nbsp; {emotion_count:,} hasil prediksi
            </div>
            """,
            unsafe_allow_html=True,
        )

        if emotion_data.empty:

            st.info(
                f"Belum terdapat hasil prediksi untuk label {emotion}."
            )

            continue

        st.caption(
            f"Menampilkan {len(emotion_data)} contoh ulasan "
            f"dengan prediksi label {emotion}."
        )

        display_columns = [
            "model",
            "Skenario",
            "predicted_label",
            "true_label",
            "seconds",
            "text",
        ]

        if "prompt" in emotion_data.columns:
            display_columns.insert(2, "prompt")

        display_data = emotion_data[display_columns].copy()

        display_data = display_data.rename(
            columns={
                "model": "Model",
                "prompt": "Prompt",
                "predicted_label": "Predicted Label",
                "true_label": "True Label",
                "seconds": "Waktu (detik)",
                "text": "Teks Ulasan",
            }
        )

        render_table(
            display_data,
            {
                "Waktu (detik)": "{:.3f}",
            },
        )

        correct_examples = int(
            (
                emotion_data["predicted_label"]
                == emotion_data["true_label"]
            ).sum()
        )

        st.caption(
            f"Dari {len(emotion_data)} contoh yang ditampilkan, "
            f"{correct_examples} memiliki prediksi yang sesuai "
            "dengan label aktual."
        )

        st.divider()

    invalid_total = int(
        (~prediction_data["predicted_label"].isin(LABEL_ORDER)).sum()
    )

    if invalid_total > 0:

        st.warning(
            f"Terdapat {invalid_total:,} hasil prediksi INVALID "
            "di luar lima kategori emosi. Hasil tersebut tidak "
            "ditampilkan dalam kelompok contoh lima label."
        )


# =============================================================================
# 11. RINGKASAN
# =============================================================================

elif page == "Ringkasan":

    st.subheader("Gambaran Umum Hasil Eksperimen")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Data", f"{len(raw):,}")
    col2.metric("Jumlah Model", len(EXPECTED_MODELS))
    col3.metric("Skenario", len(SCENARIOS))
    col4.metric("Label Emosi", len(LABEL_ORDER))

    st.markdown("### Ringkasan Metrik Evaluasi")

    st.write(
        "Tabel berikut merangkum performa setiap kombinasi model "
        "dan skenario prompting."
    )

    summary_display = metrics[
        [
            "Model",
            "Skenario",
            "Jumlah Data",
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro-F1",
        ]
    ].copy()

    summary_display = summary_display.rename(
        columns={
            "Jumlah Data": "Data",
            "Macro Precision": "Precision",
            "Macro Recall": "Recall",
        }
    )

    render_table(
        summary_display,
        {
            "Accuracy": "{:.2%}",
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "Macro-F1": "{:.3f}",
        },
    )

    st.markdown("### Efisiensi Waktu dan Prediksi INVALID")

    efficiency_display = metrics[
        [
            "Model",
            "Skenario",
            "Rata-rata Waktu (detik)",
            "Invalid",
        ]
    ].copy()

    efficiency_display = efficiency_display.rename(
        columns={
            "Rata-rata Waktu (detik)": "Waktu (detik)",
        }
    )

    render_table(
        efficiency_display,
        {
            "Waktu (detik)": "{:.2f}",
        },
    )

    st.divider()

    # -------------------------------------------------------------------------
    # GRAFIK 1: ACCURACY
    # -------------------------------------------------------------------------

    st.subheader("1. Perbandingan Accuracy")

    st.write(
        "Grafik ini menunjukkan tingkat ketepatan prediksi setiap model "
        "pada ketiga skenario prompting."
    )

    fig = px.bar(
        metrics,
        x="Model",
        y="Accuracy",
        color="Skenario",
        barmode="group",
        color_discrete_map=SCENARIO_COLORS,
        category_orders={
            "Model": EXPECTED_MODELS,
            "Skenario": [
                SCENARIOS["zero"],
                SCENARIOS["few"],
                SCENARIOS["s3"],
            ],
        },
        text="Accuracy",
        title="Accuracy berdasarkan model dan skenario",
    )

    fig.update_traces(
        texttemplate="%{y:.2%}",
        textposition="outside",
        textfont=dict(
            size=12,
            color="#26384D",
            family="Arial",
        ),
        cliponaxis=False,
    )

    fig.update_yaxes(
        range=[0, 1.18],
        tickformat=".0%",
        title="Accuracy",
    )

    fig.update_layout(
        uniformtext_minsize=11,
        uniformtext_mode="show",
    )

    st.plotly_chart(
        chart_layout(fig, 440),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.markdown(
        """
        <div class="chart-description">
            <b>Keterangan:</b> Warna batang menunjukkan skenario prompting.
            Angka di atas setiap batang menunjukkan nilai Accuracy dalam
            persentase. Semakin tinggi batang, semakin tinggi tingkat
            ketepatan prediksi model.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # -------------------------------------------------------------------------
    # GRAFIK 2: MACRO-F1
    # -------------------------------------------------------------------------

    st.subheader("2. Perbandingan Macro-F1")

    st.write(
        "Macro-F1 merupakan rata-rata F1-score dari seluruh kelas emosi "
        "dengan bobot yang sama."
    )

    fig = px.bar(
        metrics,
        x="Model",
        y="Macro-F1",
        color="Skenario",
        barmode="group",
        color_discrete_map=SCENARIO_COLORS,
        category_orders={
            "Model": EXPECTED_MODELS,
            "Skenario": [
                SCENARIOS["zero"],
                SCENARIOS["few"],
                SCENARIOS["s3"],
            ],
        },
        text="Macro-F1",
        title="Macro-F1 berdasarkan model dan skenario",
    )

    fig.update_traces(
        texttemplate="%{y:.3f}",
        textposition="outside",
        textfont=dict(
            size=12,
            color="#26384D",
            family="Arial",
        ),
        cliponaxis=False,
    )

    fig.update_yaxes(
        range=[0, 1.18],
        title="Macro-F1",
        tickformat=".2f",
    )

    fig.update_layout(
        uniformtext_minsize=11,
        uniformtext_mode="show",
    )

    st.plotly_chart(
        chart_layout(fig, 440),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.markdown(
        """
        <div class="chart-description">
            <b>Keterangan:</b> Warna batang menunjukkan skenario prompting.
            Angka di atas setiap batang menunjukkan nilai Macro-F1.
            Nilai yang semakin tinggi menunjukkan keseimbangan Precision
            dan Recall yang semakin baik pada kelima kategori emosi.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # -------------------------------------------------------------------------
    # GRAFIK 3: DISTRIBUSI LABEL
    # -------------------------------------------------------------------------

    st.subheader("3. Distribusi Label Emosi")

    st.write(
        "Grafik ini menunjukkan jumlah data untuk setiap kategori emosi "
        "berdasarkan label aktual."
    )

    counts = (
        raw["true_label"]
        .value_counts()
        .reindex(LABEL_ORDER, fill_value=0)
        .rename_axis("Emosi")
        .reset_index(name="Jumlah")
    )

    fig = px.pie(
        counts,
        names="Emosi",
        values="Jumlah",
        hole=0.48,
        color="Emosi",
        color_discrete_map=EMOTION_COLORS,
        title="Distribusi lima kategori emosi",
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        textfont=dict(
            color="#FFFFFF",
            size=12,
            family="Arial",
        ),
        marker=dict(
            line=dict(
                color="#FFFFFF",
                width=2,
            )
        ),
    )

    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.15,
            x=0.5,
            xanchor="center",
            font=dict(
                color="#26384D",
                size=12,
            ),
        ),
    )

    st.plotly_chart(
        chart_layout(fig, 450),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.markdown(
        """
        <div class="chart-description">
            <b>Keterangan:</b> Setiap warna menunjukkan kategori emosi.
            Persentase pada diagram menunjukkan proporsi jumlah data
            dari setiap label terhadap keseluruhan data.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # -------------------------------------------------------------------------
    # GRAFIK 4: WAKTU INFERENSI
    # -------------------------------------------------------------------------

    st.subheader("4. Perbandingan Rata-rata Waktu Inferensi")

    st.write(
        "Grafik ini memperlihatkan rata-rata waktu yang dibutuhkan "
        "setiap model untuk menghasilkan prediksi pada masing-masing skenario."
    )

    fig = px.bar(
        metrics,
        x="Model",
        y="Rata-rata Waktu (detik)",
        color="Skenario",
        barmode="group",
        color_discrete_map=SCENARIO_COLORS,
        category_orders={
            "Model": EXPECTED_MODELS,
            "Skenario": [
                SCENARIOS["zero"],
                SCENARIOS["few"],
                SCENARIOS["s3"],
            ],
        },
        text="Rata-rata Waktu (detik)",
        title="Rata-rata waktu inferensi",
    )

    fig.update_traces(
        texttemplate="%{y:.2f} detik",
        textposition="outside",
        textfont=dict(
            size=11,
            color="#26384D",
            family="Arial",
        ),
        cliponaxis=False,
    )

    fig.update_yaxes(
        title="Waktu (detik)",
        rangemode="tozero",
    )

    fig.update_layout(
        uniformtext_minsize=10,
        uniformtext_mode="show",
    )

    st.plotly_chart(
        chart_layout(fig, 440),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.markdown(
        """
        <div class="chart-description">
            <b>Keterangan:</b> Angka di atas setiap batang menunjukkan
            rata-rata waktu inferensi dalam detik. Batang yang lebih rendah
            menunjukkan waktu pemrosesan yang lebih singkat.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 12. FOOTER
# =============================================================================

st.divider()

st.caption(
    "Sumber data: llm_emotion_predictions.csv dari notebook penelitian "
    "PRDECT-ID. Dashboard ini digunakan untuk visualisasi dan evaluasi "
    "hasil eksperimen klasifikasi emosi."
)
