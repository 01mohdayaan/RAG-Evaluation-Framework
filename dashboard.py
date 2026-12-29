import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Evaluation Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
EXPERIMENT_FILES = [
    PROJECT_ROOT / "experiment_v1.jsonl",
    PROJECT_ROOT / "experiment_v2.jsonl",
    PROJECT_ROOT / "experiment_v3.jsonl",
]

METRIC_COLUMNS = [
    "Answer Relevancy",
    "Faithfulness",
    "Context Relevancy",
    "Correctness",
]

METRIC_HELP = {
    "Answer Relevancy": "How relevant the generated answer is to the question.",
    "Faithfulness": "How well the answer is supported by the retrieved context.",
    "Context Relevancy": "How relevant the retrieved context is to the question.",
    "Correctness": "How closely the answer matches the expected answer.",
}


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_experiment(path_string: str, modified_time: float) -> dict:
    """Load one saved experiment summary. The mtime refreshes the cache."""
    del modified_time
    path = Path(path_string)
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_dataframe(experiments: list[dict]) -> pd.DataFrame:
    rows = []

    for experiment in experiments:
        metrics = experiment["metrics"]
        rows.append(
            {
                "Run": experiment["experiment"],
                "Retriever k": experiment["retriever_k"],
                "Test Cases": experiment["number_of_test_cases"],
                "Answer Relevancy": metrics["answer_relevancy"],
                "Faithfulness": metrics["faithfulness"],
                "Context Relevancy": metrics["context_relevancy"],
                "Correctness": metrics["correctness"],
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Visual design
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #edf2ff;
        --muted: #9aa8c7;
        --panel: #111b31;
        --panel-2: #17243d;
        --line: rgba(159, 180, 220, .14);
        --cyan: #62e6d5;
        --violet: #9b8cff;
        --blue: #70a7ff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(80, 113, 210, .18), transparent 34%),
            radial-gradient(ellipse at 90% 8%, rgba(62, 210, 190, .10), transparent 28%),
            #0a1020;
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(10, 16, 32, .75);
    }

    [data-testid="stSidebar"] {
        background: #0e172a;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.8rem;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.035em;
        color: #f4f7ff;
    }

    .eyebrow {
        color: var(--cyan);
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }

    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2.1rem, 4vw, 3.25rem);
        line-height: 1.05;
        font-weight: 700;
        letter-spacing: -.055em;
        color: #f5f7ff;
        margin: 0;
    }

    .hero-copy {
        color: var(--muted);
        font-size: 1rem;
        margin-top: .7rem;
        margin-bottom: 1.35rem;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: .45rem;
        padding: .42rem .75rem;
        border: 1px solid rgba(98, 230, 213, .25);
        border-radius: 999px;
        background: rgba(98, 230, 213, .08);
        color: #9af4e8;
        font-size: .76rem;
        font-weight: 600;
    }

    .section-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.22rem;
        font-weight: 600;
        color: #f2f5ff;
        margin: .25rem 0 .2rem 0;
    }

    .section-caption {
        color: var(--muted);
        font-size: .86rem;
        margin-bottom: 1rem;
    }

    .metric-card {
        background: linear-gradient(145deg, rgba(26, 40, 67, .98), rgba(16, 27, 47, .98));
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 1.05rem 1.15rem;
        min-height: 124px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, .12);
    }

    .metric-label {
        color: #aab8d5;
        font-size: .78rem;
        font-weight: 600;
        margin-bottom: .65rem;
    }

    .metric-value {
        color: #f5f7ff;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -.045em;
        line-height: 1;
    }

    .metric-foot {
        color: #8d9bb8;
        font-size: .72rem;
        margin-top: .6rem;
    }

    .panel {
        background: rgba(17, 27, 49, .82);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.1rem 1.2rem;
    }

    .run-tag {
        display: inline-block;
        color: #c4caff;
        background: rgba(155, 140, 255, .12);
        border: 1px solid rgba(155, 140, 255, .22);
        border-radius: 7px;
        padding: .22rem .5rem;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .04em;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    div[data-testid="stSelectbox"] label,
    div[data-testid="stMultiSelect"] label {
        color: #c7d2eb !important;
        font-weight: 600;
    }

    .stButton button, .stDownloadButton button {
        border-radius: 10px;
        border: 1px solid rgba(98, 230, 213, .3);
        background: rgba(98, 230, 213, .10);
        color: #b8fff5;
        font-weight: 600;
    }

    .stButton button:hover, .stDownloadButton button:hover {
        border-color: var(--cyan);
        background: rgba(98, 230, 213, .17);
        color: white;
    }

    hr {
        border-color: var(--line);
    }

    #MainMenu, footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="eyebrow">RAG LAB / ANALYTICS</div>
        <div style="font-family:'Space Grotesk';font-size:1.35rem;font-weight:700;color:#f4f7ff;">
            Evaluation<br>Studio
        </div>
        <div style="color:#91a0bf;font-size:.8rem;margin-top:.45rem;">
            Experiment monitoring workspace
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("**WORKSPACE**")
    st.markdown(
        "<span style='color:#62e6d5'>●</span> &nbsp; RAG1 pipeline",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<span style='color:#91a0bf'>◷</span> &nbsp; Saved evaluations",
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("**DATA SOURCES**")
    for path in EXPERIMENT_FILES:
        exists = path.exists()
        dot = "🟢" if exists else "🔴"
        st.caption(f"{dot}  {path.name}")
    st.divider()
    st.caption("Evaluation metrics are loaded from the three experiment summary files in this dashboard's folder.")


# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
missing_files = [path.name for path in EXPERIMENT_FILES if not path.exists()]

if missing_files:
    st.markdown('<div class="eyebrow">DATA CONNECTION</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Evaluation Studio</div>', unsafe_allow_html=True)
    st.error(
        "Some experiment summary files are missing: "
        + ", ".join(missing_files)
    )
    st.info(
        "Place experiment_v1.jsonl, experiment_v2.jsonl and experiment_v3.jsonl "
        "in the same directory as dashboard.py, then refresh the app."
    )
    st.stop()

try:
    experiments = [
        load_experiment(str(path), path.stat().st_mtime)
        for path in EXPERIMENT_FILES
    ]
    df = build_dataframe(experiments)
except (json.JSONDecodeError, KeyError, TypeError, OSError) as error:
    st.error(f"Could not load the experiment summaries: {error}")
    st.stop()

if df.empty:
    st.warning("No evaluation runs were found in the experiment summary files.")
    st.stop()


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
header_left, header_right = st.columns([4, 1])
with header_left:
    st.markdown('<div class="eyebrow">MODEL QUALITY / EXPERIMENT OVERVIEW</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">RAG Evaluation<br>Command Center</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">A clear view of retrieval quality, answer performance and experiment outcomes.</div>',
        unsafe_allow_html=True,
    )
with header_right:
    st.markdown(
        '<div style="text-align:right;padding-top:1.2rem;"><span class="status-pill">● DATA LOADED</span></div>',
        unsafe_allow_html=True,
    )

st.divider()


# ---------------------------------------------------------------------
# Overview cards
# ---------------------------------------------------------------------
st.markdown('<div class="section-heading">Performance snapshot</div>', unsafe_allow_html=True)
st.markdown('<div class="section-caption">Aggregate view across the saved evaluation runs.</div>', unsafe_allow_html=True)

average_score = df[METRIC_COLUMNS].mean().mean()
best_average_run = df.assign(Overall=df[METRIC_COLUMNS].mean(axis=1)).sort_values("Overall", ascending=False).iloc[0]
total_cases = int(df["Test Cases"].sum())
run_count = len(df)

overview = st.columns(4)
overview_items = [
    ("Evaluation runs", f"{run_count}", "Saved experiment configurations"),
    ("Total test cases", f"{total_cases:,}", "Across all available runs"),
    ("Mean metric score", f"{average_score:.3f}", "Average across all metrics and runs"),
    ("Top overall run", str(best_average_run["Run"]), f"Mean score: {best_average_run['Overall']:.3f}"),
]

for column, (label, value, foot) in zip(overview, overview_items):
    column.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")


# ---------------------------------------------------------------------
# Run comparison
# ---------------------------------------------------------------------
left, right = st.columns([1.55, 1])

with left:
    st.markdown('<div class="section-heading">Metric comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Compare the four evaluation dimensions across experiments.</div>', unsafe_allow_html=True)
    chart_df = df.set_index("Run")[METRIC_COLUMNS]
    st.bar_chart(
        chart_df,
        use_container_width=True,
        height=340,
    )

with right:
    st.markdown('<div class="section-heading">Best result by metric</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Highest scoring experiment for each dimension.</div>', unsafe_allow_html=True)

    best_rows = []
    for metric_name in METRIC_COLUMNS:
        best_index = df[metric_name].idxmax()
        best_rows.append(
            {
                "Metric": metric_name,
                "Best run": df.loc[best_index, "Run"],
                "Score": df.loc[best_index, metric_name],
            }
        )

    best_df = pd.DataFrame(best_rows)
    for _, row in best_df.iterrows():
        st.markdown(
            f"""
            <div class="panel" style="padding:.78rem .9rem;margin-bottom:.55rem;">
                <div style="display:flex;justify-content:space-between;gap:1rem;align-items:center;">
                    <div>
                        <div style="color:#aab8d5;font-size:.75rem;">{row['Metric']}</div>
                        <div style="color:#f3f6ff;font-weight:600;margin-top:.15rem;">{row['Best run']}</div>
                    </div>
                    <div style="font-family:'Space Grotesk';font-size:1.35rem;font-weight:700;color:#62e6d5;">
                        {row['Score']:.3f}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# Detailed run inspector
# ---------------------------------------------------------------------
st.write("")
st.divider()
st.markdown('<div class="eyebrow">DEEP DIVE</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">Explore an evaluation run</div>', unsafe_allow_html=True)
st.markdown('<div class="section-caption">Select an experiment to inspect its configuration and individual metric scores.</div>', unsafe_allow_html=True)

selected_run = st.selectbox(
    "Select experiment",
    options=df["Run"].tolist(),
    label_visibility="collapsed",
)

selected_row = df[df["Run"] == selected_run].iloc[0]

st.markdown(f'<span class="run-tag">{selected_run}</span>', unsafe_allow_html=True)
st.write("")

config_cols = st.columns(2)
config_cols[0].markdown(
    f"""
    <div class="metric-card">
        <div class="metric-label">RETRIEVER TOP-K</div>
        <div class="metric-value">{int(selected_row['Retriever k'])}</div>
        <div class="metric-foot">Number of retrieved context chunks</div>
    </div>
    """,
    unsafe_allow_html=True,
)
config_cols[1].markdown(
    f"""
    <div class="metric-card">
        <div class="metric-label">TEST CASES</div>
        <div class="metric-value">{int(selected_row['Test Cases']):,}</div>
        <div class="metric-foot">Evaluation questions in this run</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
metric_cols = st.columns(4)
for column, metric_name in zip(metric_cols, METRIC_COLUMNS):
    score = float(selected_row[metric_name])
    column.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{metric_name}</div>
            <div class="metric-value">{score:.3f}</div>
            <div class="metric-foot">{METRIC_HELP[metric_name]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
with st.expander("View all saved evaluation data", expanded=False):
    display_df = df.copy()
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Answer Relevancy": st.column_config.NumberColumn(format="%.3f"),
            "Faithfulness": st.column_config.NumberColumn(format="%.3f"),
            "Context Relevancy": st.column_config.NumberColumn(format="%.3f"),
            "Correctness": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.download_button(
        "Download evaluation table (CSV)",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="rag_evaluation_results.csv",
        mime="text/csv",
    )

st.markdown(
    """
    <div style="text-align:center;color:#71809f;font-size:.72rem;padding-top:2rem;">
        RAG EVALUATION STUDIO &nbsp;·&nbsp; SAVED EXPERIMENTS &nbsp;·&nbsp; QUALITY MONITORING
    </div>
    """,
    unsafe_allow_html=True,
)
