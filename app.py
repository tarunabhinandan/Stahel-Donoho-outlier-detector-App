"""
app.py — Stahel-Donoho Outlier Detector · Streamlit App
=========================================================
Upload any numeric CSV dataset and run the Stahel-Donoho algorithm N times
with different random projections. Each data point receives a *flag frequency*
(0–100%) telling you how consistently it is identified as an outlier.

Run:  streamlit run app.py
"""

import time
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from detector import StahelDonohoDetector

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SD Outlier Detector",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global styles ────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&display=swap');

/* ── typography ── */
html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
code, .mono { font-family: 'DM Mono', monospace; }

/* ── hero header ── */
.hero-wrap {
    padding: 1.8rem 0 1.4rem;
    border-bottom: 1px solid rgba(0,230,118,0.15);
    margin-bottom: 2rem;
}
.hero-title {
    font-size: 2rem; font-weight: 800; letter-spacing: -0.03em;
    color: #00e676; margin: 0; line-height: 1.1;
}
.hero-sub {
    font-family: 'DM Mono', monospace; font-size: 0.78rem;
    color: rgba(200,255,220,0.45); margin-top: 0.35rem;
}

/* ── section labels ── */
.sec-label {
    font-family: 'DM Mono', monospace; font-size: 0.7rem;
    text-transform: uppercase; letter-spacing: 0.14em;
    color: rgba(0,230,118,0.5);
    border-left: 2px solid rgba(0,230,118,0.35);
    padding-left: 0.6rem; margin: 1.8rem 0 0.9rem;
}

/* ── metric cards ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px; margin: 1.2rem 0 1.8rem;
}
.kpi-card {
    background: rgba(0,230,118,0.04);
    border: 1px solid rgba(0,230,118,0.12);
    border-radius: 12px; padding: 1.1rem 1.3rem;
}
.kpi-label {
    font-family: 'DM Mono', monospace; font-size: 0.68rem;
    text-transform: uppercase; letter-spacing: 0.1em;
    color: rgba(200,255,220,0.4); margin-bottom: 0.4rem;
}
.kpi-value { font-size: 1.9rem; font-weight: 800; line-height: 1; }
.kpi-sub {
    font-size: 0.75rem; color: rgba(200,255,220,0.35); margin-top: 0.3rem;
}
.kv-green { color: #00e676; }
.kv-red   { color: #ff5252; }
.kv-amber { color: #ffd740; }
.kv-dim   { color: rgba(200,255,220,0.55); }

/* ── empty state ── */
.empty-state {
    text-align: center; padding: 5rem 2rem;
    color: rgba(200,255,220,0.2);
}
.empty-icon { font-size: 3.5rem; margin-bottom: 1rem; }
.empty-msg  { font-size: 1rem; font-family: 'DM Mono', monospace; }
.empty-hint { font-size: 0.8rem; margin-top: 0.5rem; }

/* ── classification chips ── */
.chip {
    display: inline-block; font-family: 'DM Mono', monospace;
    font-size: 0.7rem; padding: 2px 9px; border-radius: 20px;
}
.chip-strong   { background: rgba(255,82,82,0.15);  color: #ff5252; }
.chip-moderate { background: rgba(255,215,64,0.15); color: #ffd740; }
.chip-rare     { background: rgba(0,230,118,0.12);  color: #00e676; }
.chip-normal   { background: rgba(200,255,220,0.06); color: rgba(200,255,220,0.35); }

/* ── streamlit overrides ── */
div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #00e676, #69f0ae) !important;
}
div[data-testid="stDownloadButton"] button {
    background: rgba(0,230,118,0.1) !important;
    border: 1px solid rgba(0,230,118,0.35) !important;
    color: #00e676 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.85rem !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ─── Helpers ──────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font_color="rgba(200,255,220,0.65)",
    margin=dict(l=0, r=0, t=8, b=0),
    font_family="DM Mono",
)


def _classify(freq: float, threshold: float) -> str:
    if freq >= 0.70:
        return "strong outlier"
    if freq >= threshold:
        return "outlier"
    if freq > 0.0:
        return "rarely flagged"
    return "normal"


def _chip_html(label: str) -> str:
    cls = {
        "strong outlier": "chip-strong",
        "outlier":        "chip-moderate",
        "rarely flagged": "chip-rare",
        "normal":         "chip-normal",
    }.get(label, "chip-normal")
    return f'<span class="chip {cls}">{label}</span>'


def _build_pca_scatter(df_num: pd.DataFrame, frequencies: np.ndarray,
                        mean_scores: np.ndarray, threshold_frac: float):
    n_comp = min(2, df_num.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    coords = pca.fit_transform(df_num.values)

    pca_df = pd.DataFrame({
        "PC1":          coords[:, 0],
        "PC2":          coords[:, 1] if n_comp > 1 else np.zeros(len(coords)),
        "Flagged (%)":  (frequencies * 100).round(1),
        "Outlyingness": mean_scores.round(4),
        "Row":          df_num.index,
        "Class":        [_classify(f, threshold_frac) for f in frequencies],
    })

    color_map = {
        "strong outlier": "#ff5252",
        "outlier":        "#ffd740",
        "rarely flagged": "#69f0ae",
        "normal":         "rgba(200,255,220,0.18)",
    }

    fig = px.scatter(
        pca_df, x="PC1", y="PC2",
        color="Class",
        color_discrete_map=color_map,
        size="Flagged (%)",
        size_max=20,
        hover_data={"Row": True, "Flagged (%)": True, "Outlyingness": True,
                    "PC1": False, "PC2": False},
        category_orders={"Class": ["strong outlier", "outlier",
                                   "rarely flagged", "normal"]},
    )
    fig.update_traces(marker=dict(line=dict(width=0)))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0,
                    font=dict(size=11, color="rgba(200,255,220,0.6)")),
        xaxis=dict(title="PC 1", showticklabels=False,
                   gridcolor="rgba(0,230,118,0.06)", zeroline=False),
        yaxis=dict(title="PC 2", showticklabels=False,
                   gridcolor="rgba(0,230,118,0.06)", zeroline=False),
    )
    return fig


def _build_freq_histogram(frequencies: np.ndarray, threshold_frac: float):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=frequencies * 100,
        nbinsx=40,
        marker_color="#00e676",
        marker_line_color="rgba(0,230,118,0.2)",
        marker_line_width=0.5,
        opacity=0.75,
        name="data points",
    ))
    fig.add_vline(
        x=threshold_frac * 100,
        line_dash="dot",
        line_color="#ff5252",
        line_width=1.5,
        annotation_text=f" threshold {threshold_frac*100:.0f}%",
        annotation_font_color="#ff5252",
        annotation_font_size=11,
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        bargap=0.04,
        xaxis=dict(title="Flagged in X% of runs", range=[0, 100],
                   gridcolor="rgba(0,230,118,0.06)", zeroline=False),
        yaxis=dict(title="# data points",
                   gridcolor="rgba(0,230,118,0.06)", zeroline=False),
        showlegend=False,
    )
    return fig


def _build_top_bar(df_num: pd.DataFrame, frequencies: np.ndarray,
                   mean_scores: np.ndarray, threshold_frac: float, top_n: int = 40):
    idx     = np.argsort(frequencies)[::-1][:top_n]
    labels  = [str(df_num.index[i]) for i in idx]
    freqs   = frequencies[idx] * 100
    scores  = mean_scores[idx]
    classes = [_classify(frequencies[i], threshold_frac) for i in idx]

    color_map = {"strong outlier": "#ff5252", "outlier": "#ffd740",
                 "rarely flagged": "#69f0ae", "normal": "rgba(200,255,220,0.18)"}
    colors = [color_map[c] for c in classes]

    fig = go.Figure(go.Bar(
        x=freqs,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{f:.1f}%" for f in freqs],
        textposition="outside",
        textfont=dict(size=10, color="rgba(200,255,220,0.55)"),
        customdata=np.stack([scores, classes], axis=1),
        hovertemplate=(
            "Row %{y}<br>"
            "Flagged: %{x:.1f}%<br>"
            "Mean score: %{customdata[0]}<br>"
            "Class: %{customdata[1]}<extra></extra>"
        ),
    ))
    fig.add_vline(x=threshold_frac * 100, line_dash="dot",
                  line_color="#ff5252", line_width=1.5)
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=max(320, top_n * 22),
        xaxis=dict(title="Flagged in X% of runs", range=[0, 115],
                   gridcolor="rgba(0,230,118,0.06)", zeroline=False),
        yaxis=dict(title="Row index", autorange="reversed",
                   tickfont=dict(family="DM Mono", size=10),
                   gridcolor="rgba(0,230,118,0.06)"),
    )
    return fig


def _build_run_heatmap(run_matrix: np.ndarray, frequencies: np.ndarray,
                       df_num: pd.DataFrame, top_n: int = 50):
    """Show per-run flags for the top-N most-flagged points."""
    top_idx = np.argsort(frequencies)[::-1][:top_n]
    mat     = run_matrix[:, top_idx].astype(int)           # (n_runs, top_n)
    row_labels = [str(df_num.index[i]) for i in top_idx]

    fig = go.Figure(go.Heatmap(
        z=mat,
        x=row_labels,
        colorscale=[[0, "rgba(0,230,118,0.06)"], [1, "#ff5252"]],
        showscale=False,
        hovertemplate="Row %{x}<br>Run %{y}<br>Flagged: %{z}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=max(260, run_matrix.shape[0] * 3),
        xaxis=dict(title="Data row index (top flagged)",
                   tickfont=dict(family="DM Mono", size=9)),
        yaxis=dict(title="Run #", tickfont=dict(family="DM Mono", size=9)),
    )
    return fig


# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="hero-wrap">
  <p class="hero-title">◈  Stahel–Donoho Outlier Detector</p>
  <p class="hero-sub">
    multivariate · projection-based · medcouple-adjusted ·
    any numeric dataset
  </p>
</div>
""",
    unsafe_allow_html=True,
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙  Configuration")
    st.divider()

    n_runs = st.slider(
        "Number of runs (N)",
        min_value=10, max_value=500, value=100, step=10,
        help=(
            "Algorithm runs N times, each with different random projections. "
            "A point's *flag frequency* = how often it was flagged / N. "
            "Higher N → more stable estimates but slower."
        ),
    )
    n_projections = st.slider(
        "Projections per run",
        min_value=50, max_value=1000, value=400, step=50,
        help=(
            "Random unit-vector directions generated per run. "
            "More projections → more thorough coverage of feature space."
        ),
    )

    st.divider()

    threshold_pct = st.slider(
        "Outlier threshold (%)",
        min_value=5, max_value=90, value=50, step=5,
        help=(
            "A point is labelled 'outlier' if its flag frequency ≥ this value. "
            "Points flagged in ≥ 70% of runs are always 'strong outliers' "
            "regardless of this setting."
        ),
    )
    threshold_frac = threshold_pct / 100.0

    st.divider()

    random_seed = st.number_input(
        "Random seed",
        min_value=0, max_value=9999, value=42,
        help="Fix for reproducible results across runs.",
    )

    st.divider()
    st.markdown(
        """
<div style='font-family:"DM Mono",monospace; font-size:0.72rem;
     color:rgba(200,255,220,0.3); line-height:1.7'>
<b style='color:rgba(200,255,220,0.5)'>Algorithm steps</b><br>
1 · standardise features<br>
2 · random unit vectors<br>
3 · project data<br>
4 · compute medcouple<br>
5 · adjusted whiskers<br>
6 · supremum score<br>
7 · flag outliers<br>
→ repeat N times
</div>
""",
        unsafe_allow_html=True,
    )

# ─── Upload ───────────────────────────────────────────────────────────────────
st.markdown('<p class="sec-label">01 — Upload dataset</p>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Drop any numeric CSV — CBC, financial, sensor, research data — the algorithm is general",
    type=["csv"],
)

if uploaded is None:
    st.markdown(
        """
<div class="empty-state">
  <div class="empty-icon">◈</div>
  <p class="empty-msg">Waiting for a dataset</p>
  <p class="empty-hint">Any numeric CSV · no domain knowledge required</p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()

# ─── Load & preview ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


df_raw = load_csv(uploaded.read())

st.markdown(
    f"Loaded **{df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns**"
)
st.dataframe(df_raw.head(8), use_container_width=True, height=220)

# ─── Column selection ─────────────────────────────────────────────────────────
st.markdown('<p class="sec-label">02 — Select feature columns</p>', unsafe_allow_html=True)

numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
if not numeric_cols:
    st.error("No numeric columns found. Please upload a file with at least 2 numeric columns.")
    st.stop()

selected = st.multiselect(
    "Columns to include in outlier detection (all numeric selected by default)",
    options=numeric_cols,
    default=numeric_cols,
)

if len(selected) < 2:
    st.warning("Select at least 2 columns for multivariate detection.")
    st.stop()

df_work = df_raw[selected].dropna()
n_dropped = len(df_raw) - len(df_work)

col_a, col_b = st.columns([3, 1])
with col_a:
    st.info(
        f"**{len(df_work):,} samples × {len(selected)} features** "
        f"{'— ' + str(n_dropped) + ' rows dropped (missing values)' if n_dropped else ''}"
    )
with col_b:
    pass  # spacer

if len(df_work) < 10:
    st.error(
        f"Only {len(df_work)} usable rows after dropping NaNs. "
        "Need at least 10 for stable detection."
    )
    st.stop()

# ─── Run section ──────────────────────────────────────────────────────────────
st.markdown('<p class="sec-label">03 — Detect</p>', unsafe_allow_html=True)

c_btn, c_info = st.columns([1, 4])
with c_btn:
    run_clicked = st.button("▶  Run detector", type="primary", use_container_width=True)
with c_info:
    st.markdown(
        f"""
        Will run **{n_runs} independent passes** with **{n_projections} projections** each.  
        Points flagged in **≥ {threshold_pct}%** of runs → labelled outlier.
        """
    )

if not run_clicked and "results" not in st.session_state:
    st.stop()

# ─── Compute (with progress bar) ──────────────────────────────────────────────
if run_clicked:
    detector = StahelDonohoDetector(
        n_projections=n_projections,
        random_state=int(random_seed),
    )

    X        = df_work.values
    Xs       = __import__("sklearn.preprocessing", fromlist=["StandardScaler"])\
               .StandardScaler().fit_transform(X)
    master_rng  = np.random.default_rng(int(random_seed))
    flag_counts = np.zeros(len(df_work))
    score_sum   = np.zeros(len(df_work))
    run_matrix  = np.empty((n_runs, len(df_work)), dtype=bool)

    prog = st.progress(0.0, text="Initialising…")
    t0   = time.time()

    for i in range(n_runs):
        child_rng        = np.random.default_rng(master_rng.integers(0, 2**31))
        mask, scores     = detector.run_once(Xs, child_rng)
        flag_counts     += mask.astype(float)
        score_sum       += scores
        run_matrix[i]    = mask
        prog.progress(
            (i + 1) / n_runs,
            text=f"Run {i+1} / {n_runs} …",
        )

    elapsed     = time.time() - t0
    frequencies = flag_counts / n_runs
    mean_scores = score_sum   / n_runs
    prog.empty()

    st.session_state["results"] = dict(
        frequencies=frequencies,
        mean_scores=mean_scores,
        run_matrix=run_matrix,
        elapsed=elapsed,
        n_runs=n_runs,
        n_projections=n_projections,
        threshold_frac=threshold_frac,
        df_work_index=df_work.index.tolist(),
        selected=selected,
    )

# ─── Display results ──────────────────────────────────────────────────────────
res = st.session_state.get("results")
if res is None:
    st.stop()

frequencies    = res["frequencies"]
mean_scores    = res["mean_scores"]
run_matrix     = res["run_matrix"]
elapsed        = res["elapsed"]
# Use sidebar threshold (may have changed since last run — that is fine)

n_total    = len(frequencies)
n_strong   = int((frequencies >= 0.70).sum())
n_outliers = int((frequencies >= threshold_frac).sum())
n_clean    = int((frequencies == 0.0).sum())

st.divider()
st.markdown('<p class="sec-label">04 — Results</p>', unsafe_allow_html=True)

# KPI cards
st.markdown(
    f"""
<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Total samples</div>
    <div class="kpi-value kv-dim">{n_total:,}</div>
    <div class="kpi-sub">{len(selected)} features · {res['n_runs']} runs</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Outliers (≥{threshold_pct}%)</div>
    <div class="kpi-value kv-amber">{n_outliers}</div>
    <div class="kpi-sub">{n_outliers / n_total * 100:.1f}% of dataset</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Strong outliers (≥70%)</div>
    <div class="kpi-value kv-red">{n_strong}</div>
    <div class="kpi-sub">flagged in ≥ 70% of runs</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Detection time</div>
    <div class="kpi-value kv-green" style="font-size:1.6rem">{elapsed:.1f}s</div>
    <div class="kpi-sub">{res['n_runs']} × {res['n_projections']} projections</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── Row 1: histogram + PCA ────────────────────────────────────────────────────
r1a, r1b = st.columns(2)

with r1a:
    st.markdown("#### Flag-frequency distribution")
    st.caption("How often each data point is identified as an outlier across all runs.")
    st.plotly_chart(
        _build_freq_histogram(frequencies, threshold_frac),
        use_container_width=True,
    )

with r1b:
    st.markdown("#### PCA projection · coloured by class")
    st.caption("2-D principal-component view. Dot size ∝ flag frequency.")
    st.plotly_chart(
        _build_pca_scatter(df_work, frequencies, mean_scores, threshold_frac),
        use_container_width=True,
    )

# ── Row 2: top outliers bar ───────────────────────────────────────────────────
flagged_any = int((frequencies > 0).sum())
if flagged_any > 0:
    st.markdown("#### Most-flagged data points")
    st.caption(
        f"Top {min(40, flagged_any)} rows ranked by flag frequency. "
        "Dashed line = current threshold."
    )
    st.plotly_chart(
        _build_top_bar(df_work, frequencies, mean_scores,
                       threshold_frac, top_n=min(40, flagged_any)),
        use_container_width=True,
    )
else:
    st.info("No data points were flagged in any run. Try increasing N or reducing the threshold.")

# ── Row 3: run-matrix heatmap ─────────────────────────────────────────────────
if run_matrix.shape[0] > 1 and flagged_any > 0:
    with st.expander("🔬  Per-run flag matrix (top 50 flagged rows)", expanded=False):
        st.caption(
            "Red = flagged as outlier in that run. "
            "A consistently red column → stable outlier."
        )
        st.plotly_chart(
            _build_run_heatmap(run_matrix, frequencies, df_work),
            use_container_width=True,
        )

# ── Results table ─────────────────────────────────────────────────────────────
st.markdown("#### Full results table")

results_df = df_raw.loc[df_work.index].copy()
results_df.insert(0, "SD_freq_%",   (frequencies * 100).round(1))
results_df.insert(1, "SD_score",    mean_scores.round(4))
results_df.insert(2, "SD_class",    [_classify(f, threshold_frac) for f in frequencies])
results_df = results_df.sort_values("SD_freq_%", ascending=False).reset_index()
results_df = results_df.rename(columns={"index": "orig_row"})

st.dataframe(results_df, use_container_width=True, height=380)

# ── Download ──────────────────────────────────────────────────────────────────
st.download_button(
    label="⬇  Download results CSV",
    data=results_df.to_csv(index=False),
    file_name="sd_outlier_results.csv",
    mime="text/csv",
    use_container_width=True,
)

st.caption(
    f"Completed in {elapsed:.2f}s · "
    f"{res['n_runs']} runs × {res['n_projections']} projections · "
    f"seed={res.get('random_seed', random_seed)}"
)
