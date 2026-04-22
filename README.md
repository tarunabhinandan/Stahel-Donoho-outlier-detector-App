# ◈ Stahel–Donoho Outlier Detector

A production-ready web app for **multivariate outlier detection** using the
Stahel-Donoho algorithm with medcouple-adjusted boxplot fences.

Upload **any numeric CSV dataset** — CBC blood panels, financial time series,
sensor readings, research data — and get back a per-row **flag frequency**:
the fraction of independent algorithm runs in which each point was identified
as an outlier.

---

## Why Stahel-Donoho?

| Method | Handles skewed data | Multivariate | No distribution assumption |
|---|---|---|---|
| Z-score | ✗ | ✗ | ✗ |
| IQR boxplot | Partial | ✗ | ✓ |
| Isolation Forest | ✓ | ✓ | ✓ |
| **Stahel-Donoho** | **✓ (medcouple)** | **✓ (projections)** | **✓** |

The **medcouple** (a robust measure of skewness) adjusts the IQR whiskers
so outlier boundaries are asymmetric when data is skewed — CBC values like
white cell counts and platelet distributions are almost always skewed.

Running the algorithm **N times** with different random projection directions
gives every data point a **stability score**: a genuine outlier will be
flagged in most runs; a borderline point will not. This turns a binary
decision into a continuous confidence metric.

---

## Quick start

```bash
# 1. Clone / download the project
git clone https://github.com/you/sd-outlier-detector.git
cd sd-outlier-detector

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## Docker

```bash
# Build
docker build -t sd-detector .

# Run
docker run -p 8501:8501 sd-detector
```

---

## Using the app

1. **Upload** — drop any CSV with numeric columns.
2. **Select columns** — choose which features to include (default: all numeric).
3. **Configure** in the sidebar:
   - **N runs** (10–500): more runs → more stable frequency estimates.
   - **Projections per run** (50–1000): more projections → finer coverage of
     feature space, slower computation.
   - **Outlier threshold (%)**: a point is labelled *outlier* when its
     flag frequency ≥ this value. Points flagged in ≥ 70% of runs are always
     *strong outliers* regardless of the threshold setting.
4. **Run** — a progress bar tracks each of the N passes.
5. **Explore results**:
   - **Flag-frequency histogram** — see how the dataset splits into
     clean / borderline / outlier points.
   - **PCA scatter** — 2-D projection coloured by classification.
   - **Top-flagged bar chart** — ranked list of most suspicious rows.
   - **Run-matrix heatmap** — per-run flag pattern for the most-flagged rows.
   - **Full results table** — every row with `SD_freq_%`, `SD_score`, `SD_class`.
6. **Download** — export results as CSV for further analysis.

---

## Output columns

| Column | Description |
|---|---|
| `SD_freq_%` | Flag frequency 0–100: percentage of runs this row was flagged |
| `SD_score` | Mean outlyingness score across all runs (higher = more outlying) |
| `SD_class` | `normal` / `rarely flagged` / `outlier` / `strong outlier` |
| `orig_row` | Original row index from the uploaded file |

---

## Using the detector as a Python library

```python
from detector import StahelDonohoDetector
import pandas as pd

df = pd.read_csv("your_data.csv")
X  = df.select_dtypes(include="number").dropna().values

detector = StahelDonohoDetector(n_projections=400, random_state=42)

# N-runs API (recommended)
frequencies, mean_scores, run_matrix = detector.run_n_times(X, n_runs=100)
# frequencies[i] in [0,1] — how often sample i was flagged

# sklearn-compatible single run
labels = detector.fit_predict(X)          # +1 normal, -1 outlier
scores = detector.decision_function(X)    # raw outlyingness scores

# Works in sklearn pipelines
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("detector", StahelDonohoDetector(n_projections=400)),
])
pipe.fit(X)
```

---

## Algorithm reference

1. Stahel, W.A. (1981). *Robuste Schätzungen: infinitesimale Optimalität und
   Schätzungen von Kovarianzmatrizen.* ETH Zürich PhD thesis.
2. Donoho, D.L. (1982). *Breakdown properties of multivariate location
   estimators.* Harvard University qualifying paper.
3. Brys, G., Hubert, M., Struyf, A. (2004). *A robust measure of skewness.*
   Journal of Computational and Graphical Statistics, 13(4), 996–1017.

---

## Project structure

```
sd_app/
├── app.py            ← Streamlit web application
├── detector.py       ← sklearn-compatible StahelDonohoDetector class
├── requirements.txt  ← pinned Python dependencies
├── Dockerfile        ← production container
├── .streamlit/
│   └── config.toml   ← dark theme configuration
└── README.md         ← this file
```

---

## License

MIT — use freely, attribution appreciated.
