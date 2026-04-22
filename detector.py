"""
detector.py — Stahel-Donoho Outlyingness Estimator
====================================================
A sklearn-compatible multivariate outlier detector based on robust
random projections and the medcouple-adjusted boxplot (Brys–Hubert–Struyf 2004).

Why this is better than Z-score / plain IQR:
  • Works in high dimensions via random projections
  • Medcouple adjustment makes whiskers robust to skewed distributions
  • Running N times with different random seeds gives a stability frequency:
    a true outlier is flagged consistently, a borderline case is not.

Usage (sklearn API):
    detector = StahelDonohoDetector(n_projections=400, random_state=42)
    labels = detector.fit_predict(X)          # +1 normal, -1 outlier (single run)
    scores = detector.decision_function(X)    # outlyingness scores

Usage (N-runs API):
    freq, mean_scores = detector.run_n_times(X, n_runs=100)
    # freq[i] ∈ [0,1]  — fraction of runs in which sample i was flagged
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.preprocessing import StandardScaler


class StahelDonohoDetector(BaseEstimator, OutlierMixin):
    """
    Stahel-Donoho Outlyingness Estimator.

    Parameters
    ----------
    n_projections : int, default=400
        Number of random unit-vector directions generated per run.
        Higher values → more thorough search, slower computation.
    random_state : int or None, default=None
        Master seed. Each run within run_n_times draws an independent
        child seed so results vary across runs by design (that is the
        point of the frequency metric).
    """

    def __init__(self, n_projections: int = 400, random_state=None):
        self.n_projections = n_projections
        self.random_state = random_state

    # ─── private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _make_unit_vectors(rng, n_projections: int, n_features: int) -> np.ndarray:
        """Return a (n_features, n_projections) matrix of random unit vectors.

        Each column is an independently normalised direction in feature space,
        replicating the original ArrayOfVectors logic exactly.
        """
        raw = rng.random((n_projections, n_features))          # (k, p)
        norms = np.linalg.norm(raw, axis=0)                    # (p,)
        norms[norms == 0] = 1.0                                # guard zero columns
        return (raw / norms).T                                  # (p, k)

    @staticmethod
    def _medcouple_batch(med: np.ndarray, data: np.ndarray) -> np.ndarray:
        """Vectorised medcouple across k independent 1-D distributions.

        Parameters
        ----------
        med  : (k,)   median of each column in data
        data : (n, k) each column is an independent 1-D sample

        Returns
        -------
        mc : (k,) medcouple value per column, clamped to [-5, 5] to prevent
             exp() overflow in the whisker computation.
        """
        sorted_d = np.sort(data, axis=0)                       # (n, k)
        half = data.shape[0] // 2

        z_plus  = sorted_d[half:, :][::-1, :]                 # upper half, descending
        z_minus = sorted_d[:half, :]                           # lower half, ascending

        # Trim to equal length (handles odd n gracefully)
        min_len = min(z_plus.shape[0], z_minus.shape[0])
        z_plus  = z_plus[:min_len]
        z_minus = z_minus[:min_len]

        num   = (z_plus - med) - (med - z_minus)
        denom = z_plus - z_minus
        denom[denom == 0] = 1e-10                              # avoid division by zero

        mc = np.median(num / denom, axis=0)                    # (k,)
        return np.clip(mc, -5.0, 5.0)                          # prevent exp overflow

    @staticmethod
    def _adj_whiskers(
        data: np.ndarray, mc: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Adjusted boxplot fences (Brys–Hubert–Struyf 2004).

        Replicates the Quartiles() function from the original notebook,
        extended to handle arbitrary column count k.

        Parameters
        ----------
        data : (n, k)
        mc   : (k,)

        Returns
        -------
        lower, upper : each (k, 1)
        """
        Q1  = np.percentile(data, 25, axis=0).reshape(-1, 1)  # (k, 1)
        Q3  = np.percentile(data, 75, axis=0).reshape(-1, 1)  # (k, 1)
        IQR = Q3 - Q1                                          # (k, 1)
        mc  = mc.reshape(-1, 1)                                # (k, 1)

        lower = np.where(
            mc < 0,
            Q1 - 1.5 * np.exp(-3 * mc) * IQR,
            Q1 - 1.5 * np.exp(-4 * mc) * IQR,
        )
        upper = np.where(
            mc < 0,
            Q3 + 1.5 * np.exp(4 * mc) * IQR,
            Q3 + 1.5 * np.exp(3 * mc) * IQR,
        )
        return lower, upper                                    # (k, 1) each

    def run_once(
        self, X_scaled: np.ndarray, rng
    ) -> tuple[np.ndarray, np.ndarray]:
        """One draw: random projections → outlyingness scores → outlier flags.

        This is a public method so the Streamlit app can call it in a loop
        and update a progress bar between iterations.

        Parameters
        ----------
        X_scaled : (n, p)  already standardised feature matrix
        rng      : np.random.Generator

        Returns
        -------
        is_outlier : (n,) bool
        sup        : (n,) float  — outlyingness score (higher = more outlying)
        """
        n, p = X_scaled.shape

        # ── Step 1: random projections ────────────────────────────────────────
        V    = self._make_unit_vectors(rng, self.n_projections, p)  # (p, k)
        proj = X_scaled @ V                                          # (n, k)

        # ── Step 2: medcouple per projection direction ────────────────────────
        med = np.median(proj, axis=0)                               # (k,)
        mc  = self._medcouple_batch(med, proj)                      # (k,)

        # ── Step 3: adjusted whiskers for each direction ──────────────────────
        lower_w, upper_w = self._adj_whiskers(proj, mc)            # (k,1), (k,1)
        lower_w = lower_w.reshape(1, -1)                            # (1, k)
        upper_w = upper_w.reshape(1, -1)                            # (1, k)
        med_row = med.reshape(1, -1)                                # (1, k)

        # ── Step 4: outlyingness score per (sample, direction) ────────────────
        denom_hi = upper_w - med_row
        denom_lo = med_row - lower_w
        denom_hi[denom_hi == 0] = 1e-10
        denom_lo[denom_lo == 0] = 1e-10

        AO = np.where(
            proj >= med_row,
            (proj - med_row) / denom_hi,
            (med_row - proj) / denom_lo,
        )                                                            # (n, k)

        # ── Step 5: supremum — worst-case outlyingness across all directions ──
        sup = np.max(AO, axis=1, keepdims=True)                     # (n, 1)

        # ── Step 6: apply adjusted boxplot to the supremum scores ─────────────
        sup_med = np.median(sup, axis=0)                            # (1,)
        sup_mc  = self._medcouple_batch(sup_med, sup)               # (1,)
        _, sup_upper = self._adj_whiskers(sup, sup_mc)              # (1,1)

        is_outlier = (sup > sup_upper).flatten()                    # (n,) bool
        return is_outlier, sup.flatten()                            # (n,), (n,)

    # ─── public N-runs API ────────────────────────────────────────────────────

    def run_n_times(
        self,
        X,
        n_runs: int = 100,
        callback=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the detector *n_runs* times with independent random projections.

        Each run uses a different child seed drawn from the master RNG so
        the projection directions differ. A point consistently flagged across
        many runs is a robust outlier; one flagged rarely is borderline.

        Parameters
        ----------
        X        : array-like of shape (n_samples, n_features)
        n_runs   : int
        callback : callable(i, n_runs) | None — called after each run,
                   useful for Streamlit progress bars.

        Returns
        -------
        frequencies : (n_samples,) float in [0, 1]
            Fraction of runs each sample was flagged as an outlier.
        mean_scores : (n_samples,) float
            Average outlyingness score across all runs.
        run_matrix  : (n_runs, n_samples) bool
            Raw per-run flags for advanced analysis (e.g. heatmaps).
        """
        X  = np.asarray(X, dtype=float)
        Xs = StandardScaler().fit_transform(X)

        master_rng  = np.random.default_rng(self.random_state)
        flag_counts = np.zeros(Xs.shape[0])
        score_sum   = np.zeros(Xs.shape[0])
        run_matrix  = np.empty((n_runs, Xs.shape[0]), dtype=bool)

        for i in range(n_runs):
            child_rng = np.random.default_rng(
                master_rng.integers(0, 2**31)
            )
            mask, scores = self.run_once(Xs, child_rng)
            flag_counts += mask.astype(float)
            score_sum   += scores
            run_matrix[i] = mask
            if callback is not None:
                callback(i + 1, n_runs)

        return flag_counts / n_runs, score_sum / n_runs, run_matrix

    # ─── sklearn compat ───────────────────────────────────────────────────────

    def fit(self, X, y=None):
        return self

    def fit_predict(self, X, y=None):
        """Single run. Returns +1 (inlier) or -1 (outlier), sklearn convention."""
        X  = np.asarray(X, dtype=float)
        Xs = StandardScaler().fit_transform(X)
        rng = np.random.default_rng(self.random_state)
        mask, _ = self.run_once(Xs, rng)
        return np.where(mask, -1, 1)

    def decision_function(self, X):
        """Single run. Returns raw outlyingness scores (higher = more outlying)."""
        X  = np.asarray(X, dtype=float)
        Xs = StandardScaler().fit_transform(X)
        rng = np.random.default_rng(self.random_state)
        _, scores = self.run_once(Xs, rng)
        return scores
