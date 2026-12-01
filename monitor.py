"""
Monitoring: quality signals over time, drift against the reference set, alerts.

Thresholds, and why:

- PSI_ALERT = 0.25 is the usual level for a large shift. On its own it fires by
  chance with our small samples, so a feature must also exceed NOISE_MULTIPLE
  times the PSI expected with no drift at all (psi_noise).
- NOISE_MULTIPLE = 3. Simulated on normal data (60 reference inputs, 16 to 100
  live ones), a multiple of 2 gives a false alarm on 22-36% of checks across
  our 6 continuous features; 3 gives 3-8%. The shifted inputs of the drift demo
  (Spanish posts without images) still exceed it many times over.
- PSI uses half a count of smoothing per bin. The template clipped empty bins
  to 1e-4, which turns one empty bin among 16 live inputs into a PSI of about
  1.5: a false alarm on 38% of normal checks of just two features.
- THUMBS_DOWN_ALERT = 0.4 over at least 20 rated requests: if 20% of answers
  are really 👎, it fires by chance 1% of the time; if 50% are, 75% of the time.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE_FILE = ROOT / "monitoring" / "reference_features.csv"

PSI_BINS = 5           # quantile bins of the reference; few, because samples are small
PSI_ALERT = 0.25       # alert when a feature's PSI exceeds this...
NOISE_MULTIPLE = 3     # ...and this many times the PSI expected by chance (psi_noise)
SMOOTHING = 0.5        # counts added to every bin, so an empty bin is not an infinite shift
WINDOW = 100           # the drift check looks at the last WINDOW requests...
MIN_WINDOW = 20        # ...and stays silent with fewer than this
THUMBS_DOWN_ALERT = 0.4  # alert when this share of rated requests is 👎 (see the docstring)


def _bin(values: np.ndarray, reference: np.ndarray, bins: int) -> np.ndarray:
    """Bin index of each value, with bins defined by the reference.

    A feature with few distinct values in the reference (counts, labels coded as
    numbers) gets one bin per value plus one for anything else; a continuous one
    gets quantile bins, so each holds about the same share of the reference.
    """
    distinct = np.unique(reference)
    if len(distinct) <= bins:
        index = np.searchsorted(distinct, values)
        found = (index < len(distinct)) & (distinct[np.minimum(index, len(distinct) - 1)] == values)
        return np.where(found, index, len(distinct))
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.searchsorted(edges, values, side="right")


def psi(reference, current, bins: int = PSI_BINS) -> float:
    """Population stability index of `current` against `reference`.

    0 means the same distribution; the usual rule of thumb is < 0.1 stable,
    0.1-0.25 moderate, > 0.25 a large shift. With small samples, though, PSI is
    large by chance alone: see `psi_noise`.
    """
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    ref_bins, cur_bins = _bin(reference, reference, bins), _bin(current, reference, bins)
    n_bins = max(ref_bins.max(), cur_bins.max()) + 1
    # Half a count in every bin: with 16 live inputs, a bin left empty by chance would
    # otherwise count as a shift of ln(0.2 / 1e-4), a false alarm on its own.
    expected = (np.bincount(ref_bins, minlength=n_bins) + SMOOTHING) / (len(reference) + SMOOTHING * n_bins)
    actual = (np.bincount(cur_bins, minlength=n_bins) + SMOOTHING) / (len(current) + SMOOTHING * n_bins)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_noise(n_reference: int, n_current: int, bins: int = PSI_BINS) -> float:
    """PSI you would expect by chance, with no drift at all, for these sample sizes.

    About (bins - 1) * (1/n_reference + 1/n_current): with 40 reference inputs and
    20 live ones that is already 0.3. An alert below this is a coin toss.
    """
    return (bins - 1) * (1 / n_reference + 1 / n_current)


def load_reference() -> pd.DataFrame | None:
    """Features of the reference inputs (`main.py reference` writes them)."""
    return pd.read_csv(REFERENCE_FILE) if REFERENCE_FILE.is_file() else None


def drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature, and whether it alerts. Both frames have one column per feature (no `f_` prefix).

    The rule: alert when PSI exceeds PSI_ALERT *and* NOISE_MULTIPLE times what
    chance alone would give with these sample sizes.
    """
    rows = []
    for feature in reference.columns:
        if feature in current.columns:
            value = psi(reference[feature], current[feature])
            noise = psi_noise(reference[feature].notna().sum(), max(current[feature].notna().sum(), 1))
            threshold = max(PSI_ALERT, NOISE_MULTIPLE * noise)
            rows.append({"feature": feature, "psi": round(value, 3), "threshold": round(threshold, 3), "alert": bool(value > threshold)})
    return pd.DataFrame(rows, columns=["feature", "psi", "threshold", "alert"])


def live_features(logs: pd.DataFrame) -> pd.DataFrame:
    """The features of the last WINDOW logged requests, without the `f_` prefix."""
    columns = [c for c in logs.columns if c.startswith("f_")]
    return logs[columns].tail(WINDOW).rename(columns=lambda c: c[2:])


def quality(logs: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Quality signals per period, in long format (time, signal, value) for a line plot."""
    if logs.empty:
        return pd.DataFrame(columns=["time", "signal", "value"])
    df = logs.set_index("timestamp")
    rated = df["feedback"].dropna().astype(float)
    signals = pd.DataFrame({
        "share sent to review": df["review"].astype(float).resample(freq).mean(),
        "share 👎 (of rated)": (rated < 0).astype(float).resample(freq).mean(),
    })
    if "f_confidence" in df:
        signals["mean confidence"] = df["f_confidence"].resample(freq).mean()
    long = signals.reset_index(names="time").melt("time", var_name="signal", value_name="value")
    return long.dropna()


def quality_by_period(logs: pd.DataFrame, max_periods: int = 14) -> tuple[pd.DataFrame, str]:
    """The two quality signals the Monitoring tab charts, one row per period.

    Per day, or per hour when every request is from the same day. Columns: time,
    posts, review (share sent to review), rated (posts with a 👍/👎), thumbs_down
    (share 👎 of rated, NaN when nothing was rated). Returns (table, "D" or "h").
    """
    columns = ["time", "posts", "review", "rated", "thumbs_down"]
    if logs.empty:
        return pd.DataFrame(columns=columns), "D"
    freq = "h" if logs["timestamp"].dt.date.nunique() == 1 else "D"
    df = logs.set_index("timestamp")
    feedback = pd.to_numeric(df["feedback"], errors="coerce")   # pd.NA (nothing rated) -> NaN
    grouped = pd.DataFrame({
        "posts": df["review"].resample(freq).size(),
        "review": df["review"].astype(float).resample(freq).mean(),
        "rated": feedback.notna().resample(freq).sum(),
        "thumbs_down": (feedback < 0).astype(float).where(feedback.notna()).resample(freq).mean(),
    })
    grouped = grouped[grouped["posts"] > 0].tail(max_periods)
    return grouped.reset_index(names="time")[columns], freq


def summary(logs: pd.DataFrame) -> pd.DataFrame:
    if logs.empty:
        return pd.DataFrame({"metric": ["requests"], "value": [0]})
    rated = logs["feedback"].dropna().astype(float)
    rows = {
        "requests": len(logs),
        "sent to review": f"{logs['review'].mean():.0%}",
        "rated 👍/👎": len(rated),
        "share 👎 (of rated)": f"{(rated < 0).mean():.0%}" if len(rated) else "-",
        "median latency (s)": round(float(logs["latency_s"].median()), 2),
        "mean cost per request (€)": round(float(logs["cost_eur"].mean()), 5),
        "total cost (€)": round(float(logs["cost_eur"].sum()), 4),
    }
    return pd.DataFrame({"metric": list(rows), "value": [str(v) for v in rows.values()]})


def alerts(logs: pd.DataFrame, reference: pd.DataFrame | None) -> list[str]:
    """The alert rules. Each fired alert is one message."""
    fired = []
    window = logs.tail(WINDOW)
    if reference is not None and len(window) >= MIN_WINDOW:
        report = drift(reference, live_features(window))
        for row in report[report["alert"]].itertuples():
            fired.append(f"Drift in `{row.feature}`: PSI {row.psi} > {row.threshold} over the last {len(window)} requests.")
    rated = window["feedback"].dropna().astype(float) if not window.empty else pd.Series(dtype=float)
    if len(rated) >= MIN_WINDOW and (rated < 0).mean() > THUMBS_DOWN_ALERT:
        fired.append(f"{(rated < 0).mean():.0%} of the last {len(rated)} rated requests are 👎 (> {THUMBS_DOWN_ALERT:.0%}).")
    return fired
