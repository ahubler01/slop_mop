"""
Trains the components and the decision rule, and writes what pipeline.py needs.

    uv run python data/fetch_data.py   # once
    uv run python train.py

The chain ("warn me before, not after"):

    image ──► VISION (frozen CLIP + linear probes)
                ├─ P(disturbing image)           UnsafeBench, if downloaded
                └─ P(claim | image)              CheckThat images
    text ───► P(claim | text) + simple claim features
                ▼
    TABULAR fusion (logistic regression) ──► P(claim worth fact-checking) ──► show / warn / hide + fact-check

Splits: CheckThat train + dev fit the probes and the fusion (the fusion sees
out-of-fold probe scores), dev_test chooses C and the thresholds, test is used
once, at the end. No raw text or image is written to artifacts/: only models,
scores and figures.
"""

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import components
import config
import decision

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

config.CACHE.mkdir(parents=True, exist_ok=True)
config.MODELS.mkdir(parents=True, exist_ok=True)
config.FIG_DIR.mkdir(parents=True, exist_ok=True)

CV = StratifiedKFold(5, shuffle=True, random_state=config.SEED)


# --- Embeddings, cached -------------------------------------------------------------

def cached(name, compute, n_rows=None):
    """Embeddings saved once; recomputed when the data changed size (e.g. after a new fetch)."""
    path = config.CACHE / f"{name}.npy"
    if path.exists():
        values = np.load(path)
        if n_rows is None or len(values) == n_rows:
            return values
    values = compute()
    np.save(path, values)
    return values


def image_embeddings(files, name):
    def compute():
        pictures = [components.as_served_by_x(Image.open(config.DATA_DIR / f), config.X_JPEG_QUALITY) for f in files]
        return components.embed_images(pictures)
    return cached(name, compute, len(files))


# --- Probes -----------------------------------------------------------------------

def probe(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def choose_C(X, y):
    """C with the best cross-validated log loss on the fitting data."""
    scores = {}
    for C in config.C_GRID:
        p = cross_val_predict(probe(C), X, y, cv=CV, method="predict_proba")[:, 1]
        scores[C] = log_loss(y, p)
    return min(scores, key=scores.get)


def fit_probe(X_fit, y_fit, X_rest):
    """(model, out-of-fold scores on the fitting rows, scores on the other rows)."""
    C = choose_C(X_fit, y_fit)
    oof = cross_val_predict(probe(C), X_fit, y_fit, cv=CV, method="predict_proba")[:, 1]
    model = probe(C).fit(X_fit, y_fit)
    return model, oof, model.predict_proba(X_rest)[:, 1], C


def metrics(y, p, threshold=0.5):
    return {"AUC": roc_auc_score(y, p), "average precision": average_precision_score(y, p),
            "F1 (claim)": f1_score(y, p >= threshold), "log loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}


# --- 1. Disturbing images (UnsafeBench) -------------------------------------------

def disturbing_component():
    if not config.UNSAFE_CSV.exists():
        print("UnsafeBench not downloaded (see data/fetch_data.py): no disturbing-image probe this time.")
        return None, {}
    table = pd.read_csv(config.UNSAFE_CSV)
    X = image_embeddings(table.image_file, "unsafe_images")
    fit, test = (table.split == "train").to_numpy(), (table.split == "test").to_numpy()
    model, _, p_test, C = fit_probe(X[fit], table.disturbing[fit], X[test])
    y_test = table.disturbing[test].to_numpy()
    fpr, tpr, thresholds = roc_curve(y_test, p_test)
    at5 = int(np.searchsorted(fpr, config.DISTURBING_FALSE_ALARM, side="right") - 1)
    summary = {"disturbing_C": C, "disturbing_auc_test": roc_auc_score(y_test, p_test),
               "disturbing_ap_test": average_precision_score(y_test, p_test),
               "disturbing_false_alarm_rate": config.DISTURBING_FALSE_ALARM,
               "disturbing_recall_at_false_alarm_rate": float(tpr[at5]),
               "t_disturbing": float(thresholds[at5]), "disturbing_n_train": int(fit.sum()), "disturbing_n_test": int(test.sum())}
    print(f"Disturbing images: AUC {summary['disturbing_auc_test']:.3f}, recall {summary['disturbing_recall_at_false_alarm_rate']:.0%} "
          f"when {config.DISTURBING_FALSE_ALARM:.0%} of safe images are flagged (test, n={test.sum()}).")
    joblib.dump(model, config.MODELS / "disturbing_probe.joblib")
    return model, summary


# --- 2-3. Claim probes and the fusion (CheckThat) ----------------------------------

def main():
    posts = pd.read_csv(config.CHECKTHAT_CSV)
    posts["text"] = posts.text.fillna("").astype(str)
    posts["part"] = posts.split.map({"train": "fit", "dev": "fit", "dev_test": "val", "test": "test"})
    y = posts.checkworthy.to_numpy()
    fit, val, test = (posts.part == p for p in ["fit", "val", "test"])
    fit, val, test = fit.to_numpy(), val.to_numpy(), test.to_numpy()
    print(posts.groupby(["part", "checkworthy"]).size().unstack().to_string())
    print(f"{posts.has_face.mean():.0%} of the images show a face (kept for training, never for eval or demo examples)\n")

    print("Embedding images and texts with CLIP (cached)...")
    X_img = image_embeddings(posts.image_file, "checkthat_images")
    X_txt = cached("checkthat_texts", lambda: components.embed_texts([t or " " for t in posts.text]), len(posts))

    # Disturbing-image probe (trained on UnsafeBench) applied to the post's image.
    disturbing_model, disturbing_summary = disturbing_component()
    posts["disturbing_score"] = disturbing_model.predict_proba(X_img)[:, 1] if disturbing_model else 0.0

    # Claim probes: out-of-fold on the fitting rows, so the fusion learns how much to trust them.
    rest = ~fit
    text_model, oof, p_rest, C_text = fit_probe(X_txt[fit], y[fit], X_txt[rest])
    posts.loc[fit, "text_claim_score"], posts.loc[rest, "text_claim_score"] = oof, p_rest
    image_model, oof, p_rest, C_image = fit_probe(X_img[fit], y[fit], X_img[rest])
    posts.loc[fit, "image_claim_score"], posts.loc[rest, "image_claim_score"] = oof, p_rest
    posts = posts.join(pd.DataFrame([components.claim_features(t) for t in posts.text]))

    features_full = ["text_claim_score", "image_claim_score", "video_thumbnail", *components.CLAIM_FEATURES]
    if disturbing_model:
        features_full.insert(2, "disturbing_score")
    features_text = ["text_claim_score", *components.CLAIM_FEATURES]

    def fit_fusion(features):
        """C chosen on the validation posts (dev_test)."""
        best = None
        for C in config.C_GRID:
            model = probe(C).fit(posts.loc[fit, features], y[fit])
            loss = log_loss(y[val], model.predict_proba(posts.loc[val, features])[:, 1])
            if best is None or loss < best[0]:
                best = (loss, C, model)
        return best[2], best[1]

    fusion, C_fusion = fit_fusion(features_full)
    fusion_text, C_fusion_text = fit_fusion(features_text)
    for name, model, features in [("p_claim", fusion, features_full), ("p_claim_text_only", fusion_text, features_text)]:
        posts[name] = model.predict_proba(posts[features])[:, 1]

    # --- Decision: the cheapest band on the validation posts ----------------------------
    t_low, t_high = decision.best_band(posts.loc[val, "p_claim"].to_numpy(), y[val].astype(bool))
    print(f"\nBand chosen on validation posts: warn from {t_low:.2f}, hide + fact-check from {t_high:.2f}")

    # --- Results on the test posts, used once ------------------------------------------
    mute = posts.text.str.lower().apply(lambda t: any(w in t for w in config.MUTE_WORDS)).astype(float)
    candidates = {
        "mute words (baseline)": mute,
        "text probe only": posts.text_claim_score,
        "image probe only": posts.image_claim_score,
        "fusion, text features only": posts.p_claim_text_only,
        "fusion, text + image (the product)": posts.p_claim,
    }
    rows = []
    for name, p in candidates.items():
        m = metrics(y[test], p[test].to_numpy(), threshold=0.5)
        # The lab's teams tuned their threshold: F1 at the threshold that is best on the validation posts.
        best_t = max(np.unique(np.round(p[val], 3)), key=lambda t: f1_score(y[val], p[val] >= t))
        m["F1 (threshold tuned on val)"] = f1_score(y[test], p[test] >= best_t)
        rows.append({"model": name, **{k: round(v, 3) for k, v in m.items()}})
    results = pd.DataFrame(rows)
    flagged_test = y[test].astype(bool)
    n_test = int(test.sum())
    designs = {
        "no filter": np.full(n_test, "show"),
        "mute words": np.where(mute[test] > 0, "hide", "show"),
        # The trivial policy to beat on the time metric: a warning costs only 1.5 s, so blurring
        # everything already removes every miss. It breaks the 40% warning cap, though.
        "warn every post": np.full(n_test, "blur"),
        "one threshold (0.5)": decision.decide(posts.loc[test, "p_claim"], 0.5, 0.5),
        "cost band (the product)": decision.decide(posts.loc[test, "p_claim"], t_low, t_high),
    }
    decisions = pd.DataFrame({name: decision.summarise(d, flagged_test) for name, d in designs.items()}).T
    no_filter_minutes = decisions.at["no filter", "minutes_lost_per_day"]
    decisions["minutes_saved_vs_no_filter"] = no_filter_minutes - decisions["minutes_lost_per_day"]
    low, high = decision.bootstrap_minutes_saved(designs["cost band (the product)"], designs["no filter"], flagged_test)
    decisions["saved_ci_low"], decisions["saved_ci_high"] = np.nan, np.nan
    decisions.loc["cost band (the product)", ["saved_ci_low", "saved_ci_high"]] = [low, high]
    # Does the product beat the trivial "warn every post" policy, beyond resampling noise?
    low, high = decision.bootstrap_minutes_saved(designs["cost band (the product)"], designs["warn every post"], flagged_test)
    decisions["saved_vs_warn_all_ci_low"], decisions["saved_vs_warn_all_ci_high"] = np.nan, np.nan
    decisions.loc["cost band (the product)", ["saved_vs_warn_all_ci_low", "saved_vs_warn_all_ci_high"]] = [low, high]
    decisions = decisions.round(3)
    decisions.to_csv(config.ARTIFACTS / "decision_results.csv", index_label="design")
    print("\nTest posts (n=%d, %d worth checking): the lab's official test set. Its best team reached F1 0.73 "
          "(Fraunhofer SIT, fine-tuned BERT + image model).\n" % (test.sum(), y[test].sum()))
    print(results.to_string(index=False))
    print("\n" + decisions.to_string())

    coefs = pd.Series(fusion[-1].coef_.ravel(), index=features_full).sort_values()
    print("\nFusion coefficients (standardised):\n" + coefs.round(3).to_string())

    # --- Figures ------------------------------------------------------------------
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in ["text probe only", "image probe only", "fusion, text + image (the product)"]:
        fpr, tpr, _ = roc_curve(y[test], candidates[name][test])
        left.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y[test], candidates[name][test]):.2f})")
    left.plot([0, 1], [0, 1], color="#ccc", lw=1)
    left.set(xlabel="share of other posts flagged", ylabel="share of claims worth checking flagged", title="Claim worth fact-checking: test posts")
    left.legend(frameon=False, fontsize=8)
    bins = np.linspace(0, 1, 11)
    which = np.digitize(posts.loc[val, "p_claim"], bins[1:-1])
    observed = pd.Series(y[val]).groupby(which).mean()
    predicted = posts.loc[val, "p_claim"].groupby(which).mean()
    right.plot([0, 1], [0, 1], color="#ccc", lw=1)
    right.plot(predicted.to_numpy(), observed.to_numpy(), marker="o")
    right.set(xlabel="predicted P(claim)", ylabel="observed share", title="Calibration (validation posts)")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "1_claim_model.png", dpi=150)
    plt.close(fig)

    # --- Arms for the bandit: the cheapest band for users who want more / fewer warnings --
    q = IsotonicRegression(y_min=0.002, y_max=0.998, out_of_bounds="clip").fit(posts.loc[val, "p_claim"], y[val])
    p_val = posts.loc[val, "p_claim"].to_numpy()
    x = np.log(q.predict(p_val) / (1 - q.predict(p_val)))
    grid = decision.GRID[::2]

    def soft_best(delta):
        s = 1 / (1 + np.exp(-(x + delta)))
        best = None
        for lo in grid:
            for hi in grid[grid >= lo]:
                d = decision.decide(p_val, lo, hi)
                c = np.where(d == "hide", (1 - s) * config.COST_FALSE_HIDE,
                             np.where(d == "blur", config.COST_BLUR, s * config.COST_MISSED)).mean()
                if best is None or (c, hi - lo) < best[0]:
                    best = ((c, hi - lo), float(lo), float(hi))
        return best[1], best[2]

    arms = {"fewest-warnings": soft_best(-3), "fewer-warnings": soft_best(-1), "current": (float(t_low), float(t_high)),
            "more-warnings": soft_best(1), "most-warnings": soft_best(2)}
    arms = {name: (max(lo, config.MIN_T_LOW), max(hi, config.MIN_T_LOW)) for name, (lo, hi) in arms.items()}
    print("\nBandit arms (t_low, t_high):", arms)

    # --- Save ----------------------------------------------------------------------
    joblib.dump(text_model, config.MODELS / "claim_text_probe.joblib")
    joblib.dump(image_model, config.MODELS / "claim_image_probe.joblib")
    joblib.dump(fusion, config.MODELS / "claim_fusion.joblib")
    joblib.dump(fusion_text, config.MODELS / "claim_fusion_text_only.joblib")
    (config.MODELS / "config.json").write_text(json.dumps({
        "version": "v2-claims",
        "clip_model": config.CLIP_MODEL, "x_jpeg_quality": config.X_JPEG_QUALITY,
        "fusion_features": features_full, "fusion_features_text_only": features_text,
        "has_disturbing_probe": bool(disturbing_model),
        "t_low": float(t_low), "t_high": float(t_high), "arms": arms,
        "C": {"text": C_text, "image": C_image, "fusion": C_fusion, "fusion_text_only": C_fusion_text},
        "test": results.set_index("model").to_dict("index"), "test_decisions": decisions.to_dict("index"),
        **disturbing_summary,
    }, indent=2, default=float))
    # Scores only (no text, no image): the bandit's prior and simulation read these.
    posts[["part", "checkworthy", "p_claim", "text_claim_score", "image_claim_score", "disturbing_score",
           "video_thumbnail"]].to_csv(config.ARTIFACTS / "claim_scores.csv", index=False)
    results.to_csv(config.ARTIFACTS / "claim_results.csv", index=False)
    coefs.to_csv(config.ARTIFACTS / "claim_fusion_coefficients.csv", header=["coefficient"])
    print(f"\nSaved models to {config.MODELS}, scores to artifacts/claim_scores.csv, figure 1_claim_model.png")


if __name__ == "__main__":
    main()
