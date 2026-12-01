"""
The product: one X post in, show / blur (warning) / hide (sent to the fact-check) out.

    image ──► VISION: CLIP + probes ──► P(claim | image), P(disturbing) ─┐
    text ───► CLIP text probe + claim features ───────────────────────────┴─► TABULAR fusion
          ──► P(claim worth checking) ──► show / warn / hide ──► (hide) AGENT: Gemini + Google Search fact-check

The vision component's outputs are columns of the tabular component's input:
the fusion never sees pixels. The agent only sees posts the fusion sends to review.

`raw_input` follows the template's convention (text, or a file path), with one
addition so a post can carry both: a last line `image: <path>`. A bare image
path is a post with no text.

train.py writes every model and threshold this file loads into artifacts/models/.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

import components
import config
import decision
import factcheck
import topic

MODELS = config.MODELS
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

VERSIONS = {
    "vision": f"{config.CLIP_MODEL}+probes(claim, disturbing)-v2.1",
    "fusion": "logreg-claim-fusion-v2.1",
    "decision": "cost-band-v2",
    "agent": f"{config.GEMINI_MODEL}+google-search/{config.FACTCHECK_PROMPT_VERSION}",
}

REASONS = {
    "text_claim_score": "it makes a factual claim worth checking",
    "image_claim_score": "the image backs a claim (chart, screenshot, document)",
    "disturbing_score": "the image may be disturbing",
    "n_numbers": "it cites figures",
    "share_caps": "lots of CAPITALS",
    "n_hashtags": "many hashtags",
}
VERDICT_DECISION = {"false": "hide", "misleading": "hide", "unverified": "blur", "supported": "show", "no_claim": "show"}


@lru_cache(maxsize=1)
def models():
    if not (MODELS / "config.json").is_file() or not (MODELS / "claim_fusion.joblib").is_file():
        raise RuntimeError("No trained models in artifacts/models/. Run `uv run python train.py` first.")
    settings = json.loads((MODELS / "config.json").read_text())
    load = lambda name: joblib.load(MODELS / name) if (MODELS / name).is_file() else None  # noqa: E731
    return {
        "settings": settings,
        "disturbing": load("disturbing_probe.joblib") if settings.get("has_disturbing_probe") else None,
        "claim_image": load("claim_image_probe.joblib"),
        "claim_text": load("claim_text_probe.joblib"),
        "fusion": load("claim_fusion.joblib"),
        "fusion_text": load("claim_fusion_text_only.joblib"),
    }


def _is_file(path: Path) -> bool:
    """Path.is_file, but a string that cannot be a file name (a long post: over 255 bytes
    between slashes) is simply not a file, instead of an OSError."""
    try:
        return path.is_file()
    except OSError:
        return False


def read_input(raw_input: str) -> tuple[str, Path | None]:
    """(text, image path or None)."""
    raw = str(raw_input).strip()
    if len(raw) < 300 and Path(raw).suffix.lower() in IMAGE_SUFFIXES and _is_file(Path(raw)):
        return "", Path(raw)
    lines = raw.splitlines()
    if lines and lines[-1].lower().startswith("image:"):
        path = Path(lines[-1].split(":", 1)[1].strip())
        return "\n".join(lines[:-1]).strip(), path if _is_file(path) else None
    return raw, None


def vision(images: list, posters: list | None = None) -> dict:
    """Component 1. `images` are photos, `posters` video thumbnails (paths or file-like objects).

    Several pictures: the highest score of each kind.
    """
    posters = posters or []
    if not images and not posters:
        return {"has_image": False, "video_thumbnail": False,
                "image_claim_score": None, "disturbing_score": None, "disturbing_hint": None}
    m = models()
    quality = m["settings"]["x_jpeg_quality"]
    pictures = [components.as_served_by_x(Image.open(p), quality) for p in [*images, *posters]]
    X = components.embed_images(pictures)
    disturbing = m["disturbing"].predict_proba(X)[:, 1] if m["disturbing"] else None
    return {
        "has_image": True,
        "video_thumbnail": not images,
        "image_claim_score": round(float(m["claim_image"].predict_proba(X)[:, 1].max()), 4),
        "disturbing_score": round(float(disturbing.max()), 4) if disturbing is not None else None,
        # What the most disturbing picture may show (weapons, blood...): a hint for the warning bar.
        "disturbing_hint": topic.image_hint(X[int(disturbing.argmax())]) if disturbing is not None else None,
    }


def fusion(text: str, v: dict, thresholds: tuple[float, float] | None = None) -> dict:
    """Component 2: P(claim worth checking) from the vision scores and the text, then the decision."""
    m = models()
    settings = m["settings"]
    t_low, t_high = thresholds or (settings["t_low"], settings["t_high"])
    cleaned = factcheck.clean(text)
    text_embedding = components.embed_texts([cleaned or " "])
    row = {
        "text_claim_score": float(m["claim_text"].predict_proba(text_embedding)[0, 1]),
        "image_claim_score": v["image_claim_score"] or 0.0,
        "disturbing_score": v["disturbing_score"] or 0.0,
        "video_thumbnail": float(v["video_thumbnail"]),
        **components.claim_features(cleaned),
    }
    model, features = ((m["fusion"], settings["fusion_features"]) if v["has_image"]
                       else (m["fusion_text"], settings["fusion_features_text_only"]))
    x = np.array([[row[f] for f in features]])
    p = float(model.predict_proba(x)[0, 1])
    verdict = str(decision.decide([p], t_low, t_high)[0])

    # A disturbing image gets a warning whatever the claim score says.
    t_disturbing = settings.get("t_disturbing")
    disturbing = t_disturbing is not None and v["disturbing_score"] is not None and v["disturbing_score"] >= t_disturbing
    if disturbing and verdict == "show":
        verdict = "blur"

    # Reasons: the features that pushed this post's log-odds up the most.
    scaler, logreg = model[0], model[-1]
    push = scaler.transform(x)[0] * logreg.coef_.ravel()
    ranked = sorted(zip(features, push), key=lambda kv: -kv[1])
    reasons = [REASONS[f] for f, value in ranked if value > 0.3 and f in REASONS][:2] if verdict != "show" else []
    if disturbing:
        hint = [v["disturbing_hint"]] if v.get("disturbing_hint") else []
        reasons = [REASONS["disturbing_score"], *hint, *[r for r in reasons if r != REASONS["disturbing_score"]]][:2]
    # No warning the model cannot explain: a strict setting alone does not blur a post nothing stands out in.
    if verdict == "blur" and not reasons:
        verdict = "show"
    # The free, vague topic (CLIP's closest in topic.TOPICS): shown when Gemini cannot name one.
    clip_topic = topic.from_embedding(text_embedding) if cleaned and verdict != "show" else None
    return {"p_claim": round(p, 4), "decision": verdict, "reasons": reasons, "disturbing": bool(disturbing),
            "text_claim_score": round(row["text_claim_score"], 4), "clip_topic": clip_topic, "features": row}


def run(raw_input: str, policy: dict | None = None, check: bool = True) -> dict:
    text, image_path = read_input(raw_input)
    return score_post(text, [image_path] if image_path else [], policy, check=check)


def score_post(text: str, images: list, policy: dict | None = None, posters: list | None = None, check: bool = False) -> dict:
    """One post in, the request record out. server.py calls this directly.

    `policy` is what bandit.choose() picked (arm, thresholds, propensity); it is logged under
    outputs.policy. With `check`, a post sent to review goes to the fact-check agent now
    (the App tab); the extension's server runs it in the background instead.
    """
    v = vision(images, posters)
    f = fusion(text, v, (policy["t_low"], policy["t_high"]) if policy else None)
    agent = factcheck.check(text) if check and f["decision"] == "hide" and not f["disturbing"] else None
    final = VERDICT_DECISION.get(agent["verdict"], f["decision"]) if agent else f["decision"]
    words = len(text.split())
    outputs = {"vision": v, "fusion": {k: f[k] for k in ["p_claim", "decision", "reasons", "disturbing", "text_claim_score"]}}
    if agent:
        outputs["agent"] = agent
    outputs["decision"] = final
    if policy:
        outputs["policy"] = policy
    return {
        # No post text, image or handle is ever logged: only a hash and a shape.
        "input_summary": f"post {hashlib.sha256(text.encode()).hexdigest()[:10]}: {words} words, "
                         f"{'with' if v['has_image'] else 'no'} image{' (video)' if v['video_thumbnail'] else ''}",
        "features": {
            "n_words": float(words),
            "share_caps": f["features"]["share_caps"],
            "has_image": float(v["has_image"]),
            "image_claim_score": f["features"]["image_claim_score"],
            "disturbing_score": f["features"]["disturbing_score"],
            "text_claim_score": f["text_claim_score"],
            "confidence": abs(f["p_claim"] - 0.5) * 2,
        },
        "outputs": outputs,
        "versions": VERSIONS | ({"policy": policy["version"]} if policy else {}),
        "review": f["decision"] == "hide",     # sent to the fact-check agent
        "tokens": int(agent["tokens"]) if agent else 0,
        "cost_eur": float(agent["cost_eur"]) if agent else 0.0,
        # For the warning bar only. Callers pop it before logging: a topic can contain a name.
        "display": {"clip_topic": f["clip_topic"]},
    }
