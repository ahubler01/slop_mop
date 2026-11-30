"""
The HTML the app shows: the verdict card (App tab) and the monitoring views.

Plain HTML and CSS, no chart library: every view is a few divs whose widths are
the data, so it stays light, follows Gradio's light and dark themes (`.dark`),
and every mark carries a hover tooltip (`title`). Colours by job:
- status (shown / warned / hidden, alerts): the status palette, always with a label;
- magnitude (scores, shares): one blue;
- the bandit's settings, which are ordered (fewest -> most warnings): one blue ramp.
"""

from html import escape

import pandas as pd

import bandit
import monitor

CSS = """
.sm { --ink:#0b0b0b; --ink-2:#52514e; --muted:#8a8984; --line:#e6e5e1; --track:#eeede9; --card:#fcfcfb;
      --blue:#2a78d6; --good:#0ca30c; --warn:#fab219; --crit:#d03b3b; --shown:#b9b8b2;
      --r1:#86b6ef; --r2:#5598e7; --r3:#2a78d6; --r4:#1c5cab; --r5:#104281;
      font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--ink); }
.dark .sm { --ink:#f0efec; --ink-2:#c3c2b7; --muted:#8f8e86; --line:#33332f; --track:#2b2b28; --card:#1a1a19;
            --blue:#3987e5; --shown:#5c5b56; --r1:#184f95; --r2:#1c5cab; --r3:#2a78d6; --r4:#5598e7; --r5:#86b6ef; }
.sm .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 18px 20px; }
.sm .muted { color: var(--muted); } .sm .ink2 { color: var(--ink-2); }
.sm .small { font-size: 12px; } .sm .num { font-variant-numeric: tabular-nums; }
.sm h3 { margin: 0 0 12px; font-size: 14px; font-weight: 600; color: var(--ink-2); letter-spacing: .01em; }
.sm .pill { display:inline-flex; align-items:center; gap:7px; padding:3px 11px 3px 9px; border-radius:999px;
            font-size:13px; font-weight:600; border:1px solid var(--line); }
.sm .dot { width:8px; height:8px; border-radius:50%; display:inline-block; flex:none; }
.sm .topic { font-size: 22px; font-weight: 650; margin: 14px 0 2px; line-height: 1.25; }
.sm .meters { display:grid; grid-template-columns: max-content 1fr 44px; gap: 16px 14px; align-items:center; margin-top: 20px; }
.sm .mname { font-size: 13px; color: var(--ink-2); }
.sm .mval { font-size: 13px; text-align: right; font-variant-numeric: tabular-nums; }
.sm .track { position:relative; height:8px; background:var(--track); border-radius:4px; }
.sm .fill { position:absolute; left:0; top:0; bottom:0; border-radius:4px; background:var(--blue); }
.sm .tick { position:absolute; top:-5px; bottom:-5px; width:2px; background:var(--ink-2); border-radius:1px; }
.sm .tick span { position:absolute; top:-15px; left:50%; transform:translateX(-50%); font-size:10px; color:var(--muted); white-space:nowrap; }
.sm .fact { margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--line); font-size: 14px; line-height: 1.5; }
.sm .fact a { color: var(--blue); text-decoration: none; margin-right: 12px; font-size: 13px; }
.sm .foot { margin-top: 16px; }
.sm .empty { padding: 28px 0; text-align:center; color: var(--muted); font-size: 14px; }
.sm .tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
.sm .tile { background: var(--card); border:1px solid var(--line); border-radius: 12px; padding: 14px 16px; }
.sm .tile .label { font-size: 12px; color: var(--muted); }
.sm .tile .value { font-size: 28px; font-weight: 650; margin-top: 4px; font-variant-numeric: tabular-nums; }
.sm .tile .sub { font-size: 12px; color: var(--ink-2); margin-top: 2px; }
.sm .status { display:flex; flex-wrap:wrap; gap: 10px; }
.sm .cols { display:flex; align-items:flex-end; gap: 4px; height: 160px; padding-bottom: 2px; border-bottom:1px solid var(--line); }
.sm .col { flex:1; display:flex; flex-direction:column-reverse; height:100%; min-width: 6px; max-width: 56px; gap: 2px; }
.sm .seg { width:100%; } .sm .seg:last-child { border-radius: 4px 4px 0 0; }
.sm .xlabels { display:flex; gap:4px; margin-top:6px; }
.sm .xlabels div { flex:1; min-width:6px; max-width:56px; text-align:center; font-size:11px; color:var(--muted); overflow:hidden; white-space:nowrap; }
.sm .legend { display:flex; gap:16px; margin-bottom: 12px; font-size: 12px; color: var(--ink-2); }
.sm .legend span { display:inline-flex; align-items:center; gap:6px; }
.sm .rows { display:grid; grid-template-columns: max-content 1fr max-content; gap: 12px 14px; align-items:center; }
"""

STATUS = {"show": ("Shown", "var(--shown)"), "blur": ("Warned", "var(--warn)"), "hide": ("Hidden", "var(--crit)")}

SHORT_REASONS = {
    "it makes a factual claim worth checking": "Claim worth checking",
    "the image backs a claim (chart, screenshot, document)": "image backs a claim",
    "the image may be disturbing": "Possibly disturbing image",
    "it cites figures": "cites figures",
    "lots of CAPITALS": "lots of capitals",
    "many hashtags": "many hashtags",
}

VERDICTS = {"false": ("False", "var(--crit)"), "misleading": ("Misleading", "var(--crit)"),
            "unverified": ("Unverified", "var(--warn)"), "supported": ("Supported", "var(--good)"),
            "no_claim": ("Nothing to check", "var(--shown)"), "not_checked": ("Not checked", "var(--shown)")}

FEATURES = {"text_claim_score": "Claim in text", "image_claim_score": "Claim in image", "disturbing_score": "Disturbing image",
            "has_image": "Posts with an image", "n_words": "Post length",
            "share_caps": "Capital letters", "confidence": "Model confidence"}

ARMS = {"fewest-warnings": "Fewest warnings", "fewer-warnings": "Fewer warnings", "current": "Trained setting",
        "more-warnings": "More warnings", "most-warnings": "Most warnings"}
ARM_COLORS = ["var(--r1)", "var(--r2)", "var(--r3)", "var(--r4)", "var(--r5)"]


def wrap(inner: str) -> str:
    return f'<div class="sm">{inner}</div>'


def pill(label: str, color: str) -> str:
    return f'<span class="pill"><span class="dot" style="background:{color}"></span>{escape(label)}</span>'


def empty(message: str) -> str:
    return wrap(f'<div class="card empty">{escape(message)}</div>')


# --- App tab: the verdict card ------------------------------------------------------

def meter(name: str, value: float | None, ticks: list[tuple[float, str]]) -> str:
    if value is None:
        return ""
    marks = "".join(f'<div class="tick" style="left:calc({t * 100:.1f}% - 1px)" title="{escape(label)} from {t:.0%}">'
                    f'<span>{escape(label)}</span></div>' for t, label in ticks)
    return (f'<div class="mname">{escape(name)}</div>'
            f'<div class="track" title="{escape(name)}: {value:.0%}"><div class="fill" style="width:{value * 100:.1f}%"></div>{marks}</div>'
            f'<div class="mval">{value:.0%}</div>')


def verdict_card(record: dict, disturbing_threshold: float | None) -> str:
    outputs = record["outputs"]
    fused, vision, policy = outputs["fusion"], outputs["vision"], outputs.get("policy") or {}
    decision = outputs["decision"]
    label, color = STATUS[decision]
    tags = [SHORT_REASONS.get(r, r) for r in fused["reasons"]]
    if decision == "show":
        why = "Nothing stands out"
    else:
        head = "Possibly disturbing image" if fused["disturbing"] else "Claim worth checking"
        detail = next((t for t in tags if t != head), None)
        why = head + (f" · {detail}" if detail else "")
    topic = (record.get("display") or {}).get("topic")

    meters = meter("Claim worth checking", fused["p_claim"],
                   [(policy["t_low"], "warn"), (policy["t_high"], "hide")] if policy else [])
    meters += meter("Disturbing image", vision.get("disturbing_score"),
                    [(disturbing_threshold, "warn")] if disturbing_threshold else [])

    fact = ""
    if agent := outputs.get("agent"):
        v_label, v_color = VERDICTS.get(agent["verdict"], (agent["verdict"], "var(--shown)"))
        links = "".join(f'<a href="{escape(s["url"])}" target="_blank" rel="noopener">{escape(s.get("title") or "source")}</a>'
                        for s in agent.get("sources", [])[:3])
        fact = (f'<div class="fact">{pill("Fact-check: " + v_label, v_color)}'
                f'<div style="margin-top:10px">{escape(agent.get("explanation") or "")}</div>'
                f'<div style="margin-top:6px">{links}</div></div>')

    cost = f' · {record["tokens"]:,} tokens · €{record["cost_eur"]:.4f}' if record["tokens"] else ""
    return wrap(
        f'<div class="card">{pill(label, color)}'
        f'<div class="topic">{escape(topic) if topic else escape(why)}</div>'
        + (f'<div class="ink2">{escape(why)}</div>' if topic else "")
        + f'<div class="meters">{meters}</div>{fact}'
        f'<div class="foot small muted num">{record["latency_s"]:.2f} s{cost}</div></div>'
    )


def placeholder_card() -> str:
    return empty("Paste a post and score it.")


# --- Monitoring tab ----------------------------------------------------------------

def _decision(outputs) -> str | None:
    return outputs.get("decision") if isinstance(outputs, dict) else None


def tiles(logs: pd.DataFrame, events: pd.DataFrame) -> str:
    if logs.empty:
        return empty("No posts scored yet.")
    decisions = logs["outputs"].map(_decision)
    rated = logs["feedback"].dropna().astype(float)
    today = logs["timestamp"].dt.date == pd.Timestamp.now(tz="UTC").date()
    cost = float(logs["cost_eur"].sum()) + (float(events["cost_eur"].fillna(0).sum()) if "cost_eur" in events else 0.0)
    items = [
        ("Posts scored", f"{len(logs):,}", f"{int(today.sum()):,} today"),
        ("Warned", f"{(decisions == 'blur').mean():.0%}", "blurred with a reason"),
        ("Hidden", f"{(decisions == 'hide').mean():.0%}", "sent to the fact-check"),
        ("Rated wrong", f"{(rated < 0).mean():.0%}" if len(rated) else "–", f"of {len(rated)} rated"),
        ("Scoring time", f"{logs['latency_s'].median():.2f} s", "median per post"),
        ("Gemini cost", f"€{cost:.2f}", "fact-checks and topics"),
    ]
    return wrap('<div class="tiles">' + "".join(
        f'<div class="tile"><div class="label">{a}</div><div class="value">{b}</div><div class="sub">{c}</div></div>'
        for a, b, c in items) + "</div>")


def status_line(logs: pd.DataFrame, drift_table: pd.DataFrame | None) -> str:
    window = logs.tail(monitor.WINDOW)
    if drift_table is None:
        drift = pill("Drift: no reference set", "var(--shown)")
    elif len(window) < monitor.MIN_WINDOW:
        drift = pill(f"Drift: waiting for {monitor.MIN_WINDOW} posts", "var(--shown)")
    elif drift_table["alert"].any():
        names = ", ".join(FEATURES.get(f, f) for f in drift_table.loc[drift_table["alert"], "feature"])
        drift = pill(f"Drift alert: {names}", "var(--crit)")
    else:
        drift = pill("No drift", "var(--good)")
    rated = window["feedback"].dropna().astype(float) if not window.empty else pd.Series(dtype=float)
    if len(rated) < monitor.MIN_WINDOW:
        feedback = pill(f"Feedback: {len(rated)} of {monitor.MIN_WINDOW} ratings needed", "var(--shown)")
    elif (rated < 0).mean() > monitor.THUMBS_DOWN_ALERT:
        feedback = pill(f"Alert: {(rated < 0).mean():.0%} rated wrong", "var(--crit)")
    else:
        feedback = pill(f"Feedback OK: {(rated < 0).mean():.0%} rated wrong", "var(--good)")
    return wrap(f'<div class="status">{drift}{feedback}</div>')


def decisions_chart(logs: pd.DataFrame) -> str:
    """Share of posts shown, warned and hidden per day (per hour over a short span)."""
    if logs.empty:
        return empty("No posts scored yet.")
    df = pd.DataFrame({"time": logs["timestamp"], "decision": logs["outputs"].map(_decision)}).dropna()
    # Per hour only within a single day: across days, empty hours would be skipped and the labels jump.
    one_day = df["time"].dt.date.nunique() == 1
    freq, fmt = ("h", "%H:00") if one_day else ("D", "%d %b")
    counts = df.groupby([pd.Grouper(key="time", freq=freq), "decision"]).size().unstack(fill_value=0)
    counts = counts[counts.sum(axis=1) > 0].tail(30)
    order = ["show", "blur", "hide"]
    cols, labels = [], []
    for when, row in counts.iterrows():
        total = int(row.sum())
        segs = "".join(
            f'<div class="seg" style="height:{row.get(d, 0) / total * 100:.2f}%;background:{STATUS[d][1]}" '
            f'title="{when.strftime(fmt)}: {STATUS[d][0].lower()} {row.get(d, 0) / total:.0%} ({int(row.get(d, 0))} of {total})"></div>'
            for d in order if row.get(d, 0))
        cols.append(f'<div class="col">{segs}</div>')
        labels.append(f'<div>{when.strftime(fmt)}<br><span class="num">{total:,}</span></div>')
    legend = "".join(f'<span><span class="dot" style="background:{STATUS[d][1]}"></span>{STATUS[d][0]}</span>' for d in order)
    return wrap(f'<div class="card"><h3>What the filter did, {"per day" if freq == "D" else "per hour"}</h3>'
                f'<div class="legend">{legend}</div><div class="cols">{"".join(cols)}</div>'
                f'<div class="xlabels">{"".join(labels)}</div>'
                f'<div class="foot small muted">Share of posts. Under each date: posts scored.</div></div>')


def drift_chart(drift_table: pd.DataFrame | None, n_live: int) -> str:
    """PSI of each feature against the reference set, with the alert line."""
    if drift_table is None:
        return empty("Drift check: no reference set yet (main.py reference).")
    if n_live < monitor.MIN_WINDOW or drift_table.empty:
        return empty(f"Drift check starts after {monitor.MIN_WINDOW} posts.")
    table = drift_table.assign(psi=drift_table["psi"].fillna(0)).sort_values("psi", ascending=False)
    top = max(float(table["psi"].max()), float(table["threshold"].max())) * 1.1
    rows = []
    for r in table.itertuples():
        name = FEATURES.get(r.feature, r.feature)
        color = "var(--crit)" if r.alert else "var(--blue)"
        rows.append(
            f'<div class="mname">{escape(name)}</div>'
            f'<div class="track" title="{escape(name)}: PSI {r.psi:.2f}, alert above {r.threshold:.2f}">'
            f'<div class="fill" style="width:{r.psi / top * 100:.1f}%;background:{color}"></div>'
            f'<div class="tick" style="left:calc({r.threshold / top * 100:.1f}% - 1px)"></div></div>'
            f'<div class="mval">{r.psi:.2f}</div>')
    return wrap(f'<div class="card"><h3>How different the last {n_live} posts are from the reference</h3>'
                f'<div class="meters" style="margin-top:4px">{"".join(rows)}</div>'
                f'<div class="foot small muted">Bar: shift (PSI). Mark: alert level.</div></div>')


def bandit_view(learner: "bandit.Bandit") -> str:
    """Each threshold setting: how likely the bandit is to play it next, and how often it has."""
    summary = learner.summary()
    if summary.empty:
        return empty("The bandit has no settings.")
    model = learner.model()
    rows = []
    for i, (_, r) in enumerate(summary.iterrows()):
        name = ARMS.get(r["arm"], r["arm"])
        share, played = float(r["P(picked next)"]), int(r["posts played"])
        rows.append(
            f'<div class="mname">{escape(name)}'
            f'<div class="small muted num">warn {r["t_low"]:.2f} · hide {r["t_high"]:.2f}</div></div>'
            f'<div class="track" title="{escape(name)}: picked next with probability {share:.0%}, played on {played} posts">'
            f'<div class="fill" style="width:{share * 100:.1f}%;background:{ARM_COLORS[i % len(ARM_COLORS)]}"></div></div>'
            f'<div class="mval">{share:.0%}</div>')
    hide = learner.hide_share()
    foot = f'{model["labels"]} answer{"" if model["labels"] == 1 else "s"} learned from'
    if hide is not None:
        foot += f' · {hide:.0%} of recent posts hidden (cap {bandit.MAX_HIDE_SHARE:.0%})'
    return wrap(f'<div class="card"><h3>Which setting the bandit picks next</h3>'
                f'<div class="meters" style="margin-top:4px">{"".join(rows)}</div>'
                f'<div class="foot small muted">{escape(foot)}</div></div>')
