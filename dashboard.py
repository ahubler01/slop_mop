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
.sm { --ink:#0b0b0b; --ink-2:#52514e; --muted:#6c6b66; --line:#e6e5e1; --track:#eeede9; --card:#ffffff;
      --blue:#2a78d6; --good:#0ca30c; --warn:#fab219; --crit:#d03b3b; --shown:#b9b8b2;
      --r1:#86b6ef; --r2:#5598e7; --r3:#2a78d6; --r4:#1c5cab; --r5:#104281;
      font-family: inherit; color: var(--ink); }
.dark .sm { --ink:#f0efec; --ink-2:#c3c2b7; --muted:#8f8e86; --line:#33332f; --track:#2b2b28; --card:#1a1a19;
            --blue:#3987e5; --crit:#ef6b6b; --shown:#5c5b56; --r1:#184f95; --r2:#1c5cab; --r3:#2a78d6; --r4:#5598e7; --r5:#86b6ef; }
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
.sm .tick span { position:absolute; top:-15px; left:50%; transform:translateX(-50%); font-size:10px; color:var(--muted); white-space:nowrap; background:var(--card); padding:0 2px; }
.sm .fact { margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--line); font-size: 14px; line-height: 1.5; }
.sm .fact a { color: var(--blue); text-decoration: none; margin-right: 12px; font-size: 13px; }
.sm .foot { margin-top: 16px; }
.sm .empty { padding: 28px 0; text-align:center; color: var(--muted); font-size: 14px; }

.sm .reasons { display:flex; flex-wrap:wrap; gap: 6px; margin-top: 10px; }
.sm .reason { font-size: 12px; color: var(--ink-2); background: var(--track); border-radius: 6px; padding: 2px 8px; }
.sm .foot span + span { margin-left: 14px; }

/* Monitoring tab. One card look, one status component, one bar look, one alert line. */
.sm .mon { box-shadow: 0 1px 2px rgba(30,28,24,.04), 0 6px 20px rgba(30,28,24,.05); }
.dark .sm .mon { box-shadow: none; }
.sm .mon h3 { margin: 0 0 18px; font-size: 15px; font-weight: 600; color: var(--ink); letter-spacing: 0; }
.sm .mon h3 small { font-size: 13px; font-weight: 400; color: var(--muted); margin-left: 8px; }
.sm .state { display:flex; flex-wrap:wrap; align-items:center; gap: 10px 28px; padding: 2px 2px 4px; }
.sm .state > div { display:flex; align-items:baseline; gap: 8px; font-size: 14px; }
.sm .state .dot { align-self: center; }
.sm .state b { font-weight: 600; white-space: nowrap; }
.sm .state span { color: var(--ink-2); }
.sm .state .when { margin-left:auto; font-size: 12px; color: var(--muted); }
.sm .figs { display:grid; grid-template-columns: 1.4fr repeat(5, 1fr); }
.sm .fig { padding: 2px 18px; border-left: 1px solid var(--line); min-width: 0; }
.sm .fig:first-child { border-left: 0; padding-left: 0; }
.sm .fig b { display:block; font-size: 22px; font-weight: 600; line-height: 1.2; font-variant-numeric: tabular-nums; white-space: nowrap; }
.sm .fig:first-child b { font-size: 34px; }
.sm .fig span { display:block; font-size: 13px; color: var(--ink-2); margin-top: 4px; }
.sm .fig small { display:block; font-size: 12px; color: var(--muted); }
.sm .multi { display:grid; grid-template-columns: 1fr 1fr; gap: 36px; }
.sm .multi h4 { margin: 0 0 10px; font-size: 13px; font-weight: 600; color: var(--ink-2); }
.sm .multi h4 small { font-weight: 400; color: var(--muted); margin-left: 6px; }
.sm .plot { position:relative; height: 132px; display:flex; align-items:flex-end; gap: 6px; border-bottom: 1px solid var(--line); }
.sm .bar { position:relative; flex: 1; min-width: 0; max-width: 44px; height: 100%; display:flex; flex-direction:column; justify-content:flex-end; align-items:center; }
.sm .bar i { display:block; width: 100%; min-height: 2px; background: var(--blue); border-radius: 4px 4px 0 0; }
.sm .bar.is-alert i { background: var(--crit); }
.sm .bar.is-none i { background: transparent; }
.sm .bar b { font-size: 11px; font-weight: 600; margin-bottom: 4px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.sm .bar.is-none b { color: var(--muted); font-weight: 400; }
.sm .xs { display:flex; gap: 6px; margin-top: 6px; }
.sm .xs div { flex: 1; min-width: 0; max-width: 44px; text-align:center; font-size: 11px; line-height: 1.35; color: var(--muted); white-space: nowrap; overflow: hidden; }
.sm .xs div span { color: var(--ink-2); }
.sm .limit { position:absolute; left: 0; right: 0; border-top: 1.5px dashed var(--crit); pointer-events: none; }
.sm .limit span { position:absolute; right: 0; top: -9px; font-size: 11px; line-height: 16px; color: var(--crit); background: var(--card); padding-left: 6px; }
.sm .has-limit { padding-right: 64px; }
.sm .psi { display:grid; grid-template-columns: max-content 1fr 40px 64px; gap: 14px 14px; align-items:center; }
.sm .psi .track { height: 10px; }
.sm .psi .line { position:absolute; top: -9px; bottom: -9px; width: 0; border-left: 1.5px dashed var(--crit); }
.sm .psi .line span { position:absolute; top: -16px; left: -2px; transform: translateX(-50%); font-size: 11px; color: var(--crit); white-space: nowrap; background: var(--card); padding: 0 3px; }
.sm .word { font-size: 13px; font-weight: 600; color: var(--crit); }
.sm .bandit { display:grid; grid-template-columns: max-content 1fr 40px; gap: 14px 14px; align-items:center; }
.sm .bandit .mname small { display:block; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.sm .mon .foot { margin-top: 18px; font-size: 12px; color: var(--muted); }
.sm .mon.empty { padding: 32px 20px; }
.sm .mon.empty b { display:block; color: var(--ink); font-weight: 600; margin-bottom: 4px; }
.sm code { font-size: 12px; background: var(--track); padding: 1px 6px; border-radius: 4px; }
@media (max-width: 720px) {
  .sm .figs { grid-template-columns: 1fr 1fr; row-gap: 18px; }
  .sm .fig:nth-child(odd) { border-left: 0; padding-left: 0; }
  .sm .multi { grid-template-columns: 1fr; gap: 28px; }
  .sm .state > div { flex-wrap: wrap; }
  .sm .state .when { margin-left: 0; width: 100%; }
  .sm .plot, .sm .xs { gap: 3px; }
  .sm .bar b { font-size: 10px; }
  .sm .xs div { white-space: normal; font-size: 10px; }
  .sm .psi { grid-template-columns: 104px 1fr 34px 52px; gap: 12px 8px; }
  .sm .psi .mname { font-size: 12px; }
}
"""

STATUS = {"show": ("Shown", "var(--shown)"), "blur": ("Warned", "var(--warn)"), "hide": ("Hidden", "var(--crit)")}

SHORT_REASONS = {
    "it makes a factual claim worth checking": "Claim worth checking",
    "the image backs a claim (chart, screenshot, document)": "Image backs a claim",
    "the image may be disturbing": "Possibly disturbing image",
    "it cites figures": "Cites figures",
    "lots of CAPITALS": "Lots of capitals",
    "many hashtags": "Many hashtags",
}

VERDICTS = {"false": ("False", "var(--crit)"), "misleading": ("Misleading", "var(--crit)"),
            "unverified": ("Unverified", "var(--warn)"), "supported": ("Supported", "var(--good)"),
            "no_claim": ("Nothing to check", "var(--shown)"), "not_checked": ("Not checked", "var(--shown)")}

FEATURES = {"text_claim_score": "Claim in text", "image_claim_score": "Claim in image", "disturbing_score": "Disturbing image",
            "has_image": "Posts with an image", "n_words": "Post length",
            "share_caps": "Capital letters", "confidence": "Model confidence"}

ARMS = {"fewest-warnings": "Fewest warnings", "fewer-warnings": "Fewer warnings", "current": "Trained setting",
        "more-warnings": "More warnings", "most-warnings": "Most warnings"}


def wrap(inner: str) -> str:
    return f'<div class="sm">{inner}</div>'


def pill(label: str, color: str) -> str:
    return f'<span class="pill"><span class="dot" style="background:{color}"></span>{escape(label)}</span>'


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
    tags = [SHORT_REASONS.get(r, r[:1].upper() + r[1:]) for r in fused["reasons"]]
    topic = (record.get("display") or {}).get("topic")
    if decision == "show":
        title, tags = "Under the warning line", []   # true at every bandit setting; the meter shows the line
    else:
        head = "Possibly disturbing image" if fused["disturbing"] else "Claim worth checking"
        tags = [head, *[t for t in tags if t != head]]
        title = topic or tags.pop(0)   # without a topic the main reason is the title, not repeated below
    reasons = "".join(f'<span class="reason">{escape(t)}</span>' for t in tags)

    meters = meter("Claim score", fused["p_claim"],
                   [(policy["t_low"], "warn"), (policy["t_high"], "hide")] if policy else [])
    meters += meter("Disturbing score", vision.get("disturbing_score"),
                    [(disturbing_threshold, "warn")] if disturbing_threshold else [])

    fact = ""
    if agent := outputs.get("agent"):
        v_label, v_color = VERDICTS.get(agent["verdict"], (agent["verdict"], "var(--shown)"))
        links = "".join(f'<a href="{escape(s["url"])}" target="_blank" rel="noopener">{escape(s.get("title") or "source")}</a>'
                        for s in agent.get("sources", [])[:3])
        fact = (f'<div class="fact">{pill("Fact-check: " + v_label, v_color)}'
                f'<div style="margin-top:10px">{escape(agent.get("explanation") or "")}</div>'
                f'<div style="margin-top:6px">{links}</div></div>')

    foot = [f'Scored in {record["latency_s"]:.2f}\u00a0s']
    if record["tokens"]:
        foot += [f'{record["tokens"]:,} tokens', f'€{record["cost_eur"]:.4f}']
    return wrap(
        f'<div class="card mon">{pill(label, color)}'
        f'<div class="topic">{escape(title)}</div>'
        + (f'<div class="reasons">{reasons}</div>' if reasons else "")
        + f'<div class="meters">{meters}</div>{fact}'
        f'<div class="foot small muted num">{"".join(f"<span>{f}</span>" for f in foot)}</div></div>'
    )


def placeholder_card() -> str:
    return mon_empty("Nothing checked yet", "Paste a post, add its image if it has one, and press Check.")


# Text inside the image drop area (gr.Image placeholder): what to drop, and that it is optional.
UPLOAD_PLACEHOLDER = "# Add the post's image\nDrop it here, paste it, or click to choose. Optional."


def feedback_note(what: str, learnt: bool) -> str:
    """Shown in place of Right call / Wrong call once one is clicked."""
    detail = "the bandit learned from it" if learnt else "a rating on a warning doesn't teach the bandit"
    return wrap(f'<div class="state"><div><span class="dot" style="background:var(--good)"></span>'
                f'<b>Logged: {escape(what)}</b><span>{detail}</span></div></div>')


# --- Monitoring tab ----------------------------------------------------------------
# Top to bottom: is anything wrong (state), how much traffic and what it cost (figures),
# is quality holding up over time (quality chart), are inputs drifting (drift chart),
# and what the bandit will play next. Blue = a measured value, red = over an alert line.

def _decision(outputs) -> str | None:
    return outputs.get("decision") if isinstance(outputs, dict) else None


def mon_empty(title: str, next_step: str) -> str:
    return wrap(f'<div class="card mon empty"><b>{escape(title)}</b><span class="ink2">{next_step}</span></div>')


def _state(color: str, word: str, detail: str = "") -> str:
    return (f'<div><span class="dot" style="background:{color}"></span><b>{escape(word)}</b>'
            + (f'<span>{escape(detail)}</span>' if detail else "") + "</div>")


def status_line(logs: pd.DataFrame, drift_table: pd.DataFrame | None) -> str:
    """The two alert rules as one line: drift, then feedback. Red only when a rule fires."""
    window = logs.tail(monitor.WINDOW)
    if drift_table is None:
        drift = _state("var(--shown)", "Drift check off", "no reference set")
    elif len(window) < monitor.MIN_WINDOW:
        drift = _state("var(--shown)", "Drift check waiting", f"{len(window)} of {monitor.MIN_WINDOW} posts")
    elif drift_table["alert"].any():
        names = ", ".join(FEATURES.get(f, f) for f in drift_table.loc[drift_table["alert"], "feature"])
        drift = _state("var(--crit)", "Drift alert", names)
    else:
        drift = _state("var(--good)", "No drift", f"last {len(window)} posts")
    rated = window["feedback"].dropna().astype(float) if not window.empty else pd.Series(dtype=float)
    share = (rated < 0).mean() if len(rated) else 0.0
    if len(rated) < monitor.MIN_WINDOW:
        feedback = _state("var(--shown)", "Feedback alert waiting", f"{len(rated)} of {monitor.MIN_WINDOW} ratings")
    elif share > monitor.THUMBS_DOWN_ALERT:
        feedback = _state("var(--crit)", "Feedback alert", f"{share:.0%} rated wrong")
    else:
        feedback = _state("var(--good)", "Feedback OK", f"{share:.0%} rated wrong")
    when = pd.Timestamp.now(tz="UTC").strftime("%H:%M UTC")
    return wrap(f'<div class="state">{drift}{feedback}<div class="when">Updated {when}</div></div>')


def tiles(logs: pd.DataFrame, events: pd.DataFrame) -> str:
    """One strip of figures: posts scored leads, the rest are what those posts became and cost."""
    if logs.empty:
        return mon_empty("No posts scored yet", "Check a post in the first tab and press Refresh.")
    decisions = logs["outputs"].map(_decision)
    rated = logs["feedback"].dropna().astype(float)
    today = int((logs["timestamp"].dt.date == pd.Timestamp.now(tz="UTC").date()).sum())
    cost = float(logs["cost_eur"].sum()) + (float(events["cost_eur"].fillna(0).sum()) if "cost_eur" in events else 0.0)
    items = [
        (f"{len(logs):,}", "posts scored", f"{today:,} today"),
        (f"{(decisions == 'blur').mean():.0%}", "warned", ""),
        (f"{logs['review'].mean():.0%}", "sent to review", ""),
        (f"{(rated < 0).mean():.0%}" if len(rated) else "–", "rated wrong", f"of {len(rated):,} rated"),
        (f"{logs['latency_s'].median():.2f} s", "scoring time", "median"),
        (f"€{cost:.2f}", "Gemini cost", "total"),
    ]
    cells = "".join(f'<div class="fig"><b>{a}</b><span>{b}</span>' + (f'<small>{c}</small>' if c else "") + '</div>'
                    for a, b, c in items)
    return wrap(f'<div class="card mon"><div class="figs">{cells}</div></div>')


def _bars(table: pd.DataFrame, column: str, top: float, fmt: str, limit: float | None = None) -> str:
    """Columns of one share per period, the value on top; over `limit` turns red."""
    bars, labels = [], []
    for r in table.itertuples():
        value, when = getattr(r, column), r.time.strftime(fmt)
        n = int(r.rated if column == "thumbs_down" else r.posts)
        if pd.isna(value):
            bars.append(f'<div class="bar is-none" title="{when}: nothing rated"><b>–</b><i style="height:0"></i></div>')
        else:
            alert = " is-alert" if limit is not None and value > limit else ""
            bars.append(f'<div class="bar{alert}" title="{when}: {value:.0%} of {n:,}">'
                        f'<b>{value:.0%}</b><i style="height:{value / top * 100:.1f}%"></i></div>')
        labels.append(f'<div>{when}<br><span class="num">{n:,}</span></div>')
    line = (f'<div class="limit" style="bottom:{limit / top * 100:.1f}%"><span>alert {limit:.0%}</span></div>'
            if limit is not None else "")
    gutter = " has-limit" if limit is not None else ""   # room at the right for the line's label
    return f'<div class="plot{gutter}">{"".join(bars)}{line}</div><div class="xs{gutter}">{"".join(labels)}</div>'


def quality_chart(logs: pd.DataFrame) -> str:
    """Quality over time: share sent to review and share rated wrong, per day (per hour on day one)."""
    table, freq = monitor.quality_by_period(logs)
    if table.empty:
        return mon_empty("Quality over time", "Starts with the first scored post.")
    fmt, unit = ("%H:00", "per hour") if freq == "h" else ("%d %b", "per day")
    # Each chart gets its own scale: they are different quantities, and on a shared 0-100% scale
    # a review share of a few percent would be a flat line. Rated wrong always shows its alert line.
    def top(column, floor):
        highest = table[column].max(skipna=True)
        return min(1.0, max(0.0 if pd.isna(highest) else float(highest), floor) * 1.25)
    review = _bars(table, "review", top("review", 0.10), fmt)
    wrong = _bars(table, "thumbs_down", top("thumbs_down", monitor.THUMBS_DOWN_ALERT), fmt, monitor.THUMBS_DOWN_ALERT)
    posts, rated = int(table["posts"].sum()), int(table["rated"].sum())
    return wrap(f'<div class="card mon"><h3>Quality over time<small>{unit}</small></h3><div class="multi">'
                f'<div><h4>Sent to review<small>of {posts:,} posts</small></h4>{review}</div>'
                f'<div><h4>Rated wrong<small>of {rated:,} rated</small></h4>{wrong}</div></div></div>')


def drift_chart(drift_table: pd.DataFrame | None, n_live: int) -> str:
    """PSI of each feature against the reference set, against one dashed alert line."""
    if drift_table is None:
        return mon_empty("Drift check is off", "Run <code>uv run python main.py reference</code> and commit "
                                               "<code>monitoring/reference_features.csv</code>.")
    if n_live < monitor.MIN_WINDOW or drift_table.empty:
        return mon_empty("Drift check is waiting", f"It starts after {monitor.MIN_WINDOW} posts; "
                                                   f"{n_live} so far.")
    table = drift_table.assign(psi=drift_table["psi"].fillna(0)).sort_values(["alert", "psi"], ascending=False)
    limit = float(table["threshold"].max())
    top = max(float(table["psi"].max()), limit) * 1.15
    rows = []
    for i, r in enumerate(table.itertuples()):
        name = FEATURES.get(r.feature, r.feature)
        color = "var(--crit)" if r.alert else "var(--blue)"
        tag = f'<span>alert {limit:.2f}</span>' if i == 0 else ""
        rows.append(
            f'<div class="mname">{escape(name)}</div>'
            f'<div class="track" title="{escape(name)}: PSI {r.psi:.2f}, alert above {r.threshold:.2f}">'
            f'<div class="fill" style="width:{min(r.psi / top, 1) * 100:.1f}%;background:{color}"></div>'
            f'<div class="line" style="left:{limit / top * 100:.1f}%">{tag}</div></div>'
            f'<div class="mval">{r.psi:.2f}</div>'
            f'<div class="word">{"Shifted" if r.alert else ""}</div>')
    return wrap(f'<div class="card mon"><h3>Inputs vs. reference set<small>PSI, last {n_live} posts</small></h3>'
                f'<div class="psi" style="margin-top:26px">{"".join(rows)}</div></div>')


def bandit_view(learner: "bandit.Bandit") -> str:
    """Each threshold setting: how likely the bandit is to play it next."""
    summary = learner.summary()
    if summary.empty:
        return mon_empty("The bandit has no settings", "Run <code>uv run python train.py</code>.")
    model = learner.model()
    rows = []
    for _, r in summary.iterrows():
        name = ARMS.get(r["arm"], r["arm"])
        share, played = float(r["P(picked next)"]), int(r["posts played"])
        rows.append(
            f'<div class="mname">{escape(name)}<small>warn {r["t_low"]:.2f}, hide {r["t_high"]:.2f}</small></div>'
            f'<div class="track" title="{escape(name)}: picked next with probability {share:.0%}, played on {played:,} posts">'
            f'<div class="fill" style="width:{share * 100:.1f}%"></div></div>'
            f'<div class="mval">{share:.0%}</div>')
    hide = learner.hide_share()
    foot = f'Learned from {model["labels"]:,} answer{"" if model["labels"] == 1 else "s"}.'
    if hide is not None:
        foot += f' Hidden lately: {hide:.0%}, capped at {bandit.MAX_HIDE_SHARE:.0%}.'
    return wrap(f'<div class="card mon"><h3>Threshold the bandit picks next</h3>'
                f'<div class="bandit">{"".join(rows)}</div><div class="foot">{escape(foot)}</div></div>')
