# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Armand | ahubler01 | Product code and iterations |
| James | jhaunso | Evaluation |
| Samer | Kaib03 | Monitoring tab, App tab polish |
| Juan | JuanDiazBernardo1234 | Evaluation results in the report |
| Leopoldo | lsirolliieu2022 | Presentation |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-18 | Armand | Project idea and first summary (AI feed filter browser extension) |
| 2026-11-30 | Armand | First push of the product code |
| 2026-12-01 | Armand | Iterations on the code and report: warn-every-post baseline and bootstrap intervals in `train.py`, report and slide fixes |
| 2026-11-30 | James | Evaluation: 32 cases, drift reference and shifted sets, fact-check labels, LLM judge, alert thresholds |
| 2026-12-01 | Leopoldo | Presentation slides (built with Claude) |
| 2026-12-01 | Juan | Checked the report and updated it with the evaluation and drift results |
| 2026-11-30 | Samer | Redesigned the Monitoring tab (`dashboard.py`, `app.py`, `monitor.quality_by_period`): one alert status line, a figures strip, a per-day quality chart (share sent to review and share rated wrong, with the 40% alert line) and a drift chart (PSI per feature against the reference set, with the alert threshold as a dashed line); works in light, dark and on phones. Measured the template drift rule's false-alarm rate by reference-set size (about 42% with 40 reference posts, about 2% with 200). |
| 2026-11-30 | Samer | Polished the "Check a post" tab: a compact image drop area in the app's own words, a "Checking…" state on the button, Right call / Wrong call shown only after a verdict and replaced by what was logged (and whether the bandit learned from it), and a tidier verdict card (reasons as separate tags, no repeated label, "Claim score" / "Disturbing score" meters). |
| 2026-11-30 | Samer | Final design pass on both tabs: one Gradio theme so inputs and cards share the same white panels on a warm background (one radius, border and shadow), cards aligned with the inputs, AA text contrast (subtitle, labels, button, selected tab), no box around the text field, leaner figures, separate scales for the two quality charts, and "Under the warning line" on shown posts so the headline matches the bandit's threshold. |
| 2026-12-01 | Samer | Fixed `pipeline.read_input` crashing with "File name too long" on long posts that have an image line, which broke `main.py drift-demo` and `check.py`; the drift demo now passes (quiet on the 16 normal inputs, alert on the 12 shifted ones). |
