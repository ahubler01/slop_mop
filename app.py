"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your Space, with one input from
eval/cases.csv (text, or a file path).

The browser extension uses the same Space: the routes of server.py are exposed as
Gradio API endpoints named ext_<route> (see "Extension API" below).
"""

try:  # ZeroGPU hardware (deploy.py's default): `spaces` has to be imported before torch
    import spaces
except ImportError:  # locally, or on CPU hardware
    spaces = None

import time

import gradio as gr

import bandit
import dashboard
import env
import logbook
import monitor
import pipeline
import server
import topic

if spaces is not None:
    @spaces.GPU(duration=5)
    def gpu_available() -> bool:
        """Declared for the ZeroGPU runtime, never called by the app. Slop Mop runs CLIP on the
        CPU (about 0.1 s a post once loaded), so it never spends the daily GPU quota."""
        import torch
        return torch.cuda.is_available()

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Slop Mop"
SUBTITLE = "Warns you before you see an unchecked claim or a disturbing image on X."


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    policy = bandit.shared().choose() | {"spot_check": False}   # the RL layer picks this request's thresholds
    result = pipeline.run(raw_input, policy)
    display = result.pop("display")   # never logged: a topic can contain a name
    record = logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})
    if record["outputs"]["fusion"]["decision"] != "show":
        found = topic.topic(pipeline.read_input(raw_input)[0], display["clip_topic"])
        display["topic"] = found["topic"]
        logbook.log_event(record["id"], "topic", source=found["source"], tokens=found["tokens"],
                          cost_eur=found["cost_eur"], latency_s=found["latency_s"])
    record = record | {"display": display}
    fused = record["outputs"]["fusion"]
    bandit.shared().record(record["id"], policy["arm"], fused["decision"], fused["p_claim"])
    return record


# --- App tab -----------------------------------------------------------------

def disturbing_threshold() -> float | None:
    return pipeline.models()["settings"].get("t_disturbing")


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Give me an input first.")
    record = serve(raw_input)
    return dashboard.verdict_card(record, disturbing_threshold()), record["id"]


def on_post(text, image_path):
    """The App tab's form: text and an optional image, joined into the pipeline's one-string input."""
    if not (text or "").strip() and not image_path:
        raise gr.Error("Paste a post's text, add its image, or both.")
    return on_run(f"{text or ''}\nimage: {image_path}" if image_path else text)


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Score a post first.")
        return
    learned = bandit.shared().add_feedback(request_id, value=value, source="app")
    extra = {k: v for k, v in (learned or {}).items() if k != "value"}
    logbook.log_feedback(request_id, value, **extra)
    gr.Info("Thanks. The bandit learned from it." if learned and learned["label"] != "none"
            else "Thanks. A rating on a warning is logged but not learned from.")


# --- Extension API ---------------------------------------------------------------
# The extension calls these through Gradio's own API, which every Space supports:
#   POST /gradio_api/call/ext_score {"data": [{"posts": [...]}]}  ->  {"event_id": ...}
#   GET  /gradio_api/call/ext_score/<event_id>                     ->  "event: complete\ndata: [{...}]"
# Each one runs the same function as the local server's route (server.py).

def extension_post(route):
    def call(body: dict) -> dict:
        try:
            return server.to_json(route(body or {}))
        except Exception as error:  # noqa: BLE001 - the extension shows the post as is
            return {"error": str(error)}
    return call


def extension_get(route):
    def call() -> dict:
        return server.to_json(route())
    return call


# --- Monitoring tab ----------------------------------------------------------

def on_refresh():
    logs, events = logbook.load(), logbook.load_events()
    reference = monitor.load_reference()
    n_live = len(logs.tail(monitor.WINDOW))
    drift_table = (monitor.drift(reference, monitor.live_features(logs)) if reference is not None and n_live else None)
    if reference is not None and drift_table is None:
        drift_table = monitor.drift(reference, reference.head(0))
    return (dashboard.tiles(logs, events), dashboard.status_line(logs, drift_table),
            dashboard.decisions_chart(logs), dashboard.drift_chart(drift_table, n_live),
            dashboard.bandit_view(bandit.shared()))


THEME = gr.themes.Default(primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.stone,
                          font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])
CSS = dashboard.CSS + """
.gradio-container { width: 100% !important; max-width: 1080px !important; margin: 0 auto !important; }
#sm-header h1 { font-size: 26px; font-weight: 700; margin: 8px 0 0; }
#sm-header p { margin: 2px 0 8px; color: var(--body-text-color-subdued); }
footer { display: none !important; }
"""

with gr.Blocks(title=TITLE) as demo:
    gr.HTML(f'<div id="sm-header"><h1>{TITLE}</h1><p>{SUBTITLE}</p></div>')
    if missing := env.missing():
        gr.HTML(dashboard.wrap(dashboard.pill("Missing settings: " + ", ".join(missing), "var(--warn)")))

    with gr.Tab("Check a post"):
        request_id = gr.State("")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                post_text = gr.Textbox(label="Post text", lines=5, placeholder="Paste the text of a post on X")
                post_image = gr.Image(label="Image (optional)", type="filepath", height=200, sources=["upload", "clipboard"])
                run_button = gr.Button("Check", variant="primary")
            with gr.Column(scale=6):
                card = gr.HTML(dashboard.placeholder_card())
                with gr.Row():
                    up = gr.Button("Right call", size="sm", variant="secondary")
                    down = gr.Button("Wrong call", size="sm", variant="secondary")
        # check.py and the Space API call /run with one string (see pipeline.read_input).
        raw_input = gr.Textbox(visible=False)
        api_button = gr.Button(visible=False)
        run_button.click(on_post, [post_text, post_image], [card, request_id], api_name=False)
        api_button.click(on_run, raw_input, [card, request_id], api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        with gr.Row():
            status = gr.HTML()
            refresh = gr.Button("Refresh", size="sm", variant="secondary", scale=0, min_width=100)
        kpis = gr.HTML()
        decisions = gr.HTML()
        with gr.Row(equal_height=False):
            drift = gr.HTML()
            policy = gr.HTML()
        outputs = [kpis, status, decisions, drift, policy]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)

    # The fact-check and topic routes wait for Gemini, so they get more parallel slots than scoring.
    for path, route in server.POST_ROUTES.items():
        gr.api(extension_post(route), api_name="ext_" + path.strip("/"), api_visibility="undocumented",
               concurrency_limit=2 if path == "/score" else 8)
    for path, route in server.GET_ROUTES.items():
        gr.api(extension_get(route), api_name="ext_" + path.strip("/"), api_visibility="undocumented")


if __name__ == "__main__":
    print("Loading models (CLIP + probes)...")
    pipeline.fusion("warm-up", pipeline.vision([]))   # loads CLIP now, not on the first post; not logged
    demo.launch(theme=THEME, css=CSS)
