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
    """The App tab's form: text and an optional image, joined into the pipeline's one-string input.
    Also shows the Right call / Wrong call buttons, which only make sense once there is a verdict."""
    if not (text or "").strip() and not image_path:
        raise gr.Error("Paste a post's text, add its image, or both.")
    card, request_id = on_run(f"{text or ''}\nimage: {image_path}" if image_path else text)
    return card, request_id, gr.update(visible=True), gr.update(value="", visible=False)


def on_feedback(request_id, value):
    """Log the answer, then swap the two buttons for what was logged and whether the bandit learned."""
    if not request_id:
        gr.Warning("Score a post first.")
        return gr.update(), gr.update()
    learned = bandit.shared().add_feedback(request_id, value=value, source="app")
    extra = {k: v for k, v in (learned or {}).items() if k != "value"}
    logbook.log_feedback(request_id, value, **extra)
    what = "right call" if value > 0 else "wrong call"
    learnt = learned and learned["label"] != "none"
    return gr.update(visible=False), gr.update(value=dashboard.feedback_note(what, bool(learnt)), visible=True)


def busy():
    return gr.update(value="Checking…", interactive=False)


def ready():
    return gr.update(value="Check", interactive=True)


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
            dashboard.quality_chart(logs), dashboard.drift_chart(drift_table, n_live),
            dashboard.bandit_view(bandit.shared()))


# One look for Gradio's blocks and our HTML cards: white panels floating on a warm canvas, one radius,
# one hairline, one soft shadow; text and accent tokens dark enough for AA contrast.
PANEL_SHADOW = "0 1px 2px rgba(30,28,24,.04), 0 6px 20px rgba(30,28,24,.05)"
THEME = gr.themes.Default(primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.stone,
                          font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]).set(
    body_background_fill="#f6f5f2", body_background_fill_dark="#0f0e0d",
    body_text_color_subdued="#6c6b66", body_text_color_subdued_dark="#a8a79f",
    block_background_fill="#ffffff", block_background_fill_dark="#1a1a19",
    block_border_color="#e6e5e1", block_border_color_dark="#33332f",
    block_radius="12px", block_shadow=PANEL_SHADOW, block_shadow_dark="none",
    block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
    block_label_border_width="0px", block_label_shadow="none", block_label_text_weight="600",
    block_label_text_color="#52514e", block_label_text_color_dark="#c3c2b7",
    block_title_text_color="#52514e", block_title_text_color_dark="#c3c2b7", block_title_text_weight="600",
    input_background_fill="#ffffff", input_background_fill_dark="#141413",
    input_border_color="#e1e0db", input_border_color_dark="#3a3935",
    color_accent="#1f6cc8",
    button_primary_background_fill="#1f6cc8", button_primary_background_fill_dark="#1f6cc8",
    button_primary_background_fill_hover="#185aa8", button_primary_background_fill_hover_dark="#185aa8",
    button_primary_border_color="#1f6cc8", button_primary_border_color_dark="#1f6cc8",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    button_primary_shadow="0 1px 2px rgba(16,40,80,.22), 0 2px 8px rgba(31,108,200,.18)",
)

CSS = dashboard.CSS + """
.gradio-container { width: 100% !important; max-width: 1080px !important; margin: 0 auto !important; }
#sm-header h1 { font-size: 26px; font-weight: 700; margin: 8px 0 0; }
#sm-header p { margin: 2px 0 8px; color: var(--body-text-color-subdued); }
footer { display: none !important; }
#sm-image { border-style: dashed !important; }
#sm-image .prompt p { white-space: pre-line !important; overflow: visible !important; text-overflow: clip !important;
                      text-align: center; font-size: 13px; line-height: 1.6; color: var(--body-text-color-subdued); }
#sm-image .prompt { display: flex !important; flex-direction: column !important; align-items: center !important; }
#sm-image .prompt h1, #sm-image .prompt h2 { font-size: 15px !important; font-weight: 600 !important; margin: 0 0 2px !important; color: var(--body-text-color) !important; }
#sm-feedback { gap: 8px; margin-top: 4px; }
/* The text field is the panel: no second card around it (Gradio wraps inputs in a .form). */
.form:has(#sm-text), #sm-text { background: transparent !important; border: 0 !important; box-shadow: none !important; padding: 0 !important; }
#sm-image { box-shadow: none !important; }
/* Gradio pads every HTML block; without it the cards line up with the inputs and the tabs. */
.gradio-container .html-container { padding: 0 !important; }
.dark { --color-accent: #5598e7; }   /* the theme has no dark accent token; AA on the dark canvas */
/* Animate colour and shadow only, never layout (Gradio's default is transition: all). */
.gradio-container button, .gradio-container .html-container, .gradio-container .eta-bar {
  transition-property: color, background-color, border-color, box-shadow, opacity !important; }
"""

with gr.Blocks(title=TITLE) as demo:
    gr.HTML(f'<div id="sm-header"><h1>{TITLE}</h1><p>{SUBTITLE}</p></div>')
    if missing := env.missing():
        gr.HTML(dashboard.wrap(dashboard.pill("Missing settings: " + ", ".join(missing), "var(--warn)")))

    with gr.Tab("Check a post"):
        request_id = gr.State("")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                post_text = gr.Textbox(label="Post text", lines=5, placeholder="Paste the text of a post on X", elem_id="sm-text")
                post_image = gr.Image(label="Image", type="filepath", height=150, sources=["upload", "clipboard"],
                                      elem_id="sm-image", placeholder=dashboard.UPLOAD_PLACEHOLDER)
                run_button = gr.Button("Check", variant="primary")
            with gr.Column(scale=6):
                card = gr.HTML(dashboard.placeholder_card())
                with gr.Row(visible=False, elem_id="sm-feedback") as feedback_row:
                    up = gr.Button("Right call", size="sm", variant="secondary", scale=0, min_width=110)
                    down = gr.Button("Wrong call", size="sm", variant="secondary", scale=0, min_width=110)
                feedback_done = gr.HTML(visible=False)
        # check.py and the Space API call /run with one string (see pipeline.read_input).
        raw_input = gr.Textbox(visible=False)
        api_button = gr.Button(visible=False)
        (run_button.click(busy, None, run_button, api_name=False, queue=False)
         .then(on_post, [post_text, post_image], [card, request_id, feedback_row, feedback_done], api_name=False)
         .then(ready, None, run_button, api_name=False, queue=False))
        api_button.click(on_run, raw_input, [card, request_id], api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, [feedback_row, feedback_done], api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, [feedback_row, feedback_done], api_name=False)

    with gr.Tab("Monitoring"):
        with gr.Row():
            status = gr.HTML()
            refresh = gr.Button("Refresh", size="sm", variant="secondary", scale=0, min_width=100)
        kpis = gr.HTML()
        quality = gr.HTML()
        with gr.Row(equal_height=False):
            with gr.Column(min_width=420):    # side by side on a laptop, stacked on a phone
                drift = gr.HTML()
            with gr.Column(min_width=420):
                policy = gr.HTML()
        outputs = [kpis, status, quality, drift, policy]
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
