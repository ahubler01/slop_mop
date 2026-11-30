"""
Local scoring server for the Slop Mop browser extension (extension/).

    uv run python server.py          # listens on http://127.0.0.1:8765

The extension sends the posts it sees on x.com; this server downloads their
images from X's image CDN, runs pipeline.score_post on each post, logs it like
the Gradio app does (a hash, never the text), and answers show / blur / hide.

    GET  /health                      -> {"ok": true}
    GET  /policy                      -> the bandit's arms, what it has learned, the guardrail
    POST /score     {"posts": [{"id", "text", "images": [url, ...], "posters": [url, ...]}]}   posters: video thumbnails
                    -> {"results": {post_id: {"decision", "p_claim", "reasons", "request_id", "arm", "ask", ...}}}
    POST /factcheck {"request_id"}   -> the agent's verdict for a hidden post (started in the background
                                        when the post was scored; waits for it, at most FACTCHECK_WAIT_S)
    POST /topic     {"request_id"}   -> {"topic": "Doping in pro cycling" | null}, for a warned or hidden post
    POST /feedback  {"request_id", "label", "source"}   label: "slop" | "wanted" | "none" (taken back)
                                                        source: "after-reveal" | "spot-check" | "mop-this"
    POST /event     {"request_id", "kind"}              kind: "reveal" | "dismiss"

Each post's thresholds come from the bandit (bandit.py). Clicking Show is only
an event; the label is the answer to the question asked after it.

Only 127.0.0.1 is bound, so nothing outside this machine can reach it.
"""

import base64
import io
import json
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import bandit
import env
import factcheck
import logbook
import pipeline
import topic

HOST, PORT = "127.0.0.1", 8765
IMAGE_HOST = "pbs.twimg.com"      # X's image CDN: the only host we download from
MAX_IMAGES_PER_POST = 4
MAX_IMAGE_BYTES = 8 * 1024 * 1024
CACHE_SIZE = 5000                 # post id -> result, so scrolling back costs nothing

_model_lock = threading.Lock()    # one post through CLIP at a time
_cache: OrderedDict[str, dict] = OrderedDict()
_cache_lock = threading.Lock()
_downloads = ThreadPoolExecutor(max_workers=8)
_checks = ThreadPoolExecutor(max_workers=2)       # the fact-check agent, off the scoring path
_pending: dict = {}                               # request id -> Future of the agent's verdict
FACTCHECK_WAIT_S = 15                             # per call; the extension asks again while it is pending
_topic_pool = ThreadPoolExecutor(max_workers=4)   # the post's topic for the warning bar
_topics: dict = {}                                # request id -> Future of the topic (str or None)
TOPIC_WAIT_S = 10


def start_factcheck(request_id: str, text: str):
    """Run the agent in the background; log its verdict (never the text) when it lands."""
    def work():
        verdict = factcheck.check(text)
        logbook.log_event(request_id, "factcheck", verdict=verdict["verdict"], tokens=verdict["tokens"],
                          cost_eur=verdict["cost_eur"], latency_s=verdict["latency_s"], model=verdict["model"])
        return verdict
    _pending[request_id] = _checks.submit(work)


def start_topic(request_id: str, text: str, clip_topic: str | None):
    """Name the post's topic in the background (Gemini, else CLIP's). Logged without the topic itself."""
    def work():
        found = topic.topic(text, clip_topic)
        logbook.log_event(request_id, "topic", source=found["source"], tokens=found["tokens"],
                          cost_eur=found["cost_eur"], latency_s=found["latency_s"])
        return found["topic"]
    _topics[request_id] = _topic_pool.submit(work)


def image_url(url: str) -> str | None:
    """X's CDN URL at the 'medium' size (about 1200 px, close to what the probe was trained on), or None if not X's CDN."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.hostname != IMAGE_HOST:
        return None
    query = dict(urllib.parse.parse_qsl(parts.query))
    if "name" in query:
        query["name"] = "medium"
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def download(url: str) -> io.BytesIO | None:
    safe = image_url(url)
    if safe is None:
        return None
    try:
        request = urllib.request.Request(safe, headers={"User-Agent": "slop-mop-local/1.0"})
        with urllib.request.urlopen(request, timeout=8) as response:
            data = response.read(MAX_IMAGE_BYTES + 1)
        return io.BytesIO(data) if len(data) <= MAX_IMAGE_BYTES else None
    except Exception as error:  # a missing image should not block the post's text score
        print(f"image download failed: {error}")
        return None


def decode(data) -> io.BytesIO | None:
    """One image sent by the extension as base64, or None if it is not one (or too big)."""
    try:
        raw = base64.b64decode(str(data).split(",", 1)[-1], validate=True)
    except (ValueError, TypeError):
        return None
    return io.BytesIO(raw) if 0 < len(raw) <= MAX_IMAGE_BYTES else None


def score(post: dict) -> dict:
    post_id = str(post.get("id") or "")
    with _cache_lock:
        if post_id and post_id in _cache:
            _cache.move_to_end(post_id)
            return _cache[post_id]

    started = time.perf_counter()
    def fetch(key):
        # The extension sends the bytes it already has ("<key>_data", base64): on the Space, the
        # server never fetches anything from X. URLs remain for older copies of the extension.
        if isinstance(post.get(f"{key}_data"), list):
            return [image for image in map(decode, post[f"{key}_data"][:MAX_IMAGES_PER_POST]) if image is not None]
        urls = [u for u in post.get(key, []) if isinstance(u, str)][:MAX_IMAGES_PER_POST]
        return [image for image in _downloads.map(download, urls) if image is not None]

    images, posters = fetch("images"), fetch("posters")
    text = str(post.get("text") or "")
    learner = bandit.shared()
    policy = learner.choose() | {"spot_check": learner.spot_check()}
    with _model_lock:
        record = pipeline.score_post(text, images, policy, posters=posters)
    display = record.pop("display")
    record = logbook.log_request(record | {"latency_s": round(time.perf_counter() - started, 3), "source": "x-extension"})
    fused, vision = record["outputs"]["fusion"], record["outputs"]["vision"]
    learner.record(record["id"], policy["arm"], fused["decision"], fused["p_claim"], policy["spot_check"])
    if record["review"] and not fused["disturbing"]:
        start_factcheck(record["id"], text)
    if fused["decision"] != "show":
        start_topic(record["id"], text, display["clip_topic"])

    result = {
        "request_id": record["id"],
        "decision": fused["decision"],
        "p_claim": fused["p_claim"],
        "reasons": fused["reasons"],
        "disturbing": fused["disturbing"],
        "factcheck": record["id"] in _pending,
        "topic": record["id"] in _topics,     # ask /topic for it: Gemini takes about a second
        "text_claim_score": fused["text_claim_score"],
        "image_claim_score": vision["image_claim_score"],
        "disturbing_score": vision["disturbing_score"],
        "latency_s": record["latency_s"],
        "arm": policy["arm"],
        "ask": policy["spot_check"],
    }
    if post_id:
        with _cache_lock:
            _cache[post_id] = result
            while len(_cache) > CACHE_SIZE:
                _cache.popitem(last=False)
    return result


# --- The routes, as plain functions: this local server and the Space (app.py) share them ---

def api_score(body: dict) -> dict:
    posts = body.get("posts", [])[:50]
    return {"results": {str(p.get("id")): score(p) for p in posts}}


def api_feedback(body: dict) -> dict:
    request_id, label = str(body["request_id"]), body.get("label")
    if label not in ("slop", "wanted", "none"):
        raise ValueError('label must be "slop", "wanted" or "none"')
    learned = bandit.shared().add_feedback(request_id, label=label, source=str(body.get("source") or "other"))
    if learned is None:
        raise ValueError(f"unknown request {request_id}")
    logbook.log_feedback(request_id, learned.pop("value"), **learned)
    return {"ok": True}


def api_factcheck(body: dict) -> dict:
    future = _pending.get(str(body["request_id"]))
    if future is None:
        return {"verdict": "not_checked", "explanation": "This post was not sent to the fact-check."}
    try:
        verdict = future.result(timeout=FACTCHECK_WAIT_S)
    except TimeoutError:
        return {"verdict": "pending", "explanation": "Still checking: try again in a moment."}
    return {k: verdict[k] for k in ["verdict", "explanation", "sources", "confidence"]}


def api_topic(body: dict) -> dict:
    future = _topics.get(str(body["request_id"]))
    if future is None:
        return {"topic": None}
    try:
        return {"topic": future.result(timeout=TOPIC_WAIT_S)}
    except TimeoutError:
        return {"topic": None}


def api_event(body: dict) -> dict:
    kind = str(body.get("kind"))
    if kind not in ("reveal", "dismiss"):
        raise ValueError('kind must be "reveal" or "dismiss"')
    logbook.log_event(str(body["request_id"]), kind)
    return {"ok": True}


GET_ROUTES = {"/health": lambda: {"ok": True}, "/policy": lambda: bandit.shared().status()}
POST_ROUTES = {"/score": api_score, "/feedback": api_feedback, "/factcheck": api_factcheck,
               "/topic": api_topic, "/event": api_event}


def to_json(value) -> dict:
    """Plain JSON types only (the bandit's status holds numpy numbers)."""
    return json.loads(json.dumps(value, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(to_json(body)).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        route = GET_ROUTES.get(self.path)
        self._send(200, route()) if route else self._send(404, {"error": "not found"})

    def do_POST(self):
        route = POST_ROUTES.get(self.path)
        if route is None:
            return self._send(404, {"error": "not found"})
        try:
            self._send(200, route(self._body()))
        except Exception as error:
            print(f"error on {self.path}: {error!r}")
            self._send(400, {"error": str(error)})

    def log_message(self, fmt, *args):  # quieter than the default one-line-per-request
        if not str(args[1] if len(args) > 1 else "").startswith("2"):
            super().log_message(fmt, *args)


def main() -> None:
    env.load_env()
    print(logbook.start())
    print("Loading models (CLIP + probes)...")
    pipeline.models()
    pipeline.fusion("warm-up", pipeline.vision([]))   # loads CLIP now, not on the first post; not logged
    status = bandit.shared().status()                 # rebuilt from the logs
    print(f"Bandit: {status['posts_seen']} posts and {status['labels']} answers replayed from the logs.")
    print(f"Slop Mop server ready on http://{HOST}:{PORT}. Load extension/ in Chrome and open x.com.")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
