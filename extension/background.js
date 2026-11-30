// Talks to the scoring server: the local one (server.py) or the Hugging Face Space (app.py).
// The content script can't call either itself from an https://x.com page, so every request
// goes through here. Which server: the popup's setting (chrome.storage "server").
const LOCAL_SERVER = "http://127.0.0.1:8765";
const MAX_IMAGES = 4;
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;

async function serverUrl() {
  const { server } = await chrome.storage.local.get({ server: LOCAL_SERVER });
  return (server || LOCAL_SERVER).trim().replace(/\/+$/, "");
}

const isLocal = (url) => /^http:\/\/(127\.0\.0\.1|localhost)(:|\/|$)/.test(url);

// Local server: one plain JSON route per path.
async function callLocal(base, path, body) {
  const response = await fetch(base + path, {
    method: body ? "POST" : "GET",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

// The Space: the same routes as Gradio API endpoints (ext_score, ext_topic...), called in two steps.
async function callSpace(base, path, body) {
  const name = "ext_" + path.replace(/^\//, "");
  const start = await fetch(`${base}/gradio_api/call/${name}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data: body ? [body] : [] }),
  });
  if (!start.ok) throw new Error(`${path}: HTTP ${start.status}`);
  const { event_id: eventId } = await start.json();
  const stream = await fetch(`${base}/gradio_api/call/${name}/${eventId}`);
  const events = await stream.text(); // server-sent events, closed once the answer is complete
  const match = events.match(/event: (complete|error)\r?\ndata: (.*)/);
  if (!match || match[1] === "error") throw new Error(`${path}: ${match ? match[2] : "no answer"}`);
  const result = JSON.parse(match[2])[0];
  if (result && result.error) throw new Error(`${path}: ${result.error}`);
  return result;
}

async function call(path, body) {
  const base = await serverUrl();
  return isLocal(base) ? callLocal(base, path, body) : callSpace(base, path, body);
}

// Images: the browser sends the pictures it is already showing, so the server never fetches
// from X. Only X's image CDN, at the "medium" size (about what the probes were trained on).
function mediumUrl(url) {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== "https:" || parsed.hostname !== "pbs.twimg.com") return null;
    if (parsed.searchParams.has("name")) parsed.searchParams.set("name", "medium");
    return parsed.toString();
  } catch {
    return null;
  }
}

function toBase64(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

async function imageData(urls) {
  const safe = (urls || []).map(mediumUrl).filter(Boolean).slice(0, MAX_IMAGES);
  const loaded = await Promise.all(safe.map(async (url) => {
    try {
      const response = await fetch(url);
      if (!response.ok) return null;
      const bytes = new Uint8Array(await response.arrayBuffer());
      return bytes.length <= MAX_IMAGE_BYTES ? toBase64(bytes) : null;
    } catch {
      return null; // a missing image should not block the post's text score
    }
  }));
  return loaded.filter(Boolean);
}

async function scorePost(post) {
  const [images, posters] = await Promise.all([imageData(post.images), imageData(post.posters)]);
  const body = { posts: [{ id: post.id, text: post.text, images_data: images, posters_data: posters }] };
  return (await call("/score", body)).results[post.id];
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  let work;
  if (message.type === "score") {
    work = scorePost(message.post);
  } else if (message.type === "feedback") {
    work = call("/feedback", { request_id: message.requestId, label: message.label, source: message.source });
  } else if (message.type === "factcheck") {
    work = call("/factcheck", { request_id: message.requestId });
  } else if (message.type === "topic") {
    work = call("/topic", { request_id: message.requestId });
  } else if (message.type === "event") {
    work = call("/event", { request_id: message.requestId, kind: message.kind });
  } else if (message.type === "health") {
    work = call("/health");
  } else if (message.type === "policy") {
    work = call("/policy");
  } else {
    return false;
  }
  work
    .then((result) => sendResponse({ ok: true, result }))
    .catch((error) => sendResponse({ ok: false, error: String(error) }));
  return true; // keeps sendResponse alive for the async answer
});

// After an install or a reload, the copies of content.js already running in open
// x.com tabs are cut off from the extension. Inject a fresh copy so those tabs
// keep working without a manual page reload.
chrome.runtime.onInstalled.addListener(async () => {
  const tabs = await chrome.tabs.query({ url: ["https://x.com/*", "https://twitter.com/*"] });
  for (const tab of tabs) {
    try {
      await chrome.scripting.insertCSS({ target: { tabId: tab.id }, files: ["content.css"] });
      await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content.js"] });
    } catch (error) {
      console.warn(`Slop Mop: could not refresh tab ${tab.id}: ${error}`);
    }
  }
});
