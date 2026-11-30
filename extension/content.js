// Slop Mop content script: finds each post on x.com as it appears, asks the
// local server for show / blur / hide, and applies it.
//
// X changes its markup from time to time. Every selector we depend on is here.
(() => {
const SEL = {
  post: 'article[data-testid="tweet"]',
  text: '[data-testid="tweetText"]',
  photo: '[data-testid="tweetPhoto"]',
  photoImg: '[data-testid="tweetPhoto"] img',
  videoPoster: "video[poster]",
  permalinkTime: 'a[href*="/status/"] time',
};
const PENDING_TIMEOUT_MS = 8000; // if the server hasn't answered by then, show the post as is
const IMAGE_WAIT_RETRIES = 6; // photos load lazily: wait up to 6 x 250 ms for their URLs

const results = new Map(); // post id -> server result (X re-creates articles while you scroll)
const stats = { scored: 0, show: 0, blur: 0, hide: 0, labels: 0, errors: 0 };

// What the user did, per post id, so it survives X re-creating the article while you scroll.
// Clicking Show is NOT a label (people open posts out of curiosity): it only opens the post
// and asks the question. The answer to the question is the label the bandit learns from.
const revealed = new Set();   // posts opened with Show
const answers = new Map();    // post id -> "slop" | "wanted"
const dismissed = new Set();  // posts whose question was closed
const mopped = new Set();     // shown posts the user hid with "Mop this"
let enabled = true;
let serverDown = false;

// --- Surviving an extension reload ---------------------------------------------
// Reloading the extension cuts this script off from it ("Extension context
// invalidated") while it keeps running in the page. background.js then injects
// a fresh copy. Each copy stamps itself as the page's owner; a cut-off copy stops,
// and only cleans up if no newer copy has taken over.
const INSTANCE = Math.random().toString(36).slice(2);
document.documentElement.dataset.slopmopOwner = INSTANCE;
let stopped = false;
let observer = null;

function alive() {
  if (stopped) return false;
  let ok = false;
  try {
    ok = Boolean(chrome.runtime?.id);
  } catch {}
  if (!ok) shutdown();
  return ok;
}

function shutdown() {
  if (stopped) return;
  stopped = true;
  observer?.disconnect();
  if (document.documentElement.dataset.slopmopOwner !== INSTANCE) return; // a newer copy is in charge
  for (const article of document.querySelectorAll(SEL.post)) {
    clearDecoration(article);
    delete article.dataset.slopmop;
  }
}

function send(message, callback) {
  if (!alive()) return;
  try {
    chrome.runtime.sendMessage(message, (response) => {
      if (stopped) return;
      callback?.(response, chrome.runtime.lastError);
    });
  } catch {
    shutdown();
  }
}

// --- Reading a post ---------------------------------------------------------

function textOf(element) {
  // innerText drops emoji, which X renders as <img alt="😂">; the model counts emoji.
  let out = "";
  const walk = (node) => {
    if (node.nodeType === Node.TEXT_NODE) out += node.textContent;
    else if (node.nodeName === "IMG") out += node.alt || "";
    else if (node.nodeName === "BR") out += "\n";
    else node.childNodes.forEach(walk);
  };
  walk(element);
  return out;
}

function postId(article) {
  const href = article.querySelector(SEL.permalinkTime)?.closest("a")?.getAttribute("href") || "";
  const match = href.match(/\/status\/(\d+)/);
  if (match) return match[1];
  // Ads have no permalink: fall back to a hash of the text.
  const text = [...article.querySelectorAll(SEL.text)].map(textOf).join("\n");
  let hash = 0;
  for (const ch of text) hash = (hash * 31 + ch.codePointAt(0)) | 0;
  return text ? `t${hash}` : null;
}

// Photos and video thumbnails go separately: a post with only thumbnails is a video post.
function imageUrls(article) {
  const photos = [...article.querySelectorAll(SEL.photoImg)]
    .map((img) => img.currentSrc || img.src)
    .filter((src) => src && src.includes("pbs.twimg.com/media/"));
  const posters = [...article.querySelectorAll(SEL.videoPoster)]
    .map((video) => video.getAttribute("poster"))
    .filter((src) => src && src.includes("pbs.twimg.com/"));
  return { photos: [...new Set(photos)], posters: [...new Set(posters)] };
}

function imagesStillLoading(article) {
  const photos = article.querySelectorAll(SEL.photo).length;
  return photos > 0 && article.querySelectorAll(SEL.photoImg).length < photos;
}

// --- Showing the decision ---------------------------------------------------
// State lives in data-slopmop-state, not in a class: X's React re-renders the
// article's class attribute and would wipe ours, but leaves unknown attributes alone.

const BADGES = { blur: "Warning", hide: "Hidden" };
const HEADLINES = { blur: "Claim worth checking", hide: "Hidden: being fact-checked" };
const DISTURBING_HEADLINE = "Possibly disturbing image";

// pipeline.REASONS sentences -> a few words each. Unknown reasons show as they come.
const SHORT_REASONS = {
  "it makes a factual claim worth checking": "Claim worth checking",
  "the image backs a claim (chart, screenshot, document)": "Image backs a claim",
  "the image may be disturbing": "Disturbing image",
  "it cites figures": "Cites figures",
  "lots of CAPITALS": "ALL CAPS",
  "many hashtags": "Hashtag spam",
};

const SVG_NS = "http://www.w3.org/2000/svg";
function mopIcon() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "slopmop-icon");
  svg.setAttribute("aria-hidden", "true");
  for (const d of [
    "M18.5 2.5 13 11",                                   // handle
    "M9 11h8l1.5 3h-11z",                                // head
    "M8.5 14 7.5 20.5M11 14l-.4 6.5M13 14v6.5M15 14l.4 6.5M17.5 14l1 6.5", // strands
  ]) {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

function setState(article, state) {
  if (state) article.dataset.slopmopState = state;
  else delete article.dataset.slopmopState;
}

function clearDecoration(article) {
  setState(article, null);
  for (const node of article.querySelectorAll(":scope > .slopmop-bar, :scope > .slopmop-mop")) node.remove();
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// The whole post is a link on X: keep clicks on our controls from opening it.
function onOwnClick(node, handler) {
  node.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (!stopped) handler(event);
  });
}

// --- The question: one label, the same two answers everywhere ---------------

// One label everywhere: did this post deserve a warning? ("slop" = yes, "wanted" = no)
const QUESTIONS = {
  hide: "Slop Mop hid this. Did it deserve a warning?",
  blur: "Slop Mop warned you about this. Was that right?",
  show: "Should Slop Mop have warned you about this?",
};
const CHOICES = [["slop", "Yes, warn me"], ["wanted", "No, not needed"]];
const THANKS = "Thanks, Slop Mop learns from this. You can still change it.";
// Spot-checks: a random ~3% of posts, whatever the decision, get the question unasked.
// Being asked doesn't depend on the answer, which makes these the unbiased labels.
const SPOT_CHECK_HEADLINES = {
  hide: "Slop Mop hid this. Take a look and tell us if a warning was right?",
  blur: "Slop Mop warned about this one. Take a look and tell us?",
};

function answer(id, result, label) {
  // The server has the last word on the source (it knows which posts were spot-checked).
  const source = mopped.has(id) ? "mop-this" : result.ask ? "spot-check" : revealed.has(id) ? "after-reveal" : "other";
  if (label === "none") answers.delete(id);
  else {
    if (!answers.has(id)) stats.labels++;
    answers.set(id, label);
  }
  send({ type: "feedback", requestId: result.request_id, label, source });
}

function buildQuestion(article, id, result) {
  const bar = el("div", "slopmop-bar slopmop-ask");
  const headline = el("div", "slopmop-headline");
  headline.append(mopIcon(), el("span", "", answers.has(id) ? THANKS : QUESTIONS[result.decision]));
  const choices = el("div", "slopmop-choices");
  for (const [label, text] of CHOICES) {
    const button = el("button", "slopmop-choice", text);
    button.dataset.label = label;
    button.setAttribute("aria-pressed", String(answers.get(id) === label));
    choices.append(button);
  }
  const close = el("button", "slopmop-close", "✕");
  close.title = close.ariaLabel = "Close this question";
  bar.append(headline, choices, close);

  onOwnClick(bar, (event) => {
    const choice = event.target.closest(".slopmop-choice");
    if (choice) {
      answer(id, result, choice.dataset.label);
    } else if (close.contains(event.target)) {
      if (!answers.has(id)) send({ type: "event", requestId: result.request_id, kind: "dismiss" });
      dismissed.add(id);
    } else return;
    apply(article, result);
  });
  return bar;
}

// --- One quiet line under the headline: what the post is about, and one detail ---
// The headline already says why (claim worth checking, disturbing image), so the line only
// adds the topic ("Doping in pro cycling", from Gemini, or a vaguer one from CLIP) and the
// most specific other reason ("cites figures", "may show weapons"). Never more than that.

const IMPLIED_BY_HEADLINE = new Set(["Claim worth checking", "Disturbing image"]);
const topics = new Map(); // request id -> topic (or null), so a re-render doesn't ask again

function detailOf(result) {
  const tags = (result.reasons || []).map((r) => SHORT_REASONS[r] || r).filter((t) => !IMPLIED_BY_HEADLINE.has(t));
  return tags.length ? tags[0].charAt(0).toLowerCase() + tags[0].slice(1) : null;
}

function buildAbout(result) {
  const line = el("div", "slopmop-about");
  const fill = (topic) => {
    line.textContent = "";
    const detail = detailOf(result);
    if (topic) line.append(el("span", "slopmop-topic", topic));
    if (topic && detail) line.append(el("span", "slopmop-sep", " · "));
    if (detail) line.append(el("span", "", topic ? detail : detail.charAt(0).toUpperCase() + detail.slice(1)));
    line.hidden = !topic && !detail;
  };
  if (topics.has(result.request_id)) {
    fill(topics.get(result.request_id));
  } else {
    fill(null);
    if (result.topic) {
      send({ type: "topic", requestId: result.request_id }, (response) => {
        const topic = response?.ok ? response.result.topic : null;
        topics.set(result.request_id, topic);
        if (line.isConnected) fill(topic);
      });
    }
  }
  return line;
}

// --- The fact-check (agent) on hidden posts -------------------------------------

const VERDICTS = {
  false: "Fact-check: false", misleading: "Fact-check: misleading", unverified: "Fact-check: unverified",
  supported: "Fact-check: supported", no_claim: "Fact-check: nothing to check", not_checked: "Fact-check unavailable",
};
const factchecks = new Map(); // request id -> verdict, so a re-render doesn't ask again

// The verdict has the last word on a hidden post: no source, no hide.
const VERDICT_DECISION = {
  false: "hide", misleading: "hide", unverified: "blur", not_checked: "blur", supported: "show", no_claim: "show",
};
const VERDICT_HEADLINES = { false: "Hidden: the fact-check found it false", misleading: "Hidden: the fact-check found it misleading" };

function withVerdict(result) {
  const v = factchecks.get(result.request_id);
  if (!v || !(v.verdict in VERDICT_DECISION)) return result;
  return { ...result, decision: VERDICT_DECISION[v.verdict], verdict: v };
}

function buildFactcheck(article, result) {
  const box = el("div", "slopmop-factcheck", "Checking with Google Search…");
  const show = (v) => {
    box.textContent = "";
    box.dataset.verdict = v.verdict;
    box.append(el("strong", "", VERDICTS[v.verdict] || "Fact-check"), el("span", "", v.explanation ? ` ${v.explanation}` : ""));
    for (const source of (v.sources || []).slice(0, 2)) {
      const link = el("a", "slopmop-source", source.title || "source");
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.addEventListener("click", (event) => event.stopPropagation());
      box.append(link);
    }
  };
  // A vague claim can take Gemini a minute of searching: ask again until the verdict lands.
  const ask = (attempt) => send({ type: "factcheck", requestId: result.request_id }, (response) => {
    const v = response?.ok ? response.result : { verdict: "not_checked", explanation: "" };
    if (v.verdict === "pending") {
      if (attempt < 8 && box.isConnected) setTimeout(() => ask(attempt + 1), 5000);
      return;
    }
    factchecks.set(result.request_id, v);
    show(v);
    // Re-draw the post with the verdict's decision (unhide what was cleared, warn what is unverified).
    const id = article.dataset.slopmop;
    if (box.isConnected && results.has(id)) apply(article, results.get(id));
  });
  const known = factchecks.get(result.request_id);
  if (known) show(known);
  else ask(0);
  return box;
}

// --- Hidden or blurred: the bar with the reasons and Show --------------------

function buildBar(article, id, result) {
  const bar = el("div", "slopmop-bar");

  const badge = el("div", "slopmop-badge");
  const meter = el("span", "slopmop-meter");
  meter.append(el("span", "slopmop-meter-fill"));
  // The badge shows the score behind THIS warning: the image's for a disturbing-image warning
  // (whatever the claim score), the claim's otherwise.
  const shown = result.disturbing && result.disturbing_score != null ? result.disturbing_score : result.p_claim;
  meter.firstChild.style.width = `${Math.round(shown * 100)}%`;
  badge.append(el("span", "slopmop-badge-label", BADGES[result.decision]),
               el("span", "slopmop-p", `${Math.round(shown * 100)}%`), meter);
  const score = (name, value) => (value != null ? `\n${name}: ${value.toFixed(2)}` : "");
  badge.title = `P(claim worth checking) = ${result.p_claim.toFixed(3)}`
    + score("Claim in text", result.text_claim_score) + score("Claim in image", result.image_claim_score)
    + score("Disturbing image", result.disturbing_score);

  const spotCheck = Boolean(result.ask);
  const headline = el("div", "slopmop-headline");
  const title = spotCheck ? SPOT_CHECK_HEADLINES[result.decision]
    : result.disturbing ? DISTURBING_HEADLINE
    : VERDICT_HEADLINES[result.verdict?.verdict] || (result.verdict ? "Unverified claim: check before you trust it" : HEADLINES[result.decision]);
  headline.append(mopIcon(), el("span", "", title));
  const text = el("div", "slopmop-text");
  text.append(headline, buildAbout(result));
  if (result.factcheck) text.append(buildFactcheck(article, result));

  const button = el("button", "slopmop-show", spotCheck ? "Take a look" : "Show");
  bar.append(badge, text, button);

  onOwnClick(bar, (event) => {
    if (!button.contains(event.target)) return;
    // Opening is curiosity, not a verdict: log it as an event, then ask.
    revealed.add(id);
    send({ type: "event", requestId: result.request_id, kind: "reveal" });
    apply(article, result);
  });
  return bar;
}

// --- Shown: "Mop this" for the slop Slop Mop missed -----------------------------

function buildMopButton(article, id, result) {
  const button = el("button", "slopmop-mop");
  button.append(mopIcon(), el("span", "", "Mop this"));
  button.title = "Hide this post for me";
  onOwnClick(button, () => {
    mopped.add(id);
    answer(id, result, "slop");
    apply(article, result);
  });
  return button;
}

function buildMoppedBar(article, id, result) {
  const bar = el("div", "slopmop-bar");
  const headline = el("div", "slopmop-headline");
  headline.append(mopIcon(), el("span", "", "Mopped by you"));
  const reasons = el("ul", "slopmop-reasons");
  reasons.append(el("li", "", "Hidden for you"));
  const text = el("div", "slopmop-text");
  text.append(headline, reasons);
  const undo = el("button", "slopmop-show", "Undo");
  bar.append(text, undo);
  onOwnClick(bar, (event) => {
    if (!undo.contains(event.target)) return;
    answer(id, result, "none");
    mopped.delete(id);
    apply(article, result);
  });
  return bar;
}

// --- Cleared by the fact-check: a thin strip with the verdict and its sources -----------

const checkedClosed = new Set();

function buildChecked(article, id, result) {
  const bar = el("div", "slopmop-bar slopmop-ask slopmop-checked");
  const headline = el("div", "slopmop-headline");
  headline.append(el("span", "slopmop-tick", "✓"), buildFactcheck(article, result));
  const close = el("button", "slopmop-close", "✕");
  close.title = close.ariaLabel = "Close";
  bar.append(headline, close);
  onOwnClick(bar, (event) => {
    if (!close.contains(event.target)) return;
    checkedClosed.add(id);
    apply(article, results.get(id) || result);
  });
  return bar;
}

function apply(article, original) {
  clearDecoration(article);
  const id = article.dataset.slopmop;
  if (!enabled || !original || !id) return;
  const result = withVerdict(original);
  if (mopped.has(id)) {
    setState(article, "hide");
    article.prepend(buildMoppedBar(article, id, result));
    return;
  }
  const open = result.decision === "show" || revealed.has(id);
  if (!open) {
    setState(article, result.decision);
    article.prepend(buildBar(article, id, result)); // its own row on top: never over the post
    return;
  }
  // Ask after a Show click, or unasked on a spot-check, until answered and closed.
  if (!dismissed.has(id) && (revealed.has(id) || result.ask)) {
    setState(article, "ask");
    article.prepend(buildQuestion(article, id, result));
    return;
  }
  if (result.verdict && result.decision === "show" && !checkedClosed.has(id)) {
    setState(article, "ask");
    article.prepend(buildChecked(article, id, result));
    return;
  }
  if (result.decision === "show") {
    setState(article, "show");
    article.prepend(buildMopButton(article, id, result));
  }
}

function needsRepair(article) {
  const state = article.dataset.slopmopState;
  return Boolean(state) && state !== "pending"
    && !article.querySelector(":scope > .slopmop-bar, :scope > .slopmop-mop");
}

// Match X's theme (light, dim or dark) from the page background.
function syncTheme() {
  const [r, g, b] = (getComputedStyle(document.body).backgroundColor.match(/\d+/g) || [255, 255, 255]).map(Number);
  const theme = 0.299 * r + 0.587 * g + 0.114 * b < 128 ? "dark" : "light";
  if (document.documentElement.dataset.slopmopTheme !== theme) document.documentElement.dataset.slopmopTheme = theme;
}

// --- Scoring ----------------------------------------------------------------

function score(article, id, attempt = 0) {
  if (!alive()) return;
  if (imagesStillLoading(article) && attempt < IMAGE_WAIT_RETRIES) {
    setTimeout(() => score(article, id, attempt + 1), 250);
    return;
  }
  const media = imageUrls(article);
  const post = {
    id,
    text: [...article.querySelectorAll(SEL.text)].map(textOf).join("\n"),
    images: media.photos,
    posters: media.posters,
  };
  const timer = setTimeout(() => article.dataset.slopmopState === "pending" && setState(article, null), PENDING_TIMEOUT_MS);

  send({ type: "score", post }, (response, error) => {
    clearTimeout(timer);
    if (error || !response?.ok) {
      stats.errors++;
      serverDown = true;
      setState(article, null);
      delete article.dataset.slopmop; // try again on the next scan
      return;
    }
    serverDown = false;
    results.set(id, response.result);
    stats.scored++;
    stats[response.result.decision]++;
    // The article may have been re-used for another post while we waited.
    if (article.dataset.slopmop === id) apply(article, response.result);
  });
}

function scan() {
  if (!enabled || !alive()) return;
  syncTheme();
  for (const article of document.querySelectorAll(SEL.post)) {
    const id = postId(article);
    if (!id) continue;
    if (article.dataset.slopmop === id) {
      if (needsRepair(article) && results.has(id)) apply(article, results.get(id)); // X removed our bar
      continue;
    }
    article.dataset.slopmop = id;
    if (results.has(id)) {
      apply(article, results.get(id));
    } else if (!serverDown || Math.random() < 0.1) {
      // While the server is down, only retry now and then instead of hammering it.
      setState(article, "pending");
      score(article, id);
    }
  }
}

let scheduled = false;
function scheduleScan() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    scan();
  });
}

// --- On / off and the popup ---------------------------------------------------

function setEnabled(value) {
  enabled = value;
  for (const article of document.querySelectorAll(SEL.post)) {
    if (!enabled) clearDecoration(article);
    else delete article.dataset.slopmop; // re-apply from the cache on the next scan
  }
  if (enabled) scheduleScan();
}

chrome.storage.local.get({ enabled: true }, (saved) => setEnabled(saved.enabled));
chrome.storage.onChanged.addListener((changes) => {
  if (changes.enabled) setEnabled(changes.enabled.newValue);
});
chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === "stats") sendResponse({ ...stats, serverDown });
});

// Take over posts a previous (reloaded) copy decorated: their buttons are dead.
for (const article of document.querySelectorAll(SEL.post)) {
  clearDecoration(article);
  delete article.dataset.slopmop;
}
observer = new MutationObserver(scheduleScan);
observer.observe(document.body, { childList: true, subtree: true });
scheduleScan();
})();
