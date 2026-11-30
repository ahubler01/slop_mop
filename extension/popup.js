const enabled = document.getElementById("enabled");
const server = document.getElementById("server");
const statsTable = document.getElementById("stats");
const hint = document.getElementById("hint");

chrome.storage.local.get({ enabled: true }, (saved) => (enabled.checked = saved.enabled));
enabled.addEventListener("change", () => chrome.storage.local.set({ enabled: enabled.checked }));

// Which server scores the posts: the local one (server.py) or the team's Hugging Face Space,
// e.g. https://<user>-<space>.hf.space (empty = local).
const LOCAL_SERVER = "http://127.0.0.1:8765";
const serverUrl = document.getElementById("server-url");
chrome.storage.local.get({ server: LOCAL_SERVER }, (saved) => (serverUrl.value = saved.server === LOCAL_SERVER ? "" : saved.server));
document.getElementById("server-form").addEventListener("submit", (event) => {
  event.preventDefault();
  chrome.storage.local.set({ server: serverUrl.value.trim() || LOCAL_SERVER }, checkHealth);
});

function checkHealth() {
  server.textContent = "Server: checking…";
  chrome.storage.local.get({ server: LOCAL_SERVER }, ({ server: url }) => {
    const local = url === LOCAL_SERVER;
    chrome.runtime.sendMessage({ type: "health" }, (response) => {
      const up = response?.ok;
      server.innerHTML = `${local ? "Local server" : "Space"}: `
        + (up ? '<span class="ok">running</span>' : '<span class="bad">not reachable</span>');
      hint.textContent = up ? "" : local ? "Start it in the project folder: uv run python server.py"
        : "The Space may be asleep: open it in a tab once, then try again.";
    });
  });
}
checkHealth();

chrome.tabs.query({ active: true, currentWindow: true }, ([tab]) => {
  if (!tab) return;
  chrome.tabs.sendMessage(tab.id, { type: "stats" }, (stats) => {
    if (chrome.runtime.lastError || !stats) {
      if (!hint.textContent) hint.textContent = "Open x.com (reload the tab after installing) to see counts.";
      return;
    }
    const rows = [["Posts scored", stats.scored], ["Shown", stats.show], ["Blurred", stats.blur], ["Hidden", stats.hide],
                  ["Your answers", stats.labels]];
    if (stats.errors) rows.push(["Errors", stats.errors]);
    statsTable.innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  });
});

// The bandit: which threshold setting it plays next, and how much evidence it has.
const policyTable = document.getElementById("policy");
const guard = document.getElementById("guard");
chrome.runtime.sendMessage({ type: "policy" }, (response) => {
  if (!response?.ok) return;
  const { arms, hide_share: share, max_hide_share: cap, labels } = response.result;
  policyTable.innerHTML = "<tr><th>Setting</th><th>s lost/post</th><th>Picked</th></tr>"
    + arms.map((a) => `<tr><td>${a.arm}</td><td>${a["seconds lost / post"].toFixed(2)}</td>`
      + `<td>${Math.round(a["P(picked next)"] * 100)}%</td></tr>`).join("");
  guard.textContent = `${labels} answers so far. `
    + (share == null ? "" : `Hidden: ${Math.round(share * 100)}% of recent posts (at most ${Math.round(cap * 100)}%).`);
});
