"""
The RL layer: a Thompson-sampling bandit that picks the show / warn / hide
thresholds on P(claim worth checking) for THIS user, from this user's own answers.

Why it is needed: train.py chose one band for the average CheckThat annotator.
Users differ: some want a warning on every unverified claim, others only on the
most blatant ones, and their taste is only visible through their feedback. The
simulation (`bandit.py simulate`, artifacts/figures/2_bandit_simulation.png)
measures what a fixed band costs each kind of user, and what the bandit saves.

    /score ──► Thompson sampling picks an arm (t_low, t_high) ──► pipeline decides ──► log arm, propensity, P(claim)
    answer ──► posterior over this user's calibration curve ──► each arm's expected seconds lost per post

What it learns. Not a reward per arm, but the user's own calibration curve:

    P(user calls the post slop | p) = sigmoid(a + b * logit(q(p)))

where q(p) is the average annotator's curve, measured on the validation posts
train.py chose its band on. a = 0, b = 1 is that annotator (the prior); a > 0
is a user who calls more posts slop, a < 0 a more tolerant one. Given a curve, every
arm's expected cost per post is known, on the user's own recent posts, with the
same costs as train.py (config.py):

    show & slop -> 10 s    show & wanted -> 0 s    blur -> 1.5 s    hide & slop -> 0 s    hide & wanted -> 20 s

So each label teaches about every arm at once (the arms are thresholds on the
same logged p), and Thompson sampling draws one curve from the posterior and
plays the arm that is cheapest under it: arms nobody can rule out yet keep
being tried, and exploration stops once the evidence is clear.

Which answers count, and why (the reward-hacking guard):
- spot-checks: a random SPOT_CHECK_RATE of all posts, whatever the decision, get
  the question unasked. Being asked does not depend on the answer, so these
  labels are unbiased and fix the curve's level (a).
- answers after Show, and 👍/👎 in the App tab: people open posts they suspect
  they wanted far more often than ones they suspect are slop. That is
  outcome-dependent sampling, which in a logistic model only shifts the
  intercept (Prentice & Pyke, 1979). So each of these sources gets its own
  intercept: they still teach the slope (b), never the level.
- "Mop this": only ever says "slop", so it carries no information about the
  curve. It is logged and monitored, not learned from.
- any answer can be a slip (SLIP = 3%): a misclick must not read as a change of taste.

Clicking Show is never a label. State is rebuilt from the logs at start-up.
`uv run python bandit.py simulate` measures the benefit on three simulated users.
"""

import json
import sys
import threading
from collections import deque
from functools import lru_cache

import numpy as np
import pandas as pd

import config
import decision

VERSION = "ts-calibration-v2"

# Arms: the cheapest band (on the simulated feed) for users whose curve is shifted
# by -3, -1, +1, +2 from the average annotator, plus train.py's own band.
def _load_arms() -> dict[str, tuple[float, float]]:
    """The cheapest band for users who want fewer / more warnings than the average annotator (train.py)."""
    path = config.MODELS / "config.json"
    arms = json.loads(path.read_text()).get("arms") if path.exists() else None
    return {name: tuple(band) for name, band in arms.items()} if arms else {"current": (0.18, 0.90)}


ARMS = _load_arms()
NAMES = list(ARMS)
DEFAULT_ARM = "current"

PRIOR_MEAN = {"a": 0.0, "b": 1.0}   # the average annotator (the validation posts' curve)
# How far a user may plausibly differ from the average annotator before any answer.
# Tightened from (1.0, 0.5) after a live test (Nov 2026): with no answers yet, the wide
# prior played the trained band on only 35% of posts and let borderline claims through;
# (0.4, 0.2) plays it on 71% and still lets ~100 answers move a user who really differs.
PRIOR_SD = {"a": 0.4, "b": 0.2, "offset": 2.0}
# People misclick. Without this, a few "I wanted this" on obvious slop read as a taste
# for hiding less, and with a 20 s false hide that pulls every user toward lenient arms.
SLIP = 0.03

SPOT_CHECK_RATE = 0.03    # about one question per 33 posts, ~9 a day at 300 posts
FLOOR = 0.01              # every arm keeps >= 1%: propensities stay > 0 for offline evaluation
DRAWS = 500               # posterior draws for the arm probabilities
SAMPLE = 1000             # expected costs are averaged over the user's last 1000 posts...
MIN_SAMPLE = 200          # ...once there are 200; before that, over the simulated feed

# Guardrail: never hide more than this share of the user's recent posts, whatever
# the labels say. Hiding is the one decision the user cannot see, so a bias
# toward it would never be corrected by feedback.
MAX_HIDE_SHARE = 0.40
GUARD_WINDOW, GUARD_MIN = 200, 50

LABELS = {"slop": True, "wanted": False}


def cost(decided, slop):
    """Seconds lost (config.py costs). Works on arrays too."""
    decided, slop = np.asarray(decided), np.asarray(slop, float)
    c_slop = np.where(decided == "hide", config.COST_TP, np.where(decided == "blur", config.COST_BLUR, config.COST_MISSED))
    c_wanted = np.where(decided == "hide", config.COST_FALSE_HIDE, np.where(decided == "blur", config.COST_BLUR, config.COST_TN))
    return slop * c_slop + (1 - slop) * c_wanted


def reward(decided: str, slop: bool) -> float:
    """What the label says about the decision that was played, in [0, 1] (logged for traceability)."""
    return round(1.0 - float(cost(decided, slop)) / config.COST_FALSE_HIDE, 4)


def thumbs(decided: str, slop: bool) -> int:
    """The template's 👍/👎: 👎 only when the call was wrong (a wanted post hidden, slop shown)."""
    return -1 if (decided == "hide" and not slop) or (decided == "show" and slop) else 1


def label_of(decided: str, value: int, label: str | None) -> bool | None:
    """True = slop, False = wanted, None = no label (taken back, or a 👍/👎 on a blur, which says neither)."""
    if label is not None:
        return LABELS.get(label)
    if value == 0 or decided == "blur":
        return None
    return (value > 0) == (decided == "hide")    # 👍 on a hide or 👎 on a show means slop


def logit(q):
    q = np.clip(np.asarray(q, float), 1e-3, 1 - 1e-3)
    return np.log(q / (1 - q))


@lru_cache(maxsize=2)
def _feed(part: str):
    """(P(claim), worth checking) for the CheckThat posts of one part: "val" or "test" (no text stored)."""
    scores = pd.read_csv(config.ARTIFACTS / "claim_scores.csv")
    scores = scores[scores["part"] == part].reset_index(drop=True)
    return scores["p_claim"].to_numpy(), scores["checkworthy"].to_numpy(bool)


@lru_cache(maxsize=1)
def _base_curve():
    """The average annotator's curve: P(worth checking | p) measured on the validation posts (isotonic).

    It is the prior's centre: the band train.py chose was chosen on the same posts.
    """
    from sklearn.isotonic import IsotonicRegression
    p, label = _feed("val")
    return IsotonicRegression(y_min=0.002, y_max=0.998, out_of_bounds="clip").fit(p, label.astype(float))


def base_logit(p):
    """x in the model: the logit of the average annotator's P(slop) for a post scored p."""
    return logit(_base_curve().predict(np.atleast_1d(np.asarray(p, float))))


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * np.asarray(z, float)))   # no overflow for large |z|


def fit_curve(x, y, sources):
    """Bayesian logistic regression with slips, Laplace approximation (as in Chapelle & Li, 2011).

    P(answer "slop") = SLIP + (1 - 2 SLIP) * sigmoid(a + b * x + offset[source]); spot-checks have
    no offset. Fitted by Fisher scoring with step halving; the posterior covariance is the
    inverse Fisher information. Returns the mean and covariance of (a, b), and the offsets.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    keys = sorted({s for s in sources if s != "spot-check"})
    X = np.zeros((len(x), 2 + len(keys)))
    X[:, 0], X[:, 1] = 1.0, x
    for i, s in enumerate(sources):
        if s != "spot-check":
            X[i, 2 + keys.index(s)] = 1.0
    mean0 = np.r_[PRIOR_MEAN["a"], PRIOR_MEAN["b"], np.zeros(len(keys))]
    precision0 = np.diag(1 / np.r_[PRIOR_SD["a"], PRIOR_SD["b"], np.full(len(keys), PRIOR_SD["offset"])] ** 2)

    def answer_prob(t):
        s = sigmoid(X @ t)
        return s, SLIP + (1 - 2 * SLIP) * s

    def log_posterior(t):
        _, pi = answer_prob(t)
        return float(np.sum(y * np.log(pi) + (1 - y) * np.log(1 - pi)) - 0.5 * (t - mean0) @ precision0 @ (t - mean0))

    def score_and_information(t):
        s, pi = answer_prob(t)
        slope = (1 - 2 * SLIP) * s * (1 - s)                  # d pi / d z
        gradient = X.T @ ((y - pi) / (pi * (1 - pi)) * slope) - precision0 @ (t - mean0)
        information = X.T @ (X * (slope ** 2 / (pi * (1 - pi)))[:, None]) + precision0
        return gradient, information

    theta = mean0.copy()
    current = log_posterior(theta)
    for _ in range(100):
        gradient, information = score_and_information(theta)
        step = np.linalg.solve(information, gradient)
        for _ in range(30):                                   # halve the step until it improves
            candidate = log_posterior(theta + step)
            if candidate >= current - 1e-9:
                break
            step = step / 2
        theta, gain, current = theta + step, candidate - current, candidate
        if np.abs(step).max() < 1e-6 or gain < 1e-10:
            break
    covariance = np.linalg.inv(score_and_information(theta)[1])
    return theta[:2], covariance[:2, :2], dict(zip(keys, theta[2:].round(3)))


def arm_decisions(p_sample) -> dict[str, np.ndarray]:
    return {arm: decision.decide(p_sample, *ARMS[arm]) for arm in NAMES}


def expected_costs(ab: np.ndarray, p_sample: np.ndarray, decisions: dict) -> np.ndarray:
    """(draws x arms) expected seconds lost per post, for each curve (a, b) in `ab`."""
    s = sigmoid(ab[:, :1] + ab[:, 1:2] * base_logit(p_sample)[None, :])
    return np.column_stack([(s * cost(decisions[arm], 1.0) + (1 - s) * cost(decisions[arm], 0.0)).mean(1) for arm in NAMES])


def feed_sample() -> np.ndarray:
    """P(claim) of the validation posts: the stand-in until the user has 200 posts of their own."""
    return _feed("val")[0]


class Bandit:
    def __init__(self, fallback_sample=None, seed=None, spot_check_rate=SPOT_CHECK_RATE):
        self.requests: dict[str, dict] = {}       # request id -> arm, decision, p, spot_check
        self.labels: dict[str, tuple] = {}        # request id -> (slop, source), latest wins
        self.recent = deque(maxlen=GUARD_WINDOW)  # decisions of the last posts
        self.recent_p = deque(maxlen=SAMPLE)      # P(claim) of the last posts
        self.fallback = fallback_sample
        self.spot_check_rate = spot_check_rate
        self.rng = np.random.default_rng(seed)
        self.lock = threading.RLock()
        self._posterior = None
        self._probs = None
        self._sample = None

    # --- What it believes --------------------------------------------------------

    def training_labels(self):
        x, y, sources = [], [], []
        for request_id, (slop, source) in self.labels.items():
            request = self.requests.get(request_id)
            if slop is None or request is None or source == "mop-this":
                continue
            x.append(request["p"])
            y.append(float(slop))
            sources.append(source)
        return list(base_logit(x)) if x else [], y, sources

    def posterior(self):
        if self._posterior is None:
            self._posterior = fit_curve(*self.training_labels())
        return self._posterior

    def p_sample(self) -> np.ndarray:
        if self._sample is None:
            if len(self.recent_p) >= MIN_SAMPLE:
                self._sample = np.array(self.recent_p)
            else:
                if self.fallback is None:
                    self.fallback = feed_sample()
                if len(self.fallback) > SAMPLE:   # a fixed subsample keeps each update fast
                    self.fallback = np.random.default_rng(config.SEED).choice(self.fallback, SAMPLE, replace=False)
                self._sample = self.fallback
            self._decisions = arm_decisions(self._sample)
        return self._sample

    def cost_draws(self) -> np.ndarray:
        mean, covariance, _ = self.posterior()
        ab = self.rng.multivariate_normal(mean, covariance, DRAWS)
        return expected_costs(ab, self.p_sample(), self._decisions)

    def probabilities(self) -> np.ndarray:
        """What the policy plays: P(arm is cheapest under the posterior), with a FLOOR for every arm."""
        if self._probs is None:
            best = np.bincount(self.cost_draws().argmin(1), minlength=len(NAMES)) / DRAWS
            self._probs = FLOOR + (1 - FLOOR * len(NAMES)) * best
        return self._probs

    def _changed(self, sample=False):
        self._posterior = self._probs = None
        if sample:
            self._sample = None

    # --- Acting ----------------------------------------------------------------

    def hide_share(self) -> float | None:
        if len(self.recent) < GUARD_MIN:
            return None
        return sum(d == "hide" for d in self.recent) / len(self.recent)

    def choose(self) -> dict:
        """The policy for the next post: an arm, its thresholds, and the probability it was picked."""
        with self.lock:
            share, guard = self.hide_share(), None
            if share is not None and share > MAX_HIDE_SHARE:
                arm, propensity, guard = DEFAULT_ARM, 1.0, f"hiding {share:.0%} > {MAX_HIDE_SHARE:.0%}"
            else:
                probs = self.probabilities()
                index = int(self.rng.choice(len(NAMES), p=probs))
                arm, propensity = NAMES[index], float(probs[index])
        t_low, t_high = ARMS[arm]
        return {"arm": arm, "t_low": t_low, "t_high": t_high, "propensity": round(propensity, 4),
                "guardrail": guard, "version": VERSION}

    def spot_check(self) -> bool:
        """Ask this post's question unasked? Random, whatever the decision: that is what makes it unbiased."""
        with self.lock:
            return bool(self.rng.random() < self.spot_check_rate)

    def record(self, request_id: str, arm: str, decided: str, p: float, spot_check: bool = False) -> None:
        with self.lock:
            self.requests[request_id] = {"arm": arm, "decision": decided, "p": float(p), "spot_check": spot_check}
            self.recent.append(decided)
            self.recent_p.append(float(p))
            # The cost sample follows the user's own feed: refresh it every 100 posts.
            if len(self.recent_p) == MIN_SAMPLE or (len(self.recent_p) >= MIN_SAMPLE and len(self.requests) % 100 == 0):
                self._changed(sample=True)

    def add_feedback(self, request_id: str, value: int = 0, label: str | None = None, source: str = "other") -> dict | None:
        """Record an answer (the latest per request wins). Returns what to log, or None for an unknown request.

        The source decides how the answer is used (see the module docstring). A request
        that was spot-checked counts as a spot-check whatever the client says.
        """
        with self.lock:
            request = self.requests.get(request_id)
            if request is None:
                return None
            slop = label_of(request["decision"], value, label)
            if source != "mop-this":
                source = "spot-check" if request["spot_check"] else f"{source}:{request['decision']}"
            self.labels[request_id] = (slop, source)
            self._changed()
        if slop is None:
            return {"value": 0, "label": "none", "source": source}
        return {"value": thumbs(request["decision"], slop), "label": "slop" if slop else "wanted",
                "source": source, "reward": reward(request["decision"], slop)}

    # --- Reading it ------------------------------------------------------------

    def summary(self) -> pd.DataFrame:
        with self.lock:
            draws, probs = self.cost_draws(), self.probabilities()
            best = np.bincount(draws.argmin(1), minlength=len(NAMES)) / DRAWS
            played = pd.Series([r["arm"] for r in self.requests.values()], dtype=object).value_counts()
            rows = []
            for i, arm in enumerate(NAMES):
                low, high = np.quantile(draws[:, i], [0.05, 0.95])
                rows.append({
                    "arm": arm, "t_low": ARMS[arm][0], "t_high": ARMS[arm][1],
                    "hides (share of posts)": round(float((self._decisions[arm] == "hide").mean()), 3),
                    "seconds lost / post": round(float(draws[:, i].mean()), 2),
                    "90% interval": f"{low:.2f}-{high:.2f}",
                    "P(best)": round(float(best[i]), 3), "P(picked next)": round(float(probs[i]), 3),
                    "posts played": int(played.get(arm, 0)),
                })
            return pd.DataFrame(rows)

    def model(self) -> dict:
        """The user's calibration curve as learned so far, and the labels behind it."""
        with self.lock:
            (a, b), covariance, offsets = self.posterior()
            _, y, sources = self.training_labels()
            by_source = pd.Series(sources, dtype=object).value_counts().to_dict()
            mopped = sum(1 for slop, source in self.labels.values() if source == "mop-this" and slop)
        return {"a": round(float(a), 3), "a_sd": round(float(np.sqrt(covariance[0, 0])), 3),
                "b": round(float(b), 3), "b_sd": round(float(np.sqrt(covariance[1, 1])), 3),
                "labels": len(y), "labels_by_source": by_source, "mop_this_clicks": mopped, "offsets": offsets,
                "p_slop_at_score_0.5": round(float(sigmoid(a)), 3),
                "cost_sample": "user's recent posts" if len(self.recent_p) >= MIN_SAMPLE else "simulated feed (fewer than 200 posts yet)"}

    def status(self) -> dict:
        return {"arms": self.summary().to_dict("records"), "model": self.model(), "hide_share": self.hide_share(),
                "max_hide_share": MAX_HIDE_SHARE, "posts_seen": len(self.requests),
                "labels": sum(slop is not None for slop, _ in self.labels.values())}

    # --- Rebuilding from the logs ------------------------------------------------

    def rebuild(self, requests: pd.DataFrame, feedback: pd.DataFrame) -> "Bandit":
        """Replay the logs. Only requests the bandit itself decided (outputs.policy) count:
        older ones used fixed thresholds, and their feedback was a Show click, not a label.
        Requests without a P(claim) predate the claim model and are skipped."""
        if not requests.empty:
            for row in requests.itertuples():
                outputs = row.outputs if isinstance(row.outputs, dict) else {}
                policy = outputs.get("policy")
                fused = outputs.get("fusion") or {}
                if policy and policy.get("arm") in ARMS and "p_claim" in fused:
                    self.record(row.id, policy["arm"], fused["decision"], fused["p_claim"],
                                bool(policy.get("spot_check")))
        if not feedback.empty:
            for row in feedback.sort_values("timestamp").to_dict("records"):
                label, source = row.get("label"), row.get("source")
                source = str(source).split(":")[0] if isinstance(source, str) else "other"
                self.add_feedback(row["id"], int(row.get("feedback") or 0), label if isinstance(label, str) else None, source)
        return self


_shared = None
_shared_lock = threading.Lock()


def shared() -> Bandit:
    """The process-wide bandit, rebuilt from the logs the first time it is needed."""
    global _shared
    with _shared_lock:
        if _shared is None:
            import logbook
            _shared = Bandit().rebuild(logbook.load(), logbook.load_feedback())
        return _shared


# --- Simulation: does it pay off? -------------------------------------------------
#
# Three simulated users scroll the CheckThat TEST posts (never used to choose the band
# or the prior). The average user answers like the CheckThat annotators; the others
# want a warning more or less often: their P(yes, warn me | p) is the annotators'
# curve shifted by DELTA on the logit scale. Their behaviour (curiosity, laziness,
# mistakes) is SIM_USER. Nothing here is used by the live app: it starts from the
# training prior and learns only from real answers.

USERS = {   # name -> shift of the annotators' curve (logit)
    "average": 0.0,
    "wants more warnings": 1.5,
    "wants fewer warnings": -2.0,
}
SIM_USER = {
    "reveal": {"hide": {True: 0.15, False: 0.60}, "blur": {True: 0.35, False: 0.80}},  # curiosity vs wanting it
    "answer_after_reveal": 0.5,
    "mop_missed_slop": 0.08,
    "answer_spot_check": 0.8,
    "label_noise": 0.05,
}


def _simulated_feed(seed: int = config.SEED):
    """The test posts' P(claim), and each simulated user's true wish for a warning on each."""
    p, label = _feed("test")
    rng = np.random.default_rng(seed)
    x = base_logit(p)
    tastes = {"average": label}   # the annotators' own labels
    for user, delta in USERS.items():
        if delta:
            tastes[user] = rng.random(len(p)) < sigmoid(x + delta)
    return p, tastes


class _NaiveBandit:
    """The first version, kept for comparison: Beta-Bernoulli TS on the reward of every answer, whatever its source."""

    def __init__(self, seed):
        self.ab = {arm: [1.0, 1.0] for arm in NAMES}
        self.rng = np.random.default_rng(seed)

    def choose(self):
        draws = [self.rng.beta(*self.ab[arm]) for arm in NAMES]
        probs = np.full(len(NAMES), FLOOR)
        probs[int(np.argmax(draws))] += 1 - FLOOR * len(NAMES)
        return NAMES[int(self.rng.choice(len(NAMES), p=probs))]

    def learn(self, arm, decided, slop):
        r = reward(decided, slop)
        self.ab[arm][0] += r
        self.ab[arm][1] += 1 - r


def simulate_user(p, truth, policy: str, n_posts: int, seed: int):
    """True seconds lost on each post, and the arm played, for one policy and one simulated user."""
    rng = np.random.default_rng(seed)
    learner = Bandit(seed=seed) if policy == "bandit" else _NaiveBandit(seed) if policy == "naive" else None
    lost, arms = np.empty(n_posts), []
    for i in range(n_posts):
        j = int(rng.integers(len(p)))
        slop = bool(truth[j])
        if policy == "bandit":
            arm = learner.choose()["arm"]
        elif policy == "naive":
            arm = learner.choose()
        else:
            arm = policy                      # a fixed arm
        decided = str(decision.decide([p[j]], *ARMS[arm])[0])
        lost[i] = cost(decided, slop)
        arms.append(arm)

        spot = learner.spot_check() if policy == "bandit" else rng.random() < SPOT_CHECK_RATE
        if policy == "bandit":
            learner.record(f"s{i}", arm, decided, p[j], spot)
        source = None
        if spot:
            source = "spot-check" if rng.random() < SIM_USER["answer_spot_check"] else None
        elif decided in SIM_USER["reveal"]:
            if rng.random() < SIM_USER["reveal"][decided][slop] and rng.random() < SIM_USER["answer_after_reveal"]:
                source = "after-reveal"
        elif slop and rng.random() < SIM_USER["mop_missed_slop"]:
            source = "mop-this"
        if source is None or learner is None:
            continue
        said = slop if rng.random() >= SIM_USER["label_noise"] else not slop
        if policy == "bandit":
            learner.add_feedback(f"s{i}", label="slop" if said else "wanted", source=source)
        else:
            learner.learn(arm, decided, said)
    return lost, arms


def simulate(n_posts: int = 3000, seeds: int = 5):
    p, tastes = _simulated_feed()
    rows, traces = [], {}
    for user, truth in tastes.items():
        best_arm = min(NAMES, key=lambda arm: float(cost(decision.decide(p, *ARMS[arm]), truth).mean()))
        for name, policy in [("fixed band (train.py)", "current"), ("first bandit (biased reward)", "naive"),
                             ("bandit (this design)", "bandit"), (f"best arm in hindsight ({best_arm})", best_arm)]:
            for seed in range(seeds):
                lost, arms = simulate_user(p, truth, policy, n_posts, config.SEED + seed)
                rows.append({"user": user, "policy": name, "seed": seed,
                             "seconds lost / post": lost.mean(), "last 1000 posts": lost[-1000:].mean()})
                if policy == "bandit" and seed == 0:
                    traces[user] = arms
            print(f"{user:>10} | {name:<32} {np.mean([r['seconds lost / post'] for r in rows if r['user'] == user and r['policy'] == name]):.3f} s/post")
    return pd.DataFrame(rows), traces


def plot(results: pd.DataFrame, traces: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = results.groupby(["user", "policy"], sort=False)["seconds lost / post"].mean().unstack()
    order = ["fixed band (train.py)", "first bandit (biased reward)", "bandit (this design)"]
    users = list(USERS)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    width = 0.26
    colors = ["#b0b0b0", "#e5a36f", "#4c78a8"]
    for k, policy in enumerate(order):
        values = [table.loc[u, policy] for u in users]
        bars = left.bar(np.arange(len(users)) + (k - 1) * width, values, width, label=policy, color=colors[k])
        left.bar_label(bars, fmt="%.2f", fontsize=8)
    hindsight = [table.loc[u].filter(like="hindsight").dropna().iloc[0] for u in users]
    left.scatter(np.arange(len(users)) + width, hindsight, marker="_", s=600, color="black", label="best arm in hindsight", zorder=3)
    left.set_xticks(np.arange(len(users)), [f"{u}\n(shift {USERS[u]:+.1f})" for u in users], fontsize=8)
    left.set(ylabel="seconds lost per post (lower is better)", title="CheckThat test posts, 3,000 scrolled (~10 days), mean of 5 runs")
    left.legend(frameon=False, fontsize=8)

    for user in users:
        played = pd.Series(traces[user])
        index = played.map({arm: i for i, arm in enumerate(NAMES)})
        right.plot(index.rolling(150, min_periods=30).mean(), label=user)
    right.set_yticks(range(len(NAMES)), NAMES)
    right.set(title="Which arm the bandit plays (rolling mean, run 1)", xlabel="posts scored")
    right.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    if sys.argv[1:2] != ["simulate"]:
        raise SystemExit("Usage: uv run python bandit.py simulate")
    results, traces = simulate()
    summary = (results.groupby(["user", "policy"], sort=False)[["seconds lost / post", "last 1000 posts"]]
               .agg(["mean", "std"]).round(3))
    out = config.ARTIFACTS / "bandit_simulation.csv"
    summary.to_csv(out)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure = config.FIG_DIR / "2_bandit_simulation.png"
    plot(results, traces, figure)
    print(summary.to_string())
    print(f"Wrote {out.relative_to(config.ROOT)} and {figure.relative_to(config.ROOT)}.")


if __name__ == "__main__":
    main()
