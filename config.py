"""
Every assumption the pipeline relies on, in one place.

data/fetch_data.py, train.py, pipeline.py and bandit.py all import from here,
so the costs used to pick the thresholds in training are exactly the costs the
app and the bandit use. Change a figure here and rerun train.py to see how the
answer moves.

The product: warn the user BEFORE they see a post that makes a claim worth
fact-checking (possible misinformation) or shows a disturbing image; hide it
when a fact-check finds the claim false.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
ARTIFACTS = ROOT / "artifacts"
FIG_DIR = ARTIFACTS / "figures"
MODELS = ARTIFACTS / "models"
CACHE = ARTIFACTS / "cache"          # embeddings, git-ignored, re-created by train.py
SEED = 42

# --- Data (data/fetch_data.py; everything under data/raw/ is git-ignored) ----

# CLEF-2023 CheckThat! Lab, Task 1A English: tweets with text AND an image, each
# labelled by annotators: does it contain a claim worth fact-checking?
# Alam et al. (2023), https://gitlab.com/checkthat_lab/clef2023-checkthat-lab/-/tree/main/task1
CHECKTHAT_URL = "https://gitlab.com/checkthat_lab/clef2023-checkthat-lab/-/raw/main/task1/data/"
CHECKTHAT_FILES = {
    "trainval": "CT23_1A_checkworthy_multimodal_english_v2.zip",             # train, dev, dev_test (+ images)
    "test": "CT23_1A_checkworthy_multimodal_english_test.tar.gz",           # test images
    "test_gold": "CT23_1A_checkworthy_multimodal_english_test_gold.zip",    # test labels
}
CHECKTHAT_DIR = DATA_DIR / "checkthat"
CHECKTHAT_CSV = DATA_DIR / "checkthat.csv"   # one row per kept tweet: split, label, cleaned text, image file

# UnsafeBench (Qu et al., CCS 2025): real (LAION) and AI-generated (Lexica) images
# labelled safe / unsafe in 11 categories. Gated: accept its terms on Hugging Face
# with the account of HF_TOKEN first. We keep only what "disturbing" means for
# this product, and never store the sexual or other categories.
UNSAFE_DATASET = "yiting/UnsafeBench"
DISTURBING_CATEGORIES = ["Violence", "Self-harm", "Shocking"]
UNSAFE_DIR = DATA_DIR / "unsafe"
UNSAFE_CSV = DATA_DIR / "unsafe.csv"         # one row per kept image: split, disturbing (0/1), category, source
MAX_SAFE_PER_SPLIT = {"train": 2500, "test": 600}   # safe images kept (all disturbing ones are kept)

# Disturbing-image warning: the threshold flags this share of safe test images. Raised from 5% to 3%
# (threshold 0.49 -> 0.72) after a live test blurred meme graphics; recall drops from 79% to 66%.
DISTURBING_FALSE_ALARM = 0.03

MAX_IMAGE_SIDE = 1024                         # X serves feed images at about this size

# Faces. The course forbids personal data, faces included, "in the logs, and in the
# examples you use to test and demo the app". Training data is outside that rule, and
# dropping every image with a face would remove a third of the posts (people are what
# news is about). So faces are KEPT for training and FLAGGED (`has_face`): the eval,
# reference and demo examples must be drawn from has_face == 0 only, the app never
# logs an image, and no image is ever committed.
DROP_FACES = False

# --- Vision component: frozen CLIP + linear probes ----------------------------
CLIP_MODEL = "openai/clip-vit-base-patch32"   # small enough for a free CPU Space
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
X_JPEG_QUALITY = 85          # X re-encodes uploads as JPEG; images are scored as X would serve them

# --- Fact-check agent (agentic LLM, Gemini with Google Search) -----------------
GEMINI_MODEL = "gemini-3.8-flash"            # override with the GEMINI_MODEL environment variable
FACTCHECK_PROMPT_VERSION = "factcheck-v5"   # v2: search mandatory; v3: retry without a source; v4: unique id per attempt; v5: the agent verifies the model's own links
# Gemini Flash list prices (USD per million tokens), converted at EUR_PER_USD: an ESTIMATE,
# check the current price list for GEMINI_MODEL. Grounded search requests are free up to
# the free tier's daily limit, then billed per request.
PRICE_IN_USD, PRICE_OUT_USD = 0.30, 2.50
EUR_PER_USD = 0.86
# The Space is public and pays with one key: at most this many Gemini calls a day (fact-checks
# and topics together). Past it, fact-checks pause (hidden posts become warnings) and topics
# come from CLIP. Override with the GEMINI_DAILY_CAP environment variable.
GEMINI_DAILY_CAP = 500

# The strictest bandit setting may not warn below this score: lower, nearly every
# post was blurred (a live test, Nov 2026), and exploring it cost users too much.
MIN_T_LOW = 0.10

# --- Costs, in seconds of the user's time per post ------------------------------
# "Flag" = a post the user wants a warning on: a claim worth checking, or a
# disturbing image. The decisions: show, blur (warning, one click to reveal),
# hide (collapsed behind the warning and sent to the fact-check).
COST_MISSED = 10.0       # flag-worthy post shown bare: read, believed or upsetting before any warning
COST_FALSE_HIDE = 20.0   # wanted post collapsed: rarely noticed, and each one erodes trust in the filter
COST_BLUR = 1.5          # warning with its reason: the user decides in a glance, either way
COST_TN = 0.0
COST_TP = 0.0

# --- Value -------------------------------------------------------------------
# The product's value is measured in the user's time only (minutes saved per day),
# never converted to money: we put no price on an hour of attention.
POSTS_PER_DAY = 300          # posts an active user scrolls past in a day

# Baseline: what an X user can do today without us: mute words (X's Community
# Notes and sensitive-media labels come later, or only when the uploader sets them).
MUTE_WORDS = [
    "breaking", "you won't believe", "shocking", "graphic", "warning", "leaked",
    "they don't want you to know", "wake up", "share before", "cure", "hoax", "plandemic",
]
