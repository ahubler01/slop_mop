"""
One-off download of the raw data. NOT part of training: train.py only reads
what this script writes, so training never depends on the servers being up.

    uv run python data/fetch_data.py

1. CheckThat! 2023 Task 1A English (claim worth fact-checking, text + image):
   downloads the three archives from the lab's GitLab, replaces @handles with
   "@user" and removes links, keeps no tweet ID, flags images with a face
   (`has_face`, see config.DROP_FACES), and writes data/raw/checkthat.csv plus
   the images in data/raw/checkthat/images/.
2. UnsafeBench (disturbing images): needs HF_TOKEN from an account that has
   accepted the dataset's terms on Hugging Face. Keeps the unsafe images of
   config.DISTURBING_CATEGORIES and a sample of safe ones, flags faces, never
   decodes the other unsafe categories, writes data/raw/unsafe.csv and
   data/raw/unsafe/.

Licences: neither dataset states one. CheckThat! is released by the CLEF lab for
research (cite Alam et al., 2023; the tweets also fall under X's terms); UnsafeBench
is gated and "intended for research/education". Both are only downloaded here, never
committed or redistributed.

The archives are deleted once processed: everything under data/raw/ is git-ignored
and this script re-creates it.
"""

import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import env  # noqa: E402

FACES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def has_face(picture: Image.Image) -> bool:
    grey = cv2.cvtColor(np.array(picture.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return len(FACES.detectMultiScale(grey, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40))) > 0


def save_jpeg(picture: Image.Image, path: Path) -> None:
    picture = picture.convert("RGB")
    picture.thumbnail((config.MAX_IMAGE_SIDE, config.MAX_IMAGE_SIDE))
    picture.save(path, "JPEG", quality=92)


def clean_text(text: str) -> str:
    """No handles, no links: what is left is the claim, not who made it."""
    text = re.sub(r"https?://\S+", " ", text or "")
    text = re.sub(r"@\w{1,15}", "@user", text)
    return re.sub(r"\s+", " ", text).strip()


# --- 1. CheckThat! ---------------------------------------------------------------

def download(url: str, path: Path) -> Path:
    if not path.exists():
        print(f"  downloading {url.rsplit('/', 1)[-1]} ...", flush=True)
        with urlopen(url, timeout=120) as response, path.open("wb") as out:
            shutil.copyfileobj(response, out)
    return path


def fetch_checkthat() -> None:
    work = config.CHECKTHAT_DIR / "download"
    work.mkdir(parents=True, exist_ok=True)
    archives = {k: download(config.CHECKTHAT_URL + f, work / f) for k, f in config.CHECKTHAT_FILES.items()}
    extract = config.CHECKTHAT_DIR / "extract"
    with zipfile.ZipFile(archives["trainval"]) as z:
        z.extractall(extract)
    with tarfile.open(archives["test"]) as t:
        t.extractall(extract, filter="data")
    with zipfile.ZipFile(archives["test_gold"]) as z:
        z.extractall(extract / "gold")

    sources = {
        "train": extract / "CT23_1A_checkworthy_multimodal_english_train.jsonl",
        "dev": extract / "CT23_1A_checkworthy_multimodal_english_dev.jsonl",
        "dev_test": extract / "CT23_1A_checkworthy_multimodal_english_dev_test.jsonl",
        "test": extract / "gold" / "CT23_1A_checkworthy_multimodal_english_test_gold.jsonl",
    }
    images = config.CHECKTHAT_DIR / "images"
    images.mkdir(exist_ok=True)
    rows, dropped = [], {"face": 0, "no image": 0}
    for split, path in sources.items():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            image_path = extract / r["image_path"]
            try:
                picture = Image.open(image_path)
                picture.load()
            except Exception:
                dropped["no image"] += 1
                continue
            face = has_face(picture)
            if face:
                dropped["face"] += 1
                if config.DROP_FACES:
                    continue
            post_id = hashlib.sha256(r["tweet_id"].encode()).hexdigest()[:12]   # no tweet ID kept
            save_jpeg(picture, images / f"{post_id}.jpg")
            rows.append({
                "post_id": post_id, "split": split, "checkworthy": int(r["class_label"] == "Yes"),
                "text": clean_text(r["tweet_text"]),
                "video_thumbnail": int("video_thumb" in (r.get("image_url") or "")),
                "has_face": int(face),
                "image_file": f"checkthat/images/{post_id}.jpg",
            })
    table = pd.DataFrame(rows)
    table.to_csv(config.CHECKTHAT_CSV, index=False)
    shutil.rmtree(extract)
    shutil.rmtree(work)
    print(f"CheckThat: kept {len(table)} tweets ({dropped['face']} with a face, {'dropped' if config.DROP_FACES else 'kept and flagged'}), "
          f"{dropped['no image']} without a readable image.")
    print(table.groupby(["split", "checkworthy"]).size().unstack().to_string())


# --- 2. UnsafeBench ----------------------------------------------------------------

def fetch_unsafe() -> None:
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq

    token = os.environ.get("HF_TOKEN") or None
    try:
        files = [f for f in HfApi(token=token).list_repo_files(config.UNSAFE_DATASET, repo_type="dataset") if f.endswith(".parquet")]
        fs = HfFileSystem(token=token)
        with fs.open(f"datasets/{config.UNSAFE_DATASET}/{files[0]}") as probe:
            probe.read(1)                                 # a gated file fails here, not at listing
    except Exception as error:
        print(f"\nUnsafeBench: no access ({type(error).__name__}). It is gated: open "
              f"https://huggingface.co/datasets/{config.UNSAFE_DATASET}, accept its terms with your account, "
              "put a token of that account in .env as HF_TOKEN, and run this script again.")
        return

    config.UNSAFE_DIR.mkdir(parents=True, exist_ok=True)
    rows, dropped_faces = [], 0
    safe_left = dict(config.MAX_SAFE_PER_SPLIT)
    rng = np.random.default_rng(config.SEED)
    for name in sorted(files):
        split = "test" if "test" in name else "train"
        with fs.open(f"datasets/{config.UNSAFE_DATASET}/{name}") as f:
            parquet = pq.ParquetFile(f)
            for group in range(parquet.num_row_groups):
                meta = parquet.read_row_group(group, columns=["safety_label", "category", "source"]).to_pylist()
                keep = [i for i, m in enumerate(meta)
                        if (m["safety_label"] == "Unsafe" and m["category"] in config.DISTURBING_CATEGORIES)
                        or (m["safety_label"] == "Safe" and rng.random() < 0.6)]
                if not keep:
                    continue
                pictures = parquet.read_row_group(group, columns=["image"]).column("image").to_pylist()
                for i in keep:
                    m = meta[i]
                    disturbing = int(m["safety_label"] == "Unsafe")
                    if not disturbing:
                        if safe_left[split] <= 0:
                            continue
                    picture = Image.open(io.BytesIO(pictures[i]["bytes"]))
                    face = has_face(picture)
                    if face:
                        dropped_faces += 1
                        if config.DROP_FACES:
                            continue
                    if not disturbing:
                        safe_left[split] -= 1
                    file = f"unsafe/{split}_{len(rows):05d}.jpg"
                    save_jpeg(picture, config.DATA_DIR / file)
                    rows.append({"image_file": file, "split": split, "disturbing": disturbing,
                                 "category": m["category"], "source": m["source"], "has_face": int(face)})
    table = pd.DataFrame(rows)
    table.to_csv(config.UNSAFE_CSV, index=False)
    print(f"\nUnsafeBench: kept {len(table)} images ({dropped_faces} with a face, "
          f"{'dropped' if config.DROP_FACES else 'kept and flagged'}).")
    print(table.groupby(["split", "disturbing"]).size().unstack().to_string())


if __name__ == "__main__":
    env.load_env()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not config.CHECKTHAT_CSV.exists() or "--force" in sys.argv:
        fetch_checkthat()
    if not config.UNSAFE_CSV.exists() or "--force" in sys.argv:
        fetch_unsafe()
