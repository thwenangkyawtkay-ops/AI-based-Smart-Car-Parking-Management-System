"""Local result cache for the Kaggle parking pipeline.

Every finished Kaggle run is remembered here, keyed by the *content* of the
video plus the model/confidence/start-id settings.  Before touching Kaggle the
runner asks this cache first, so:

  * same video + same settings  -> result plays instantly, no upload, no GPU
  * different video             -> cache miss, normal Kaggle run
  * different settings          -> cache miss (new result is stored next to the
                                   old one, so both stay available)

The cache lives next to the downloaded results::

    output_videos/.cache/index.json
    output_videos/<video>_kaggle_<key8>/...

Nothing here imports Qt or Kaggle, so it is safe to use from the worker thread
and from the command line.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = Path(os.environ.get("PARKING_OUTPUT_DIR") or (ROOT / "output_videos"))

CACHE_VERSION = 1
CACHE_DIR = OUTPUT_ROOT / ".cache"
INDEX_FILE = CACHE_DIR / "index.json"

_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
#  Hashing / keys
# ---------------------------------------------------------------------------
def sha256_file(path, chunk_size=4 * 1024 * 1024, on_progress=None):
    """Return the sha256 of a file. Never loads the whole video into RAM."""
    path = Path(path)
    total = path.stat().st_size or 1
    digest = hashlib.sha256()
    done = 0
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
            done += len(block)
            if on_progress:
                on_progress(min(100, int(done * 100 / total)))
    return digest.hexdigest()



def make_key(video_hash, model_dataset, conf, start_id):
  """Stable key for one (video content, model, confidence, start id) combo."""
  raw = "|".join((
      f"v{CACHE_VERSION}",
      (video_hash or "").strip().lower(),
      (model_dataset or "").strip().lower(),
      f"{float(conf):.4f}",
      str(int(start_id)),
  ))
  return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def find_saved_gate_folder(media_path, media_hash="", gate="gate", output_root=None):
  """Find a saved result folder under output_videos/plate_videos/<gate>."""
  root = Path(output_root) if output_root else OUTPUT_ROOT
  gate_dir = root / "plate_videos" / (gate or "gate")
  if not gate_dir.is_dir():
    return None

  stem = Path(media_path).stem
  hash8 = (media_hash or "").strip().lower()[:8]
  candidates = [p for p in gate_dir.iterdir() if p.is_dir() and not p.name.endswith(".download")]
  if not candidates:
    return None

  exact_name = f"{stem}_{gate}_{hash8}" if hash8 else ""
  matched = None
  if exact_name:
    exact_dir = gate_dir / exact_name
    if exact_dir.is_dir():
      matched = exact_dir

  if matched is None and hash8:
    hash_matches = sorted(
        [p for p in candidates if p.name.endswith(f"_{hash8}")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if hash_matches:
      matched = hash_matches[0]

  if matched is None:
    stem_matches = sorted(
        [p for p in candidates if p.name.startswith(f"{stem}_{gate}_")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if stem_matches:
      matched = stem_matches[0]

  if matched is None:
    return None

  json_path = matched / "plate_result.json"
  image_path = matched / "plate_result.jpg"
  video_path = matched / "plate_result.mp4"

  plate_data = {}
  if json_path.is_file():
    try:
      plate_data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
      plate_data = {}

  img_str = str(image_path) if image_path.is_file() and image_path.stat().st_size > 0 else ""
  vid_str = str(video_path) if video_path.is_file() and video_path.stat().st_size > 0 else ""
  if not img_str and not vid_str:
    return None

  media_type = "video" if vid_str else "image"
  return {
      "task": "plate_recognition",
      "kind": "gate_plate",
      "gate": gate,
      "media_type": media_type,
      "output_dir": str(matched),
      "video": vid_str,
      "image": img_str,
      "plate_result_json": str(json_path) if json_path.is_file() else "",
      "plate_result": plate_data,
      "plate": plate_data.get("plate") or "",
      "success": bool(plate_data.get("success", bool(img_str or vid_str))),
      "region": plate_data.get("region"),
      "yolo_confidence": plate_data.get("yolo_confidence"),
      "character_probabilities": plate_data.get("character_probabilities") or [],
      "cached": True,
      "cache_key": make_gate_key(media_hash, gate=gate, media_type=media_type, conf=0.25),
  }


# ── Add right here (below make_key, above # Index storage) ──────────────────
GATE_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
GATE_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def detect_gate_media_type(path):
  ext = Path(path).suffix.lower()
  return "image" if ext in GATE_IMAGE_EXTS else "video"


def make_gate_key(media_hash, gate="gate", media_type="video", conf=0.25):
  """Stable cache key for an entry/exit gate image or video."""
  raw = "|".join((
      f"v{CACHE_VERSION}",
      "gate_plate",
      (gate or "gate").strip().lower(),
      (media_type or "video").strip().lower(),
      (media_hash or "").strip().lower(),
      f"{float(conf):.4f}",
  ))
  return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _gate_entry_ok(entry):
  if not isinstance(entry, dict):
    return False
  media_type = entry.get("media_type", "video")
  target = entry.get("video") if media_type == "video" else entry.get("image")
  return bool(target and os.path.isfile(target) and os.path.getsize(target) > 0)


def find_gate_result(media_hash, gate="gate", media_type="video", conf=0.25):
  """Return cached gate result dict if its output video/image still exists."""
  key = make_gate_key(media_hash, gate=gate, media_type=media_type, conf=conf)
  with _LOCK:
    entry = _load_index()["entries"].get(key)
  if not _gate_entry_ok(entry):
    return None
  return {
      **entry,
      "cached": True,
      "cache_key": key,
  }


def store_gate_result(
    result, *, media_path, media_hash, gate="gate", media_type="video", conf=0.25
):
  """Store a gate plate result (video or image) in the same cache index."""
  media_path = Path(media_path)
  kind = media_type or detect_gate_media_type(media_path)
  key = make_gate_key(media_hash, gate=gate, media_type=kind, conf=conf)
  entry = {
      "key": key,
      "kind": "gate_plate",
      "gate": gate,
      "media_type": kind,
      "media_hash": media_hash,
      "video_name": media_path.name,
      "video_path": str(media_path.resolve()),
      "output_dir": str(result.get("output_dir") or ""),
      "video": str(result.get("video") or ""),
      "image": str(result.get("image") or ""),
      "plate": result.get("plate") or "",
      "success": bool(result.get("success", False)),
      "region": result.get("region"),
      "yolo_confidence": result.get("yolo_confidence"),
      "character_probabilities": result.get("character_probabilities") or [],
      "created_at": datetime.now().isoformat(timespec="seconds"),
  }
  with _LOCK:
    index = _load_index()
    index["entries"] = _prune(index["entries"])
    index["entries"][key] = entry
    _save_index(index)
  return {**entry, "cached": True, "cache_key": key}




# ---------------------------------------------------------------------------
#  Index storage
# ---------------------------------------------------------------------------
def _empty_index():
    return {"version": CACHE_VERSION, "entries": {}}


def _load_index():
    try:
        with open(INDEX_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:  # noqa: BLE001 - missing or corrupt cache is just a miss
        return _empty_index()

    if not isinstance(data, dict):
        return _empty_index()
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return _empty_index()
    return {"version": CACHE_VERSION, "entries": entries}


def _save_index(index):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = INDEX_FILE.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)
    os.replace(tmp, INDEX_FILE)


def _entry_files_ok(entry):
    if not isinstance(entry, dict):
        return False
    for field in ("video", "slots", "timeline"):
        value = entry.get(field)
        if not value or not os.path.isfile(value):
            return False
    return True


def _prune(entries):
  alive = {}
  for k, v in entries.items():
    if isinstance(v, dict) and v.get("kind") == "gate_plate":
      if _gate_entry_ok(v):
        alive[k] = v
    elif _entry_files_ok(v):
      alive[k] = v
  return alive

# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------
def find(video_hash, model_dataset, conf, start_id):
    """Return the cached entry for these settings, or ``None``."""
    key = make_key(video_hash, model_dataset, conf, start_id)
    with _LOCK:
        entry = _load_index()["entries"].get(key)
    return entry if _entry_files_ok(entry) else None


def get_by_key(key):
    if not key:
        return None
    with _LOCK:
        entry = _load_index()["entries"].get(key)
    return entry if _entry_files_ok(entry) else None


def store(result, *, video_path, video_hash, model_dataset, conf, start_id,
          kernel=""):
    """Remember a downloaded result. Returns the stored entry."""
    video_path = Path(video_path)
    key = make_key(video_hash, model_dataset, conf, start_id)
    entry = {
        "key": key,
        "video_hash": video_hash,
        "video_name": video_path.name,
        "video_path": str(video_path.resolve()),
        "video_size": video_path.stat().st_size,
        "model_dataset": model_dataset,
        "conf": float(conf),
        "start_id": int(start_id),
        "kernel": kernel,
        "output_dir": str(result.get("output_dir") or ""),
        "video": str(result.get("video") or ""),
        "raw_video": str(result.get("raw_video") or result.get("video") or ""),
        "roi_video": str(result.get("roi_video") or ""),
        "slots": str(result.get("slots") or ""),
        "timeline": str(result.get("timeline") or ""),
        "summary": result.get("summary") or {},
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    with _LOCK:
        index = _load_index()
        index["entries"] = _prune(index["entries"])
        index["entries"][key] = entry
        _save_index(index)
    return entry

def _entry_latest_ts(entry):
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("roi_updated_at") or entry.get("created_at") or "")

def latest():
    """Newest cached entry whose result files still exist, or ``None``."""
    with _LOCK:
        entries = _prune(_load_index()["entries"])
    if not entries:
        return None
    return max(entries.values(), key=lambda e: e.get("created_at") or "")

def attach_roi_to_latest(rois, roi_video_path):
    """Update the newest cache entry to point to an ROI-rendered video."""
    roi_video_path = str(Path(roi_video_path).resolve())
    with _LOCK:
        index = _load_index()
        entries = _prune(index["entries"])
        if not entries:
            return None

        newest_key = max(entries.keys(), key=lambda k: _entry_latest_ts(entries[k]))
        entry = entries[newest_key]

        if not entry.get("raw_video") and entry.get("video"):
            entry["raw_video"] = entry["video"]

        entry["rois"] = rois
        entry["roi_video"] = roi_video_path
        entry["video"] = roi_video_path
        entry["roi_updated_at"] = datetime.now().isoformat(timespec="seconds")

        index["entries"] = entries
        _save_index(index)
        return entry


def latest_result():
    """Newest cached entry, already shaped like a runner result (or ``None``)."""
    return entry_result(latest())


def entry_result(entry):
    """Shape a cache entry like ``KaggleRunner.run()``'s return value."""
    if not entry:
        return None
    return {
        "output_dir": entry.get("output_dir"),
        "video": entry.get("video"),
        "raw_video": entry.get("raw_video") or entry.get("video"),
        "roi_video": entry.get("roi_video"),
        "summary": entry.get("summary") or {},
        "slots": entry.get("slots"),
        "timeline": entry.get("timeline"),
        "cached": True,
        "cached_at": entry.get("created_at"),
        "cache_key": entry.get("key"),
        "video_name": entry.get("video_name"),
        "video_path": entry.get("video_path"),
        "video_hash": entry.get("video_hash"),
        "model_dataset": entry.get("model_dataset"),
        "conf": entry.get("conf"),
        "start_id": entry.get("start_id"),
    }
