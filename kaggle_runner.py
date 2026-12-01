"""Desktop -> Kaggle -> Desktop bridge for the parking YOLO pipeline.

Flow implemented here (all automatic):

  1. publish the selected video as a new version of a private Kaggle dataset
  2. push ``kaggle_bridge/kaggle_kernel/main.py`` as a T4 GPU script kernel
  3. poll the kernel until it finishes (forwarding log lines to the desktop)
  4. download ``/kaggle/working`` (annotated mp4 + JSON) into ``output_videos``

The class has no Qt dependency so it can also be used headless:

    python -m kaggle_bridge.kaggle_runner --video "C:/path/to/your_video.mp4"

Only the standard Kaggle credentials are needed (``~/.kaggle/kaggle.json`` or
``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` environment variables).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

try:  # package import (python -m kaggle_bridge.kaggle_runner / desktop client)
  from .result_cache import (
      entry_result as cache_entry_result,
      find as cache_find,
      find_gate_result,
      make_key,
      sha256_file,
      store as cache_store,
      store_gate_result,
  )
except ImportError:  # executed as a plain script: python kaggle_bridge\kaggle_runner.py
  from result_cache import (  # type: ignore[no-redef]
      entry_result as cache_entry_result,
      find as cache_find,
      find_gate_result,
      make_key,
      sha256_file,
      store as cache_store,
      store_gate_result,
  )

ROOT = Path(__file__).resolve().parent.parent
BRIDGE_DIR = ROOT / "kaggle_bridge"
KERNEL_SRC = BRIDGE_DIR / "kaggle_kernel"
WORK_DIR = BRIDGE_DIR / "_work"
OUTPUT_ROOT = ROOT / "output_videos"

DEFAULT_MODEL_DATASET = "nangkyawtkaythwe/new-model"
DEFAULT_VIDEO_DATASET = "nangkyawtkaythwe/parking-video-inbox"
DEFAULT_KERNEL = "nangkyawtkaythwe/parking-yolo-kaggle"
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TERMINAL_OK = {"COMPLETE"}
TERMINAL_FAIL = {"ERROR", "CANCEL_ACKNOWLEDGED"}
TERMINAL_STATES = TERMINAL_OK | TERMINAL_FAIL


class KagglePipelineError(RuntimeError):
    """A user-facing failure in the Kaggle round trip."""


class KaggleCancelled(KagglePipelineError):
    """The user pressed STOP while the pipeline was running."""


def _now():
    return datetime.now().strftime("%H:%M:%S")


def _plain_logs(raw):
    """Turn Kaggle's JSON log payload into plain text.

    ``kernels_logs`` returns either free text (older kernels) or a JSON array of
    ``{"stream_name": ..., "data": ...}`` chunks. The desktop status bar and the
    error tail need readable lines, not raw JSON, so both shapes are normalised.
    """
    text = (raw or "").strip()
    if not text:
        return ""

    if not text.startswith("["):
        return text

    payload = None
    try:
        payload = json.loads(text)
    except ValueError:
        # Kaggle sometimes inserts a newline before each separating comma.
        try:
            payload = json.loads(re.sub(r"\n\s*,", ",", text))
        except ValueError:
            return text

    if not isinstance(payload, list):
        return text

    chunks = []
    for item in payload:
        if isinstance(item, dict):
            data = item.get("data")
            if data:
                chunks.append(str(data))
        elif isinstance(item, str):
            chunks.append(item)

    plain = "".join(chunks).strip()
    return plain or text


def _credentials_available() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    kaggle_dir = Path.home() / ".kaggle"
    for name in ("kaggle.json", "credentials.json", "access_token", "access_token.txt"):
        if (kaggle_dir / name).is_file():
            return True
    return False


def _read_username_from_file():
    kaggle_dir = Path.home() / ".kaggle"
    for name in ("kaggle.json", "credentials.json"):
        try:
            with open(kaggle_dir / name, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            username = data.get("username") or data.get("user")
            if username:
                return username
        except Exception:  # noqa: BLE001 - optional fallback only
            continue
    return None


def _own_ref(ref: str, username: str) -> str:
    """Force ``owner/slug`` refs that we must be able to write to."""
    ref = (ref or "").strip().strip("/")
    if not ref:
        return ref
    if "/" not in ref:
        return f"{username}/{ref}"
    owner, slug = ref.split("/", 1)
    if owner.lower() != username.lower():
        return f"{username}/{slug}"
    return ref


def check_setup(
    model_dataset=DEFAULT_MODEL_DATASET,
    video_dataset=DEFAULT_VIDEO_DATASET,
    kernel=DEFAULT_KERNEL,
    on_log=print,
):
    """Read-only pre-flight check: credentials, model dataset, kernel.

    Nothing is uploaded and no kernel is started, so this is safe to run any
    number of times.  Returns True when the required pieces are usable.
    """
    if not _credentials_available():
        raise KagglePipelineError(
            "Kaggle credentials not found. Log in once with the Kaggle CLI "
            "(~/.kaggle/credentials.json), create ~/.kaggle/kaggle.json, "
            "or set KAGGLE_USERNAME / KAGGLE_KEY."
        )

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except SystemExit as exc:
        raise KagglePipelineError("Kaggle authentication failed") from exc

    username = None
    try:
        username = api.get_config_value(api.CONFIG_NAME_USER)
    except Exception:  # noqa: BLE001
        username = None
    username = username or os.environ.get("KAGGLE_USERNAME") or _read_username_from_file()
    if not username:
        raise KagglePipelineError("Could not determine the Kaggle username")

    on_log(f"Authenticated as: {username}")

    video_ref = _own_ref(video_dataset, username)
    kernel_ref = _own_ref(kernel, username)
    on_log(f"Video dataset   : {video_ref}")
    on_log(f"Kernel          : {kernel_ref}")

    ok = True

    try:
        status = api.dataset_status(model_dataset)
        files = [f.name for f in (api.dataset_list_files(model_dataset).files or [])]
        has_weights = any(name.lower().endswith(".pt") for name in files)
        on_log(f"Model dataset   : {model_dataset} [{status}]")
        on_log(f"  files         : {files}")
        if not has_weights:
            ok = False
            on_log("  ✗ no .pt weights found in the model dataset")
        else:
            on_log("  ✓ best.pt/.pt found")
    except Exception as exc:  # noqa: BLE001
        ok = False
        on_log(f"Model dataset   : ✗ {exc}")

    try:
        on_log(f"Video dataset   : {video_ref} [{api.dataset_status(video_ref)}]")
    except Exception:  # noqa: BLE001
        on_log(f"Video dataset   : {video_ref} not created yet "
               "(the app creates it on the first run)")

    try:
        response = api.kernels_status(kernel_ref)
        state = getattr(response, "status", response)
        state = getattr(state, "name", str(state)).upper()
        on_log(f"Kernel          : {kernel_ref} [{state}]")
    except Exception:  # noqa: BLE001
        on_log(f"Kernel          : {kernel_ref} not created yet "
               "(created automatically on the first run)")

    on_log("GPU             : phone-verified Kaggle accounts can use Tesla T4")
    on_log("Result          : " + ("READY" if ok else "NOT READY - see ✗ above"))
    return ok


class KaggleRunner:
    """Run one video through Kaggle and return the downloaded results."""

    def __init__(
        self,
        video_path,
        model_dataset=DEFAULT_MODEL_DATASET,
        video_dataset=DEFAULT_VIDEO_DATASET,
        kernel=DEFAULT_KERNEL,
        conf=0.25,
        start_id=1,
        accelerator=DEFAULT_ACCELERATOR,
        on_log=None,
        on_progress=None,
        should_stop=None,
        keep_staging=False,
        use_cache=True,
        rois=None,
        task="parking_detection",
        plate_conf=0.25,
        gate="gate"
    ):
        self.video_path = Path(video_path)
        self.input_path = self.video_path
        self.input_kind = "image" if self.input_path.suffix.lower() in IMAGE_EXTS else "video"
        self.rois = rois or []
        self.task = task
        self.gate = gate
        self.plate_conf = float(plate_conf)
        
        self.model_dataset = model_dataset
        self.video_dataset = video_dataset
        self.kernel = kernel
        self.conf = float(conf)
        self.start_id = int(start_id)
        self.accelerator = accelerator
        self.on_log = on_log or print
        self.on_progress = on_progress or (lambda pct, msg: None)
        self.should_stop = should_stop or (lambda: False)
        self.keep_staging = keep_staging
        self.use_cache = bool(use_cache)

        self.api = None
        self.username = ""
        self.video_ref = ""
        self.kernel_ref = ""
        self.staging = None
        self.output_dir = None
        self.video_hash = ""
        self.cache_key = ""

    # ------------------------------------------------------------------
    #  helpers
    # ------------------------------------------------------------------
    def log(self, msg):
        self.on_log(f"{_now()}  {msg}")

    def progress(self, pct, msg):
        self.on_progress(int(pct), msg)
        self.log(msg)

    def check_stop(self):
        if self.should_stop():
            raise KaggleCancelled("Stopped by user")

    # ------------------------------------------------------------------
    #  main entry point
    # ------------------------------------------------------------------
    def run(self):
        if not self.input_path.is_file():
            raise KagglePipelineError(f"Input file not found: {self.input_path}")
        allowed = IMAGE_EXTS if self.input_kind == "image" else VIDEO_EXTS
        if self.input_path.suffix.lower() not in allowed:
            raise KagglePipelineError(f"Unsupported {self.input_kind} format: {self.input_path.suffix}")

        # Fingerprint the video first: a cache hit needs no credentials and no
        # network at all.
        self.progress(0, f"Fingerprinting the {self.input_kind}...")
        self.video_hash = sha256_file(
            self.input_path, on_progress=self._hash_progress)
        self.cache_key = make_key(
            self.video_hash, self.model_dataset, self.conf, self.start_id)
        self.log(f"Video sha256 {self.video_hash[:16]}... | "
                 f"settings key {self.cache_key[:8]}")

        if self.use_cache and self.task == "plate_recognition":
          hit = find_gate_result(
              self.video_hash,
              gate=self.gate,
              media_type=self.input_kind,
              conf=self.plate_conf,
          )
          if hit:
            self.log(
                f"Gate cache hit ({self.gate}, {self.input_kind}) - reusing"
                " saved result"
            )
            self.progress(100, "Cached gate result ready")
            return hit

        if self.use_cache and self.input_kind == "video" and not self.rois:
            entry = cache_find(self.video_hash, self.model_dataset, self.conf,
                               self.start_id)
            if entry:
                when = str(entry.get("created_at") or "")[:19].replace("T", " ")
                self.log(f"Cache hit - same video and settings as {when}; "
                         "reusing the downloaded result")
                self.progress(100, "Cached result ready - Kaggle was not used")
                return cache_entry_result(entry)
            self.log("Cache miss - this video/setting combination is new")

        self.check_stop()
        self.progress(2, "Checking Kaggle credentials...")
        self._connect()

        try:
            self.progress(6, f"Preparing upload staging for {self.input_path.name}...")
            ds_dir, config = self._stage_input()

            self.check_stop()
            self.progress(12, "Uploading video dataset to Kaggle (this can take a while)...")
            self._publish_dataset(ds_dir)

            self.check_stop()
            self.progress(30, "Waiting for Kaggle to process the dataset...")
            self._wait_dataset_ready()

            self.check_stop()
            self.progress(40, "Pushing the T4 notebook kernel...")
            kernel_dir = self._stage_kernel(config)
            self._push_kernel(kernel_dir)

            self.check_stop()
            self.progress(48, "Kernel queued - waiting for a Tesla T4...")
            self._wait_kernel()

            self.check_stop()
            self.progress(90, "Downloading results to output_videos...")
            result = self._download_results()
            result.update({
                "cached": False,
                "input_kind": self.input_kind,
                "cache_key": self.cache_key,
                "video_hash": self.video_hash,
                "video_path": str(self.video_path.resolve()),
                "video_name": self.video_path.name,
                "model_dataset": self.model_dataset,
                "conf": self.conf,
                "start_id": self.start_id,
            })

            if self.task == "plate_recognition":
              try:
                store_gate_result(
                    result,
                    media_path=self.input_path,
                    media_hash=self.video_hash,
                    gate=self.gate,
                    media_type=self.input_kind,
                    conf=self.plate_conf,
                )
                self.log("Gate result saved to the local cache")
              except Exception as exc:  # noqa: BLE001
                self.log(f"Could not update gate cache ({exc})")
            else:
              try:
                if self.input_kind != "video" or self.rois:
                  raise RuntimeError(
                      "Cache skipped for image input or ROI-specific runs"
                  )
                cache_store(
                    result,
                    video_path=self.input_path,
                    video_hash=self.video_hash,
                    model_dataset=self.model_dataset,
                    conf=self.conf,
                    start_id=self.start_id,
                    kernel=self.kernel_ref or self.kernel,
                )
                self.log("Result saved to the local cache")
              except Exception as exc:  # noqa: BLE001 - caching is best effort
                self.log(f"Could not update the cache index ({exc})")

            self.progress(100, "Done - result is ready in Live View")
            return result
        finally:
            if self.staging and not self.keep_staging:
                shutil.rmtree(self.staging, ignore_errors=True)
                self.staging = None

    def _hash_progress(self, pct):
        # Hashing is a small slice of the whole run: keep the bar in 0..2 %.
        self.on_progress(min(2, int(pct * 2 / 100)), "Fingerprinting the video...")

    # ------------------------------------------------------------------
    #  credentials + API
    # ------------------------------------------------------------------
    def _connect(self):
        if not _credentials_available():
            raise KagglePipelineError(
                "Kaggle credentials not found. Log in once with the Kaggle CLI "
                "(~/.kaggle/credentials.json) or create ~/.kaggle/kaggle.json "
                "(Kaggle -> Settings -> Create New Token), or set "
                "KAGGLE_USERNAME and KAGGLE_KEY."
            )

        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
        except ImportError as exc:
            raise KagglePipelineError(
                "The 'kaggle' package is not installed. Run: pip install kaggle"
            ) from exc

        api = KaggleApi()
        try:
            api.authenticate()
        except SystemExit as exc:  # authenticate() calls exit() on failure
            raise KagglePipelineError("Kaggle authentication failed") from exc

        username = None
        try:
            username = api.get_config_value(api.CONFIG_NAME_USER)
        except Exception:  # noqa: BLE001
            username = None
        username = username or os.environ.get("KAGGLE_USERNAME") or _read_username_from_file()
        if not username:
            raise KagglePipelineError(
                "Could not determine the Kaggle username. Add 'username' to kaggle.json."
            )

        self.api = api
        self.username = username
        self.video_ref = _own_ref(self.video_dataset, username)
        self.kernel_ref = _own_ref(self.kernel, username)

        self.log(f"Authenticated as {username}")
        self.log(f"Model dataset : {self.model_dataset}")
        self.log(f"Input dataset : {self.video_ref}")
        self.log(f"Kernel        : {self.kernel_ref} ({self.accelerator})")

    # ------------------------------------------------------------------
    #  dataset upload
    # ------------------------------------------------------------------
    def _stage_input(self):
        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.staging = WORK_DIR / run_id
        ds_dir = self.staging / "video_dataset"
        ds_dir.mkdir(parents=True, exist_ok=True)

        target = ds_dir / self.input_path.name
        try:
            os.link(self.input_path, target)  # no extra disk usage on NTFS
        except OSError:
            self.log("Hardlink not possible, copying video...")
            shutil.copy2(self.input_path, target)

        slug = self.video_ref.split("/", 1)[1]
        with open(ds_dir / "dataset-metadata.json", "w", encoding="utf-8") as fh:
            json.dump({
                "title": "Parking Input Inbox",
                "id": self.video_ref,
                "subtitle": "Private video uploads for the parking desktop app",
                "description": (
                    "Private input inbox used by the Myanmar Smart Car Parking System "
                    "desktop client. Each version contains one image or video."
                ),
                "licenses": [{"name": "other"}],
            }, fh, indent=2)

        config = {
            "input_name": self.input_path.name,
            "input_kind": self.input_kind,
            "conf": self.conf,
            "start_id": self.start_id,
            "rois": self.rois,
            "task": self.task,
            "plate_conf": self.plate_conf,
        }
        with open(ds_dir / "config.json", "w", encoding="utf-8") as fh:
            json.dump(config, fh, indent=2)

        self.log(f"Staged {self.input_path.name} ({self.input_kind}, "
                 f"{self.input_path.stat().st_size / (1024 * 1024):.1f} MB)")
        return ds_dir, config

    def _publish_dataset(self, ds_dir):
        mine = []
        try:
            mine = self.api.dataset_list(mine=True) or []
        except Exception as exc:  # noqa: BLE001
            self.log(f"Could not list own datasets ({exc}); will try create first")

        refs = {getattr(d, "ref", "") for d in mine}
        notes = f"input {self.input_path.name} @ {datetime.now().isoformat(timespec='seconds')}"

        if self.video_ref in refs:
            self.log("Existing dataset found - creating a new version")
            self.api.dataset_create_version(
                str(ds_dir), version_notes=notes, dir_mode="skip",
                quiet=True, delete_old_versions=False,
            )
        else:
            self.log("Dataset does not exist yet - creating it")
            self.api.dataset_create_new(
                str(ds_dir), public=False, dir_mode="skip", quiet=True,
            )
        self.log("Dataset upload accepted by Kaggle")

    def _wait_dataset_ready(self, timeout=1800, interval=10):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            self.check_stop()
            try:
                status = (self.api.dataset_status(self.video_ref) or "").lower()
            except Exception as exc:  # noqa: BLE001
                status = f"pending ({exc})"
            if status != last:
                self.log(f"Dataset status: {status}")
                last = status
            if status in {"ready", "ok"}:
                return
            if status in {"failed", "deleted"}:
                raise KagglePipelineError(f"Kaggle dataset processing failed ({status})")
            time.sleep(interval)
        raise KagglePipelineError("Timed out waiting for the Kaggle dataset")

    # ------------------------------------------------------------------
    #  kernel push + monitoring
    # ------------------------------------------------------------------
    def _stage_kernel(self, config):
        kernel_dir = self.staging / "kernel"
        kernel_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(KERNEL_SRC / "main.py", kernel_dir / "main.py")

        meta = {
            "id": self.kernel_ref,
            "title": "Parking Yolo Kaggle",
            "code_file": "main.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            # Newer Kaggle images (Python 3.13) ship without ultralytics, so the
            # kernel needs internet once to pip-install it.
            "enable_internet": True,
            "machine_shape": self.accelerator,
            "dataset_sources": [self.model_dataset, self.video_ref],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        with open(kernel_dir / "kernel-metadata.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        self.log(f"Kernel metadata prepared ({self.input_kind}, conf={self.conf}, start_id={self.start_id}, ROI zones={len(self.rois)})")
        return kernel_dir

    def _push_kernel(self, kernel_dir, attempts=6, delay=20):
        last_error = None
        for attempt in range(1, attempts + 1):
            self.check_stop()
            try:
                self.api.kernels_push(
                    str(kernel_dir), acc=self.accelerator, no_run=False,
                )
                self.log("Kernel pushed - execution started")
                return
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                self.log(f"Kernel push attempt {attempt}/{attempts} failed: {exc}")
                if attempt < attempts:
                    time.sleep(delay)
        raise KagglePipelineError(f"Could not push the Kaggle kernel: {last_error}")

    def _wait_kernel(self, timeout=4 * 3600, interval=15):
            deadline = time.time() + timeout
            started = time.time()
            last_state = None
            log_offset = 0
            last_marker = time.time()
            last_pct = 48
    
            while time.time() < deadline:
                self.check_stop()
    
                try:
                    response = self.api.kernels_status(self.kernel_ref)
                except Exception as exc:  # noqa: BLE001
                    self.log(f"Status check failed ({exc}); retrying...")
                    time.sleep(interval)
                    continue
    
                state = getattr(response, "status", response)
                state = getattr(state, "name", str(state)).upper()
    
                if state != last_state:
                    self.log(f"Kernel status: {state}")
                    last_state = state
    
                if state in TERMINAL_OK:
                    return
                if state in TERMINAL_FAIL:
                    tail = self._failure_tail()
                    raise KagglePipelineError(
                        f"Kaggle kernel ended with {state}.\n\n{tail}"
                    )
    
                if time.time() - last_marker >= 20:
                    last_marker = time.time()
                    logs = self._fetch_logs()
                    if logs and len(logs) > log_offset:
                        new = logs[log_offset:]
                        log_offset = len(logs)
                        for line in new.strip().splitlines()[-4:]:
                            line = line.strip()
                            if line:
                                self.log(f"  {line}")
                    # Running is by far the longest phase; creep the bar forward.
                    pct = 50 + min(35, int((time.time() - started) // 120))
                    if pct != last_pct:
                        last_pct = pct
                        self.progress(pct, "Kernel running on Kaggle...")
    
                time.sleep(interval)
    
            raise KagglePipelineError("Timed out waiting for the Kaggle kernel (4h)")

    def _fetch_logs(self):
        try:
            raw = self.api.kernels_logs(self.kernel_ref) or ""
        except Exception:  # noqa: BLE001
            return ""
        return _plain_logs(raw)

    def _failure_tail(self, attempts=3, delay=6, lines=20):
        """Return the useful end of the kernel log for an ERROR state."""
        logs = ""
        for attempt in range(attempts):
            logs = self._fetch_logs()
            if logs.strip():
                break
            if attempt < attempts - 1:
                time.sleep(delay)

        if not logs.strip():
            return ("(no kernel log available yet - open the kernel page on "
                    "kaggle.com to inspect it)")

        all_lines = [ln.rstrip() for ln in logs.splitlines() if ln.strip()]
        markers = ("Error", "error:", "Traceback", "Exception", "raise ", "[parking]")
        interesting = [ln for ln in all_lines if any(m in ln for m in markers)]
        chosen = interesting[-lines:] if interesting else all_lines[-lines:]
        return "\n".join(chosen)

    # ------------------------------------------------------------------
    #  output download
    # ------------------------------------------------------------------
    def _download_results(self):
        if self.task == "plate_recognition":
            return self._download_plate_results()
        
        suffix = (self.cache_key or "")[:8] or datetime.now().strftime("%H%M%S")
        name = f"{self.input_path.stem}_kaggle_{suffix}"
        final_dir = OUTPUT_ROOT / name
        out_dir = OUTPUT_ROOT / f"{name}.download"
        if out_dir.exists(): shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            for attempt in range(1, 4):
                try:
                    self.api.kernels_output(self.kernel_ref, str(out_dir), force=True, quiet=True)
                    break
                except Exception as exc:
                    self.log(f"Download attempt {attempt}/3 failed: {exc}")
                    if attempt == 3: raise
                    time.sleep(10)
        except Exception as exc:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise KagglePipelineError(f"Result download failed: {exc}") from exc

        summary_path = next(out_dir.rglob("summary.json"), None)
        slots_path = next(out_dir.rglob("slots.json"), None)
        timeline_path = next(out_dir.rglob("timeline.json"), None)
        media_name = "parking_result.jpg" if self.input_kind == "image" else "parking_result.mp4"
        media_path = next(out_dir.rglob(media_name), None)
        if not all((summary_path, slots_path, timeline_path, media_path)):
            files = [str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file()]
            shutil.rmtree(out_dir, ignore_errors=True)
            raise KagglePipelineError("Kernel finished but expected outputs are missing. Downloaded: " + str(files[:20]))
        try:
            with open(summary_path, "r", encoding="utf-8") as fh: summary = json.load(fh)
        except Exception as exc:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise KagglePipelineError(f"Could not read summary.json: {exc}") from exc
        if final_dir.exists(): shutil.rmtree(final_dir, ignore_errors=True)
        os.replace(out_dir, final_dir)
        summary_path = next(final_dir.rglob("summary.json"), None)
        media_path = next(final_dir.rglob(media_name), None)
        slots_path = next(final_dir.rglob("slots.json"), None)
        timeline_path = next(final_dir.rglob("timeline.json"), None)
        self.output_dir = final_dir
        self.log(f"Downloaded result to {final_dir}")
        return {"output_dir": str(final_dir),
                "video": str(media_path) if self.input_kind == "video" else None,
                "raw_video": str(media_path) if self.input_kind == "video" else None,
                "image": str(media_path) if self.input_kind == "image" else None,
                "media": str(media_path), "summary": summary,
                "slots": str(slots_path), "timeline": str(timeline_path)}
    
    def _download_plate_results(self):
      gate_root = OUTPUT_ROOT / "plate_videos" / (self.gate or "gate")
      gate_root.mkdir(parents=True, exist_ok=True)
      suffix = (self.video_hash or "")[:8] or datetime.now().strftime("%H%M%S")
      name = f"{self.input_path.stem}_{self.gate}_{suffix}"
      final_dir = gate_root / name
      out_dir = gate_root / f"{name}.download"

      if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
      out_dir.mkdir(parents=True, exist_ok=True)

      try:
        self.api.kernels_output(
            self.kernel_ref,
            str(out_dir),
            force=True,
            quiet=True,
        )
      except Exception as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise KagglePipelineError(
            f"Plate result download failed: {exc}"
        ) from exc

      json_path = next(out_dir.rglob("plate_result.json"), None)
      image_path = next(out_dir.rglob("plate_result.jpg"), None)
      video_path = next(out_dir.rglob("plate_result.mp4"), None)

      if not json_path or (not image_path and not video_path):
        files = [
            str(p.relative_to(out_dir))
            for p in out_dir.rglob("*")
            if p.is_file()
        ]
        shutil.rmtree(out_dir, ignore_errors=True)
        raise KagglePipelineError(
            "Plate recognition outputs are missing: " + str(files[:20])
        )

      try:
        with open(json_path, "r", encoding="utf-8") as fh:
          plate_result = json.load(fh)
      except Exception as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise KagglePipelineError(
            f"Could not read plate_result.json: {exc}"
        ) from exc

      if final_dir.exists():
        shutil.rmtree(final_dir, ignore_errors=True)
      os.replace(out_dir, final_dir)

      json_path = next(final_dir.rglob("plate_result.json"), None)
      image_path = next(final_dir.rglob("plate_result.jpg"), None)
      video_path = next(final_dir.rglob("plate_result.mp4"), None)

      self.output_dir = final_dir
      self.log(f"Downloaded plate result to {final_dir}")

      return {
          "task": "plate_recognition",
          "gate": self.gate,
          "media_type": "video" if video_path else "image",
          "output_dir": str(final_dir),
          "video": str(video_path) if video_path else None,
          "image": str(image_path) if image_path else None,
          "plate_result_json": str(json_path),
          "plate_result": plate_result,
          "plate": plate_result.get("plate"),
          "success": plate_result.get("success", False),
          "region": plate_result.get("region"),
          "yolo_confidence": plate_result.get("yolo_confidence"),
          "character_probabilities": plate_result.get(
              "character_probabilities"
          ),
      }


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one video through Kaggle T4")
    parser.add_argument("--video", help="Path to the input video")
    parser.add_argument("--model-dataset", default=DEFAULT_MODEL_DATASET)
    parser.add_argument("--video-dataset", default=DEFAULT_VIDEO_DATASET)
    parser.add_argument("--kernel", default=DEFAULT_KERNEL)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--start-id", type=int, default=1)
    parser.add_argument("--keep-staging", action="store_true")
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignore the local result cache and always run Kaggle")
    parser.add_argument("--check", action="store_true",
                        help="Only verify credentials/datasets/kernel, then exit")
    args = parser.parse_args(argv)

    if args.check:
        try:
            ok = check_setup(
                model_dataset=args.model_dataset,
                video_dataset=args.video_dataset,
                kernel=args.kernel,
            )
        except KagglePipelineError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        return 0 if ok else 2

    if not args.video:
        parser.error("--video is required (or use --check)")

    runner = KaggleRunner(
        args.video,
        model_dataset=args.model_dataset,
        video_dataset=args.video_dataset,
        kernel=args.kernel,
        conf=args.conf,
        start_id=args.start_id,
        keep_staging=args.keep_staging,
        use_cache=not args.no_cache,
        on_log=print,
        on_progress=lambda pct, msg: print(f"[{pct:3d}%] {msg}", flush=True),
    )
    try:
        result = runner.run()
    except KagglePipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0

def run_plate_recognition(media_path, gate="gate", use_cache=True, **kwargs):
  """Run license plate recognition on an image or video via KaggleRunner."""
  kwargs.pop("task", None)
  runner = KaggleRunner(
      media_path,
      task="plate_recognition",
      gate=gate,
      use_cache=use_cache,
      **kwargs,
  )
  return runner.run()

if __name__ == "__main__":
    sys.exit(main())
