"""
Local LLM scene policy provider.
Calls Ollama native API (/api/chat) with a custom Modelfile model
(system prompt baked in). Non-blocking: background daemon thread.
Auto-creates/updates model from Modelfile on startup.
"""

import json
import os
import re
import time
import threading
import queue
from collections import deque
import urllib.request
import urllib.error

from .lever_defs import SCENE_LEVERS, validate_and_clamp, enforce_constraints
from .scene_prompts import build_scene_user_prompt

_DEFAULT_ENDPOINT = "http://localhost:11434/api/chat"
_DEFAULT_MODEL = "scene-engineer"
_DEFAULT_TIMEOUT = 3.0


class ScenePolicyProvider:
    """
    Manages LLM-based scene bias generation.
    - Background daemon thread for non-blocking calls
    - Only invoked on scene transitions (not every tick)
    - Caches result for duration of current scene
    - Falls back to {} on any failure
    """

    def __init__(self, endpoint=None, model=None, timeout=None,
                 enabled=True, shadow=True):
        self._endpoint = endpoint or os.environ.get(
            "SCENE_LLM_ENDPOINT", _DEFAULT_ENDPOINT)
        self._model = model or os.environ.get(
            "SCENE_LLM_MODEL", _DEFAULT_MODEL)
        self._timeout = timeout or float(os.environ.get(
            "SCENE_LLM_TIMEOUT", str(_DEFAULT_TIMEOUT)))
        self._enabled = enabled
        self._shadow = shadow

        self._current_scene = None
        self._cached_biases = {}
        self._lock = threading.Lock()
        self._scene_cache = {}          # {scene_name: biases} persists across transitions
        self._last_submit_time = 0.0    # monotonic timestamp
        self._min_interval = float(os.environ.get(
            "SCENE_LLM_MIN_INTERVAL", "3.0"))

        self._request_queue = queue.Queue(maxsize=1)
        self._worker_thread = threading.Thread(
            target=self._background_worker, daemon=True)
        self._worker_thread.start()

        # Recent outcome memory: {scene → deque of short outcome strings}
        self._recent_outcomes = {}     # populated after each LLM call

        # JSONL session log
        self._log_dir = os.environ.get("SCENE_LLM_LOG_DIR", "scene_policy_logs")
        os.makedirs(self._log_dir, exist_ok=True)
        _ts = time.strftime("%Y%m%d_%H%M%S")
        self._log_path = os.path.join(self._log_dir, f"session_{_ts}.jsonl")
        self._log_file = open(self._log_path, "a", encoding="utf-8")

        _mode = "SHADOW" if self._shadow else "LIVE"
        print(f"[ScenePolicy] Provider ready  mode={_mode}  model={self._model}  "
              f"endpoint={self._endpoint}")
        print(f"[ScenePolicy] Log -> {self._log_path}")

        # Auto-create model + pre-warm (non-blocking)
        threading.Thread(target=self._setup_and_warm, daemon=True).start()

    # ------------------------------------------------------------------
    # Startup: auto-create model from Modelfile, then pre-warm
    # ------------------------------------------------------------------

    def _setup_and_warm(self):
        """Create/update Ollama model from Modelfile, then warm up."""
        self._auto_create_model()
        self._pre_warm()

    def _auto_create_model(self):
        """Call Ollama /api/create to sync model with local Modelfile."""
        modelfile_path = os.path.join(os.path.dirname(__file__), "Modelfile")
        if not os.path.isfile(modelfile_path):
            print("[ScenePolicy] Modelfile not found, skipping auto-create")
            return
        try:
            with open(modelfile_path, "r", encoding="utf-8") as f:
                modelfile_content = f.read()
            create_url = self._endpoint.rsplit("/", 1)[0] + "/create"
            payload = json.dumps({
                "model": self._model,
                "modelfile": modelfile_content,
            }).encode("utf-8")
            req = urllib.request.Request(
                create_url, data=payload,
                headers={"Content-Type": "application/json"}, method="POST")
            # /api/create streams status lines; read until done
            with urllib.request.urlopen(req, timeout=60) as resp:
                for line in resp:
                    pass  # consume stream
            print(f"[ScenePolicy] Model '{self._model}' created/updated from Modelfile")
        except Exception as e:
            print(f"[ScenePolicy] Model auto-create failed: {e}")

    def _pre_warm(self):
        """Send a tiny request to force Ollama to load the model into VRAM."""
        try:
            payload = json.dumps({
                "model": self._model,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": -1,
                "options": {"num_predict": 1},
            }).encode("utf-8")
            req = urllib.request.Request(
                self._endpoint, data=payload,
                headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=30)
            print("[ScenePolicy] Model pre-warmed")
        except Exception as e:
            print(f"[ScenePolicy] Pre-warm failed: {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_biases(self, scene, state_summary):
        """
        Called every tick from drive_model_step.
        Returns cached bias dict or {} if not ready / no scene.
        """
        if not self._enabled or scene is None:
            self._current_scene = scene
            return {}

        if scene == self._current_scene:
            if self._shadow:
                return {}
            with self._lock:
                return dict(self._cached_biases)

        # Scene transition — serve stale cache, trigger refresh
        self._current_scene = scene
        with self._lock:
            self._cached_biases = dict(self._scene_cache.get(scene, {}))

        # Cooldown gate
        now = time.monotonic()
        if now - self._last_submit_time >= self._min_interval:
            try:
                self._request_queue.put_nowait((scene, state_summary))
                self._last_submit_time = now
            except queue.Full:
                pass

        if self._shadow:
            return {}
        with self._lock:
            return dict(self._cached_biases)

    # ------------------------------------------------------------------
    # Background worker
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_band(summary, label):
        """Extract a band label value from summary string, e.g. 'tp=CENTERED'."""
        m = re.search(rf"\b{re.escape(label)}=(\S+)", summary)
        return m.group(1).rstrip(",") if m else "?"

    def _record_outcome(self, scene, state_summary, rc):
        """Append a short outcome string to recent_outcomes for this scene."""
        spd = self._extract_band(state_summary, "Speed")
        tp  = self._extract_band(state_summary, "tp")
        slip = self._extract_band(state_summary, "slip")
        entry = f"rc={rc}  spd={spd}  tp={tp}  slip={slip}"
        if scene not in self._recent_outcomes:
            self._recent_outcomes[scene] = deque(maxlen=3)
        self._recent_outcomes[scene].append(entry)

    def _background_worker(self):
        """Daemon thread: processes LLM requests one at a time."""
        while True:
            scene, state_summary = self._request_queue.get()
            try:
                biases, rc, raw_text = self._call_llm(scene, state_summary)
                with self._lock:
                    self._scene_cache[scene] = biases
                    if scene == self._current_scene:
                        self._cached_biases = biases
                self._record_outcome(scene, state_summary, rc)
                tag = "SHADOW" if self._shadow else "LIVE"
                print(f"[ScenePolicy] [{tag}] {scene} -> {biases}  rc={rc}")
                self._log_entry(scene, state_summary, raw_text, biases, rc)
            except Exception as e:
                print(f"[ScenePolicy] LLM call failed for {scene}: {e}")

    def _call_llm(self, scene, state_summary):
        """Streaming call to Ollama native API (runs in background thread).

        System prompt is baked into the Modelfile — only user message sent.
        Prepends recent outcome history (≤3 lines) for in-context memory.
        """
        recent = list(self._recent_outcomes.get(scene, []))
        if recent:
            history = "Recent outcomes:\n" + "\n".join(f"- {x}" for x in recent) + "\n"
        else:
            history = ""
        user_msg = history + build_scene_user_prompt(scene, state_summary)
        payload = json.dumps({
            "model": self._model,
            "messages": [{"role": "user", "content": user_msg}],
            "stream": True,
            "format": "json",
            "keep_alive": -1,
        }).encode("utf-8")

        req = urllib.request.Request(
            self._endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        chunks = []
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if obj.get("done"):
                        break
                    content = obj.get("message", {}).get("content", "")
                    if content:
                        chunks.append(content)
                except (json.JSONDecodeError, KeyError):
                    continue

        text = "".join(chunks)
        print(f"[ScenePolicy] raw LLM: {text[:200]}")
        raw = json.loads(text)

        reason_code = str(raw.pop("reason_code", raw.pop("reason", "")))
        biases = validate_and_clamp(scene, raw)
        biases = enforce_constraints(scene, biases)
        return biases, reason_code, text

    def _log_entry(self, scene, state_summary, raw_text, biases, reason_code):
        """Append one JSONL entry to the session log."""
        entry = {
            "ts": time.time(),
            "scene": scene,
            "state_summary": state_summary,
            "raw_response": raw_text,
            "biases": biases,
            "reason_code": reason_code,
        }
        try:
            self._log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._log_file.flush()
        except Exception:
            pass
