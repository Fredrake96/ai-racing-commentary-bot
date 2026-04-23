"""
Commentary LLM provider v14 — Non-blocking fire-and-forget.

submit(): submit a request, returns immediately
poll(): fetch the last result, non-blocking
Background daemon thread processes requests, stream=False single round-trip.
"""

import json
import os
import time
import threading
import queue
import urllib.request
import urllib.error


_DEFAULT_ENDPOINT = "http://localhost:11434/api/chat"
_DEFAULT_MODEL = "commentary-fast"
_DEFAULT_TIMEOUT = 3.0

_CATEGORY_DESC = {
    "SLIP": "car sliding — rear stepping out",
    "OFF_TRACK": "car went wide off the track",
    "CONTACT": "contact / collision",
    "EDGE_SAVE": "on the edge, barely saved it",
    "LOCK_UP": "wheels locked under heavy braking",
    "OVERSTEER": "rear slides out, counter-steer applied",
}

_HALLUCINATION_WORDS = {
    "wet", "rain", "pit stop", "pit lane", "tyre", "tire",
    "switchback", "drivetrain", "formation lap", "safety car",
    "yellow flag", "red flag", "caution", "championship", "rival",
    "slippery conditions", "weather",
}

# Per-category keywords that MUST appear in a valid line (at least one per set)
_REQUIRED_KEYWORDS = {
    "SLIP":      {"slide", "slip", "rear", "grip", "skid", "sideways", "snap", "step", "traction"},
    "LOCK_UP":   {"brake", "braking", "locked", "lock", "lock-up", "lockup", "wheel"},
    "OFF_TRACK": {"wide", "off", "track", "road", "limit", "grass", "gravel", "barrier"},
    "EDGE_SAVE": {"edge", "save", "close", "limit", "margin", "saved", "barely"},
    "CONTACT":   {"contact", "collision", "hit", "bump", "touch", "tap", "smash"},
    "OVERSTEER": {"oversteer", "rear", "slide", "counter", "snap", "opposite", "fishtail"},
}


def _build_user_prompt(category, severity, telemetry, recent_lines):
    """Build a grounded user prompt for fast-channel commentary."""
    speed = telemetry.get("speed", 0)
    gear = telemetry.get("gear", 1)
    steer = telemetry.get("steer", 0.0)
    steer_dir = "left" if steer > 0.05 else ("right" if steer < -0.05 else "straight")
    desc = _CATEGORY_DESC.get(category, category.lower().replace("_", " "))
    tone = {"HIGH": "thrilling", "MED": "noteworthy", "LOW": "subtle"}.get(severity, "noteworthy")
    recent = f'Avoid repeating: "{recent_lines[-1]}"\n' if recent_lines else ""
    return (
        f"{desc} — {tone} moment, {speed:.0f} km/h, corner entry steering {steer_dir}.\n"
        f"{recent}"
        f"Commentate."
    )


class CommentaryLLMProvider:
    """
    Non-blocking Ollama commentary generator.
    - submit(): fire-and-forget request
    - poll(): non-blocking result retrieval
    - Background daemon thread processes queue
    """

    def __init__(self, endpoint=None, model=None, timeout=None):
        self._endpoint = endpoint or os.environ.get(
            "COMMENTARY_LLM_ENDPOINT", _DEFAULT_ENDPOINT)
        self._model = model or os.environ.get(
            "COMMENTARY_LLM_MODEL", _DEFAULT_MODEL)
        self._timeout = timeout or float(os.environ.get(
            "COMMENTARY_LLM_TIMEOUT", str(_DEFAULT_TIMEOUT)))

        self._request_queue = queue.Queue(maxsize=1)
        self._result_box = {"line": None, "ready": threading.Event()}

        self._worker_thread = threading.Thread(
            target=self._background_worker, daemon=True)
        self._worker_thread.start()

        # JSONL session log
        self._log_dir = os.environ.get("COMMENTARY_LLM_LOG_DIR", "commentary_llm_logs")
        os.makedirs(self._log_dir, exist_ok=True)
        _ts = time.strftime("%Y%m%d_%H%M%S")
        self._log_path = os.path.join(self._log_dir, f"session_{_ts}.jsonl")
        self._log_file = open(self._log_path, "a", encoding="utf-8")

        print(f"[Commentary LLM] Provider ready  model={self._model}  "
              f"endpoint={self._endpoint}")
        print(f"[Commentary LLM] Log -> {self._log_path}")

        # Auto-create model + load into VRAM (non-blocking daemon thread)
        threading.Thread(target=self._startup, daemon=True).start()

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def _startup(self):
        """Auto-create model if needed, then load into VRAM."""
        self._auto_create_model()
        self._load_model()

    def _load_model(self):
        """Send a keep_alive request to load model into VRAM. No generation."""
        try:
            payload = json.dumps({
                "model": self._model,
                "keep_alive": -1,
            }).encode("utf-8")
            load_url = self._endpoint.rsplit("/api/", 1)[0] + "/api/generate"
            req = urllib.request.Request(
                load_url, data=payload,
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
            print(f"[Commentary LLM] Model '{self._model}' loaded into VRAM")
        except Exception as e:
            print(f"[Commentary LLM] Model load failed: {e}")

    def _model_exists(self):
        """Return True if the model is already registered in Ollama."""
        try:
            tags_url = self._endpoint.rsplit("/api/", 1)[0] + "/api/tags"
            req = urllib.request.Request(tags_url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return any(m.get("name", "").startswith(self._model)
                       for m in data.get("models", []))
        except Exception:
            return False

    def _auto_create_model(self):
        if self._model_exists():
            return  # already registered, skip create
        modelfile_path = os.path.join(os.path.dirname(__file__), "CommentaryEventModelfile")
        if not os.path.isfile(modelfile_path):
            print("[Commentary LLM] CommentaryEventModelfile not found, skipping auto-create")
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
            with urllib.request.urlopen(req, timeout=60) as resp:
                for line in resp:
                    pass
            print(f"[Commentary LLM] Model '{self._model}' created")
        except Exception as e:
            print(f"[Commentary LLM] Model auto-create failed: {e}")

    # ------------------------------------------------------------------
    # Public API — non-blocking
    # ------------------------------------------------------------------

    def submit(self, category, severity, telemetry, recent_lines):
        """Fire-and-forget. Non-blocking. Submits LLM request to background worker."""
        prompt = _build_user_prompt(category, severity, telemetry, recent_lines)
        try:
            self._request_queue.put_nowait((category, severity, prompt))
        except queue.Full:
            pass

    def poll(self):
        """Non-blocking. Returns previous LLM result or None."""
        if self._result_box["ready"].is_set():
            line = self._result_box["line"]
            self._result_box["line"] = None
            self._result_box["ready"].clear()
            return line
        return None

    # ------------------------------------------------------------------
    # Background worker
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_line(line):
        """Strip common LLM prefixes/suffixes."""
        line = line.strip().strip('"').strip("'")
        for prefix in ("Commentary:", "Commentator:", "Line:", "Output:"):
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
        return line

    @staticmethod
    def _is_relevant(category, line):
        """Return True if the line contains at least one expected keyword for the event."""
        required = _REQUIRED_KEYWORDS.get(category)
        if not required:
            return True  # no filter for categories without a defined keyword set
        lower = line.lower()
        return any(kw in lower for kw in required)

    def _background_worker(self):
        while True:
            category, severity, prompt = self._request_queue.get()
            t0 = time.time()
            try:
                line = self._call_llm(prompt)
                elapsed_ms = (time.time() - t0) * 1000
                if line:
                    line = self._clean_line(line)
                    # Hallucination filter
                    if any(w in line.lower() for w in _HALLUCINATION_WORDS):
                        print(f"[Commentary LLM] Filtered hallucination: {line}")
                        line = None
                    # Relevance filter — discard if line doesn't match event
                    if line and not self._is_relevant(category, line):
                        print(f"[Commentary LLM] Filtered off-topic ({category}): {line}")
                        line = None
                    # Length sanity check
                    if line:
                        words = line.split()
                        if len(words) < 4 or len(words) > 30:
                            print(f"[Commentary LLM] Filtered bad length ({len(words)}w): {line}")
                            line = None
                if line:
                    self._result_box["line"] = line
                    self._log_entry(category, severity, prompt, line, elapsed_ms)
                    print(f"[Commentary LLM] {category}({severity}) [{elapsed_ms:.0f}ms] -> {line}")
            except Exception as e:
                print(f"[Commentary LLM] Call failed: {e}")
            finally:
                self._result_box["ready"].set()

    def _call_llm(self, prompt):
        """Non-streaming call to Ollama — single HTTP round-trip."""
        payload = json.dumps({
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": -1,
        }).encode("utf-8")

        req = urllib.request.Request(
            self._endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data.get("message", {}).get("content", "").strip()

        if text and "\n" in text:
            text = text.split("\n")[0].strip()
        return text if text else None

    def _log_entry(self, category, severity, prompt, line, elapsed_ms=None):
        entry = {
            "ts": time.time(),
            "category": category,
            "severity": severity,
            "elapsed_ms": round(elapsed_ms, 1) if elapsed_ms is not None else None,
            "prompt": prompt,
            "generated_line": line,
        }
        try:
            self._log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._log_file.flush()
        except Exception:
            pass
