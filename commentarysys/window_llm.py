"""
Window-level LLM Scheduler v14 — independent slow channel

Sends a "window summary" to the dedicated commentary-window model every ~8 seconds,
retrieving:
- line: window-level narrative commentary sentence
- mode: suggested commentary mode
- density_hint: suggested density level

Independent from the per-event fast channel: separate model, HTTP connection, and budget.
"""

import json
import os
import re
import threading
import time
import urllib.request
import urllib.error

from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class WindowSummary:
    recent_events: list
    scene_type: str
    risk: float
    battle_state: str
    momentum: str
    trend: str
    storyline: str
    intensity: float
    current_mode: str
    recent_lines: list


@dataclass
class WindowLLMResponse:
    line: str
    mode: str
    density_hint: str
    expression: str


class WindowLLMScheduler:
    """Window-level LLM scheduler — independent slow channel with its own model/HTTP/budget."""

    def __init__(self, llm_provider, narrative_arc, config):
        # Independent parameters (not shared with fast channel provider)
        self._model = getattr(config, 'window_llm_model', 'commentary-window')
        self._timeout = getattr(config, 'window_llm_timeout', 8.0)
        self._endpoint = getattr(config, 'llm_endpoint', 'http://localhost:11434/api/chat')
        self._interval = getattr(config, 'window_llm_interval', 8.0)
        self._min_events = getattr(config, 'window_llm_min_events', 3)

        self._arc = narrative_arc

        self._last_call_time = 0.0
        self._pending_response = None
        self._lock = threading.Lock()
        self._calling = False

        # Independent budget: 3 calls / 60s
        self._call_times = deque()

        print(f"[WindowLLM] Scheduler ready  model={self._model}  interval={self._interval}s")

        # Auto-create window model on startup
        threading.Thread(target=self._setup_model, daemon=True).start()

    # ---- Model initialization ----

    def _model_exists(self):
        """Check whether the model already exists in Ollama."""
        try:
            tags_url = self._endpoint.rsplit("/api/", 1)[0] + "/api/tags"
            req = urllib.request.Request(tags_url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
            models = [m.get("name", "").split(":")[0] for m in data.get("models", [])]
            return self._model in models
        except Exception:
            return False

    def _setup_model(self):
        """Create the commentary-window model from CommentaryWindowModelfile. Skipped if already exists."""
        if self._model_exists():
            print(f"[WindowLLM] Model '{self._model}' already exists, skipping create")
            return
        mf = os.path.join(os.path.dirname(__file__), "CommentaryWindowModelfile")
        if not os.path.isfile(mf):
            print("[WindowLLM] CommentaryWindowModelfile not found, skipping model create")
            return
        try:
            with open(mf, "r", encoding="utf-8") as f:
                content = f.read()
            create_url = self._endpoint.rsplit("/", 1)[0] + "/create"
            payload = json.dumps({"model": self._model, "modelfile": content}).encode("utf-8")
            req = urllib.request.Request(
                create_url, data=payload,
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as resp:
                for _ in resp:
                    pass
            print(f"[WindowLLM] Model '{self._model}' created")
        except Exception as e:
            print(f"[WindowLLM] Model create failed: {e}")

    # ---- Independent HTTP ----

    def _call_http(self, prompt):
        """Send a request directly to Ollama using the slow-channel timeout (8s)."""
        payload = json.dumps({
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "keep_alive": -1,
        }).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint, data=payload,
            headers={"Content-Type": "application/json"}, method="POST")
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
        return "".join(chunks).strip() or None

    # ---- Independent budget ----

    def _budget_ok(self):
        """At most 3 window LLM calls within a 60-second window."""
        now = time.time()
        while self._call_times and now - self._call_times[0] > 60.0:
            self._call_times.popleft()
        return len(self._call_times) < 3

    # ---- Public API ----

    def maybe_trigger(self, now, scene, recent_lines):
        """Called every frame. Check if it's time; non-blocking background thread launch."""
        if self._calling:
            return
        if now - self._last_call_time < self._interval:
            return
        if not self._budget_ok():
            return

        snap = self._arc.snapshot
        if snap.event_count_window < self._min_events:
            return

        self._last_call_time = now
        summary = self._build_summary(snap, scene, recent_lines)
        self._calling = True
        threading.Thread(target=self._call, args=(summary,), daemon=True).start()

    def consume_response(self):
        """Called every frame. Retrieve the latest response, thread-safe."""
        with self._lock:
            resp = self._pending_response
            self._pending_response = None
            return resp

    # ---- Internal ----

    def _build_summary(self, snap, scene, recent_lines):
        events = []
        for e in list(self._arc._events)[-8:]:
            events.append({
                "cat": e.category,
                "sev": e.severity,
                "quality": e.quality,
            })
        return WindowSummary(
            recent_events=events,
            scene_type=scene.segment_type,
            risk=round(scene.risk, 2),
            battle_state=scene.battle_state.value,
            momentum=snap.momentum.value,
            trend=snap.trend.value,
            storyline=snap.storyline,
            intensity=round(snap.intensity, 2),
            current_mode=snap.mode.value,
            recent_lines=list(recent_lines)[-3:],
        )

    def _build_prompt(self, summary):
        events_str = ", ".join(
            f"{e['cat']}({e['sev']})" for e in summary.recent_events
        )
        if summary.recent_lines:
            lines_str = "\n".join(f"- {l}" for l in summary.recent_lines)
        else:
            lines_str = "(none)"

        return (
            f"WINDOW SUMMARY (last ~12 seconds):\n"
            f"Events: {events_str}\n"
            f"Scene: {summary.scene_type} | Risk: {summary.risk:.1f}"
            f" | Battle: {summary.battle_state}\n"
            f"Narrative: momentum={summary.momentum},"
            f" trend={summary.trend}\n"
            f"Storyline: {summary.storyline}\n"
            f"Intensity: {summary.intensity:.2f}\n"
            f"Current mode: {summary.current_mode}\n"
            f"\n"
            f"Recent commentary (avoid repeating):\n"
            f"{lines_str}\n"
            f"\n"
            f"Respond with EXACTLY this JSON (example format — replace values with your output):\n"
            f'{{"line": "Struggling to find the limit through there.",'
            f' "mode": "recovery",'
            f' "density_hint": "brief",'
            f' "expression": "calm"}}'
        )

    def _call(self, summary):
        """Background thread: call the slow-channel LLM."""
        try:
            prompt = self._build_prompt(summary)
            raw = self._call_http(prompt)
            if raw:
                parsed = self._parse_response(raw)
                if parsed:
                    with self._lock:
                        self._pending_response = parsed
                    self._call_times.append(time.time())
                    print(f"[WindowLLM] mode={parsed.mode}"
                          f" density={parsed.density_hint}"
                          f" -> {parsed.line}")
        except Exception as e:
            print(f"[WindowLLM] Call failed: {e}")
        finally:
            self._calling = False

    def _parse_response(self, raw):
        """Parse the JSON returned by the LLM. Fault-tolerant: regex extraction + plain-text fallback."""
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group())
                line = obj.get("line", "").strip()
                if not line:
                    return None
                return WindowLLMResponse(
                    line=line[:200],
                    mode=obj.get("mode", "play_by_play"),
                    density_hint=obj.get("density_hint", "brief"),
                    expression=obj.get("expression", "calm"),
                )
            except json.JSONDecodeError:
                pass

        # Fallback: treat the whole response as plain-text commentary
        text = raw.strip()[:150]
        if text:
            return WindowLLMResponse(
                line=text,
                mode="play_by_play",
                density_hint="brief",
                expression="calm",
            )
        return None
