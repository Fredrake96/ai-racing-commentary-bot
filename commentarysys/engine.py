import time
import threading
import queue
import random
import json
from collections import deque

from .config import CommentaryConfig
from .logger import EventLogger
from .constants import _PRIORITY


class AICommentaryEngine:

    # ---- Dual commentators ----
    _MAIN_VOICE = "en-US-GuyNeural"
    _ANALYST_VOICE = "en-GB-SoniaNeural"
    _ANALYST_CATS = {
        "IDLE", "STRAIGHT", "BRAKE_trail", "BRAKE_mild",
        "CORNER_mid", "CORNER_entry", "CORNER_exit",
        "ACCEL_mild", "CLEAN_STREAK", "BETTER_THAN_LAST",
        "PERSONAL_BEST", "LAP_COMPLETE", "GRIP_WARNING",
        "APEX_PERFECT", "APEX_MISSED", "FIGHTING_WHEEL",
        "SMOOTH_STEERING", "FUEL_LOW", "LIFT_AND_COAST",
        "LAP_TREND_IMPROVING", "LAP_TREND_DEGRADING", "STYLE_COMMENT",
        "SLIP_AGG", "LOCK_UP_AGG", "EDGE_SAVE_AGG", "UNDERSTEER_AGG", "OFF_TRACK_AGG",
        # v13: window summary
        "WINDOW_SUMMARY",
    }

    # ---- Emotion classification ----
    _INTENSE_CATS = {
        "BRAKE_hard", "SLIP", "OFF_TRACK", "CONTACT",
        "EDGE_SAVE", "MISTAKE_repeat", "WORSE_THAN_LAST",
        "WHEEL_TO_WHEEL",
        "LOCK_UP", "OVERSTEER", "UNDERSTEER",
        "FUEL_CRITICAL", "POSITION_LOST", "WHEELSPIN_LAUNCH",
    }
    _EXCITED_CATS = {
        "ACCEL_hard", "ACCEL_top_speed", "CORNER_fast",
        "LAUNCH", "CLEAN_STREAK", "BETTER_THAN_LAST", "UPSHIFTS",
        "OVERTAKE", "PERSONAL_BEST", "CHASING",
        "LATE_BRAKING", "CHICANE", "BLIND_CREST",
        "POSITION_GAINED", "AIRBORNE", "SMOOTH_STEERING",
    }
    _CALM_CATS = {
        "IDLE", "STRAIGHT", "CORNER_mid",
        "LAP_COMPLETE", "GRIP_WARNING",
        "APEX_PERFECT", "APEX_MISSED", "FIGHTING_WHEEL",
        "FUEL_LOW", "LIFT_AND_COAST",
        "LAP_TREND_IMPROVING", "LAP_TREND_DEGRADING", "STYLE_COMMENT",
    }

    # ---- LLM tiered routing ----
    # Always use LLM (high-drama / narrative / aggregation events)
    _LLM_ALWAYS = {
        "CONTACT", "OFF_TRACK", "SLIP", "OVERSTEER", "EDGE_SAVE",
        "LOCK_UP", "AIRBORNE", "WHEELSPIN_LAUNCH",
        "LAP_TREND_IMPROVING", "LAP_TREND_DEGRADING", "STYLE_COMMENT",
        "SLIP_AGG", "LOCK_UP_AGG", "EDGE_SAVE_AGG", "UNDERSTEER_AGG", "OFF_TRACK_AGG",
        "MISTAKE_repeat", "SESSION_SLIP_HIGH",
    }
    # Sometimes use LLM (probabilistic trigger)
    _LLM_SOMETIMES = {
        "BRAKE_hard", "CORNER_fast", "CORNER_tight", "ACCEL_hard", "ACCEL_top_speed",
        "LAUNCH", "LATE_BRAKING", "CHICANE", "BLIND_CREST",
        "CHASING", "WHEEL_TO_WHEEL", "OVERTAKE",
        "PERSONAL_BEST", "LAP_COMPLETE",
        "POSITION_GAINED", "POSITION_LOST",
        "UNDERSTEER", "FUEL_CRITICAL",
        "APEX_PERFECT", "APEX_MISSED",
    }
    # All others never use LLM: BRAKE_mild, CORNER_entry/mid/exit, STRAIGHT, ACCEL_mild, IDLE, etc.

    def __init__(self, config=None):
        self.config = config or CommentaryConfig()
        self._MAIN_VOICE = self.config.main_voice
        self._ANALYST_VOICE = self.config.analyst_voice

        self.event_queue = queue.PriorityQueue(maxsize=12)
        self._seq = 0
        self.is_speaking = False
        self._stop_flag = False
        self._interrupt = threading.Event()
        self._pygame_ref = None

        # Audit log
        self._logger = EventLogger() if self.config.enable_log else None

        # Minimal fallback scripts — full vocabulary is in scripts/scripts_en.py
        self.scripts = {k: [v] for k, v in {
            "BRAKE_mild":       "Braking gently at {speed}.",
            "BRAKE_hard":       "Hard on the brakes from {speed}!",
            "BRAKE_trail":      "Trail braking into the corner.",
            "CORNER_entry":     "Turning in at {speed}!",
            "CORNER_mid":       "Through the apex, balanced.",
            "CORNER_tight":     "Tight corner, wrestling the car!",
            "CORNER_fast":      "Flat through the sweeper at {speed}!",
            "CORNER_exit":      "Clean exit, on the power!",
            "ACCEL_mild":       "Building speed at {speed}.",
            "ACCEL_hard":       "Full throttle! The car surges!",
            "ACCEL_top_speed":  "Top speed — {speed} kph!",
            "STRAIGHT":         "Flat out at {speed} kph.",
            "CONTACT":          "Contact! Damage taken!",
            "SLIP":             "The rear steps out!",
            "OFF_TRACK":        "Off the track!",
            "EDGE_SAVE":        "Right on the edge — saved!",
            "RECOVERY":         "Back under control!",
            "DOWNSHIFTS":       "Rapid downshifts!",
            "UPSHIFTS":         "Through the gears!",
            "LAUNCH":           "Lights out and away we go!",
            "MISTAKE_repeat":   "That's {count} times at this corner!",
            "MISTAKE_first":    "First mistake at the {corner}.",
            "BETTER_THAN_LAST": "Cleaner than last time!",
            "WORSE_THAN_LAST":  "Not as clean as before.",
            "CLEAN_STREAK":     "{consecutive} clean corners in a row!",
            "SESSION_SLIP_HIGH":"Too many slides this session.",
            "CHASING":          "Closing in on the car ahead!",
            "WHEEL_TO_WHEEL":   "Side by side!",
            "OVERTAKE":         "Brilliant overtake!",
            "PERSONAL_BEST":    "Personal best — {lap_time} seconds!",
            "LAP_COMPLETE":     "Lap {lap_count} in {lap_time} seconds.",
            "GRIP_WARNING": "The car is struggling for grip.",
            "LOCK_UP":          "Lock-up under braking!",
            "OVERSTEER":        "Oversteer! Opposite lock!",
            "UNDERSTEER":       "Understeer — washing out wide!",
            "APEX_PERFECT":     "Kissing the apex — perfect line!",
            "APEX_MISSED":      "Missed the apex!",
            "FIGHTING_WHEEL":   "Fighting the car through the corner!",
            "SMOOTH_STEERING":  "Silky smooth through there!",
            "LATE_BRAKING":     "Very late on the brakes!",
            "CHICANE":          "Through the chicane!",
            "BLIND_CREST":      "Over the crest — the car gets light!",
            "FUEL_LOW":         "Fuel is getting low.",
            "FUEL_CRITICAL":    "Fuel is critical!",
            "POSITION_GAINED":  "Position gained!",
            "POSITION_LOST":    "Position lost!",
            "AIRBORNE":         "The car is airborne!",
            "LIFT_AND_COAST":   "Lifting and coasting.",
            "WHEELSPIN_LAUNCH": "Wheelspin off the line!",
            # v8: aggregation
            "SLIP_AGG":         "That's {agg_count} slides in quick succession!",
            "LOCK_UP_AGG":      "{agg_count} lock-ups — the braking needs adjusting!",
            "EDGE_SAVE_AGG":    "{agg_count} close calls at the edge!",
            "UNDERSTEER_AGG":   "Persistent understeer — {agg_count} times now!",
            "OFF_TRACK_AGG":    "{agg_count} track limit violations!",
            # v8: narrative
            "LAP_TREND_IMPROVING": "The pace is building — each lap faster!",
            "LAP_TREND_DEGRADING": "The lap times are dropping off.",
            "STYLE_COMMENT":    "An aggressive style today!",
            "IDLE":             "The car looks well balanced through here.",
        }.items()}

        # Deduplication: track most recent 3 lines per category
        self._last_played = {}  # {cat: deque(maxlen=3)}
        # Most recent 5 lines across all categories (for LLM to avoid repetition)
        self._recent_lines = deque(maxlen=5)

        # Load external vocabulary (overrides fallback)
        try:
            from .scripts.scripts_en import SCRIPTS
            self.scripts.update(SCRIPTS)
            total = sum(len(v) for v in SCRIPTS.values())
            print(f"[Commentary] Loaded external scripts ({total} lines across {len(SCRIPTS)} categories)")
        except ImportError:
            print("[Commentary] External scripts not found, using minimal fallback")

        # Ollama Granite LLM provider (optional)
        self._llm = None
        if self.config.llm_enabled:
            try:
                from .llm_provider import CommentaryLLMProvider
                self._llm = CommentaryLLMProvider(
                    endpoint=self.config.llm_endpoint,
                    model=self.config.llm_model,
                    timeout=self.config.llm_timeout,
                )
            except Exception as e:
                print(f"[Commentary] LLM provider unavailable: {e}")

        # v12: LLM call rate tracking
        self._llm_call_times = deque(maxlen=20)
        # v14: non-blocking cooldown
        self._llm_cooldown = 5.0
        self._llm_last_submit_time = 0.0

        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

    # ---- v12: information-gain LLM routing ----

    def _should_use_llm(self, category, severity, telemetry=None):
        """v14: fast channel — only handles _URGENT events or HIGH severity."""
        if not self._llm:
            return False
        _URGENT = {"SLIP", "OFF_TRACK", "CONTACT", "EDGE_SAVE", "LOCK_UP", "OVERSTEER"}
        if category not in _URGENT and severity != "HIGH":
            return False
        return self._llm_budget_ok()

    def _should_use_llm_legacy(self, category, severity):
        """v11 legacy-mode fallback"""
        if category in self._LLM_ALWAYS:
            return True
        if severity == "HIGH":
            return True
        if category in self._LLM_SOMETIMES:
            prob = self.config.llm_sometimes_prob
            if severity == "MED":
                prob = min(prob + 0.1, 1.0)
            return random.random() < prob
        return False

    def _estimate_template_coverage(self, category, severity, telemetry):
        """Estimate how well the template covers the (event, scene) pair. 0.0=useless 1.0=fully adequate."""
        score = 0.5  # baseline

        # Has severity-specific template → bonus
        sev_cat = f"{category}_{severity}"
        if sev_cat in self.scripts:
            score += 0.15

        # Template pool depth
        pool = self.scripts.get(category, [])
        if len(pool) >= 10:
            score += 0.1
        elif len(pool) <= 3:
            score -= 0.15

        # Context factor count: more factors = more complex = templates less adequate
        factors = 0
        if telemetry.get("slope", "FLAT") != "FLAT":
            factors += 1
        if telemetry.get("width_class", "NORMAL") != "NORMAL":
            factors += 1
        if telemetry.get("visibility", "OPEN") != "OPEN":
            factors += 1
        if telemetry.get("battle_state", "ALONE") != "ALONE":
            factors += 1
        if telemetry.get("risk", 0) > 0.6:
            factors += 1
        scene_mods = telemetry.get("scene_modifiers")
        if scene_mods:
            factors += len(scene_mods)
        score -= factors * 0.1

        # Aggregation event → more complex
        if telemetry.get("agg_count", 0) > 0:
            score -= 0.2

        return max(0.0, min(1.0, score))

    def _llm_budget_ok(self):
        """At most 4 fast-channel LLM calls within a 30-second window."""
        now = time.time()
        while self._llm_call_times and now - self._llm_call_times[0] > 30.0:
            self._llm_call_times.popleft()
        return len(self._llm_call_times) < 4

    def _pick_voice(self, category):
        return self._ANALYST_VOICE if category in self._ANALYST_CATS else self._MAIN_VOICE

    def push_event(self, category, telemetry, context=None):
        _URGENT = {"SLIP", "OFF_TRACK", "CONTACT", "EDGE_SAVE", "LOCK_UP", "OVERSTEER"}
        priority = _PRIORITY.get(category, 7)
        self._seq += 1
        ctx = context or {}
        item = (priority, self._seq, (category, telemetry, ctx))

        # audit log
        if self._logger:
            self._logger.log(time.time(), category, telemetry, ctx, priority)

        if category in _URGENT:
            # Clear queue + interrupt current playback
            while not self.event_queue.empty():
                try:
                    self.event_queue.get_nowait()
                except queue.Empty:
                    break
            self._interrupt.set()
            if self._pygame_ref:
                try:
                    self._pygame_ref.mixer.music.stop()
                except Exception:
                    pass

        try:
            self.event_queue.put_nowait(item)
        except queue.Full:
            try:
                self.event_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.event_queue.put_nowait(item)
            except queue.Full:
                pass

    def _emotion_params(self, category, telemetry=None):
        """Dynamic emotion — speech rate/pitch varies with car speed."""
        speed = telemetry.get("speed", 100) if telemetry else 100

        if category in self._INTENSE_CATS:
            rate_val = min(25, 15 + max(0, (speed - 150) * 0.1))
            return f"+{int(rate_val)}%", "+8Hz"
        elif category in self._EXCITED_CATS:
            rate_val = min(20, 10 + max(0, (speed - 160) * 0.1))
            return f"+{int(rate_val)}%", "+5Hz"
        elif category in self._CALM_CATS:
            return "-8%", "-3Hz"
        return "+0%", "+0Hz"

    def _worker(self):
        try:
            import edge_tts
        except ImportError:
            return  # TTS not available, worker exits silently
        import asyncio
        import io

        try:
            import pygame
            pygame.mixer.init(frequency=24000)
            self._pygame_ref = pygame
        except Exception as e:
            print(f"[Commentary] pygame.mixer init failed: {e}")
            return

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        print(f"[Commentary] edge-tts ready, voices={self._MAIN_VOICE} + {self._ANALYST_VOICE}")

        async def _synth(text, voice, rate, pitch):
            audio = bytearray()
            comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    audio.extend(chunk["data"])
            return bytes(audio)

        while not self._stop_flag:
            try:
                _prio, _seq, (category, telemetry, context) = self.event_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            self._interrupt.clear()
            self.is_speaking = True
            try:
                text = self._render(category, telemetry, context)
                if text:
                    voice = self._pick_voice(category)
                    rate, pitch = self._emotion_params(category, telemetry)
                    audio_bytes = loop.run_until_complete(_synth(text, voice, rate, pitch))
                    buf = io.BytesIO(audio_bytes)

                    tag = "Analyst" if voice == self._ANALYST_VOICE else "F1 Live"
                    print(f"\n[{tag}]: {text}")

                    pygame.mixer.music.load(buf, "mp3")
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        if self._interrupt.is_set():
                            pygame.mixer.music.stop()
                            self._interrupt.clear()
                            break
                        time.sleep(0.05)
            except Exception as e:
                print(f"[TTS Error]: {e}")
            finally:
                self.is_speaking = False
                self.event_queue.task_done()

    def _render(self, category, telemetry, context):
        # v13: WINDOW_SUMMARY special handling
        if category == "WINDOW_SUMMARY":
            line = context.get("window_line", "")
            if line:
                self._recent_lines.append(line)
                return line
            return None

        severity = telemetry.get("severity", "MED")

        # 1) v14: Non-blocking poll — fetch previous LLM result if ready
        if self._llm:
            llm_line = self._llm.poll()
            if llm_line:
                self._llm_call_times.append(time.time())
                self._recent_lines.append(llm_line)
                return llm_line

        # 2) v13: mode-aware script pool selection (template, returns immediately)
        severity = telemetry.get("severity")
        mode = telemetry.get("commentary_mode", "play_by_play")
        effective_cat = self._choose_pool_v13(category, context, severity, mode)

        pool = self.scripts.get(effective_cat, self.scripts["IDLE"])

        # 3) Deduplication: track most recent 3 lines
        if effective_cat not in self._last_played:
            self._last_played[effective_cat] = deque(maxlen=3)
        recent_set = set(self._last_played[effective_cat])
        candidates = [s for s in pool if s not in recent_set]
        if not candidates:
            candidates = pool

        chosen = random.choice(candidates)
        self._last_played[effective_cat].append(chosen)

        # 4) Fill placeholders
        speed = telemetry.get("speed", 0)
        gear = telemetry.get("gear", 1)
        steer_val = telemetry.get("steer", 0.0)
        steer_dir = "left" if steer_val > 0.05 else ("right" if steer_val < -0.05 else "ahead")
        corner_name = str(context.get("corner_name", "corner")).lower()
        count = context.get("corner_count", 1)
        session_count = context.get("session_count", 1)
        consecutive = context.get("consecutive_clean", 0)
        lap_time = telemetry.get("lap_time", 0.0)
        lap_count = telemetry.get("lap_count", 0)
        old_pos = telemetry.get("old_pos", 0)
        new_pos = telemetry.get("new_pos", 0)
        agg_count = telemetry.get("agg_count", 0)

        # v13: trend/momentum/narrative placeholders
        trend_phrase = telemetry.get("trend_phrase", "")
        momentum_phrase = telemetry.get("momentum_phrase", "")
        storyline = telemetry.get("storyline", "")

        try:
            chosen = chosen.format(
                speed=int(speed), gear=gear, steer_dir=steer_dir,
                corner=corner_name, count=count,
                session_count=session_count, consecutive=consecutive,
                lap_time=lap_time, lap_count=lap_count,
                old_pos=old_pos, new_pos=new_pos,
                agg_count=agg_count,
                trend_phrase=trend_phrase,
                momentum_phrase=momentum_phrase,
                storyline=storyline,
            )
        except (KeyError, IndexError, ValueError):
            pass

        # 5) v14: Fire-and-forget submit (no duplicate submit within cooldown window)
        if self._should_use_llm(category, telemetry.get("severity", "MED"), telemetry):
            now = time.time()
            if now - self._llm_last_submit_time >= self._llm_cooldown:
                self._llm.submit(category, telemetry.get("severity", "MED"),
                                 telemetry, list(self._recent_lines))
                self._llm_last_submit_time = now

        self._recent_lines.append(chosen)
        return chosen

    def _choose_pool(self, category, context):
        """Select the most appropriate script pool based on context."""
        corner_count = context.get("corner_count", 0)
        consecutive = context.get("consecutive_clean", 0)
        last_quality = context.get("last_quality")
        current_quality = context.get("quality", "neutral")
        session_count = context.get("session_count", 0)

        if consecutive >= 3 and category in ("CORNER_exit", "ACCEL_hard"):
            return "CLEAN_STREAK"

        if category in ("SLIP", "OFF_TRACK", "CONTACT"):
            if corner_count >= 2:
                return "MISTAKE_repeat"
            elif corner_count == 1:
                return "MISTAKE_first"
            if category == "SLIP" and session_count >= 5 and random.random() < 0.4:
                return "SESSION_SLIP_HIGH"

        if last_quality is not None and category not in ("IDLE", "LAUNCH", "STRAIGHT"):
            if current_quality == "good" and last_quality == "bad":
                return "BETTER_THAN_LAST"
            if current_quality == "bad" and last_quality == "good":
                return "WORSE_THAN_LAST"

        return category

    def _choose_pool_v13(self, category, context, severity, mode):
        """v13: mode-aware template pool selection. Falls back to existing logic if no mode pool."""
        # 1. Check {category}_{MODE} pool
        if mode:
            mode_cat = f"{category}_{mode.upper()}"
            if mode_cat in self.scripts:
                return mode_cat

        # 2. Check severity pool (existing since v12)
        if severity:
            sev_cat = f"{category}_{severity}"
            if sev_cat in self.scripts:
                return sev_cat

        # 3. Fall back to context-based pool selection
        return self._choose_pool(category, context)
