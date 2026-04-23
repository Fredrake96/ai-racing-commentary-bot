"""
Commentary Director v12 — event lifecycle + scene model + information gain

Layer A: _detect_candidates()  — detects all candidate events every frame, no speech
Layer B: _resolve_candidates() — cooldown filtering + suppression rules + scoring, selects single main event
Layer C: _realize()            — aggregation + memory + context + push_event

v12 additions:
  - EventTracker lifecycle (EMERGING→ACTIVE→RESOLVED→COOLDOWN)
  - SceneContext per-frame scene model
  - compute_score_v2 scene-aware scoring
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Set, Optional

from .road import _classify_segment_v2
from .narrative import SessionNarrative
from .memory import RaceMemory
from .event_tracker import EventTracker, Phase
from .scene import build_scene_context, SceneContext
from .narrative_arc import (
    NarrativeArc, CommentaryMode, DensityLevel,
    get_trend_phrase, get_momentum_phrase,
)
from .constants import (
    _event_quality, compute_score, compute_score_v2,
    _URGENT, _AGG_MAP, _SUPPRESSION, _SCENE_MODIFIERS, _FOCUS_MAP,
)


@dataclass
class Candidate:
    category: str
    score: float
    severity: str           # "HIGH" / "MED" / "LOW"
    telemetry: dict
    cooldown: float
    tags: Set[str] = field(default_factory=set)
    turn: str = ""
    state_event: bool = False


class CommentaryDirector:
    def __init__(self, engine):
        self.engine = engine
        self.memory = RaceMemory()
        self.last_speech_time = 0.0

        self._state = "IDLE"
        self._state_start = 0.0
        self._state_spoken = False

        self._prev_speed = 0.0
        self._prev_steer = 0.0
        self._prev_brake = 0.0
        self._prev_accel = 0.0
        self._prev_gear = 1
        self._last_damage = 0.0

        self._rapid_downshifts = 0
        self._rapid_upshifts = 0
        self._last_gear_time = 0.0

        self._within_cd = 6.0
        self._cat_times = {}
        self._cat_cds = {
            "CONTACT": 8.0, "SLIP": 5.0, "OFF_TRACK": 6.0,
            "EDGE_SAVE": 5.0, "RECOVERY": 5.0,
            "DOWNSHIFTS": 5.0, "UPSHIFTS": 5.0,
            "LAUNCH": 999.0,
            "CHASING": 8.0, "WHEEL_TO_WHEEL": 10.0, "OVERTAKE": 15.0,
            "PERSONAL_BEST": 5.0, "LAP_COMPLETE": 5.0,
            "GRIP_WARNING": 60.0,
            "LOCK_UP": 6.0, "OVERSTEER": 5.0, "UNDERSTEER": 8.0,
            "APEX_PERFECT": 10.0, "APEX_MISSED": 10.0,
            "FIGHTING_WHEEL": 12.0, "SMOOTH_STEERING": 15.0,
            "LATE_BRAKING": 10.0,
            "CHICANE": 8.0, "BLIND_CREST": 10.0,
            "FUEL_LOW": 30.0, "FUEL_CRITICAL": 30.0,
            "POSITION_GAINED": 8.0, "POSITION_LOST": 8.0,
            "AIRBORNE": 12.0, "LIFT_AND_COAST": 20.0,
            "WHEELSPIN_LAUNCH": 999.0,
            "SLIP_AGG": 15.0, "LOCK_UP_AGG": 15.0, "EDGE_SAVE_AGG": 15.0,
            "UNDERSTEER_AGG": 15.0, "OFF_TRACK_AGG": 15.0,
            "LAP_TREND_IMPROVING": 20.0, "LAP_TREND_DEGRADING": 20.0,
            "STYLE_COMMENT": 20.0,
        }

        # Opponent detection
        self._prev_opp_front = 200.0
        self._opp_was_ahead = False

        # Lap time tracking
        self._last_lap_time = 0.0
        self._best_lap_time = float('inf')
        self._lap_count = 0
        self._prev_cur_lap_time = 0.0

        # Grip warning
        self._slip_timestamps = deque(maxlen=20)

        # v12: EventTracker replaces raw frame counters
        self._tracker = EventTracker()
        self._tracker.configure("LOCK_UP",    emerge_frames=1, active_frames=3,
                                clear_frames=3, cooldown_sec=6.0)
        self._tracker.configure("SLIP",       emerge_frames=2, active_frames=4,
                                clear_frames=5, cooldown_sec=5.0)
        self._tracker.configure("OVERSTEER",  emerge_frames=2, active_frames=4,
                                clear_frames=5, cooldown_sec=5.0)
        self._tracker.configure("UNDERSTEER", emerge_frames=2, active_frames=4,
                                clear_frames=4, cooldown_sec=8.0)
        self._tracker.configure("AIRBORNE",   emerge_frames=1, active_frames=2,
                                clear_frames=2, cooldown_sec=12.0)

        # UNDERSTEER helper
        self._us_tp_start = 0.0

        # Corner precision tracking
        self._in_corner = False
        self._corner_max_tp = 0.0
        self._corner_entry_time = 0.0
        self._steer_history = deque(maxlen=100)

        # Track topology
        self._dir_history = deque(maxlen=5)
        self._prev_forward = 200.0
        self._prev_speedZ = 0.0

        # Fuel
        self._initial_fuel = None
        self._fuel_warned = False
        self._fuel_critical = False

        # Race position
        self._prev_race_pos = 0

        # Airborne
        self._prev_z = 0.0

        # Adaptive pacing
        self._speech_log = deque(maxlen=20)

        # Event aggregation
        self._event_window = deque(maxlen=30)

        # Race narrative
        self.narrative = SessionNarrative()

        # v12: scene tracking
        self._current_scene: Optional[SceneContext] = None
        self._last_spoken_scene_type: str = ""

        # v13: short-window narrative arc
        self.arc = NarrativeArc(
            window_sec=getattr(self.engine.config, 'narrative_arc_window_sec', 12.0),
            mode_decay_sec=getattr(self.engine.config, 'mode_decay_sec', 12.0),
        )

        # v13: window-level LLM (lazy-initialized on first check_and_send call)
        self._window_llm = None
        self._window_llm_inited = False

        # v13: cache latest S and R_out (used by _apply_window_response to build tele)
        self._last_S = {}
        self._last_R = {}

    # ---- State classification ----
    def _classify_state(self, brake, accel, steer_abs, v):
        if v < 15:
            return "SLOW"
        if brake > 0.15:
            return "BRAKING"
        if steer_abs > 0.06:
            return "CORNERING"
        if accel > 0.3 and v > 40:
            return "ACCELERATING"
        return "STRAIGHT"

    def _pick_brake_category(self, brake, steer_abs, v):
        if steer_abs > 0.08 and brake < 0.40:
            return "BRAKE_trail"
        if brake > 0.50 or v > 120:
            return "BRAKE_hard"
        return "BRAKE_mild"

    def _pick_corner_category(self, steer_abs, v, forward, accel):
        steer_decreasing = steer_abs < abs(self._prev_steer) - 0.02
        if accel > 0.5 and steer_decreasing and steer_abs < 0.12:
            return "CORNER_exit"
        if v > 130 and steer_abs < 0.15:
            return "CORNER_fast"
        if steer_abs > 0.25 or forward < 25:
            return "CORNER_tight"
        if 0.10 < accel < 0.50:
            return "CORNER_mid"
        return "CORNER_entry"

    def _pick_accel_category(self, accel, v, speed_delta):
        if v > 160:
            return "ACCEL_top_speed"
        if accel > 0.7 or speed_delta > 3.0:
            return "ACCEL_hard"
        return "ACCEL_mild"

    # ---- Adaptive cooldown ----
    def _compute_dynamic_cd(self, now, telemetry):
        base = 8.0
        config = self.engine.config
        base *= config.cd_multiplier

        recent = sum(1 for t in self._speech_log if now - t < 5.0)
        if recent >= 2:
            base *= 1.5

        steer_abs = abs(telemetry.get("steer", 0.0))
        brake = telemetry.get("brake", 0.0)
        load = steer_abs * 2 + brake
        if load > 1.0:
            base *= 1.3

        speed = telemetry.get("speed", 100)
        if speed < 60:
            base *= 0.7

        return max(3.0, min(base, 12.0))

    # ---- Helper: build base telemetry ----
    def _make_base_tele(self, S, R_out):
        terrain = _classify_segment_v2(S)
        v = float(S.get('speedX', 0.0))
        steer = float(R_out.get('steer', 0.0))
        tele = {
            "speed": int(v), "gear": int(S.get('gear', 1)),
            "steer": round(steer, 3),
            "brake": round(float(R_out.get('brake', 0.0)), 2),
            "accel": round(float(R_out.get('accel', 0.0)), 2),
            "track_pos": round(float(S.get('trackPos', 0.0)), 2),
            "angle": round(float(S.get('angle', 0.0)), 3),
            "rpm": int(S.get('rpm', 0.0)), "mode": terrain["turn"],
            "turn": terrain["turn"],
            "direction": terrain["direction"],
            "slope": terrain["slope"],
            "curvature": terrain["curvature"],
            "est_width": terrain["est_width"],
            "width_class": terrain["width_class"],
            "dist_from_start": terrain["dist_from_start"],
        }
        # Inject scene fields
        if self._current_scene:
            sc = self._current_scene
            tele["segment_type"] = sc.segment_type
            tele["phase"] = sc.phase.value
            tele["visibility"] = sc.visibility.value
            tele["risk"] = round(sc.risk, 2)
            tele["grip_state"] = sc.grip_state.value
            tele["battle_state"] = sc.battle_state.value
        return tele

    # ---- Candidate construction helper ----
    def _cand(self, cat, sev, tele, turn, tags=None, state_event=False, cd_override=None):
        cd = cd_override if cd_override is not None else self._cat_cds.get(cat, 4.0)
        now = tele.get("_now", 0.0)
        scene = self._current_scene
        if scene:
            score = compute_score_v2(cat, sev, self._cat_times, now,
                                     scene, self._last_spoken_scene_type)
        else:
            score = compute_score(cat, sev, self._cat_times, now)
        return Candidate(
            category=cat,
            score=score,
            severity=sev,
            telemetry=dict(tele, severity=sev),
            cooldown=cd,
            tags=set(tags) if tags else set(),
            turn=turn,
            state_event=state_event,
        )

    # ================================================================
    # Layer A: Detect all candidate events
    # ================================================================
    def _detect_candidates(self, S, R_out, now):
        candidates = []

        terrain = _classify_segment_v2(S)
        turn = terrain["turn"]
        forward = terrain["fwd"]

        v = float(S.get('speedX', 0.0))
        brake = float(R_out.get('brake', 0.0))
        accel = float(R_out.get('accel', 0.0))
        steer = float(R_out.get('steer', 0.0))
        steer_abs = abs(steer)
        track_pos = float(S.get('trackPos', 0.0))
        tp_abs = abs(track_pos)
        damage = float(S.get('damage', 0.0))
        gear = int(S.get('gear', 1))
        angle = float(S.get('angle', 0.0))
        rpm = float(S.get('rpm', 0.0))
        speed_delta = v - self._prev_speed

        w = S.get('wheelSpinVel', [0, 0, 0, 0])
        if isinstance(w, list) and len(w) >= 4:
            slip_diff = 0.5 * (float(w[2]) + float(w[3])) - 0.5 * (float(w[0]) + float(w[1]))
        else:
            slip_diff = 0.0

        # v12: build SceneContext every frame (before all event detection)
        self._current_scene = build_scene_context(
            S, R_out, terrain, self._slip_timestamps, self._prev_steer
        )
        scene = self._current_scene

        tele = {
            "speed": int(v), "gear": gear, "steer": round(steer, 3),
            "brake": round(brake, 2), "accel": round(accel, 2),
            "track_pos": round(track_pos, 2), "angle": round(angle, 3),
            "rpm": int(rpm), "mode": turn, "turn": turn,
            "direction": terrain["direction"],
            "slope": terrain["slope"],
            "curvature": terrain["curvature"],
            "est_width": terrain["est_width"],
            "width_class": terrain["width_class"],
            "dist_from_start": terrain["dist_from_start"],
            # v12: scene fields
            "segment_type": scene.segment_type,
            "phase": scene.phase.value,
            "visibility": scene.visibility.value,
            "risk": round(scene.risk, 2),
            "grip_state": scene.grip_state.value,
            "battle_state": scene.battle_state.value,
            "_now": now,  # used by compute_score
        }

        # ---- 1) CONTACT ----
        if damage > self._last_damage + 2.0:
            candidates.append(self._cand("CONTACT", "HIGH", tele, turn, {"collision"}))
            self._last_damage = damage

        # ---- 2) OFF_TRACK / EDGE_SAVE ----
        if tp_abs > 1.05:
            candidates.append(self._cand("OFF_TRACK", "HIGH", tele, turn, {"position"}))
        elif tp_abs > 0.90 and v > 35:
            sev = "HIGH" if tp_abs > 1.0 else ("MED" if tp_abs > 0.95 else "LOW")
            candidates.append(self._cand("EDGE_SAVE", sev, tele, turn, {"position"}))

        # ---- 3) LOCK_UP (lifecycle) ----
        front_avg = 0.5 * (float(w[0]) + float(w[1]))
        front_linear = front_avg * 0.33 * 3.6

        lockup_cond = brake > 0.7 and v > 100 and (v - front_linear) > 50
        lockup_value = v - front_linear if lockup_cond else 0.0
        self._tracker.tick("LOCK_UP", lockup_cond, lockup_value, now)

        lockup_detected = self._tracker.is_active_or_emerging("LOCK_UP")
        if self._tracker.should_emit("LOCK_UP"):
            peak = self._tracker.get_peak("LOCK_UP")
            sev = "HIGH" if peak > 80 else ("MED" if peak > 60 else "LOW")
            candidates.append(self._cand("LOCK_UP", sev, tele, turn, {"mistake", "braking"}))

        if self._tracker.should_emit_resolved("LOCK_UP"):
            candidates.append(self._cand("RECOVERY", "LOW", tele, turn, {"recovery"}))

        # ---- 4) SLIP / OVERSTEER (lifecycle) ----
        slip_threshold = 18.0 if accel > 0.5 else 12.0
        slip_cond = (not lockup_detected and slip_diff > slip_threshold and brake < 0.3)
        slip_value = slip_diff if slip_cond else 0.0

        # Determine whether counter-steering is applied → OVERSTEER vs SLIP
        counter_steer = ((angle > 0.08 and steer < -0.15)
                         or (angle < -0.08 and steer > 0.15))

        if counter_steer and slip_cond:
            # OVERSTEER tracker
            self._tracker.tick("OVERSTEER", True, slip_value, now)
            self._tracker.tick("SLIP", False, 0.0, now)
        elif slip_cond:
            # SLIP tracker
            self._tracker.tick("SLIP", True, slip_value, now)
            self._tracker.tick("OVERSTEER", False, 0.0, now)
        else:
            self._tracker.tick("SLIP", False, 0.0, now)
            self._tracker.tick("OVERSTEER", False, 0.0, now)

        if self._tracker.should_emit("SLIP"):
            self._slip_timestamps.append(now)
            peak = self._tracker.get_peak("SLIP")
            sev = "HIGH" if peak > 35 else ("MED" if peak > 22 else "LOW")
            candidates.append(self._cand("SLIP", sev, tele, turn, {"mistake", "instability"}))

        if self._tracker.should_emit("OVERSTEER"):
            self._slip_timestamps.append(now)
            peak = self._tracker.get_peak("OVERSTEER")
            sev = "HIGH" if peak > 35 else ("MED" if peak > 22 else "LOW")
            candidates.append(self._cand("OVERSTEER", sev, tele, turn, {"mistake", "instability"}))

        if self._tracker.should_emit_resolved("SLIP"):
            candidates.append(self._cand("RECOVERY", "LOW", tele, turn, {"recovery"}))
        if self._tracker.should_emit_resolved("OVERSTEER"):
            candidates.append(self._cand("RECOVERY", "LOW", tele, turn, {"recovery"}))

        # ---- 5) LAUNCH / WHEELSPIN_LAUNCH ----
        dist = float(S.get('distRaced', 99999.0))
        lap_time_cur = float(S.get('curLapTime', 99999.0))
        if turn == "LAUNCH" or (10 < v < 60 and (dist < 80 or lap_time_cur < 6.0)):
            candidates.append(self._cand("LAUNCH", "MED", tele, turn, {"start"},
                                         cd_override=999.0))
            if lap_time_cur < 5.0 and v < 40:
                rear_avg = 0.5 * (float(w[2]) + float(w[3]))
                rear_linear = rear_avg * 0.33 * 3.6
                if rear_linear > v + 30:
                    candidates.append(self._cand("WHEELSPIN_LAUNCH", "HIGH", tele, turn,
                                                 {"start", "mistake"}, cd_override=999.0))

        # ---- 6) DOWNSHIFTS / UPSHIFTS ----
        if gear != self._prev_gear:
            dt_g = now - self._last_gear_time
            self._last_gear_time = now
            if gear < self._prev_gear and dt_g < 0.6:
                self._rapid_downshifts += 1
            elif gear > self._prev_gear and dt_g < 0.5:
                self._rapid_upshifts += 1
            else:
                self._rapid_downshifts = 0
                self._rapid_upshifts = 0
        elif now - self._last_gear_time > 1.5:
            self._rapid_downshifts = 0
            self._rapid_upshifts = 0

        if self._rapid_downshifts >= 2:
            candidates.append(self._cand("DOWNSHIFTS", "LOW", tele, turn, {"gearing"}))
        if self._rapid_upshifts >= 2:
            candidates.append(self._cand("UPSHIFTS", "LOW", tele, turn, {"gearing"}))

        # ---- 7) Opponent detection ----
        opp = S.get('opponents', [200] * 36)
        if isinstance(opp, list) and len(opp) >= 36:
            opp_front = min(float(opp[0]), float(opp[35]), float(opp[1]))
            opp_side = min(float(opp[8]), float(opp[9]), float(opp[27]), float(opp[28]))
            opp_behind = min(float(opp[17]), float(opp[18]), float(opp[19]))

            if opp_front < 30 and self._prev_opp_front - opp_front > 3:
                candidates.append(self._cand("CHASING", "MED", tele, turn, {"battle"},
                                             cd_override=8.0))
            if opp_side < 8 and v > 50:
                candidates.append(self._cand("WHEEL_TO_WHEEL", "HIGH", tele, turn, {"battle"},
                                             cd_override=10.0))
            if self._opp_was_ahead and opp_front > 50 and opp_behind < 30:
                candidates.append(self._cand("OVERTAKE", "HIGH", tele, turn, {"battle"},
                                             cd_override=15.0))

            self._opp_was_ahead = (opp_front < 50)
            self._prev_opp_front = opp_front

        # ---- 8) Lap time tracking ----
        cur_lap_time = float(S.get('curLapTime', 0.0))
        last_lap = float(S.get('lastLapTime', 0.0))

        if cur_lap_time < self._prev_cur_lap_time - 1.0 and last_lap > 0:
            self._lap_count += 1
            lap_tele = dict(tele, lap_time=round(last_lap, 2), lap_count=self._lap_count)

            if last_lap < self._best_lap_time:
                self._best_lap_time = last_lap
                candidates.append(self._cand("PERSONAL_BEST", "HIGH", lap_tele, turn,
                                             {"timing"}, cd_override=5.0))
            else:
                candidates.append(self._cand("LAP_COMPLETE", "LOW", lap_tele, turn,
                                             {"timing"}, cd_override=5.0))

            self._last_lap_time = last_lap
            self.narrative.on_lap_complete(last_lap)

            if self._lap_count >= 3 and self._lap_count % 3 == 0:
                trend = self.narrative.get_trend()
                if trend == "IMPROVING":
                    candidates.append(self._cand("LAP_TREND_IMPROVING", "MED", lap_tele, turn,
                                                 {"narrative"}, cd_override=20.0))
                elif trend == "DEGRADING":
                    candidates.append(self._cand("LAP_TREND_DEGRADING", "MED", lap_tele, turn,
                                                 {"narrative"}, cd_override=20.0))

                style = self.narrative.get_style()
                if style:
                    style_tele = dict(lap_tele, driver_style=style.lower())
                    candidates.append(self._cand("STYLE_COMMENT", "LOW", style_tele, turn,
                                                 {"narrative"}, cd_override=20.0))

        self._prev_cur_lap_time = cur_lap_time

        # ---- 9) Race position change ----
        race_pos = int(S.get('racePos', 0))
        if self._prev_race_pos > 0 and race_pos > 0:
            if race_pos < self._prev_race_pos:
                pos_tele = dict(tele, old_pos=self._prev_race_pos, new_pos=race_pos)
                candidates.append(self._cand("POSITION_GAINED", "HIGH", pos_tele, turn,
                                             {"battle"}, cd_override=8.0))
            elif race_pos > self._prev_race_pos:
                pos_tele = dict(tele, old_pos=self._prev_race_pos, new_pos=race_pos)
                candidates.append(self._cand("POSITION_LOST", "MED", pos_tele, turn,
                                             {"battle"}, cd_override=8.0))
        self._prev_race_pos = race_pos

        # ---- 10) Grip warning ----
        if (len(self._slip_timestamps) >= 8 and
                self._slip_timestamps[-1] - self._slip_timestamps[-8] < 30):
            candidates.append(self._cand("GRIP_WARNING", "LOW", tele, turn,
                                         {"degradation"}, cd_override=60.0))

        # ---- 11) Track topology ----
        _direction = terrain["direction"]
        speedZ = float(S.get('speedZ', 0.0))

        if _direction != "NONE":
            if (len(self._dir_history) > 0
                    and self._dir_history[-1][0] != _direction
                    and now - self._dir_history[-1][1] < 2.5
                    and turn in ("SHARP", "GENTLE", "HAIRPIN")):
                candidates.append(self._cand("CHICANE", "MED", tele, turn,
                                             {"topology"}, cd_override=8.0))
            self._dir_history.append((_direction, now))

        if (self._prev_forward < 60 and forward > self._prev_forward + 40
                and self._prev_speedZ > 0.5 and speedZ < -0.5 and v > 80):
            candidates.append(self._cand("BLIND_CREST", "MED", tele, turn,
                                         {"topology"}, cd_override=10.0))

        # AIRBORNE (lifecycle)
        z_val = float(S.get('z', 0.0))
        airborne_cond = speedZ < -2.0 and z_val > self._prev_z + 0.1 and v > 60
        self._tracker.tick("AIRBORNE", airborne_cond, abs(speedZ), now)
        if self._tracker.should_emit("AIRBORNE"):
            candidates.append(self._cand("AIRBORNE", "HIGH", tele, turn, {"spectacular"}))

        self._prev_z = z_val
        self._prev_forward = forward
        self._prev_speedZ = speedZ

        # ---- 12) Fuel management ----
        fuel = float(S.get('fuel', 100.0))
        if self._initial_fuel is None and fuel > 0:
            self._initial_fuel = fuel
        if self._initial_fuel and self._initial_fuel > 0:
            fuel_pct = fuel / self._initial_fuel
            if fuel_pct < 0.05 and not self._fuel_critical:
                self._fuel_critical = True
                candidates.append(self._cand("FUEL_CRITICAL", "HIGH", tele, turn,
                                             {"management"}, cd_override=30.0))
            elif fuel_pct < 0.20 and not self._fuel_warned:
                self._fuel_warned = True
                candidates.append(self._cand("FUEL_LOW", "MED", tele, turn,
                                             {"management"}, cd_override=30.0))

        # ---- 13) State machine ----
        new_state = self._classify_state(brake, accel, steer_abs, v)
        state_changed = (new_state != self._state)
        was_in_corner = self._in_corner

        if state_changed:
            self._state = new_state
            self._state_start = now
            self._state_spoken = False

        # LATE_BRAKING
        if new_state == "BRAKING" and state_changed:
            if (v > 180 and forward < 80) or (v > 250 and forward < 120):
                candidates.append(self._cand("LATE_BRAKING", "HIGH", tele, turn,
                                             {"braking"}, cd_override=10.0))

        # Corner precision tracking
        if new_state == "CORNERING" and not self._in_corner:
            self._in_corner = True
            self._corner_max_tp = tp_abs
            self._corner_entry_time = now
            self._steer_history.clear()
        if self._in_corner and new_state == "CORNERING":
            self._corner_max_tp = max(self._corner_max_tp, tp_abs)

        # UNDERSTEER (lifecycle)
        lateral_v = abs(float(S.get('speedY', 0.0)))
        us_cond = (steer_abs > 0.5 and v > 60 and lateral_v > 3.0
                   and tp_abs > self._us_tp_start + 0.03)
        us_value = steer_abs * lateral_v if us_cond else 0.0
        self._tracker.tick("UNDERSTEER", us_cond, us_value, now)

        if not us_cond:
            self._us_tp_start = tp_abs

        if self._tracker.should_emit("UNDERSTEER"):
            candidates.append(self._cand("UNDERSTEER", "MED", tele, turn,
                                         {"mistake", "cornering"}))

        # Steering history
        self._steer_history.append(steer)

        # State machine events (after debounce)
        state_duration = now - self._state_start
        should_speak_state = False
        if not self._state_spoken and state_duration > 1.0:
            should_speak_state = True
        elif not state_changed and (now - self.last_speech_time > self._within_cd):
            should_speak_state = True

        if should_speak_state and new_state != "SLOW":
            category = None
            cd = 3.0

            if new_state == "BRAKING":
                category = self._pick_brake_category(brake, steer_abs, v)
                sev = "MED"
                if category == "BRAKE_hard":
                    sev = "HIGH" if (brake > 0.8 and v > 160) else "MED"
                cd = 3.5
            elif new_state == "CORNERING":
                category = self._pick_corner_category(steer_abs, v, forward, accel)
                sev = "LOW"
                cd = 3.0
            elif new_state == "ACCELERATING":
                category = self._pick_accel_category(accel, v, speed_delta)
                sev = "MED" if category == "ACCEL_hard" else "LOW"
                cd = 4.0
            elif new_state == "STRAIGHT":
                category = "ACCEL_top_speed" if v > 160 else "STRAIGHT"
                sev = "MED" if v > 160 else "LOW"
                cd = 5.0
            else:
                sev = "LOW"

            if category:
                candidates.append(self._cand(category, sev, tele, turn,
                                             {"state"}, state_event=True, cd_override=cd))

        # ---- 14) Driving precision (on corner exit) ----
        if was_in_corner and (new_state != "CORNERING" or not self._in_corner):
            corner_duration = now - self._corner_entry_time
            if corner_duration > 0.5:
                if self._corner_max_tp > 0.85:
                    candidates.append(self._cand("APEX_PERFECT", "LOW", tele, turn,
                                                 {"precision"}, cd_override=10.0))
                elif self._corner_max_tp < 0.3:
                    candidates.append(self._cand("APEX_MISSED", "LOW", tele, turn,
                                                 {"precision"}, cd_override=10.0))

                if len(self._steer_history) >= 10:
                    reversals = 0
                    hist = list(self._steer_history)
                    for i in range(2, len(hist)):
                        d_prev = hist[i - 1] - hist[i - 2]
                        d_curr = hist[i] - hist[i - 1]
                        if abs(d_prev) > 0.01 and abs(d_curr) > 0.01:
                            if (d_prev > 0) != (d_curr > 0):
                                reversals += 1
                    if reversals > 5:
                        candidates.append(self._cand("FIGHTING_WHEEL", "MED", tele, turn,
                                                     {"precision"}, cd_override=12.0))
                    elif reversals <= 1 and corner_duration > 1.0:
                        candidates.append(self._cand("SMOOTH_STEERING", "LOW", tele, turn,
                                                     {"precision"}, cd_override=15.0))

            self._in_corner = False

        # ---- 15) LIFT AND COAST ----
        if (new_state == "STRAIGHT" and 0.1 < accel < 0.6 and v > 120
                and brake < 0.05 and steer_abs < 0.03):
            candidates.append(self._cand("LIFT_AND_COAST", "LOW", tele, turn,
                                         {"management"}, cd_override=20.0))

        # ---- Frame state update (unconditional) ----
        self._prev_speed = v
        self._prev_steer = steer
        self._prev_brake = brake
        self._prev_accel = accel
        self._prev_gear = gear

        return candidates

    # ================================================================
    # Layer B: Conflict resolution
    # ================================================================
    def _resolve_candidates(self, candidates, now, base_tele):
        if not candidates:
            return None, []

        # 1) Separate scene modifiers
        scene_mods = [c for c in candidates if c.category in _SCENE_MODIFIERS]
        contenders = [c for c in candidates if c.category not in _SCENE_MODIFIERS]

        if not contenders:
            return None, scene_mods

        # 2) Cooldown filtering
        dynamic_cd = self._compute_dynamic_cd(now, base_tele)
        surviving = []
        for c in contenders:
            # Global cooldown
            if c.category in _URGENT:
                if now - self.last_speech_time < 2.0:
                    continue
            elif now - self.last_speech_time < dynamic_cd:
                continue
            # Per-category cooldown
            if now - self._cat_times.get(c.category, 0.0) < c.cooldown:
                continue
            # Focus filtering
            focus = self.engine.config.focus
            if focus:
                focused = set()
                for f in focus:
                    focused |= _FOCUS_MAP.get(f, set())
                if focused and c.category not in focused and c.category not in _URGENT:
                    if now - self.last_speech_time < dynamic_cd * 2:
                        continue
            surviving.append(c)

        if not surviving:
            return None, scene_mods

        # 3) Suppression rules
        present = {c.category for c in surviving}
        suppressed = set()
        for dominant, victims in _SUPPRESSION.items():
            if dominant in present:
                suppressed |= victims
        surviving = [c for c in surviving if c.category not in suppressed]

        if not surviving:
            return None, scene_mods

        # 4) v13: density-aware filtering
        arc_density = self.arc.snapshot.density
        if arc_density == DensityLevel.BRIEF:
            for c in surviving:
                if c.state_event and c.score < 4.0:
                    c.score *= 0.5

        # 5) Select highest score
        surviving.sort(key=lambda c: c.score, reverse=True)

        if arc_density == DensityLevel.COMPRESS and len(surviving) > 1:
            surviving = surviving[:1]

        return surviving[0], scene_mods

    # ================================================================
    # Layer C: Realization
    # ================================================================
    def _realize(self, candidate, scene_mods, now):
        category = candidate.category
        telemetry = candidate.telemetry
        turn = candidate.turn

        # Strip internal fields
        telemetry = {k: v for k, v in telemetry.items() if not k.startswith("_")}

        # 1) Aggregation
        agg_cat = _AGG_MAP.get(category)
        if agg_cat:
            window_count = sum(1 for t, c in self._event_window
                               if c == category and now - t < 15.0)
            if window_count >= 2 and agg_cat in self.engine.scripts:
                telemetry = dict(telemetry)
                telemetry["agg_count"] = window_count + 1
                category = agg_cat

        self._event_window.append((now, candidate.category))

        # 2) Scene modifier injection
        if scene_mods:
            telemetry = dict(telemetry)
            telemetry["scene_modifiers"] = [m.category for m in scene_mods]

        # v13: inject narrative arc data
        snap = self.arc.snapshot
        telemetry = dict(telemetry)
        telemetry["trend_phrase"] = get_trend_phrase(snap.trend)
        telemetry["momentum_phrase"] = get_momentum_phrase(snap.momentum)
        telemetry["storyline"] = snap.storyline
        telemetry["commentary_mode"] = snap.mode.value
        telemetry["density"] = snap.density.value
        telemetry["arc_intensity"] = round(snap.intensity, 2)

        # 3) Memory
        quality = _event_quality(category)
        corner_count = self.memory.corner_count(turn, category)
        session_count_val = self.memory.session_count(category)
        last_qual = self.memory.last_quality(turn, category)
        consecutive = self.memory.consecutive_clean_exits()
        self.memory.record(turn, category, quality)

        # 4) Context
        context = {
            "corner_name": turn.lower() if turn else "corner",
            "corner_count": corner_count + 1,
            "session_count": session_count_val + 1,
            "last_quality": last_qual,
            "quality": quality,
            "consecutive_clean": consecutive,
        }

        # 5) Timestamps
        self._cat_times[category] = now
        self.last_speech_time = now
        self._speech_log.append(now)

        # 6) Narrative engine
        self.narrative.on_event(category)

        # 7) State machine feedback
        if candidate.state_event:
            self._state_spoken = True

        # 8) Scene tracking
        if self._current_scene:
            self._last_spoken_scene_type = self._current_scene.segment_type

        # 9) v13: record to narrative arc
        self.arc.record_event(category, candidate.severity, quality,
                              candidate.score, now)
        self.arc.record_speech(now)

        # 10) Push
        self.engine.push_event(category, telemetry, context)
        return True

    # ================================================================
    # Orchestrator
    # ================================================================
    def check_and_send(self, S, R_out, now):
        # v13: cache latest inputs
        self._last_S = S
        self._last_R = R_out

        # Layer A: detect all candidates
        candidates = self._detect_candidates(S, R_out, now)

        # v13: update narrative arc
        battle = (self._current_scene.battle_state.value
                  if self._current_scene else "ALONE")
        arc_snap = self.arc.update(now, battle_state=battle)

        # v13: window LLM trigger + consume
        if not self._window_llm_inited:
            self._init_window_llm()
        if self._window_llm and self._current_scene:
            self._window_llm.maybe_trigger(
                now, self._current_scene,
                list(self.engine._recent_lines),
            )
        if self._window_llm:
            window_resp = self._window_llm.consume_response()
            if window_resp:
                self._apply_window_response(window_resp, now)

        # Layer B: conflict resolution
        base_tele = candidates[0].telemetry if candidates else self._make_base_tele(S, R_out)
        best, scene_mods = self._resolve_candidates(candidates, now, base_tele)

        # v13: density gate — SILENT suppresses non-urgent events
        if best is not None and arc_snap.density == DensityLevel.SILENT:
            if best.category not in _URGENT:
                best = None

        # Layer C: realization
        if best is not None:
            self._realize(best, scene_mods, now)
        else:
            # IDLE fallback
            idle_interval = self.engine.config.idle_interval
            # v13: shorten idle interval at ELABORATE density
            if arc_snap.density == DensityLevel.ELABORATE:
                idle_interval = min(idle_interval, 8.0)
            if now - self.last_speech_time > idle_interval and not self.engine.is_speaking:
                tele = self._make_base_tele(S, R_out)
                terrain = _classify_segment_v2(S)
                idle = Candidate(
                    category="IDLE", score=0.0, severity="LOW",
                    telemetry=tele, cooldown=12.0, turn=terrain["turn"],
                )
                self._realize(idle, [], now)

    # ---- v13: window LLM integration ----

    def _init_window_llm(self):
        """Lazy-initialize WindowLLMScheduler."""
        self._window_llm_inited = True
        if (getattr(self.engine.config, 'window_llm_enabled', True)
                and self.engine._llm):
            try:
                from .window_llm import WindowLLMScheduler
                self._window_llm = WindowLLMScheduler(
                    self.engine._llm, self.arc, self.engine.config,
                )
            except Exception as e:
                print(f"[Commentary] WindowLLM init failed: {e}")

    def _apply_window_response(self, resp, now):
        """Apply window LLM response: set mode/density and push commentary line."""
        # 1. Set mode
        try:
            self.arc.set_mode(CommentaryMode(resp.mode), now)
        except ValueError:
            pass
        # 2. Set density
        try:
            self.arc.set_density(DensityLevel(resp.density_hint), now)
        except ValueError:
            pass
        # 3. Push window-level commentary
        if resp.line and self.arc.snapshot.density != DensityLevel.SILENT:
            tele = self._make_base_tele(self._last_S, self._last_R)
            tele["window_llm"] = True
            tele["expression"] = resp.expression
            tele["severity"] = "LOW"
            self.engine.push_event("WINDOW_SUMMARY", tele,
                                   {"window_line": resp.line})
