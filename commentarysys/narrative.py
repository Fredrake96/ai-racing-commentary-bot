class SessionNarrative:
    """Tracks lap time trend and driving style."""
    _VOLATILE = {"SLIP", "OVERSTEER", "UNDERSTEER", "OFF_TRACK", "CONTACT", "LOCK_UP"}
    _AGGRESSIVE = {"LATE_BRAKING", "BRAKE_hard"}
    _SMOOTH = {"SMOOTH_STEERING", "APEX_PERFECT"}

    def __init__(self):
        self.lap_times = []
        self.incident_counts = []
        self.style_scores = {"aggressive": 0, "smooth": 0, "volatile": 0}
        self._current_lap_incidents = 0

    def on_lap_complete(self, lap_time):
        self.lap_times.append(lap_time)
        self.incident_counts.append(self._current_lap_incidents)
        self._current_lap_incidents = 0

    def on_event(self, category):
        if category in self._VOLATILE:
            self._current_lap_incidents += 1
            self.style_scores["volatile"] += 1
        if category in self._AGGRESSIVE:
            self.style_scores["aggressive"] += 1
        if category in self._SMOOTH:
            self.style_scores["smooth"] += 1

    def get_trend(self):
        if len(self.lap_times) < 3:
            return None
        t = self.lap_times[-3:]
        if t[-1] < t[-2] < t[-3]:
            return "IMPROVING"
        if t[-1] > t[-2] > t[-3]:
            return "DEGRADING"
        return None  # STABLE — no event triggered

    def get_style(self):
        s = self.style_scores
        top = max(s, key=s.get)
        if s[top] < 5:
            return None
        return top.upper()  # "AGGRESSIVE" / "SMOOTH" / "VOLATILE"
