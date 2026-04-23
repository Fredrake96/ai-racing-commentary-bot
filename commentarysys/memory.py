from collections import defaultdict, deque


class RaceMemory:
    def __init__(self):
        self._corner_counts = defaultdict(int)
        self._session_counts = defaultdict(int)
        self._last_quality = {}
        self._exit_history = deque(maxlen=20)

    def record(self, corner_type, event_cat, quality="neutral"):
        key = (corner_type, event_cat)
        self._corner_counts[key] += 1
        self._session_counts[event_cat] += 1
        self._last_quality[key] = quality
        if event_cat in ("CORNER_exit", "ACCEL_hard"):
            self._exit_history.append(quality)

    def corner_count(self, corner_type, event_cat):
        return self._corner_counts[(corner_type, event_cat)]

    def session_count(self, event_cat):
        return self._session_counts[event_cat]

    def last_quality(self, corner_type, event_cat):
        return self._last_quality.get((corner_type, event_cat), None)

    def consecutive_clean_exits(self):
        count = 0
        for q in reversed(self._exit_history):
            if q == "good":
                count += 1
            else:
                break
        return count
