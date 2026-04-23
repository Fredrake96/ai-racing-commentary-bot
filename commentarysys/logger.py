import time
import json
import os


_HIGHLIGHT_CATS = {
    "CONTACT", "OFF_TRACK", "OVERTAKE", "PERSONAL_BEST",
    "LOCK_UP", "OVERSTEER", "AIRBORNE", "WHEELSPIN_LAUNCH",
    "POSITION_GAINED", "LATE_BRAKING",
}


class EventLogger:
    """Structured JSONL log for each race session."""
    def __init__(self, log_dir="commentary_logs"):
        os.makedirs(log_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self._path = os.path.join(log_dir, f"session_{ts}.jsonl")
        self._f = open(self._path, "a", encoding="utf-8")
        print(f"[Commentary] Event log → {self._path}")

    def log(self, now, category, telemetry, context, priority):
        entry = {
            "t": round(now, 3),
            "cat": category,
            "pri": priority,
            "tele": {k: v for k, v in telemetry.items()},
            "ctx": {k: v for k, v in context.items() if k != "last_quality"},
        }
        self._f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._f.flush()

    def generate_highlights(self):
        """Generate a post-race highlight summary."""
        self._f.flush()
        highlights = []
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                for line in f:
                    entry = json.loads(line)
                    if entry["cat"] in _HIGHLIGHT_CATS:
                        highlights.append({
                            "time": entry["t"],
                            "type": entry["cat"],
                            "speed": entry["tele"].get("speed", 0),
                        })
        except Exception:
            pass
        summary_path = self._path.replace(".jsonl", "_highlights.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(highlights, f, indent=2, ensure_ascii=False)
        print(f"[Commentary] {len(highlights)} highlights → {summary_path}")
        return highlights

    def close(self):
        self.generate_highlights()
        self._f.close()
