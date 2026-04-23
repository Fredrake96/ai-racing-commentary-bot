import json
import os


class CommentaryConfig:
    """Optional JSON config file — falls back to defaults if not found."""
    def __init__(self, path=None):
        self.density = "normal"       # "sparse" / "normal" / "dense"
        self.style = "balanced"       # "technical" / "dramatic" / "balanced"
        self.focus = []               # ["battles","mistakes","speed"] empty=all
        self.main_voice = "en-US-GuyNeural"
        self.analyst_voice = "en-GB-SoniaNeural"
        self.idle_interval = 15.0
        self.enable_log = True
        # Ollama Granite LLM real-time commentary
        self.llm_enabled = True
        self.llm_endpoint = "http://localhost:11434/api/chat"
        self.llm_model = "commentary-engine"
        self.llm_timeout = 2.0
        self.llm_sometimes_prob = 0.4
        self.llm_routing = "information_gain"  # "information_gain" | "category"
        # v13: narrative arc
        self.narrative_arc_enabled = True
        self.narrative_arc_window_sec = 12.0
        self.mode_decay_sec = 12.0
        # v13: window LLM
        self.window_llm_enabled = True
        self.window_llm_interval = 8.0
        self.window_llm_min_events = 3
        # v14: dual channel — window LLM uses its own model and timeout
        self.window_llm_model = "commentary-window"
        self.window_llm_timeout = 8.0
        # v13: density control
        self.density_control_enabled = True
        if path:
            self._load(path)
        else:
            # Auto-search: package dir → working directory → gym_torcs/
            _dir = os.path.dirname(os.path.abspath(__file__))
            for p in (
                os.path.join(_dir, "commentary_config.json"),
                "commentary_config.json",
                "gym_torcs/commentary_config.json",
            ):
                if os.path.isfile(p):
                    self._load(p)
                    break

    def _load(self, path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, v in data.items():
                if hasattr(self, k):
                    setattr(self, k, v)
            print(f"[Commentary] Config loaded: density={self.density}, style={self.style}")
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    @property
    def cd_multiplier(self):
        return {"sparse": 1.5, "normal": 1.0, "dense": 0.7}.get(self.density, 1.0)
