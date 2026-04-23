"""
Commentary System v9 — false-positive fixes + Ollama Granite real-time commentary
v6: interrupts/dual-voice/priority/emotion/opponents/lap-time/tyres/LLM/built-in road detection
v7: lock-up/understeer/oversteer/apex-cut/steering-wheel/late-brake/S-bend/blind-corner/fuel/grid/airborne/coast/spin
v8: adaptive-rhythm/event-aggregation/audit-log/user-config/race-narrative/highlight-mark
v9: false-positive event fixes/severity tiering/threshold increase/Ollama Granite real-time commentary/dedup improvements
"""

from .config import CommentaryConfig
from .engine import AICommentaryEngine
from .director import CommentaryDirector

# global instances
_config = CommentaryConfig()
_engine = AICommentaryEngine(config=_config)
director = CommentaryDirector(_engine)

# LLM provider is auto-initialised in engine.__init__ (non-blocking background thread)
