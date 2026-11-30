"""Dark group-chat styling.

Each chat bubble is a Streamlit container with a ``key``; Streamlit adds the class
``st-key-<key>`` to it, so bubbles are styled by key prefix (``msg-p0-``, ``msg-user-``...).
Participant colours come from ``avatar.color`` in models.json.
"""

from __future__ import annotations

FALLBACK_COLORS = ["#10A37F", "#3B82F6", "#A855F7"]

BASE_CSS = """
<style>
:root {
  --bg: #0b0f17; --panel: #121826; --panel-2: #161d2e; --border: #232c41;
  --text: #e6e9f0; --muted: #8b93a7; --user: #1f3b63; --error: #ef4444; --warn: #f59e0b;
}
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--border); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] [data-testid="stAppDeployButton"] { display: none; }
.block-container { padding-top: 1.2rem; max-width: 980px; }

/* Room header */
.room-header { background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
  padding: 14px 18px; margin-bottom: 14px; }
.room-title { font-size: 1.25rem; font-weight: 700; display: flex; align-items: center; gap: 10px; }
.room-sub { color: var(--muted); font-size: .85rem; margin-top: 2px; display: flex; flex-wrap: wrap; gap: 6px 16px; }
.room-usage { margin-left: auto; font-variant-numeric: tabular-nums; }
.note-warn { color: var(--warn); font-size: .78rem; margin: 2px 0 4px; }
.room-people { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.chip { display: inline-flex; align-items: center; gap: 8px; background: var(--panel-2);
  border: 1px solid var(--border); border-radius: 999px; padding: 4px 12px 4px 4px; font-size: .82rem; }
.chip .dot { width: 24px; height: 24px; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; font-size: .8rem; }
.chip small { color: var(--muted); }
.status { margin-left: auto; font-size: .75rem; font-weight: 600; padding: 3px 10px; border-radius: 999px;
  background: #1e293b; color: var(--muted); }
.status.running { background: #0f3a2e; color: #34d399; }
.status.done { background: #1e2a4a; color: #93c5fd; }
.status.stopped { background: #3b2a10; color: #fbbf24; }

/* Bubbles */
[class*="st-key-msg-"] { border-radius: 14px; padding: 10px 14px 20px 14px; margin: 2px 0 8px 0;
  border: 1px solid var(--border); background: var(--panel); gap: 0.35rem; }
[class*="st-key-msg-user-"] { background: var(--user); border-color: #2b4c7e; max-width: 78%; margin-left: auto; }
[class*="st-key-msg-err-"] { border-color: var(--error); background: #2a1215; }
[class*="st-key-msg-skip-"] { border-style: dashed; background: transparent; opacity: .85; }
[class*="st-key-msg-consensus-"] { border-width: 2px; background: #111c2e; }
[class*="st-key-msg-"] p { margin-bottom: .4rem; }
[class*="st-key-msg-"] h1, [class*="st-key-msg-"] h2 { font-size: 1.1rem; padding: .5rem 0 .2rem; }
[class*="st-key-msg-"] h3, [class*="st-key-msg-"] h4 { font-size: .98rem; padding: .4rem 0 .15rem; }
.bubble-head { display: flex; align-items: center; gap: 8px; font-size: .85rem; margin-bottom: 2px; }
.bubble-head .avatar { width: 28px; height: 28px; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; font-size: .9rem; flex: none; }
.bubble-head .name { font-weight: 700; }
.bubble-head .role { color: var(--muted); }
.bubble-head .tag { font-size: .7rem; padding: 1px 8px; border-radius: 999px; background: #1e293b; color: var(--muted); }
.bubble-head .time { margin-left: auto; color: var(--muted); font-size: .72rem; }
.bubble-model { color: var(--muted); font-size: .72rem; margin: 0 0 2px 36px; }
.bubble-foot { color: var(--muted); font-size: .7rem; text-align: right; margin: 0; }
.phase-divider { text-align: center; color: var(--muted); font-size: .75rem; letter-spacing: .08em;
  text-transform: uppercase; margin: 14px 0 8px; }
.phase-divider span { background: var(--bg); padding: 0 10px; }
.phase-divider:before { content: ""; display: block; border-top: 1px solid var(--border); margin-bottom: -9px; }
.note { color: var(--muted); font-size: .8rem; text-align: center; margin: 4px 0 10px; }

/* Typing indicator */
.typing { display: inline-flex; gap: 4px; margin-left: 4px; vertical-align: middle; }
.typing i { width: 6px; height: 6px; border-radius: 50%; background: var(--muted); display: inline-block;
  animation: blink 1.2s infinite ease-in-out; }
.typing i:nth-child(2) { animation-delay: .2s; } .typing i:nth-child(3) { animation-delay: .4s; }
@keyframes blink { 0%, 80%, 100% { opacity: .25; transform: translateY(0); } 40% { opacity: 1; transform: translateY(-3px); } }

/* Action buttons: stay visible above the message box while the timeline grows */
.st-key-controls { position: sticky; bottom: 0; z-index: 5; background: var(--bg); padding: 8px 0 4px; }

/* Sidebar bits */
.model-id { color: var(--muted); font-size: .75rem; margin: -6px 0 6px 2px; }
.api-row { font-size: .8rem; margin: 2px 0; }
.empty { color: var(--muted); text-align: center; padding: 40px 10px; }
</style>
"""


def participant_css(colors: list[str]) -> str:
    rules = []
    for index, color in enumerate(colors):
        rules.append(
            f'[class*="st-key-msg-p{index}-"] {{ border-left: 4px solid {color}; }}'
            f'[class*="st-key-msg-consensus-p{index}-"] {{ border-color: {color}; }}'
        )
    return "<style>" + "\n".join(rules) + "</style>"


def participant_colors(models: list) -> list[str]:
    """Each participant's colour; falls back to a fixed palette if two would look the same."""
    colors = [m.avatar.color if m.avatar else FALLBACK_COLORS[i] for i, m in enumerate(models)]
    if len({c.lower() for c in colors}) < len(colors):
        colors = FALLBACK_COLORS[: len(models)]
    return colors


def avatar_for(model, index: int) -> str:
    return model.avatar.emoji if model.avatar else "🤖"
