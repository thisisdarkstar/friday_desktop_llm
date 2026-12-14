"""Build the v11 hard-case replay subset for DesktopIntent.

Combines:
  - Curated v8 + v9 + v10 hardcase replay cases.
  - Curated v11 hardcases fixing live production failures:
      * Standby ("Nothing, just standby", "Go to sleep friday", "Standby for now")
      * Screen vision queries vs screenshot/snap ("I asked you what do you see on the first screen")
      * Explicit memory (remember_fact, recall_memory, forget_memory) vs set_reminder vs add_learned_rule
      * Contextual follow-ups with [Pending Confirmation Action] / [Prior Executed Action]
      * Anti-repeat praise shield ("That's great!" after prior tool -> chat_response)
      * Short knowledge/contextual questions -> delegate_to_reasoning_model
      * Underspecified destructive/messaging queries -> clarification_required
      * Bare app names ("WhatsApp") -> launch_app (never fake "Alice" contacts)
      * Instant browser closing ("Close Chrome") -> close_app(app_name='chrome')
      * Scheduler list/cancel ("list out the timers", "cancel the timers")
      * Safe curated fast_path_rescue entries from D:\\Friday\\data\\v10_refinement_log.jsonl

Output:
    dataset/v11_hardcase/train.jsonl
    dataset/v11_hardcase/validation.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).parent.parent
FRIDAY_REFINEMENT_LOG = Path(r"D:\Friday\data\v10_refinement_log.jsonl")
OUT_DIR = ROOT / "dataset" / "v11_hardcase"

SYSTEM = (
    "You are DesktopIntent, the real-time neural router for FRIDAY AI. For every user input, "
    "you output ONLY a valid JSON array of tool calls matching FRIDAY's MCP tool bridge. "
    "Never generate conversational monologue, explanation, or thinking tokens. "
    "If the command requires complex coding or open-ended reasoning, invoke delegate_to_reasoning_model. "
    "If the input is conversational or greetings, invoke chat_response."
)

Case = Tuple[str, str, List[Dict[str, Any]]]


V11_NEW_CASES: List[Case] = [
    # --- Standby (0 rows in v10) ---------------------------------------------
    ("v11_standby", "Standby.", [{"tool": "standby", "args": {}}]),
    ("v11_standby", "Standby for now.", [{"tool": "standby", "args": {}}]),
    ("v11_standby", "Okay, standby for now.", [{"tool": "standby", "args": {}}]),
    ("v11_standby", "Nothing, just standby.", [{"tool": "standby", "args": {}}]),
    ("v11_standby", "Friday, go to sleep now.", [{"tool": "standby", "args": {}}]),
    ("v11_standby", "Pause the media and standby.", [
        {"tool": "media_play_pause", "args": {}},
        {"tool": "standby", "args": {}},
    ]),

    # --- Screen Vision Queries -> analyze_screen (only 2 rows in v10) --------
    ("v11_screen_vision", "What do you see on the first screen?",
     [{"tool": "analyze_screen", "args": {"prompt": "What do you see on the first screen?", "monitor_index": 0}}]),
    ("v11_screen_vision", "I asked you what do you see on the first screen",
     [{"tool": "analyze_screen", "args": {"prompt": "What do you see on the first screen?", "monitor_index": 0}}]),
    ("v11_screen_vision", "What do you see on the second screen?",
     [{"tool": "analyze_screen", "args": {"prompt": "What do you see on the second screen?", "monitor_index": 1}}]),
    ("v11_screen_vision", "Do you see on the 3rd screen?",
     [{"tool": "analyze_screen", "args": {"prompt": "What do you see on the third screen?", "monitor_index": 2}}]),
    ("v11_screen_vision", "Check the other screens, what do you see on them?",
     [{"tool": "analyze_screen", "args": {"prompt": "What do you see on the other screens?", "all_monitors": True, "exclude_primary": True}}]),
    ("v11_screen_vision", "Can you see any download buttons in the screen?",
     [{"tool": "analyze_screen", "args": {"prompt": "Can you see any download buttons on the screen?"}}]),

    # --- Memory Tools vs Reminder vs Rule vs Reasoning -----------------------
    ("v11_memory_save", "Remember that my server IP is 10.0.0.5.",
     [{"tool": "remember_fact", "args": {"fact": "my server IP is 10.0.0.5", "category": "work"}}]),
    ("v11_memory_save", "Remember my favorite editor is VS Code.",
     [{"tool": "remember_fact", "args": {"fact": "my favorite editor is VS Code", "category": "preference"}}]),
    ("v11_memory_save", "Save to memory that I live in Bengaluru.",
     [{"tool": "remember_fact", "args": {"fact": "I live in Bengaluru", "category": "general"}}]),
    ("v11_memory_save", "Don't forget that my staging URL uses port 8443.",
     [{"tool": "remember_fact", "args": {"fact": "my staging URL uses port 8443", "category": "work"}}]),

    ("v11_memory_recall", "What do you remember about my server IP?",
     [{"tool": "recall_memory", "args": {"query": "my server IP"}}]),
    ("v11_memory_recall", "Do you remember my favorite editor?",
     [{"tool": "recall_memory", "args": {"query": "my favorite editor"}}]),
    ("v11_memory_recall", "What did I tell you about my project?",
     [{"tool": "recall_memory", "args": {"query": "my project"}}]),
    ("v11_memory_recall", "Search your memory for staging URL.",
     [{"tool": "recall_memory", "args": {"query": "staging URL"}}]),
    ("v11_memory_recall", "What do you know about me?",
     [{"tool": "recall_memory", "args": {"query": "about me"}}]),

    ("v11_memory_forget", "Forget that my server IP is 10.0.0.5.",
     [{"tool": "forget_memory", "args": {"query": "my server IP is 10.0.0.5"}}]),
    ("v11_memory_forget", "Forget my staging URL.",
     [{"tool": "forget_memory", "args": {"query": "staging URL"}}]),
    ("v11_memory_forget", "Delete memory about test port.",
     [{"tool": "forget_memory", "args": {"query": "test port"}}]),

    ("v11_disambiguate_reminder", "Remember to call Mom at 5 PM.",
     [{"tool": "set_reminder", "args": {"message": "call Mom", "time_str": "5 PM"}}]),
    ("v11_disambiguate_rule", "Always open links in Brave.",
     [{"tool": "add_learned_rule", "args": {"rule": "Always open links in Brave", "category": "browser"}}]),

    # --- Short Voice Reasoning & Contextual Follow-ups -----------------------
    ("v11_short_reasoning", "is Zed Kaganu from Eminence and Saddup.",
     [{"tool": "delegate_to_reasoning_model", "args": {"prompt": "is Zed Kaganu from Eminence and Saddup."}}]),
    ("v11_short_reasoning", "What did I ask you earlier?",
     [{"tool": "delegate_to_reasoning_model", "args": {"prompt": "What did I ask you earlier?"}}]),
    ("v11_short_reasoning", "Just told you earlier.",
     [{"tool": "delegate_to_reasoning_model", "args": {"prompt": "Just told you earlier."}}]),
    ("v11_short_reasoning", "I asked you to send a WhatsApp message, proceed with that.",
     [{"tool": "delegate_to_reasoning_model", "args": {"prompt": "I asked you to send a WhatsApp message, proceed with that."}}]),
    ("v11_pending_followup",
     '[Pending Confirmation Action: {"tool": "send_whatsapp_message", "args": {"contact": "Darjeeting", "message": "how are you"}}]\nI asked you to send that WhatsApp message, proceed with that.',
     [{"tool": "delegate_to_reasoning_model", "args": {"prompt": "I asked you to send that WhatsApp message, proceed with that."}}]),
    ("v11_pending_followup",
     '[Prior Executed Action: {"tool": "launch_app", "args": {"app_name": "brave"}}]\nThat\'s great!',
     [{"tool": "chat_response", "args": {"message": "Glad to help, Boss."}}]),

    # --- Production Edge Cases (close_app, bare apps, timers, undo, snap, voice) ---
    ("v11_browser_close", "Close Chrome", [{"tool": "close_app", "args": {"app_name": "chrome"}}]),
    ("v11_browser_close", "Close Edge", [{"tool": "close_app", "args": {"app_name": "edge"}}]),
    ("v11_bare_app", "WhatsApp", [{"tool": "launch_app", "args": {"app_name": "whatsapp"}}]),
    ("v11_clarify_msg", "Send a WhatsApp message.",
     [{"tool": "clarification_required", "args": {"question": "Who would you like to message on WhatsApp, and what should I say?", "intent": "send_whatsapp_message"}}]),
    ("v11_undo", "On the other hand, Undo.", [{"tool": "undo_last_action", "args": {}}]),
    ("v11_undo", "Undo that.", [{"tool": "undo_last_action", "args": {}}]),
    ("v11_lock", "Put my laptop to sleep.", [{"tool": "lock_workstation", "args": {}}]),
    ("v11_lock", "Lock my laptop.", [{"tool": "lock_workstation", "args": {}}]),
    ("v11_timers", "list out the timers.", [{"tool": "list_timers", "args": {}}]),
    ("v11_timers", "cancel the timers.", [{"tool": "cancel_timer", "args": {"target": "all"}}]),
    ("v11_snap_voice", "ok, move Brave window to 3rd screen",
     [{"tool": "snap_window", "args": {"title_keyword": "brave", "position": "maximize", "monitor_index": 2}}]),
    ("v11_snap_voice", "Move Edge Browser to 3rd Screen",
     [{"tool": "snap_window", "args": {"title_keyword": "edge", "position": "maximize", "monitor_index": 2}}]),
    ("v11_tts_voice", "Switch your voice to Aria.", [{"tool": "switch_tts_voice", "args": {"voice_name_or_id": "Aria"}}]),
    ("v11_tts_voice", "Change voice to Prabhat.", [{"tool": "switch_tts_voice", "args": {"voice_name_or_id": "Prabhat"}}]),
]


def load_v8_v9_v10_cases() -> List[Case]:
    spec = importlib.util.spec_from_file_location("v10_hc", ROOT / "scripts" / "build_v10_hardcase.py")
    if spec is None or spec.loader is None:
        return []
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = mod.load_v8_and_v9_cases() + list(mod.V10_NEW_CASES)
    return base


def load_refinement_log_rescues(existing_norms: set) -> List[Case]:
    """Import clean, unambiguous expected_tool entries from D:\\Friday\\data\\v10_refinement_log.jsonl."""
    if not FRIDAY_REFINEMENT_LOG.is_file():
        return []

    out: List[Case] = []
    seen = set(existing_norms)
    for line in FRIDAY_REFINEMENT_LOG.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        q = (obj.get("query") or "").strip()
        exp = obj.get("expected_tool")
        if not q or not exp:
            continue
        norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", q.lower())).strip()
        if not norm or norm in seen:
            continue
        # Only import entries whose arguments are deterministic without extra unrecorded context
        if exp == "standby":
            calls = [{"tool": "standby", "args": {}}]
        elif exp == "undo_last_action":
            calls = [{"tool": "undo_last_action", "args": {}}]
        elif exp == "lock_workstation":
            calls = [{"tool": "lock_workstation", "args": {}}]
        elif exp == "list_timers":
            calls = [{"tool": "list_timers", "args": {}}]
        elif exp == "cancel_timer":
            calls = [{"tool": "cancel_timer", "args": {"target": "all"}}]
        elif exp == "media_play_pause":
            calls = [{"tool": "media_play_pause", "args": {}}]
        elif exp == "chat_response":
            calls = [{"tool": "chat_response", "args": {"message": "Glad to help, Boss."}}]
        elif exp == "click_text_on_screen":
            tgt = re.sub(r"^(?:click|tap)\s+(?:on\s+)?", "", q, flags=re.IGNORECASE).strip(" .!?")
            if not tgt:
                continue
            calls = [{"tool": "click_text_on_screen", "args": {"text_query": tgt}}]
        elif exp == "analyze_screen":
            args: Dict[str, Any] = {"prompt": q}
            q_low = q.lower()
            if "other screen" in q_low or "remaining screen" in q_low:
                args.update({"all_monitors": True, "exclude_primary": True})
            elif "all" in q_low and "screen" in q_low:
                args["all_monitors"] = True
            elif any(w in q_low for w in ("first", "1st", "primary")):
                args["monitor_index"] = 0
            elif any(w in q_low for w in ("second", "2nd")):
                args["monitor_index"] = 1
            elif any(w in q_low for w in ("third", "3rd")):
                args["monitor_index"] = 2
            calls = [{"tool": "analyze_screen", "args": args}]
        else:
            continue

        seen.add(norm)
        out.append((f"v11_reflog_{exp}", q, calls))
    return out


def to_sample(prompt: str, calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(calls, ensure_ascii=False, separators=(",", ":"))},
        ]
    }


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


def load_battery_prompts() -> set:
    path = ROOT / "tests" / "compare_friday_versions.py"
    spec = importlib.util.spec_from_file_location("friday_cmp_hc11", path)
    if spec is None or spec.loader is None:
        return set()
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {_norm(t["query"]) for t in mod.build_test_battery()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    battery = load_battery_prompts()
    base_cases = load_v8_v9_v10_cases()
    combined: List[Case] = []
    seen = set()

    # Prioritize V11_NEW_CASES first so updated semantics win any duplicate phrasing
    for fam, p, calls in V11_NEW_CASES + base_cases:
        n = _norm(p)
        if n in battery or n in seen:
            continue
        seen.add(n)
        combined.append((fam, p, calls))

    reflog_cases = load_refinement_log_rescues(seen)
    for fam, p, calls in reflog_cases:
        if _norm(p) in battery:
            continue
        combined.append((fam, p, calls))

    by_mode: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = defaultdict(list)
    for fam, p, calls in combined:
        by_mode[fam].append((p, calls))

    train: List[Dict[str, Any]] = []
    val: List[Dict[str, Any]] = []
    for fam, items in by_mode.items():
        if len(items) == 1:
            train.append(to_sample(items[0][0], items[0][1]))
        else:
            for p, c in items[:-1]:
                train.append(to_sample(p, c))
            val.append(to_sample(items[-1][0], items[-1][1]))

    print(
        f"Total v11 hardcase replay: {len(combined)} "
        f"(new_v11={len(V11_NEW_CASES)}, reflog={len(reflog_cases)}, train={len(train)}, val={len(val)})"
    )
    if args.report_only:
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", val)):
        path = OUT_DIR / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"Wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
