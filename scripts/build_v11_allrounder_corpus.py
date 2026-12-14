"""Build the v11 All-Rounder tool & dialogue coverage corpus for DesktopIntent.

Systematically covers all missing (0-row) and low-coverage (<30-row) FRIDAY MCP tools,
voice/STT phrasings, standby/delegate/clarification routing, memory tools, context-tag
anaphora ([Prior Executed Action], [Pending Confirmation Action]), and anti-repeat chat praise.

Every generated sample is validated against FRIDAY's live MCP tool schemas and checked for
zero semantic conflicts and zero benchmark contamination.

Output:
    dataset/v11_allrounder_coverage/train.jsonl
    dataset/v11_allrounder_coverage/validation.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).parent.parent
FRIDAY_ROOT = Path(r"D:\Friday")
OUT_DIR = ROOT / "dataset" / "v11_allrounder_coverage"

SYSTEM = (
    "You are DesktopIntent, the real-time neural router for FRIDAY AI. For every user input, "
    "you output ONLY a valid JSON array of tool calls matching FRIDAY's MCP tool bridge. "
    "Never generate conversational monologue, explanation, or thinking tokens. "
    "If the command requires complex coding or open-ended reasoning, invoke delegate_to_reasoning_model. "
    "If the input is conversational or greetings, invoke chat_response."
)

ROUTER_NATIVE_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "chat_response": {"properties": {"message": {"type": "string"}}, "required": []},
    "delegate_to_reasoning_model": {"properties": {"prompt": {"type": "string"}}, "required": ["prompt"]},
    "clarification_required": {"properties": {"question": {"type": "string"}, "intent": {"type": "string"}}, "required": ["question"]},
    "standby": {"properties": {}, "required": []},
}

Item = Tuple[str, str, List[Dict[str, Any]], Optional[List[Dict[str, str]]]]


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_live_friday_schemas() -> Dict[str, Dict[str, Any]]:
    """Load exact MCP tool schemas directly from FRIDAY's registry."""
    if str(FRIDAY_ROOT) not in sys.path:
        sys.path.insert(0, str(FRIDAY_ROOT))
    from backend.tools.mcp_bridge import mcp_bridge
    import backend.tools.registry  # noqa: F401

    out: Dict[str, Dict[str, Any]] = dict(ROUTER_NATIVE_SCHEMAS)
    for name, tool_def in mcp_bridge.tools.items():
        out[name] = tool_def.input_schema or {"properties": {}, "required": []}
    return out


def load_battery_prompts() -> set:
    path = ROOT / "tests" / "compare_friday_versions.py"
    spec = importlib.util.spec_from_file_location("friday_cmp_v11", path)
    if spec is None or spec.loader is None:
        return set()
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {normalize(t["query"]) for t in mod.build_test_battery()}


def c(tool: str, **args: Any) -> Dict[str, Any]:
    return {"tool": tool, "args": args}


def add_group(
    bucket: List[Item],
    family: str,
    prompts: Iterable[str],
    calls_fn,
) -> None:
    for raw in prompts:
        p = raw.strip()
        if not p:
            continue
        calls = calls_fn(p) if callable(calls_fn) else calls_fn
        bucket.append((family, p, calls, None))


def expand_voice_variants(base_prompts: List[str], tool: str, args_fn=None) -> List[Tuple[str, List[Dict[str, Any]]]]:
    prefixes = ["", "hey friday, ", "okay, ", "please ", "can you ", "could you "]
    out: List[Tuple[str, List[Dict[str, Any]]]] = []
    seen = set()
    for bp in base_prompts:
        for idx, pref in enumerate(prefixes):
            if idx > 0 and bp.lower().startswith(("hey ", "ok", "please", "can ", "could ", "nothing", "i ")):
                continue
            full = f"{pref}{bp}".strip()
            k = full.lower()
            if k not in seen:
                seen.add(k)
                a = args_fn(bp) if callable(args_fn) else (args_fn or {})
                out.append((full, [c(tool, **a)]))
    return out


def build_voice_router_items(items: List[Item]) -> None:
    # 1. Standby (45+ diverse voice patterns)
    standby_phrases = [
        "standby", "stand by", "standby for now", "stand by for now", "go to standby",
        "enter standby mode", "okay standby", "ok standby for now", "friday standby",
        "hey friday standby", "friday stand by", "nothing, just standby",
        "nothing else, standby", "that's all for now, standby", "go to sleep friday",
        "friday go to sleep", "stop listening", "stop listening for now",
        "friday stop listening", "pause listening", "go dormant", "be quiet friday",
        "take a break friday", "rest for now friday", "snooze friday",
        "i'm done for now, standby", "no more commands, stand by", "mute your mic and standby",
        "switch to standby mode", "drop to standby",
    ]
    for p, calls in expand_voice_variants(standby_phrases, "standby"):
        items.append(("standby", p, calls, None))

    # 2. Short reasoning / factual / diagnostic questions -> delegate_to_reasoning_model
    reasoning_qs = [
        "is Zed Kaganu from Eminence and Shadow",
        "who directed Interstellar and when did it release",
        "explain the difference between TCP and UDP in two sentences",
        "why does my Python asyncio script block the event loop",
        "what is the capital of Kazakhstan",
        "compare PostgreSQL and SQLite for local desktop apps",
        "how does garbage collection work in CPython",
        "who won the Champions League in 2024",
        "why is a CORS preflight OPTIONS request sent by browsers",
        "summarize the plot of Dune Part Two",
        "what caused the 502 bad gateway error in nginx",
        "explain what LoRA rank and alpha mean in fine-tuning",
        "convert 145 miles per hour to kilometers per hour and explain",
        "how do I fix ModuleNotFoundError in a Windows virtualenv",
        "tell me about Rust ownership and borrowing simply",
        "what is the fastest way to deduplicate a huge list in Python",
        "why would Whisper hallucinate repeated short words during silence",
        "is Docker Desktop required for Linux containers on Windows",
        "give me three high-protein vegetarian breakfast ideas",
        "what does HTTP 429 Too Many Requests indicate",
        "explain acoustic echo cancellation vs speaker ducking",
        "why did git rebase fail with detached HEAD",
        "suggest a clean color palette for a dark developer HUD",
        "what is the time complexity of bisect in Python",
        "how can I reduce VRAM usage when loading an LLM in Ollama",
        "is WebAssembly faster than JavaScript for audio DSP",
        "what are the symptoms of a deadlocks in sqlite WAL mode",
        "who wrote Clean Architecture and what is its core idea",
        "compare LanceDB and FAISS for small local embeddings",
        "explain WebRTC vs WebSocket for real-time audio streaming",
    ]
    for q in reasoning_qs:
        items.append(("delegate_reasoning", q, [c("delegate_to_reasoning_model", prompt=q)], None))
        if not q.lower().startswith("tell me"):
            q2 = f"tell me, {q}?"
            items.append(("delegate_reasoning", q2, [c("delegate_to_reasoning_model", prompt=q2)], None))

    # 3. Underspecified destructive or messaging commands -> clarification_required
    clarify_pairs = [
        ("send a whatsapp message", "Who should I message on WhatsApp, and what would you like me to say?", "send_whatsapp_message"),
        ("message someone on whatsapp", "Who would you like me to message on WhatsApp, and what should the text say?", "send_whatsapp_message"),
        ("text him on whatsapp", "Which contact should I send that WhatsApp message to, and what is the message?", "send_whatsapp_message"),
        ("send a telegram message", "Who should I message on Telegram, and what should the message say?", "send_telegram_message"),
        ("compose an email", "Who should the email go to, and what is the subject or message?", "compose_email"),
        ("send an email right now", "Please tell me the recipient email address and what to write.", "compose_email"),
        ("delete that file", "Which file path should I delete?", "delete_file"),
        ("delete the folder", "Which directory path do you want me to delete?", "delete_directory"),
        ("kill the process", "Which process name should I terminate?", "kill_process"),
        ("rename the file", "Which file should I rename, and what should the new name be?", "rename_file"),
        ("copy the file over", "Which source file should I copy, and to what destination?", "copy_file"),
        ("move that folder", "Which file or folder do you want to move, and where?", "move_file"),
        ("schedule a recurring task", "What message should I run, and on what schedule?", "schedule_recurring_task"),
        ("create a calendar event", "What is the event title and date or time?", "create_calendar_event"),
        ("send a slack dm", "Who on Slack should receive the direct message, and what should it say?", "slack_dm"),
        ("write a file on desktop", "What filename and content should I write?", "write_file"),
        ("open the project workspace", "Which project workspace name would you like to open?", "open_project_workspace"),
        ("configure second brain", "What folder path should I connect as your Second Brain vault?", "configure_second_brain"),
        ("add a new contact", "What is the contact's name and phone or email details?", "add_contact"),
        ("install that package", "Which pip or npm package name would you like me to install?", "install_package"),
        ("run a coding task", "What code or task would you like me to build and test?", "run_coding_task"),
        ("scaffold a new project", "What project name and template (python_cli, fastapi, react_vite) would you like?", "scaffold_project"),
        ("generate a chart", "What chart type, title, and data values should I plot?", "generate_data_chart"),
        ("create a pdf document", "What topic, title, and content should I put in the PDF?", "create_pdf_document"),
    ]
    for prompt, question, intent_name in clarify_pairs:
        items.append(("clarify_underspecified", prompt, [c("clarification_required", question=question, intent=intent_name)], None))
        polite = f"hey friday, {prompt}"
        items.append(("clarify_underspecified", polite, [c("clarification_required", question=question, intent=intent_name)], None))

    # 4. Conversational acknowledgments & bare app launches (must NEVER hallucinate fake actions/contacts)
    bare_apps = ["whatsapp", "telegram", "discord", "slack", "spotify", "chrome", "brave", "notepad", "calculator", "terminal"]
    for app in bare_apps:
        app_id = {"calculator": "calc", "terminal": "wt"}.get(app, app)
        items.append(("bare_app_launch", app.capitalize(), [c("launch_app", app_name=app_id)], None))
        items.append(("bare_app_launch", f"open just {app}", [c("launch_app", app_name=app_id)], None))

    praise_phrases = [
        "that's great", "sounds good", "awesome thanks", "thank you friday",
        "good job friday", "perfect, thanks", "nice work", "cool thank you",
        "all good friday", "appreciate it",
    ]
    for pr in praise_phrases:
        items.append(("praise_chat", pr, [c("chat_response", message="Glad to help, Boss.")], None))


def build_memory_and_rule_items(items: List[Item]) -> None:
    facts = [
        ("my server IP is 10.0.0.5", "work"),
        ("my favorite code editor is VS Code", "preference"),
        ("I live in Bengaluru", "general"),
        ("my staging server runs on port 8443", "work"),
        ("my dog's name is Milo", "general"),
        ("my coffee order is an iced americano", "preference"),
        ("my main repo lives inside D:\\Projects", "work"),
        ("Arnab's backup number ends in 4421", "contact"),
        ("my monitor 2 is positioned on the left", "general"),
        ("I prefer dark themes across all IDEs", "preference"),
        ("my flight booking reference is AI904", "general"),
        ("our weekly standup happens every Monday at 10 AM", "work"),
    ]
    for fact, cat in facts:
        for p in (
            f"remember that {fact}",
            f"hey friday, remember {fact}",
            f"save to memory that {fact}",
            f"don't forget that {fact}",
        ):
            items.append(("remember_fact", p, [c("remember_fact", fact=fact, category=cat)], None))

    recalls = [
        ("what do you remember about my server IP?", "my server IP"),
        ("do you remember my favorite code editor?", "my favorite code editor"),
        ("where did I say I live?", "live"),
        ("what did I tell you about my staging server?", "my staging server"),
        ("do you remember my dog's name?", "my dog's name"),
        ("search your memory for flight booking", "flight booking"),
        ("recall what I told you about weekly standup", "weekly standup"),
        ("check your memory for Arnab's number", "Arnab's number"),
        ("what do you know about me?", "about me"),
        ("what do you remember about me?", "about me"),
        ("list everything in your memory", ""),
        ("search my memories for dark theme", "dark theme"),
        ("what did I tell you about D:\\Projects?", "D:\\Projects"),
        ("do you remember my coffee order?", "coffee order"),
    ]
    for prompt, query in recalls:
        items.append(("recall_memory", prompt, [c("recall_memory", query=query)], None))
        if not prompt.startswith("hey"):
            items.append(("recall_memory", f"hey friday, {prompt}", [c("recall_memory", query=query)], None))

    forgets = [
        ("forget that my server IP is 10.0.0.5", "my server IP is 10.0.0.5"),
        ("forget my staging server port", "staging server port"),
        ("delete memory about flight booking", "flight booking"),
        ("remove saved memory about coffee order", "coffee order"),
        ("erase what I told you about my dog", "my dog"),
        ("forget the backup number note for Arnab", "backup number Arnab"),
        ("clear my saved server IP from memory", "server IP"),
        ("forget that I prefer dark themes", "prefer dark themes"),
    ]
    for prompt, query in forgets:
        items.append(("forget_memory", prompt, [c("forget_memory", query=query)], None))
        items.append(("forget_memory", f"please {prompt}", [c("forget_memory", query=query)], None))

    # Disambiguation: Timed reminder vs Learned behavioral rule vs Remember fact
    reminders_not_facts = [
        ("remember to call Mom at 5 PM", "call Mom", "5 PM"),
        ("remember to check the oven in 15 minutes", "check the oven", "in 15 minutes"),
        ("don't forget to take vitamin D at 9 AM", "take vitamin D", "9 AM"),
        ("remember to join standup at 10 AM", "join standup", "10 AM"),
        ("remember to drink water in 30 minutes", "drink water", "in 30 minutes"),
    ]
    for prompt, msg, tstr in reminders_not_facts:
        items.append(("disambiguate_reminder", prompt, [c("set_reminder", message=msg, time_str=tstr)], None))

    rules = [
        ("always open links in Brave browser", "always open links in Brave browser", "browser"),
        ("always keep voice answers under two sentences", "always keep voice answers under two sentences", "style"),
        ("never ask confirmation before closing Chrome", "never ask confirmation before closing Chrome", "general"),
        ("always use dark theme when generating charts", "always use dark theme when generating charts", "style"),
        ("when opening projects always use VS Code", "when opening projects always use VS Code", "files"),
        ("always save generated reports in Downloads", "always save generated reports in Downloads", "files"),
    ]
    for prompt, rule, cat in rules:
        items.append(("learned_rules_add", prompt, [c("add_learned_rule", rule=rule, category=cat)], None))
        items.append(("learned_rules_add", f"learn this rule: {prompt}", [c("add_learned_rule", rule=rule, category=cat)], None))

    for prompt in ("list my learned rules", "what behavioral rules have you learned?", "show active assistant rules", "list rules friday", "what permanent rules did I set?"):
        items.append(("learned_rules_list", prompt, [c("list_learned_rules")], None))

    for target in ("always open links in Brave browser", "always keep voice answers under two sentences", "rule 3a7f"):
        items.append(("learned_rules_remove", f"remove learned rule {target}", [c("remove_learned_rule", rule_id_or_text=target)], None))
        items.append(("learned_rules_remove", f"delete the rule '{target}'", [c("remove_learned_rule", rule_id_or_text=target)], None))

    for prompt in ("undo", "undo that", "undo last action", "revert my last change", "on the other hand, undo", "wait undo that please", "reverse the last action", "go back and undo what you just did"):
        for p, calls in expand_voice_variants([prompt], "undo_last_action"):
            items.append(("undo_action", p, calls, None))


def build_vision_and_overlay_items(items: List[Item]) -> None:
    screen_queries = [
        ("what do you see on the screen?", {}),
        ("look at my screen and tell me what's open", {}),
        ("is there any error visible on the screen?", {}),
        ("can you see any download button on screen?", {}),
        ("i asked you what do you see on the first screen", {"monitor_index": 0}),
        ("what do you see on screen 1?", {"monitor_index": 0}),
        ("check out the primary screen", {"monitor_index": 0}),
        ("what is open on the second screen?", {"monitor_index": 1}),
        ("what do you see on monitor 2?", {"monitor_index": 1}),
        ("check the third screen, what is shown there?", {"monitor_index": 2}),
        ("do you see anything on the 3rd display?", {"monitor_index": 2}),
        ("what do you see on all the screens?", {"all_monitors": True}),
        ("check all connected monitors and summarize them", {"all_monitors": True}),
        ("check the other screens, what do you see on them?", {"all_monitors": True, "exclude_primary": True}),
        ("describe what is visible on remaining displays", {"all_monitors": True, "exclude_primary": True}),
    ]
    for q, kw in screen_queries:
        args = {"prompt": q, **kw}
        items.append(("analyze_screen", q, [c("analyze_screen", **args)], None))
        if not q.startswith("i "):
            items.append(("analyze_screen", f"hey friday, {q}", [c("analyze_screen", prompt=q, **kw)], None))

    regions = [
        (0, 0, 800, 400, "read the top left header"),
        (960, 0, 960, 1080, "inspect the right half of screen"),
        (100, 200, 500, 300, "read the dialog box at 100 200"),
        (400, 300, 600, 450, "check error text in that region"),
        (0, 900, 1920, 180, "inspect the bottom taskbar"),
    ]
    for x, y, w, h, ptxt in regions:
        items.append(("vision_region", f"{ptxt} at x={x} y={y} width={w} height={h}", [c("analyze_screen_region", x=x, y=y, width=w, height=h, prompt=ptxt)], None))
        items.append(("vision_region", f"analyze screen region {x},{y} {w}x{h} to {ptxt}", [c("analyze_screen_region", x=x, y=y, width=w, height=h, prompt=ptxt)], None))

    click_texts = ["Download", "Sign In", "Submit", "Continue", "Save", "Skip Ads", "Accept All", "Gaming", "Source", "Settings", "Install", "Reply"]
    for txt in click_texts:
        items.append(("click_text_ocr", f"click on {txt}", [c("click_text_on_screen", text_query=txt)], None))
        items.append(("click_text_ocr", f"click the {txt} text on screen", [c("click_text_on_screen", text_query=txt)], None))
        items.append(("click_text_ocr", f"double click on {txt}", [c("click_text_on_screen", text_query=txt, double_click=True)], None))

    vision_targets = [
        ("red close icon", True, False),
        ("settings gear icon", True, False),
        ("search bar icon", True, False),
        ("volume slider handle", False, False),
        ("play button thumbnail", True, False),
        ("folder icon on desktop", True, True),
        ("submit form button", True, False),
        ("profile avatar menu", True, False),
    ]
    for desc, clk, dbl in vision_targets:
        items.append(("vision_locate", f"visually find the {desc} on screen and click it", [c("locate_element_vision", element_description=desc, click=clk, double_click=dbl)], None))
        items.append(("vision_locate", f"use vision to locate {desc}", [c("locate_element_vision", element_description=desc, click=False, double_click=False)], None))

    for txt in ("Save", "Export", "Settings", "Submit", "Download", "New Chat", "Extensions", "Run"):
        items.append(("overlay_point", f"point at the {txt} button on screen", [c("point_at_text_on_screen", text_query=txt, style="ring")], None))
        items.append(("overlay_point", f"highlight {txt} on my screen with an arrow", [c("point_at_text_on_screen", text_query=txt, style="arrow")], None))

    for x, y, lbl, st in [(100, 120, "Sidebar", "box"), (950, 520, "Play", "ring"), (1800, 40, "Close", "arrow"), (500, 300, "Form", "box"), (250, 700, "Status", "ring")]:
        items.append(("overlay_region", f"highlight screen region {x},{y} with {st} labeled {lbl}", [c("highlight_screen_region", x=x, y=y, width=160, height=90, label=lbl, style=st)], None))
        items.append(("overlay_region", f"draw a {st} at x={x} y={y}", [c("highlight_screen_region", x=x, y=y, style=st)], None))

    for p, calls in expand_voice_variants(["clear screen annotations", "remove overlay rings", "hide screen highlights", "clear visual pointers on screen", "clear annotations"], "clear_screen_annotations"):
        items.append(("overlay_clear", p, calls, None))


def build_uia_and_gui_items(items: List[Item]) -> None:
    for ctrl in ("Save", "Send", "Submit", "Play", "Pause", "Next", "Settings", "Extensions", "Terminal", "New Tab", "Search", "Cancel"):
        items.append(("uia_click", f"click the {ctrl} UI button in the active window", [c("click_ui_element_by_name", element_name=ctrl)], None))
        items.append(("uia_click", f"use accessibility to click {ctrl}", [c("click_ui_element_by_name", element_name=ctrl, control_type="Button")], None))

    for fld, val in [("Search", "fastapi tutorial"), ("Username", "demo_user"), ("Address bar", "github.com"), ("File name", "report.pdf"), ("Subject", "Project Update"), ("Filter", "error"), ("Title", "Sprint Notes"), ("Port", "8080")]:
        items.append(("uia_type", f"type '{val}' into the {fld} UI field", [c("set_ui_text_field", field_name_or_id=fld, text=val)], None))
        items.append(("uia_type", f"fill the {fld} box with '{val}'", [c("set_ui_text_field", field_name_or_id=fld, text=val)], None))

    for p, calls in expand_voice_variants(["inspect active window controls", "list buttons in the current window", "what UI controls are in this window?", "scan accessibility tree of active window"], "inspect_active_window_controls"):
        items.append(("uia_inspect", p, calls, None))

    for p, calls in expand_voice_variants(["what control is focused right now?", "get focused UI control", "which input box has focus?"], "get_focused_ui_control"):
        items.append(("uia_focus", p, calls, None))

    for instr, elem in [("Click File to open settings", "File"), ("Click Export PDF to save", "Export"), ("Press Connect to pair device", "Connect"), ("Enter your query in Search", "Search"), ("Click Commit to save changes", "Commit"), ("Toggle Dark Mode here", "Theme")]:
        items.append(("uia_guide", f"guide me on screen: point to {elem} and say '{instr}'", [c("guide_user_step", instruction=instr, element_name=elem)], None))
        items.append(("uia_guide", f"copilot guide step to highlight {elem}: {instr}", [c("guide_user_step", instruction=instr, element_name=elem)], None))

    # Mouse & Scroll GUI
    for x, y in [(400, 300), (960, 540), (120, 45), (1250, 720), (80, 990)]:
        items.append(("mouse_click", f"click mouse at {x} {y}", [c("click_mouse", x=x, y=y, clicks=1, button="left")], None))
        items.append(("mouse_click", f"move cursor to {x}, {y}", [c("move_mouse", x=x, y=y)], None))
        items.append(("mouse_double", f"double click at {x}, {y}", [c("double_click_mouse", x=x, y=y)], None))
        items.append(("mouse_right", f"right click at {x}, {y}", [c("right_click_mouse", x=x, y=y)], None))

    for p, calls in expand_voice_variants(["left click", "click here", "click mouse"], "click_mouse", lambda _: {"clicks": 1, "button": "left"}):
        items.append(("mouse_click", p, calls, None))
    for p, calls in expand_voice_variants(["right click", "do a right click", "right click here"], "right_click_mouse"):
        items.append(("mouse_right", p, calls, None))
    for p, calls in expand_voice_variants(["double click", "double click here"], "double_click_mouse"):
        items.append(("mouse_double", p, calls, None))

    for sx, sy, ex, ey in [(100, 200, 500, 200), (300, 400, 300, 700), (600, 500, 1200, 500), (800, 200, 200, 600), (150, 150, 450, 450)]:
        items.append(("mouse_drag", f"drag mouse from {sx},{sy} to {ex},{ey}", [c("drag_mouse", start_x=sx, start_y=sy, end_x=ex, end_y=ey)], None))
        items.append(("mouse_drag", f"drag and drop from ({sx}, {sy}) to ({ex}, {ey})", [c("drag_mouse", start_x=sx, start_y=sy, end_x=ex, end_y=ey)], None))

    for p, steps in [
        ("scroll down", -5), ("scroll down a lot", -10), ("scroll down slightly", -3),
        ("scroll up", 5), ("scroll up more", 8), ("scroll up slightly", 3),
        ("page scroll down", -6), ("scroll the screen up", 5),
    ]:
        for full, calls in expand_voice_variants([p], "scroll_screen", lambda _, st=steps: {"steps": st}):
            items.append(("scroll_screen", full, calls, None))

    for p, calls in expand_voice_variants(["what is my mouse cursor position?", "get mouse coordinates", "where is the mouse pointer?"], "get_mouse_position"):
        items.append(("mouse_pos", p, calls, None))

    hotkeys = [
        ("press ctrl k", ["ctrl", "k"]), ("trigger alt tab", ["alt", "tab"]),
        ("press ctrl shift p", ["ctrl", "shift", "p"]), ("hit ctrl alt delete shortcut", ["ctrl", "alt", "delete"]),
        ("press win plus shift plus s for snip", ["win", "shift", "s"]), ("hit ctrl tilde", ["ctrl", "`"]),
        ("press alt f4", ["alt", "f4"]), ("press ctrl b", ["ctrl", "b"]),
    ]
    for p, keys in hotkeys:
        items.append(("press_hotkey", p, [c("press_hotkey", keys=keys)], None))
        items.append(("press_hotkey", f"please {p}", [c("press_hotkey", keys=keys)], None))

    for p, calls in expand_voice_variants(["show my clipboard history", "what is in my clipboard history?", "list recent clipboard items"], "get_clipboard_history", lambda _: {"limit": 10}):
        items.append(("clipboard_hist", p, calls, None))

    for idx in (0, 1, 2, 3):
        items.append(("clipboard_paste", f"paste item {idx} from clipboard history", [c("paste_from_clipboard_history", index=idx, paste_to_active_window=True)], None))
    for q in ("api endpoint", "email address", "git command", "meeting link", "error traceback"):
        items.append(("clipboard_paste", f"paste the clipboard entry matching '{q}'", [c("paste_from_clipboard_history", search_query=q, paste_to_active_window=True)], None))

    # Coordinate normalizer utility
    for x, y, mon in [(0.5, 0.5, 0), (0.25, 0.75, 0), (0.8, 0.2, 1), (50, 50, 0), (0.1, 0.9, 2)]:
        items.append(("norm_coords", f"normalize screen coordinates {x}, {y} on monitor {mon}", [c("normalize_screen_coordinates", x=x, y=y, monitor_index=mon)], None))


def build_windows_and_system_items(items: List[Item]) -> None:
    # Multi-monitor spoken snap_window (robust against commas & "bring/take/move X to Nth screen")
    move_pairs = [
        ("bring brave window to first screen", "brave", 0),
        ("move edge browser to 3rd screen", "edge", 2),
        ("move, brave browser to first screen", "brave", 0),
        ("take chrome to the second screen", "chrome", 1),
        ("send notepad over to monitor 2", "notepad", 1),
        ("shift vscode to the third monitor", "code", 2),
        ("move brave window to 2nd display", "brave", 1),
        ("put spotify on the third screen", "spotify", 2),
    ]
    for p, kw, idx in move_pairs:
        items.append(("snap_monitor_voice", p, [c("snap_window", title_keyword=kw, position="maximize", monitor_index=idx)], None))

    for app, x, y in [("notepad", 100, 120), ("chrome", 0, 0), ("spotify", 400, 200), ("discord", 800, 100), ("vscode", 200, 150)]:
        items.append(("move_win_xy", f"move {app} window to pixel coordinates x={x} y={y}", [c("move_window", title_keyword=app, x=x, y=y)], None))
        items.append(("move_win_xy", f"reposition {app} to ({x}, {y})", [c("move_window", title_keyword=app, x=x, y=y)], None))

    for app, w, h in [("notepad", 800, 600), ("chrome", 1280, 720), ("terminal", 1000, 700), ("vscode", 1440, 900), ("spotify", 900, 650)]:
        items.append(("resize_win", f"resize {app} window to {w} by {h}", [c("resize_window", title_keyword=app, width=w, height=h)], None))
        items.append(("resize_win", f"set {app} size to {w}x{h}", [c("resize_window", title_keyword=app, width=w, height=h)], None))

    for p, calls in expand_voice_variants(["which window is active right now?", "get active window info", "what app is currently in focus?", "inspect current foreground window"], "get_active_window_info"):
        items.append(("active_win", p, calls, None))

    for store_app in ("Netflix", "WhatsApp", "Xbox", "Microsoft Store", "Snipping Tool", "Whiteboard", "Clock", "Paint"):
        items.append(("win_search_launch", f"launch {store_app} via Windows search", [c("launch_via_windows_search", app_name=store_app)], None))
        items.append(("win_search_launch", f"search Windows start menu and open {store_app}", [c("launch_via_windows_search", app_name=store_app)], None))

    for fp, app in [
        ("C:\\Users\\demo\\notes.txt", "notepad"),
        ("D:\\docs\\report.docx", "winword"),
        ("D:\\Projects\\app.py", "code"),
        ("C:\\Users\\demo\\budget.xlsx", "excel"),
        ("D:\\slides\\deck.pptx", "powerpnt"),
        ("C:\\temp\\image.png", "mspaint"),
    ]:
        items.append(("open_with", f"open {fp} with {app}", [c("open_file_with_app", file_path=fp, app_name_or_path=app)], None))

    for sname in ("wifi", "bluetooth", "night_light", "display", "sound", "theme", "battery", "storage", "windows_update"):
        label = sname.replace("_", " ")
        items.append(("sys_settings", f"open windows {label} settings", [c("open_system_setting", setting_name=sname)], None))
        items.append(("sys_settings", f"go to {label} settings page", [c("open_system_setting", setting_name=sname)], None))

    # Boost low-coverage audio / brightness / theme / hibernate / workspaces
    for p, calls in expand_voice_variants(["unmute", "unmute audio", "unmute sound", "turn sound back on", "unmute volume"], "unmute_audio"):
        items.append(("unmute_audio", p, calls, None))
    for p, calls in expand_voice_variants(["toggle mute", "toggle audio mute", "switch mute state"], "toggle_mute"):
        items.append(("toggle_mute", p, calls, None))
    for p, calls in expand_voice_variants(["check current volume level", "what percentage is the volume at?", "is audio muted right now?", "get volume status"], "get_volume_status"):
        items.append(("volume_status", p, calls, None))
    for p, calls in expand_voice_variants(["what is the brightness level?", "check screen brightness", "how bright is the display right now?", "get brightness status"], "get_brightness"):
        items.append(("brightness_status", p, calls, None))
    for p, calls in expand_voice_variants(["what theme is windows using?", "is dark mode enabled right now?", "check system theme", "am I on light mode or dark mode?"], "get_system_theme"):
        items.append(("theme_status", p, calls, None))
    for p, calls in expand_voice_variants(["turn on night light", "enable blue light filter"], "toggle_night_light", lambda _: {"enable": True}):
        items.append(("night_light", p, calls, None))
    for p, calls in expand_voice_variants(["turn off night light", "disable blue light filter"], "toggle_night_light", lambda _: {"enable": False}):
        items.append(("night_light", p, calls, None))
    for p, calls in expand_voice_variants(["turn on bluetooth", "enable bluetooth radio"], "toggle_bluetooth", lambda _: {"enabled": True}):
        items.append(("bluetooth", p, calls, None))
    for p, calls in expand_voice_variants(["turn off bluetooth", "disable bluetooth radio"], "toggle_bluetooth", lambda _: {"enabled": False}):
        items.append(("bluetooth", p, calls, None))
    for p, calls in expand_voice_variants(["list saved workspace profiles", "show all my workspace layouts"], "list_workspace_profiles"):
        items.append(("ws_profiles_list", p, calls, None))
    for prof in ("deep_work", "morning_desk", "stream_setup", "dual_monitor_dev", "review_mode"):
        items.append(("ws_profile_del", f"delete workspace profile {prof}", [c("delete_workspace_profile", profile_name=prof)], None))
    for p, calls in expand_voice_variants(["confirm hibernate pc", "yes hibernate system now", "proceed with hibernating the computer"], "hibernate_system", lambda _: {"confirmed": True}):
        items.append(("hibernate", p, calls, None))


def build_browser_automation_items(items: List[Item]) -> None:
    urls = [
        ("github.com", "https://github.com"),
        ("docs.python.org", "https://docs.python.org"),
        ("localhost:3000", "http://localhost:3000"),
        ("stackoverflow.com", "https://stackoverflow.com"),
        ("huggingface.co", "https://huggingface.co"),
        ("news.ycombinator.com", "https://news.ycombinator.com"),
    ]
    for short, url in urls:
        items.append(("browser_nav", f"browse to {short}", [c("browser_navigate", url=url)], None))
        items.append(("browser_nav", f"navigate active browser to {url}", [c("browser_navigate", url=url)], None))

    for elem in ("5", "12", "3", "button.submit", "#login-btn", "a.download-link", "9", "14"):
        target: Any = int(elem) if elem.isdigit() else elem
        items.append(("browser_click", f"in browser automation click element {elem}", [c("browser_click", target=target)], None))
        items.append(("browser_click", f"browser click target {elem}", [c("browser_click", target=target)], None))

    for tid, val in [(4, "fastapi docs"), (7, "demo@example.com"), ("#search-input", "ollama qwen2.5"), ("input[name=q]", "playwright python"), (2, "friday assistant")]:
        items.append(("browser_type", f"in browser type '{val}' into element {tid}", [c("browser_type", target=tid, text=val, press_enter=True)], None))

    for key in ("Enter", "Escape", "Tab", "ArrowDown", "ArrowUp", "Space"):
        items.append(("browser_key", f"send {key} key inside browser page", [c("browser_press_key", key=key)], None))

    for d in ("down", "up", "bottom", "top"):
        items.append(("browser_scroll", f"scroll browser page {d}", [c("browser_scroll", direction=d, amount=500)], None))

    for p, calls in expand_voice_variants(["extract text from current webpage", "read visible webpage text in browser", "scrape page text from open tab"], "browser_extract_text"):
        items.append(("browser_text", p, calls, None))
    for p, calls in expand_voice_variants(["get browser DOM snapshot", "inspect interactive elements on this webpage", "list clickable element IDs in browser"], "browser_get_dom_snapshot"):
        items.append(("browser_dom", p, calls, None))
    for p, calls in expand_voice_variants(["take a screenshot of the active webpage", "capture browser page screenshot"], "browser_screenshot"):
        items.append(("browser_shot", p, calls, None))
    for p, calls in expand_voice_variants(["save current webpage as pdf", "export open browser page to pdf"], "browser_save_pdf"):
        items.append(("browser_pdf", p, calls, None))
    for p, calls in expand_voice_variants(["wait for browser video to start playing", "verify browser media playback"], "browser_wait_media", lambda _: {"timeout": 6}):
        items.append(("browser_wait", p, calls, None))

    tasks = [
        ("go to hacker news and summarize the top three stories", "https://news.ycombinator.com"),
        ("find the pricing table on huggingface and extract tier costs", "https://huggingface.co"),
        ("log in or fill the search form on github and collect top repos", "https://github.com"),
        ("browse docs.python.org for asyncio Queue methods", "https://docs.python.org"),
        ("navigate to ollama library and check qwen2.5 tags", "https://ollama.com"),
    ]
    for task_p, start in tasks:
        items.append(("browser_agent", task_p, [c("browse_interactive_task", task_prompt=task_p, start_url=start)], None))

    for idx in (0, 1, 2, 3):
        items.append(("browser_close_idx", f"close browser tab index {idx}", [c("browser_close_tab", tab_index=idx)], None))
        items.append(("browser_close_idx", f"close playwright tab number {idx}", [c("browser_close_tab", tab_index=idx)], None))

    for site in ("youtube", "reddit", "github", "gmail", "linkedin", "twitter", "stackoverflow"):
        items.append(("close_tab_site", f"close the {site} tab", [c("close_browser_tab", title_or_url=site)], None))
        items.append(("close_tab_site", f"close {site} browser tab", [c("close_browser_tab", title_or_url=site)], None))


def build_scheduler_and_productivity_items(items: List[Item]) -> None:
    for p, calls in expand_voice_variants(["list active timers", "list out the timers", "show my timers and reminders", "what timers or alarms are running?", "least timers"], "list_timers"):
        items.append(("list_timers", p, calls, None))

    for p, target in [
        ("cancel the reminder", None), ("cancel my active reminder", None),
        ("cancel all reminders", "all"), ("cancel the call Mom reminder", "call Mom"),
        ("delete the dentist reminder", "dentist"), ("stop reminder for meeting", "meeting"),
        ("clear all scheduled reminders", "all"),
    ]:
        args = {"target": target} if target else {}
        items.append(("cancel_reminder", p, [c("cancel_reminder", **args)], None))

    for sched, msg, lbl in [
        ("every day at 8am", "Review daily tasks", "morning_review"),
        ("every 30 minutes", "Drink water and stretch", "hydration"),
        ("every Monday at 9:30am", "Join sprint planning", "sprint_planning"),
        ("every weekday at 6pm", "Push git changes and wrap up", "eod_push"),
        ("every 2 hours", "Rest eyes for 20 seconds", "eye_break"),
    ]:
        items.append(("recurring_sched", f"schedule recurring task '{msg}' {sched}", [c("schedule_recurring_task", schedule=sched, message=msg, label=lbl)], None))
        items.append(("recurring_sched", f"remind me {sched} to {msg}", [c("schedule_recurring_task", schedule=sched, message=msg, label=lbl)], None))

    for p, calls in expand_voice_variants(["list recurring tasks", "show all scheduled recurring jobs", "what recurring reminders are active?"], "list_recurring_tasks"):
        items.append(("recurring_list", p, calls, None))

    for tgt in ("hydration", "morning_review", "eye_break", "all"):
        items.append(("recurring_cancel", f"cancel recurring task {tgt}", [c("cancel_recurring_task", target=tgt)], None))

    for p, calls in expand_voice_variants(["give me my morning brief", "daily briefing please", "run morning briefing"], "morning_brief"):
        items.append(("morning_brief", p, calls, None))
    for city in ("Bengaluru", "London", "New York", "Tokyo"):
        items.append(("morning_brief", f"give me the morning brief for {city}", [c("morning_brief", city=city)], None))

    for p, calls in expand_voice_variants(["list my saved notes", "read recent quick notes", "show latest notes"], "list_notes", lambda _: {"limit": 10}):
        items.append(("list_notes", p, calls, None))
    for q in ("grocery", "docker", "passwords hint", "api keys", "book list", "project ideas"):
        items.append(("search_notes", f"search saved notes for {q}", [c("search_notes", query=q)], None))

    for ev in ("Sprint Review", "Dentist", "evt_104", "Design Sync", "Flight"):
        items.append(("get_cal_evt", f"get calendar details for {ev}", [c("get_calendar_event", event_id=ev)], None))
        items.append(("export_cal", f"export calendar event {ev} to ics", [c("export_calendar_ics", event_id=ev)], None))

    for name in ("Arnab", "Priya", "Darjeeting", "Dad", "Kiran"):
        items.append(("get_contact", f"get full contact info for {name}", [c("get_contact", name_or_id=name)], None))

    for eid in ("101", "msg_42", "invoice_april", "thread_9", "email_7"):
        items.append(("get_email_det", f"read full email details for email {eid}", [c("get_email_details", email_id=eid)], None))


def build_second_brain_and_workspace_items(items: List[Item]) -> None:
    for path in ("D:\\ObsidianVault", "C:\\Users\\demo\\SecondBrain", "D:\\Notes\\KnowledgeVault", "C:\\Docs\\Brain"):
        items.append(("sb_cfg", f"configure second brain folder at {path}", [c("configure_second_brain", folder_path=path, create_structure=True)], None))

    for q in ("architecture decisions", "friday roadmap", "deploy checklist", "rust learnings", "voice pipeline latency", "docker compose"):
        items.append(("sb_search", f"search my second brain for {q}", [c("search_second_brain", query=q)], None))
        items.append(("sb_search", f"look up {q} in second brain notes", [c("search_second_brain", query=q)], None))

    for rp in ("_context/index.md", "_research/llm_notes.md", "projects/friday.md", "_context/architecture.md", "daily/2026-12-14.md"):
        items.append(("sb_read", f"read second brain note {rp}", [c("read_second_brain", relative_path=rp)], None))

    writes = [
        ("projects/friday.md", "Added latency fix notes.", True),
        ("_research/vad.md", "# VAD Findings\nUse 720ms awake pause.", False),
        ("_context/servers.md", "Staging port is 8443.", True),
        ("notes/ideas.md", "# Ideas\nAuto-prune duplicate logs.", False),
    ]
    for rp, txt, app_flag in writes:
        items.append(("sb_write", f"write second brain note at {rp} with '{txt}'", [c("write_second_brain", relative_path=rp, content=txt, append=app_flag)], None))

    for proj, ed in [("my-api", "vscode"), ("friday-hud", "cursor"), ("rust-cli", "code"), ("ml-eval", "zed"), ("portfolio", None)]:
        kw = {"project_name": proj, **({"editor": ed} if ed else {})}
        items.append(("ws_create", f"create a new project workspace called {proj}" + (f" in {ed}" if ed else ""), [c("create_project_workspace", **kw)], None))
        items.append(("ws_open", f"open project workspace {proj}" + (f" in {ed}" if ed else ""), [c("open_project_workspace", **kw)], None))

    for p, calls in expand_voice_variants(["list all my project workspaces", "show projects in workspace folder", "list workspaces"], "list_project_workspaces"):
        items.append(("ws_list", p, calls, None))


def build_coding_git_sandbox_items(items: List[Item]) -> None:
    for code, p in [
        ("print(sum(range(1, 101)))", "run python code to sum 1 through 100"),
        ("import math; print(math.factorial(12))", "execute python snippet computing 12 factorial"),
        ("import sys; print(sys.version)", "run python snippet checking python version"),
        ("print([x**2 for x in range(10)])", "execute python list comprehension squares 0 to 9"),
    ]:
        items.append(("exec_py", p, [c("execute_python_code", code=code)], None))

    for lang, code, p in [
        ("javascript", "console.log(2 ** 16)", "execute javascript snippet 2 to the power 16"),
        ("powershell", "Get-Process | Select-Object -First 5", "run powershell code listing top 5 processes"),
        ("bash", "echo 'hello from bash'", "execute bash script printing hello"),
    ]:
        items.append(("exec_code", p, [c("execute_code", code=code, language=lang)], None))

    for code, p in [
        ("import numpy as np; print(np.mean([1,2,3]))", "run sandboxed python with numpy mean"),
        ("import requests; print(requests.__version__)", "execute isolated sandboxed python script checking requests"),
        ("import pandas as pd; print(pd.__version__)", "run sandbox python script with auto pip install for pandas"),
    ]:
        items.append(("exec_sandbox", p, [c("execute_sandboxed_python", code=code, auto_install_deps=True)], None))

    for tname, desc, instr in [
        ("csv_deduper", "Deduplicate CSV rows by column", "Read CSV path and write unique rows preserving order"),
        ("port_killer", "Stop process locking a TCP port", "Query process owning port and terminate cleanly"),
        ("markdown_toc", "Generate table of contents for markdown", "Parse H1-H3 headers and output indented TOC"),
        ("json_flattener", "Flatten nested JSON dicts", "Recursively join nested keys with dots"),
    ]:
        items.append(("heal_tool", f"create and heal a dynamic tool named {tname} to {desc.lower()}", [c("create_and_heal_tool", tool_name=tname, description=desc, task_instructions=instr)], None))

    for p, calls in expand_voice_variants(["list sandboxed tools", "show all dynamically created custom tools", "what custom tools have been synthesized?"], "list_sandboxed_tools"):
        items.append(("list_sandbox", p, calls, None))

    for fn in ("server.py", "utils/helpers.py", "app.tsx", "config.json", "test_api.py"):
        items.append(("code_create", f"create a code file named {fn}", [c("create_code_file", filename=fn)], None))

    for fp, old, new in [("backend/app.py", "DEBUG = True", "DEBUG = False"), ("src/index.ts", "const port = 3000", "const port = 8080"), ("utils.py", "timeout=5", "timeout=15")]:
        items.append(("code_patch", f"patch {fp} replacing '{old}' with '{new}'", [c("apply_code_patch", file_path=fp, target_snippet=old, replacement_snippet=new)], None))
        items.append(("code_refactor", f"refactor {fp} to use async requests", [c("refactor_code_file", file_path=fp, instruction="Convert blocking requests to async")], None))

    for p, cmd, tf in [("auto debug tests in test_api.py", "pytest test_api.py", "api.py"), ("run auto debug on unit tests", "pytest", None)]:
        args = {"test_command": cmd, **({"target_file": tf} if tf else {})}
        items.append(("auto_debug", p, [c("auto_debug_tests", **args)], None))

    for q in ("write a FastAPI health endpoint with tests", "build a CLI script that converts CSV to JSON", "implement binary search in Python and verify edge cases", "write an async port scanner script in Python"):
        items.append(("coding_task", f"run autonomous coding task to {q}", [c("run_coding_task", query=q)], None))

    for cmd, desc in [
        ("adb devices", "can you check for adb devices"),
        ("pip list", "check installed python packages in terminal"),
        ("ipconfig", "run ipconfig in terminal"),
        ("nvidia-smi", "check GPU VRAM usage via nvidia-smi"),
        ("node -v", "check node version in terminal"),
        ("pytest -q", "run pytest in powershell"),
    ]:
        items.append(("terminal_cmd", desc, [c("run_terminal_command", command=cmd)], None))

    for pkg, mgr in [("fastapi", "pip"), ("httpx", "pip"), ("rich", "pip"), ("axios", "npm"), ("zod", "npm"), ("playwright", "pip")]:
        items.append(("install_pkg", f"install package {pkg} using {mgr}", [c("install_package", package_name=pkg, manager=mgr)], None))

    for d, ed in [("D:\\Friday", "code"), ("D:\\Projects\\desktop-llm", "cursor"), ("D:\\Work\\api", "pycharm")]:
        items.append(("open_editor", f"open project {d} in {ed}", [c("open_project_in_editor", directory_path=d, editor=ed)], None))

    for nm, tpl in [("friday-cli", "python_cli"), ("billing-api", "fastapi"), ("hud-dashboard", "react_vite")]:
        items.append(("scaffold", f"scaffold a {tpl} project named {nm}", [c("scaffold_project", project_name=nm, template_type=tpl)], None))

    # Git + Docker + Hermes
    for p, calls in expand_voice_variants(["check git status", "show modified git files", "any uncommitted changes in git?"], "git_status"):
        items.append(("git_status", p, calls, None))
    for p, calls in expand_voice_variants(["show git diff", "check uncommitted code diff"], "git_diff"):
        items.append(("git_diff", p, calls, None))
    for p, calls in expand_voice_variants(["show recent git commits", "check git commit log"], "git_log", lambda _: {"limit": 10}):
        items.append(("git_log", p, calls, None))
    for p, calls in expand_voice_variants(["list git branches", "which git branch am I on?"], "git_branch"):
        items.append(("git_branch", p, calls, None))
    for msg in ("fix echo filter confirmation bypass", "update README docs", "add regression tests", "clean up imports"):
        items.append(("git_commit", f"create a git commit with message '{msg}'", [c("git_commit", message=msg)], None))
        items.append(("git_quick_c", f"quick commit changes saying {msg}", [c("git_quick_commit", message=msg)], None))
    for act, phr in [("pull", "git pull latest changes"), ("push", "push git commits"), ("sync", "sync git repository"), ("stash", "stash current git changes"), ("pop_stash", "pop the git stash")]:
        items.append(("git_quick", phr, [c("git_quick_action", action=act)], None))
    for act, cont, phr in [("ps", None, "list running docker containers"), ("logs", "api-gateway", "check docker logs for api-gateway"), ("restart", "redis", "restart docker container redis"), ("stop", "nginx", "stop docker nginx container"), ("stats", None, "show docker container stats")]:
        kw = {"action": act, **({"container": cont} if cont else {})}
        items.append(("docker", phr, [c("docker_action", **kw)], None))

    for g in ("monitor logs for errors and summarize findings", "organize Downloads folder and remove empty subfolders", "check repository tests and create summary note"):
        items.append(("hermes_goal", f"run hermes autonomous goal to {g}", [c("hermes_autonomous_goal", goal=g)], None))
    items.append(("hermes_list", "list all learned hermes skills", [c("hermes_list_skills")], None))
    items.append(("hermes_create", "create a hermes skill named ping_subnet in python", [c("hermes_create_skill", skill_name="ping_subnet", python_code="def ping_subnet():\n    return True", description="Ping local subnet hosts")], None))


def build_research_downloads_docs_items(items: List[Item]) -> None:
    for q in ("latest Rust async runtime benchmarks", "Qwen 2.5 0.5B fine tuning tips", "Windows 11 UIAutomation python examples", "weather alert Bengaluru today", "FastAPI SSE streaming example"):
        items.append(("search_web", f"search the web for {q}", [c("search_web", query=q)], None))

    for q in ("minimalist sci fi HUD wallpaper", "architecture diagram microservice flow", "bengaluru skyline night photo", "golden retriever puppy"):
        items.append(("img_search", f"search web images for {q}", [c("image_search", query=q)], None))

    for q, ext in [("attention is all you need paper", "pdf"), ("quarterly revenue template", "xlsx"), ("kubernetes architecture deck", "pptx"), ("sqlite WAL internls whitepaper", "pdf")]:
        items.append(("file_search", f"search web for {ext} files about {q}", [c("file_search", query=q, file_ext=ext)], None))
        items.append(("dl_query", f"find and download {ext} about {q}", [c("download_from_query", query=q, file_ext=ext, auto_download=True)], None))

    for ref in ("1", "2", "3", "first", "second"):
        items.append(("open_res", f"open search result {ref}", [c("open_search_result", result_ref=ref)], None))
        items.append(("dl_cache", f"download candidate {ref} from previous search", [c("download_from_cache", index=ref)], None))

    for topic in ("quantum computing error correction", "local AI voice assistants 2026", "history of RISC-V architecture", "sodium ion battery advances"):
        items.append(("deep_research", f"conduct deep research on {topic} and generate a PDF report", [c("conduct_deep_research", topic=topic, depth="comprehensive", generate_pdf=True)], None))
        items.append(("deep_research", f"research {topic} deeply", [c("conduct_deep_research", topic=topic, depth="comprehensive")], None))

    for url in ("https://docs.python.org/3/library/asyncio.html", "https://fastapi.tiangolo.com/", "https://arxiv.org/abs/1706.03762", "https://news.ycombinator.com"):
        items.append(("extract_art", f"extract clean article text from {url}", [c("extract_clean_article", url=url)], None))
        items.append(("crawl_page", f"crawl webpage {url} to markdown", [c("crawl_webpage", url=url)], None))
        items.append(("dl_url", f"download file from url {url}", [c("download_file", url=url)], None))

    for url in ("https://x.com/user/status/12345", "https://www.reddit.com/r/LocalLLaMA/comments/abc", "https://vimeo.com/123456"):
        items.append(("dl_media", f"download video from {url}", [c("download_media_video", url=url)], None))
        items.append(("dl_media", f"download audio mp3 from {url}", [c("download_media_video", url=url, extract_audio_only=True)], None))

    items.append(("pdf_create", "create a PDF document titled Weekly Status with summary notes", [c("create_pdf_document", title="Weekly Status", content_markdown="# Weekly Status\nAll voice and memory milestones completed.")], None))
    items.append(("pdf_create", "make a PDF report called Q4 Latency Review about STT optimizations", [c("create_pdf_document", title="Q4 Latency Review", content_markdown="# Q4 Latency Review\nStreaming VAD and Kokoro TTS pipeline improvements.")], None))
    items.append(("draft_paste", "draft a polite follow up email saying we can meet Thursday and paste it", [c("draft_and_paste_document", content="Hi, thank you for reaching out. Would Thursday afternoon work to connect?")], None))
    items.append(("draft_paste", "draft and paste a quick bug triage summary", [c("draft_and_paste_document", content="Root cause verified, patch applied, regression suite passing.")], None))
    items.append(("chart_gen", "generate a dark bar chart comparing latency across models", [c("generate_data_chart", chart_type="bar", title="Model Latency (ms)", data={"v9": 320, "v10": 240, "v11": 190}, theme="dark")], None))
    items.append(("chart_gen", "plot a line chart of daily active commands", [c("generate_data_chart", chart_type="line", title="Daily Commands", data={"Mon": 45, "Tue": 62, "Wed": 78}, theme="dark")], None))
    for docp in ("C:\\Users\\demo\\proposal.docx", "D:\\Reports\\quarterly.docx", "C:\\Docs\\contract.docx"):
        items.append(("read_docx", f"read Word document {docp}", [c("read_docx_document", file_path=docp)], None))

    for img, op in [("photo.png", "resize"), ("avatar.png", "convert"), ("banner.jpg", "crop"), ("scan.png", "rotate")]:
        items.append(("proc_img", f"{op} image C:\\Images\\{img}", [c("process_image", input_path=f"C:\\Images\\{img}", operation=op)], None))
        items.append(("media_meta", f"get media metadata for C:\\Images\\{img}", [c("get_media_metadata", file_path=f"C:\\Images\\{img}")], None))

    for sec in (10, 15, 30, 60):
        items.append(("rec_screen", f"record my screen for {sec} seconds", [c("record_screen", duration_seconds=sec)], None))
    for act in ("start", "stop", "launch"):
        items.append(("obs_rec", f"{act} OBS studio recording", [c("obs_record", action=act)], None))
    for q in ("Blinding Lights", "Lo-fi Beats", "Daft Punk", "Arijit Singh"):
        items.append(("spot_search", f"search Spotify for {q}", [c("spotify_search", query=q)], None))
    for g in ("Counter-Strike 2", "Cyberpunk 2077", "Hades", "Elden Ring"):
        items.append(("steam_act", f"launch {g} on Steam", [c("steam_action", action="launch", game=g)], None))

    for p, calls in expand_voice_variants(["which TTS voice are you using right now?", "what is your current voice?", "get current tts voice"], "get_current_tts_voice"):
        items.append(("tts_voice", p, calls, None))


def build_files_and_integrations_items(items: List[Item]) -> None:
    files_to_write = [
        ("C:\\Users\\demo\\todo.txt", "Finish v11 blend verification"),
        ("D:\\Projects\\notes.md", "# Project Notes\nCheck calibration."),
        ("C:\\temp\\config.ini", "[app]\nport=8080"),
    ]
    for fp, txt in files_to_write:
        items.append(("write_file", f"write '{txt}' to file {fp}", [c("write_file", path=fp, content=txt)], None))
        items.append(("file_info", f"get file info for {fp}", [c("get_file_info", path=fp)], None))

    for d in ("C:\\Users\\demo\\Downloads", "D:\\Projects", "C:\\Users\\demo\\Desktop", "D:\\Friday\\logs"):
        items.append(("list_dir", f"list files in {d}", [c("list_directory", path=d)], None))
        items.append(("org_dir", f"organize files inside {d}", [c("organize_directory_by_type", directory_path=d)], None))

    for s, d in [("C:\\Users\\demo\\drafts", "D:\\Backups\\drafts"), ("D:\\Projects\\demo", "D:\\Archive\\demo")]:
        items.append(("copy_dir", f"copy directory {s} to {d}", [c("copy_directory", source_path=s, destination_path=d)], None))

    for d in ("C:\\temp\\old_logs", "D:\\scratch\\unused_cache", "C:\\Users\\demo\\temp_build"):
        items.append(("del_dir", f"yes, delete directory {d}", [c("delete_directory", path=d, confirmed=True)], None))

    for d in ("D:\\Projects\\new_service", "C:\\Users\\demo\\Documents\\Invoices", "D:\\datasets\\eval"):
        items.append(("mk_dir", f"create folder {d}", [c("create_directory", path=d)], None))

    for s, d in [("D:\\file.txt", "D:\\backup\\file.txt"), ("C:\\notes.md", "D:\\Archive\\notes.md")]:
        items.append(("cp_file", f"copy {s} to {d}", [c("copy_file", source_path=s, destination_path=d)], None))

    # Integrations (boost low coverage)
    for room, st, col in [("bedroom", "on", "warm white"), ("living room", "on", "blue"), ("office", "off", None)]:
        kw = {"room": room, "state": st, **({"color": col} if col else {})}
        items.append(("hue", f"turn {room} hue lights {st}" + (f" with {col} color" if col else ""), [c("hue_lights", **kw)], None))

    for title, prio in [("Ship v11 router dataset", "high"), ("Review Whisper STT logs", "medium"), ("Update API docs", "low")]:
        items.append(("notion", f"create {prio} priority notion task titled '{title}'", [c("notion_create_task", title=title, priority=prio)], None))

    for rec, msg in [("design-team", "Deployed HUD z-order patch"), ("sarah", "Running benchmarks now"), ("devops", "Server health is green")]:
        items.append(("slack", f"send slack dm to {rec} saying '{msg}'", [c("slack_dm", recipient=rec, text=msg)], None))


def build_context_and_multiturn_items(items: List[Item]) -> None:
    # 1. Context tag variants matching live core.py formatting ([Prior Executed Action], [Pending Confirmation Action], [Prior Action])
    anaphora = [
        ('[Prior Executed Action: {"tool": "launch_app", "args": {"app_name": "chrome"}}]\nclose it', [c("close_app", app_name="chrome")]),
        ('[Prior Executed Action: {"tool": "launch_app", "args": {"app_name": "brave"}}]\nsnap it to third screen', [c("snap_window", title_keyword="brave", position="maximize", monitor_index=2)]),
        ('[Prior Executed Action: {"tool": "set_volume", "args": {"level": 40}}]\nmake it louder', [c("change_volume", delta=15)]),
        ('[Prior Executed Action: {"tool": "set_brightness", "args": {"level": 70}}]\nmake it a little darker', [c("decrease_brightness", amount=15)]),
        ('[Prior Executed Action: {"tool": "launch_app", "args": {"app_name": "spotify"}}]\nminimize that window', [c("minimize_window", title_keyword="spotify")]),
        ('[Prior Action: {"tool": "launch_app", "args": {"app_name": "notepad"}}]\nput it on the right', [c("snap_window", title_keyword="notepad", position="right")]),
    ]
    for u, calls in anaphora:
        items.append(("context_anaphora", u, calls, None))

    # Pending confirmation / memory follow-ups -> delegate_to_reasoning_model so session history resolves args
    pending_ctx = [
        '[Pending Confirmation Action: {"tool": "send_whatsapp_message", "args": {"contact": "Darjeeting", "message": "how are you"}}]\nI asked you to send that WhatsApp message, proceed with it',
        '[Pending Confirmation Action: {"tool": "send_whatsapp_message", "args": {"contact": "Arnab", "message": "on my way"}}]\njust told you earlier, go ahead with the message',
        '[Pending Confirmation Action: {"tool": "delete_file", "args": {"path": "C:\\\\temp\\\\old.log"}}]\nwait what was that pending action?',
        '[Prior Executed Action: {"tool": "get_detailed_hardware_stats", "args": {}}]\nThat\'s great!',
        '[Prior Executed Action: {"tool": "launch_app", "args": {"app_name": "youtube"}}]\nsounds good thank you',
    ]
    for idx, u in enumerate(pending_ctx):
        if idx < 3:
            query_part = u.split("\n", 1)[-1]
            items.append(("context_pending", u, [c("delegate_to_reasoning_model", prompt=query_part)], None))
        else:
            items.append(("context_praise", u, [c("chat_response", message="Glad to help, Boss.")], None))

    # 2. Genuine 2-turn dialogue histories
    multi = [
        (
            "mt_whatsapp_followup",
            [
                {"role": "user", "content": "Send a WhatsApp message to Kiran saying I will be late by 10 minutes"},
                {"role": "assistant", "content": "Are you sure you want me to proceed with Send WhatsApp Message?"},
                {"role": "user", "content": "What did I tell you to send earlier?"},
            ],
            [c("delegate_to_reasoning_model", prompt="What did I tell you to send earlier?")],
        ),
        (
            "mt_window_followup",
            [
                {"role": "user", "content": "Open Discord"},
                {"role": "assistant", "content": "Opening Discord for you."},
                {"role": "user", "content": "Move it to my left screen"},
            ],
            [c("snap_window", title_keyword="discord", position="maximize", monitor_index=1)],
        ),
        (
            "mt_memory_recall",
            [
                {"role": "user", "content": "Remember that the staging API port is 8443"},
                {"role": "assistant", "content": "Got it, I'll remember that: the staging API port is 8443"},
                {"role": "user", "content": "What did I just ask you to remember?"},
            ],
            [c("recall_memory", query="staging API port")],
        ),
        (
            "mt_research_followup",
            [
                {"role": "user", "content": "Search the web for Qwen 2.5 fine tuning"},
                {"role": "assistant", "content": "Found top results for Qwen 2.5 fine tuning."},
                {"role": "user", "content": "Open the first result"},
            ],
            [c("open_search_result", result_ref="1")],
        ),
    ]
    for fam, hist, calls in multi:
        items.append((fam, "", calls, hist))


def validate_calls(calls: List[Dict[str, Any]], schemas: Dict[str, Dict[str, Any]]) -> Optional[str]:
    for call in calls:
        tool = call.get("tool")
        args = call.get("args", {})
        if tool not in schemas:
            return f"Unknown tool '{tool}'"
        sch = schemas[tool]
        props = sch.get("properties", {})
        req = sch.get("required", [])
        for r in req:
            if r not in args:
                return f"Tool '{tool}' missing required arg '{r}'"
        for k, v in args.items():
            if props and k not in props:
                return f"Tool '{tool}' unknown arg '{k}'"
            enum = props.get(k, {}).get("enum") if props else None
            if enum and v not in enum:
                return f"Tool '{tool}' arg '{k}={v}' not in enum {enum}"
    return None


def to_sample(prompt: str, calls: List[Dict[str, Any]], custom_msgs: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    msgs = [{"role": "system", "content": SYSTEM}]
    if custom_msgs:
        msgs.extend(custom_msgs)
    else:
        msgs.append({"role": "user", "content": prompt})
    msgs.append({"role": "assistant", "content": json.dumps(calls, ensure_ascii=False, separators=(",", ":"))})
    return {"messages": msgs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    schemas = load_live_friday_schemas()
    battery = load_battery_prompts()

    raw_items: List[Item] = []
    build_voice_router_items(raw_items)
    build_memory_and_rule_items(raw_items)
    build_vision_and_overlay_items(raw_items)
    build_uia_and_gui_items(raw_items)
    build_windows_and_system_items(raw_items)
    build_browser_automation_items(raw_items)
    build_scheduler_and_productivity_items(raw_items)
    build_second_brain_and_workspace_items(raw_items)
    build_coding_git_sandbox_items(raw_items)
    build_research_downloads_docs_items(raw_items)
    build_files_and_integrations_items(raw_items)
    build_context_and_multiturn_items(raw_items)

    from v11_tool_templates import generate_all_tool_boosts
    raw_items.extend(generate_all_tool_boosts())

    by_key: Dict[str, List[Item]] = defaultdict(list)
    filtered: List[Item] = []
    skipped_battery = 0
    schema_errors: List[str] = []

    for fam, prompt, calls, custom_msgs in raw_items:
        err = validate_calls(calls, schemas)
        if err:
            schema_errors.append(f"{fam}: {prompt!r} -> {err}")
            continue
        user_repr = " || ".join(m["content"] for m in custom_msgs) if custom_msgs else prompt
        norm = normalize(user_repr)
        if not custom_msgs and norm in battery:
            skipped_battery += 1
            continue
        by_key[norm].append((fam, prompt, calls, custom_msgs))

    if schema_errors:
        raise SystemExit(f"Schema validation errors ({len(schema_errors)}):\n" + "\n".join(schema_errors[:15]))

    conflicts: List[str] = []
    for key, grp in by_key.items():
        seqs = {tuple(c_item["tool"] for c_item in it[2]) for it in grp}
        if len(seqs) > 1:
            conflicts.append(f"{key}: {seqs}")
        filtered.append(grp[0])

    if conflicts:
        raise SystemExit(f"Intra-corpus semantic conflicts ({len(conflicts)}):\n" + "\n".join(conflicts[:15]))

    # Stratified split per family (~82% train / ~18% val) so every capability appears in validation
    rng = random.Random(args.seed)
    by_fam: Dict[str, List[Item]] = defaultdict(list)
    for item in filtered:
        by_fam[item[0]].append(item)

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    tool_counts = Counter()

    for fam, grp in sorted(by_fam.items()):
        rng.shuffle(grp)
        if len(grp) == 1:
            tr, va = grp, []
        else:
            n_val = max(1, min(len(grp) // 5, 4))
            va = grp[:n_val]
            tr = grp[n_val:]
        for _, p, calls, cmsgs in tr:
            train_rows.append(to_sample(p, calls, cmsgs))
            for call in calls:
                tool_counts[call["tool"]] += 1
        for _, p, calls, cmsgs in va:
            val_rows.append(to_sample(p, calls, cmsgs))
            for call in calls:
                tool_counts[call["tool"]] += 1

    print(
        f"v11_allrounder_coverage: unique={len(filtered)}, train={len(train_rows)}, "
        f"val={len(val_rows)}, tools_covered={len(tool_counts)}, skipped_battery={skipped_battery}"
    )

    if args.report_only:
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_rows), ("validation", val_rows)):
        p = OUT_DIR / f"{name}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"Wrote {p} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
