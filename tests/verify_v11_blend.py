"""Rigorous verification suite for dataset/v11_blend."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Set

ROOT = Path(__file__).parent.parent
FRIDAY_ROOT = Path(r"D:\Friday")
BLEND_DIR = ROOT / "dataset" / "v11_blend"

ROUTER_NATIVE_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "chat_response": {"properties": {"message": {"type": "string"}}, "required": []},
    "delegate_to_reasoning_model": {"properties": {"prompt": {"type": "string"}}, "required": ["prompt"]},
    "clarification_required": {"properties": {"question": {"type": "string"}, "intent": {"type": "string"}}, "required": ["question"]},
    "standby": {"properties": {}, "required": []},
}

LEGACY_ALIAS_TOOLS: Set[str] = {
    "get_time",
    "set_master_volume",
    "mute_volume",
    "unmute_volume",
    "launch_application",
    "organize_files",
    "create_reminder",
    "browser_take_screenshot",
    "browser_snapshot_dom",
    "browser_perform_task",
}


def load_live_schemas() -> Dict[str, Dict[str, Any]]:
    if str(FRIDAY_ROOT) not in sys.path:
        sys.path.insert(0, str(FRIDAY_ROOT))
    from backend.tools.mcp_bridge import mcp_bridge
    import backend.tools.registry  # noqa: F401

    schemas = dict(ROUTER_NATIVE_SCHEMAS)
    for name, td in mcp_bridge.tools.items():
        schemas[name] = td.input_schema or {"properties": {}, "required": []}
    return schemas


def verify_split(path: Path, schemas: Dict[str, Dict[str, Any]]) -> Counter:
    print(f"\n--- Verifying {path.name} ---")
    total = 0
    tools = Counter()
    issues = Counter()

    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            total += 1
            sample = json.loads(line)
            msgs = sample.get("messages") or []
            assert len(msgs) >= 3, f"Row {idx}: too few messages"
            asst = msgs[-1]
            assert asst.get("role") == "assistant", f"Row {idx}: last message must be assistant"
            calls = json.loads(asst["content"])
            assert isinstance(calls, list) and len(calls) >= 1, f"Row {idx}: empty/non-list tool calls"

            for c in calls:
                tool = c.get("tool")
                args = c.get("args", {})
                tools[tool] += 1

                if tool not in schemas:
                    issues[f"unknown_tool:{tool}"] += 1
                    continue

                sch = schemas[tool]
                props = sch.get("properties", {})
                req = sch.get("required", [])
                for r in req:
                    if r not in args:
                        issues[f"missing_req:{tool}:{r}"] += 1
                for k, v in args.items():
                    if props and k not in props:
                        # Legacy v10 mute_audio kept {"mute": True} which desktop.mute_volume accepts via **kwargs
                        if not (tool == "mute_audio" and k == "mute"):
                            issues[f"unknown_arg:{tool}:{k}"] += 1
                    enum = props.get(k, {}).get("enum") if props else None
                    if enum and v not in enum:
                        issues[f"bad_enum:{tool}:{k}={v}"] += 1

                if tool == "kill_process" and not args.get("confirmed"):
                    issues["kill_process_missing_confirmed"] += 1

    print(f"Total rows: {total:,} | Unique tools in split: {len(tools)} | Issues: {dict(issues)}")
    assert len(issues) == 0, f"Schema/integrity issues detected in {path.name}: {dict(issues)}"
    return tools


def verify_targeted_and_coverage(train_path: Path, val_path: Path, train_tools: Counter, val_tools: Counter, schemas: Dict[str, Dict[str, Any]]) -> None:
    # 1. Check train/val zero overlap & unique exposure minimums
    train_unique_per_tool = Counter()
    train_keys: Set[str] = set()
    val_keys: Set[str] = set()
    seen_train_for_unique: Set[str] = set()
    verified = Counter()

    for line in train_path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        key = " || ".join(m["content"] for m in obj["messages"][:-1] if m["role"] in ("user", "assistant"))
        train_keys.add(key)
        calls = json.loads(obj["messages"][-1]["content"])
        if key not in seen_train_for_unique:
            seen_train_for_unique.add(key)
            for c in calls:
                train_unique_per_tool[c["tool"]] += 1

        u = next(m["content"] for m in reversed(obj["messages"]) if m["role"] == "user").lower()
        tseq = [c["tool"] for c in calls]
        if u in ("standby.", "nothing, just standby.") and tseq == ["standby"]:
            verified["standby"] += 1
        elif "what do you see on the first screen" in u and tseq == ["analyze_screen"]:
            verified["analyze_screen"] += 1
        elif "remember that my server ip is 10.0.0.5" in u and tseq == ["remember_fact"]:
            verified["remember_fact"] += 1
        elif "what do you remember about my server ip" in u and tseq == ["recall_memory"]:
            verified["recall_memory"] += 1
        elif "forget that my server ip is 10.0.0.5" in u and tseq == ["forget_memory"]:
            verified["forget_memory"] += 1
        elif "always open links in brave" in u and tseq == ["add_learned_rule"]:
            verified["add_learned_rule"] += 1
        elif u == "close chrome" and tseq == ["close_app"]:
            verified["close_chrome"] += 1
        elif u == "whatsapp" and tseq == ["launch_app"]:
            verified["bare_whatsapp"] += 1
        elif "[pending confirmation action:" in obj["messages"][-2]["content"].lower() and tseq == ["delegate_to_reasoning_model"]:
            verified["pending_followup"] += 1
        elif "[prior executed action:" in obj["messages"][-2]["content"].lower() and "that's great" in u and tseq == ["chat_response"]:
            verified["praise_shield"] += 1
        elif "make notepad full screen" in u and tseq == ["maximize_window"]:
            verified["v10_fullscreen"] += 1
        elif "type 'search query' and hit enter" in u and tseq == ["type_text", "press_key"]:
            verified["v10_type_enter"] += 1

    for line in val_path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        key = " || ".join(m["content"] for m in obj["messages"][:-1] if m["role"] in ("user", "assistant"))
        val_keys.add(key)

    overlap = train_keys & val_keys
    assert not overlap, f"Train/val leakage detected: {len(overlap)} shared prompts!"

    # Check blend report
    report = json.loads((BLEND_DIR / "blend_report.json").read_text(encoding="utf-8"))
    assert report["train_unresolved_semantic_conflicts"] == 0, f"Conflicts: {report['train_unresolved_semantic_conflicts']}"
    assert report.get("v11_battery_contamination_count", 0) == 0

    # Check every active non-alias tool has >= 18 unique train rows AND >= 1 validation row
    active_tools = set(schemas.keys()) - LEGACY_ALIAS_TOOLS
    low_unique = sorted((train_unique_per_tool[t], train_tools[t], val_tools[t], t) for t in active_tools if train_unique_per_tool[t] < 18)
    missing_val = sorted(t for t in active_tools if val_tools[t] == 0)
    print(f"\nActive non-alias tools={len(active_tools)} | <18 unique train={len(low_unique)} {low_unique} | 0 in val={len(missing_val)} {missing_val}")
    assert len(low_unique) == 0, f"Tools under-represented in train unique rows: {low_unique}"
    assert len(missing_val) == 0, f"Active tools missing from validation split: {missing_val}"

    required_targets = [
        "standby", "analyze_screen", "remember_fact", "recall_memory", "forget_memory",
        "add_learned_rule", "close_chrome", "bare_whatsapp", "pending_followup",
        "praise_shield", "v10_fullscreen", "v10_type_enter",
    ]
    print("Targeted assertions:", dict(verified))
    for k in required_targets:
        assert verified[k] > 0, f"Missing targeted assertion '{k}'"


if __name__ == "__main__":
    schemas = load_live_schemas()
    tr_tools = verify_split(BLEND_DIR / "train.jsonl", schemas)
    va_tools = verify_split(BLEND_DIR / "validation.jsonl", schemas)
    verify_targeted_and_coverage(BLEND_DIR / "train.jsonl", BLEND_DIR / "validation.jsonl", tr_tools, va_tools, schemas)
    print("\nALL V11 ALL-ROUNDER BLEND VERIFICATIONS PASSED WITH ZERO ERRORS!")
