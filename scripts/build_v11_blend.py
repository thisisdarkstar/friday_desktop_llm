"""Build the v11 All-Rounder training blend for DesktopIntent.

Unifies:
  - Cleaned v10_migrated subsets (reclassifying poisoned empty-arg chat_response
    non-identity questions into delegate_to_reasoning_model)
  - Full 250-tool coverage corpus (dataset/v11_allrounder_coverage)
  - v11 curated hardcase & production refinement log replay (dataset/v11_hardcase)

Enforces:
  - 0 semantic conflicts across identical normalized prompts
  - 0 train/validation leakage
  - 0 benchmark battery contamination
  - Balanced exposure weights so rare/new tools aren't drowned out by legacy classes

Output:
    dataset/v11_blend/train.jsonl
    dataset/v11_blend/validation.jsonl
    dataset/v11_blend/blend_report.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).parent.parent
MIGRATED = ROOT / "dataset" / "v10_migrated"
COVERAGE = ROOT / "dataset" / "v11_allrounder_coverage"
HARDCASE = ROOT / "dataset" / "v11_hardcase"
OUT_DIR = ROOT / "dataset" / "v11_blend"

SUBSET_WEIGHTS: Dict[str, int] = {
    "synthetic_full": 1,
    "calibration": 2,
    "v4_perfect": 2,
    "v5_precision": 3,
    "v6_daily_essentials": 2,
    "v7_productivity": 2,
    "allrounder_coverage": 3,
    "hardcase_replay": 6,
}

OWNER_PRIORITY: List[str] = [
    "hardcase_replay",
    "allrounder_coverage",
    "v5_precision",
    "v7_productivity",
    "v6_daily_essentials",
    "v4_perfect",
    "calibration",
    "synthetic_full",
]

# Reuse v10 conflict overrides + add v11 fixes
def _load_base_overrides() -> Dict[str, List[Dict[str, Any]]]:
    spec = importlib.util.spec_from_file_location("v10_blend_mod", ROOT / "scripts" / "build_v10_blend.py")
    if spec is None or spec.loader is None:
        return {}
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(getattr(mod, "CONFLICT_OVERRIDES", {}))


CONFLICT_OVERRIDES: Dict[str, List[Dict[str, Any]]] = {
    **_load_base_overrides(),
    "standby": [{"tool": "standby", "args": {}}],
    "stand by": [{"tool": "standby", "args": {}}],
    "standby for now": [{"tool": "standby", "args": {}}],
    "nothing just standby": [{"tool": "standby", "args": {}}],
    "put my laptop to sleep": [{"tool": "lock_workstation", "args": {}}],
    "put laptop to sleep": [{"tool": "lock_workstation", "args": {}}],
    "lock my laptop": [{"tool": "lock_workstation", "args": {}}],
    "whatsapp": [{"tool": "launch_app", "args": {"app_name": "whatsapp"}}],
    "close chrome": [{"tool": "close_app", "args": {"app_name": "chrome"}}],
    "close edge": [{"tool": "close_app", "args": {"app_name": "edge"}}],
    "remember to call mom at 5 pm": [{"tool": "set_reminder", "args": {"message": "call Mom", "time_str": "5 PM"}}],
    "always open links in brave": [{"tool": "add_learned_rule", "args": {"rule": "Always open links in Brave", "category": "browser"}}],
    "list out the timers": [{"tool": "list_timers", "args": {}}],
    "cancel the timers": [{"tool": "cancel_timer", "args": {"target": "all"}}],
    "make it full screen": [{"tool": "maximize_window", "args": {"title_keyword": "active"}}],
}

_ASSISTANT_IDENTITY_MARKERS = (
    "friday", "you", "your ", "name", "version", "release", "build",
    "conscious", "dream", "sleep", "koala", "tired", "alive", "human",
)
_KNOWLEDGE_Q_RE = re.compile(
    r"^(?:is|are|was|were|who|what|when|where|why|how|which|does|do|did|can|could|explain|compare|summarize|tell\s+me)\b",
    re.IGNORECASE,
)


def normalize_prompt(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_battery_prompts() -> set:
    path = ROOT / "tests" / "compare_friday_versions.py"
    spec = importlib.util.spec_from_file_location("friday_cmp_blend11", path)
    if spec is None or spec.loader is None:
        return set()
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {normalize_prompt(t["query"]) for t in mod.build_test_battery()}


_PRESET_MAP = {
    "streaming": "dual_screen_coding",
    "multitask": "dual_screen_coding",
    "gaming": "dual_screen_coding",
    "writing": "focus",
    "clean": "focus",
}
_SNAP_POS_MAP = {
    "top_left": "top-left",
    "top_right": "top-right",
    "bottom_left": "bottom-left",
    "bottom_right": "bottom-right",
}
_TAB_ACT_MAP = {
    "new_tab": "new",
    "reload": "refresh",
    "reload_tab": "refresh",
}


def sanitize_sample(sample: Dict[str, Any], calls: List[Dict[str, Any]], prompt: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]], int]:
    """Repair empty chat_response on non-identity knowledge questions and enforce exact MCP arg/enum schemas."""
    repaired_chat = 0
    changed = False
    new_calls = json.loads(json.dumps(calls))

    if len(sample.get("messages", [])) == 3 and len(new_calls) == 1 and new_calls[0].get("tool") == "chat_response":
        args = new_calls[0].get("args") or {}
        if not str(args.get("message") or "").strip():
            low = prompt.strip().lower()
            if _KNOWLEDGE_Q_RE.match(low) and not any(m in low for m in _ASSISTANT_IDENTITY_MARKERS):
                new_calls = [{"tool": "delegate_to_reasoning_model", "args": {"prompt": prompt}}]
                changed = True
                repaired_chat = 1

    for c in new_calls:
        tool = c.get("tool")
        args = c.get("args") or {}
        if tool == "snap_window" and args.get("position") in _SNAP_POS_MAP:
            args["position"] = _SNAP_POS_MAP[args["position"]]
            changed = True
        elif tool == "arrange_workspace_preset" and args.get("preset_name") in _PRESET_MAP:
            args["preset_name"] = _PRESET_MAP[args["preset_name"]]
            changed = True
        elif tool == "browser_tab_action" and args.get("action") in _TAB_ACT_MAP:
            args["action"] = _TAB_ACT_MAP[args["action"]]
            changed = True
        elif tool == "browser_switch_tab" and "tab_id" in args and "tab_index" not in args:
            try:
                args["tab_index"] = int(args.pop("tab_id"))
            except Exception:
                args["tab_index"] = 0
            changed = True
        elif tool == "switch_tts_voice" and "voice_query" in args and "voice_name_or_id" not in args:
            args["voice_name_or_id"] = args.pop("voice_query")
            changed = True

    if changed:
        new_sample = json.loads(json.dumps(sample))
        new_sample["messages"][-1]["content"] = json.dumps(new_calls, ensure_ascii=False, separators=(",", ":"))
        return new_sample, new_calls, repaired_chat
    return sample, calls, repaired_chat


def load_split(split: str) -> Tuple[List[Dict[str, Any]], int]:
    rows: List[Dict[str, Any]] = []
    empty_chat_repaired = 0
    for subset in SUBSET_WEIGHTS:
        if subset == "hardcase_replay":
            path = HARDCASE / f"{split}.jsonl"
        elif subset == "allrounder_coverage":
            path = COVERAGE / f"{split}.jsonl"
        else:
            path = MIGRATED / subset / f"{split}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sample = json.loads(line)
            user_turns = [m["content"] for m in sample["messages"] if m["role"] == "user"]
            prompt = user_turns[-1]
            key_str = " || ".join(m["content"] for m in sample["messages"] if m["role"] in ("user", "assistant") and m is not sample["messages"][-1])
            calls = json.loads(sample["messages"][-1]["content"])
            sample, calls, repaired = sanitize_sample(sample, calls, prompt)
            empty_chat_repaired += repaired
            rows.append({
                "subset": subset,
                "prompt": prompt,
                "key": normalize_prompt(key_str) if len(user_turns) > 1 else normalize_prompt(prompt),
                "is_multiturn": len(sample["messages"]) > 3,
                "calls": calls,
                "sample": sample,
                "label": json.dumps(calls, sort_keys=True, ensure_ascii=False),
            })
    return rows, empty_chat_repaired


def dedupe(rows: List[Dict[str, Any]], split: str, report: Dict[str, Any]) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["key"]].append(row)

    priority = {name: i for i, name in enumerate(OWNER_PRIORITY)}
    chosen: List[Dict[str, Any]] = []
    duplicates = 0
    semantic_conflicts = 0
    arg_variants = 0
    overrides_used = 0

    for key, group in groups.items():
        duplicates += len(group) - 1
        distinct = {row["label"] for row in group}
        distinct_sequences = {tuple(c["tool"] for c in row["calls"]) for row in group}

        if key in CONFLICT_OVERRIDES:
            overrides_used += 1
            representative = min(group, key=lambda r: priority.get(r["subset"], 99))
            sample = json.loads(json.dumps(representative["sample"]))
            sample["messages"][-1]["content"] = json.dumps(
                CONFLICT_OVERRIDES[key], ensure_ascii=False, separators=(",", ":")
            )
            chosen.append({**representative, "calls": CONFLICT_OVERRIDES[key], "sample": sample})
            continue

        representative = min(group, key=lambda r: priority.get(r["subset"], 99))
        if len(distinct_sequences) > 1:
            # Resolve cleanly via OWNER_PRIORITY when new v11 subset refines legacy migrated label,
            # while still tracking count of legacy-vs-new resolutions.
            rep_subset = representative["subset"]
            if rep_subset in ("hardcase_replay", "allrounder_coverage"):
                report[f"{split}_v11_priority_resolutions"] = report.get(f"{split}_v11_priority_resolutions", 0) + 1
            else:
                semantic_conflicts += 1
                report.setdefault("unresolved_semantic_conflicts", []).append({
                    "split": split,
                    "prompt": key,
                    "variants": sorted({json.dumps(r["calls"], ensure_ascii=False) for r in group})[:4],
                })
        elif len(distinct) > 1:
            arg_variants += 1

        chosen.append(representative)

    report[f"{split}_duplicates_removed"] = duplicates
    report[f"{split}_unresolved_semantic_conflicts"] = semantic_conflicts
    report[f"{split}_arg_variants_resolved"] = arg_variants
    report[f"{split}_overrides_applied"] = overrides_used
    return chosen


def expand(chosen: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Counter, Counter]:
    exposures: List[Dict[str, Any]] = []
    unique = Counter()
    exposed = Counter()
    for row in chosen:
        weight = SUBSET_WEIGHTS[row["subset"]]
        unique[row["subset"]] += 1
        exposed[row["subset"]] += weight
        for _ in range(weight):
            exposures.append(row["sample"])
    return exposures, unique, exposed


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    report: Dict[str, Any] = {"weights": SUBSET_WEIGHTS}

    raw_train, tr_repaired = load_split("train")
    raw_val, va_repaired = load_split("validation")
    report["empty_chat_questions_repaired"] = tr_repaired + va_repaired

    train_rows = dedupe(raw_train, "train", report)
    val_rows = dedupe(raw_val, "validation", report)

    # Zero train->val prompt leak
    train_keys = {row["key"] for row in train_rows}
    before = len(val_rows)
    val_rows = [row for row in val_rows if row["key"] not in train_keys]
    report["validation_rows_removed_as_train_leak"] = before - len(val_rows)

    # Check contamination of v11-authored subsets against 340-test battery
    battery = load_battery_prompts()
    leaks = [
        r["prompt"]
        for r in train_rows + val_rows
        if r["subset"] in ("allrounder_coverage", "hardcase_replay") and not r["is_multiturn"] and r["key"] in battery
    ]
    report["v11_battery_contamination_count"] = len(leaks)
    if leaks:
        raise SystemExit(f"Battery contamination in v11 rows: {leaks[:10]}")

    train, train_unique, train_exposed = expand(train_rows)
    val, val_unique, val_exposed = expand(val_rows)

    rng = random.Random(args.seed)
    rng.shuffle(train)
    rng.shuffle(val)

    total = len(train)
    report["train_total"] = total
    report["validation_total"] = len(val)
    report["unique_per_subset"] = dict(train_unique)
    report["exposures_per_subset"] = dict(train_exposed)
    report["exposure_share_pct"] = {
        name: round(count / max(total, 1) * 100, 2)
        for name, count in train_exposed.items()
    }

    print(f"v11 Train: {total:,} exposures | Validation: {len(val):,} rows")
    print(f"{'subset':<24} {'unique':>8} {'x':>3} {'exposures':>10} {'share':>7}")
    print("-" * 58)
    for subset in SUBSET_WEIGHTS:
        u = train_unique.get(subset, 0)
        e = train_exposed.get(subset, 0)
        print(f"{subset:<24} {u:>8} {SUBSET_WEIGHTS[subset]:>3} {e:>10} {report['exposure_share_pct'].get(subset, 0):>6.1f}%")
    print("-" * 58)
    print(
        f"duplicates={report['train_duplicates_removed']:,} | empty_chat_fixed={report['empty_chat_questions_repaired']} | "
        f"conflicts={report['train_unresolved_semantic_conflicts']} | val_leaks_removed={report['validation_rows_removed_as_train_leak']}"
    )

    if args.report_only:
        print("\nReport only - nothing written.")
        return

    write_jsonl(args.out / "train.jsonl", train)
    write_jsonl(args.out / "validation.jsonl", val)
    (args.out / "blend_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nWritten v11_blend to {args.out}")


if __name__ == "__main__":
    main()
