---
language:
- en
license: mit
task_categories:
- text-generation
- zero-shot-classification
tags:
- function-calling
- tool-calling
- agent
- desktop-automation
- windows
- slm
- qwen2.5
- friday-ai
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
- config_name: calibration
  data_files:
  - split: train
    path: subsets/calibration/train.jsonl
  - split: validation
    path: subsets/calibration/validation.jsonl
- config_name: synthetic_full
  data_files:
  - split: train
    path: subsets/synthetic_full/train.jsonl
  - split: validation
    path: subsets/synthetic_full/validation.jsonl
- config_name: benchmark
  data_files:
  - split: test
    path: benchmark/test.jsonl
- config_name: v4_perfect
  data_files:
  - split: train
    path: subsets/v4_perfect/train.jsonl
  - split: validation
    path: subsets/v4_perfect/validation.jsonl
- config_name: v5_precision
  data_files:
  - split: train
    path: subsets/v5_precision/train.jsonl
  - split: validation
    path: subsets/v5_precision/validation.jsonl
- config_name: v6_daily_essentials
  data_files:
  - split: train
    path: subsets/v6_daily_essentials/train.jsonl
  - split: validation
    path: subsets/v6_daily_essentials/validation.jsonl
- config_name: v7_productivity
  data_files:
  - split: train
    path: subsets/v7_productivity/train.jsonl
  - split: validation
    path: subsets/v7_productivity/validation.jsonl
- config_name: v8_blend
  data_files:
  - split: train
    path: subsets/v8_blend/train.jsonl
  - split: validation
    path: subsets/v8_blend/validation.jsonl
- config_name: v9_blend
  data_files:
  - split: train
    path: subsets/v9_blend/train.jsonl
  - split: validation
    path: subsets/v9_blend/validation.jsonl
- config_name: v10_blend
  data_files:
  - split: train
    path: subsets/v10_blend/train.jsonl
  - split: validation
    path: subsets/v10_blend/validation.jsonl
- config_name: v11_blend
  data_files:
  - split: train
    path: subsets/v11_blend/train.jsonl
  - split: validation
    path: subsets/v11_blend/validation.jsonl
---

# FRIDAY DesktopIntent Dataset 🖥️⚡

The **FRIDAY DesktopIntent Dataset** is a high-precision, production-grade function-calling dataset designed specifically for training ultra-fast Small Language Models (SLMs) such as **Qwen2.5-0.5B** and **SmolLM2** to act as real-time local Windows desktop neural routers.

Originally built for the **FRIDAY AI Assistant**, this dataset enables sub-300ms deterministic neural routing across **250 distinct tool categories**, including 248 active FRIDAY MCP tools and native router tools, replacing thousands of lines of fragile regex parsers.

---

## 📂 Dataset Configurations (Subsets)

This repository provides multiple configurations via the Hugging Face `datasets` library:

| Configuration | Samples | Description |
| :--- | :---: | :--- |
| **`default` (Gold Master)** | **~7,200** | **Recommended**: Curated, stratified, de-duplicated dataset balancing high-frequency system controls with rare boundary operations. |
| **`calibration`** | **677** | Sharp contrastive edge-case pairs covering 4 query archetypes: Direct, Conversational, Multi-Intent, and STT Acoustic Noise. |
| **`synthetic_full`** | **15,000** | Full raw synthetic corpus covering extensive linguistic variations. |
| **`benchmark`** | **293** | The complete 293-query test battery used to evaluate desktop automation accuracy. |
| **`v7_productivity`** | **~3,400** | v7's productivity-focused subset (new desktop/app/process tools). |
| **`v8_blend`** | **~15,100** | Deduped, rebalanced blend (v5 core restored to 28%, v7 cut to 2x) plus a 34-case hard-case replay. Planned tool intents preserved. |
| **`v9_blend`** | **~15,800** | v8 plus the shortcut-schema fix, 20 new hard cases for the v8 gate failures, and v5 core lifted to ~32%. |
| **`v10_blend` (Definitive)** | **29,551** | 100% unified MCP schema, single-key GUI guard (`press_key`), read-only inspection safety (`get_system_theme`), zero hallucinations, and all 18 planned future tools preserved. |
| **`v11_blend` (All-Rounder)** | **40,798** | **⭐ Recommended (Latest Master Corpus)**: Full 250-tool coverage (all 248 active FRIDAY MCP + native router tools with >=18 unique train rows each), `standby`, `analyze_screen`, explicit memory tools (`remember_fact`, `recall_memory`, `forget_memory`, `add_learned_rule`), `undo_last_action`, voice-ASR preambles, confirmation/prior-action follow-ups, praise shield, and live refinement rescues (0 conflicts, 0 leaks). |

---

## 🚀 How to Load

```python
from datasets import load_dataset

# 1. Load the default Gold Master dataset (ready for SFT / LoRA fine-tuning)
dataset = load_dataset("ThisisDarkstar/friday-desktop-intent")

# 2. Load the high-precision calibration boundary subset
calibration_ds = load_dataset("ThisisDarkstar/friday-desktop-intent", "calibration")

# 3. Load the 293-query stress & limit-testing benchmark
benchmark_ds = load_dataset("ThisisDarkstar/friday-desktop-intent", "benchmark")
```

---

## 🛠️ Supported Tool Primitives (250 Tools)

The latest **v11 blend** covers **250 unique tool categories** across the unified MCP and native router vocabulary. Major domains include:

1. **System & Hardware**: volume, brightness, power, battery, monitors, network, clipboard, toast notifications, and system settings
2. **Window & Desktop Control**: launch, close, switch, focus, minimize, maximize, restore, resize, move, snap, and workspace presets
3. **Browser & Web**: navigation, tabs, search, text extraction, screenshots, DOM snapshots, interactive clicks/types, media, PDFs, and crawling
4. **Mouse, Keyboard & Vision**: pointer movement, clicks, text/field actions, shortcuts, screen captures, OCR, coordinate normalization, and UI inspection
5. **Filesystem & Documents**: directories, file operations, archives, search, file metadata, PDF/DOCX/text tools, and project workspaces
6. **Calendar & Scheduling**: events, recurring tasks, timers, alarms, reminders, shutdowns, and iCalendar export
7. **Communication & Productivity**: email, WhatsApp, Telegram, Slack, Word/PDF documents, notes, contacts, charts, and presentations
8. **Development & Automation**: terminal commands, Python/code execution, code patching/refactoring, Git, Docker, package installation, and sandbox tools
9. **Media & Entertainment**: music, Spotify, YouTube, playlists, video/download tools, screen/monitor recording, OBS, Steam, and Hue lights
10. **Research & Knowledge**: web/news/Wikipedia search, deep research, article extraction, image search, and second-brain memory
11. **Memory & Personalization**: remember/recall/forget facts, learned rules, workspace profiles, and assistant preferences
12. **Cloud, Safety & Dialogue**: reasoning delegation, clarification, standby, autonomous coding goals, confirmation-sensitive actions, and chat responses

The v11 corpus is schema-verified against the live tool registry and ensures every active tool has at least 18 unique training prompts and validation coverage.

---

## 📊 Verification Benchmark Results (293 Tests)

Fine-tuned on **Qwen2.5-0.5B-Instruct** and evaluated in Ollama (Q8_0 GGUF, 525 MB) on a local laptop GPU (NVIDIA RTX 2050):

| Benchmark Battery | Score | Accuracy | Avg Latency |
| :--- | :---: | :---: | :---: |
| 1. Comprehensive Baseline (32 tests) | 31 / 32 | 96.9% | 274.9 ms |
| 2. Stress Test Benchmark (190 tests) | 185 / 190 | 97.4% | 276.6 ms |
| 3. Exhaustive All-Tools Matrix (71 tests) | 68 / 71 | 95.8% | 291.8 ms |
| **GRAND TOTAL BATTERY** | **284 / 293** | **96.9%** | **280.1 ms** |

---

## 📜 Citation & License

This dataset is released under the **MIT License**. Free for commercial and research use.
