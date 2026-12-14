"""Structured natural-language + voice-ASR query templates ensuring every active
non-alias FRIDAY MCP tool reaches abundant (>=25+) schema-valid training/validation coverage.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

Item = Tuple[str, str, List[Dict[str, Any]], None]

VOICE_WRAPPERS = (
    "",
    "hey friday, ",
    "friday, ",
    "please ",
    "can you ",
    "could you ",
    "go ahead and ",
)


def _c(tool: str, **args: Any) -> Dict[str, Any]:
    return {"tool": tool, "args": args}


def _emit_variants(
    out: List[Item],
    family: str,
    tool: str,
    seed_pairs: List[Tuple[List[str], Dict[str, Any]]],
    max_per_tool: int = 36,
) -> None:
    """Expand seed (templates, args) across varied voice wrappers without exceeding budget."""
    seen = set()
    added = 0
    for templates, args in seed_pairs:
        for tpl in templates:
            for wrap in VOICE_WRAPPERS:
                if wrap and tpl.lower().startswith(("hey ", "friday", "please", "can ", "could ", "ok", "yes ")):
                    continue
                prompt = f"{wrap}{tpl}".strip()
                k = prompt.lower()
                if k in seen:
                    continue
                seen.add(k)
                out.append((family, prompt, [_c(tool, **args)], None))
                added += 1
                if added >= max_per_tool:
                    return


def generate_all_tool_boosts() -> List[Item]:
    items: List[Item] = []

    # 1. Hermes & Self-Healing Sandbox Tools
    _emit_variants(items, "hermes_skill_create", "hermes_create_skill", [
        (["create a hermes skill named ping_host", "save python skill ping_host in data skills"],
         {"skill_name": "ping_host", "python_code": "def run():\n    return 'ok'", "description": "Ping host check"}),
        (["write and register hermes skill port_check", "teach hermes a custom skill port_check"],
         {"skill_name": "port_check", "python_code": "def run(port=80):\n    return port", "description": "Check open TCP port"}),
        (["persist a new hermes skill called disk_alert", "add reusable hermes skill disk_alert"],
         {"skill_name": "disk_alert", "python_code": "def run():\n    return True", "description": "Warn on low disk space"}),
        (["save hermes automation skill log_tail", "build hermes python skill log_tail"],
         {"skill_name": "log_tail", "python_code": "def run(n=20):\n    return n", "description": "Tail latest log lines"}),
    ])

    _emit_variants(items, "hermes_skill_list", "hermes_list_skills", [
        (["list all learned hermes skills", "show persisted hermes skills", "what custom skills does hermes have?",
          "display active hermes skills", "check learned skills in hermes vault", "enumerate hermes skills"], {}),
    ])

    _emit_variants(items, "hermes_goal", "hermes_autonomous_goal", [
        (["run hermes autonomous goal to audit logs and summarize errors", "use hermes agent to inspect logs and write summary"],
         {"goal": "Audit logs and summarize recent errors", "max_steps": 6}),
        (["launch hermes autonomous task to clean temporary folders", "let hermes autonomously clean temp folders and verify"],
         {"goal": "Clean temporary folders and verify disk space", "max_steps": 5}),
        (["use hermes loop to verify all project unit tests", "execute autonomous hermes goal to verify unit tests"],
         {"goal": "Run unit tests and report failures", "max_steps": 6}),
        (["start hermes multi-step goal to collect system diagnostics", "run hermes autonomous workflow for diagnostics"],
         {"goal": "Collect hardware and network diagnostics", "max_steps": 5}),
    ])

    _emit_variants(items, "sandbox_create_tool", "create_and_heal_tool", [
        (["create and heal a tool called csv_deduper", "synthesize custom tool csv_deduper to dedupe CSV files"],
         {"tool_name": "csv_deduper", "description": "Deduplicate CSV rows", "task_instructions": "Read CSV and remove duplicate rows"}),
        (["build self-healing tool json_flattener", "create dynamic sandbox tool json_flattener"],
         {"tool_name": "json_flattener", "description": "Flatten nested JSON", "task_instructions": "Flatten dict keys using dot notation"}),
        (["synthesize and test dynamic tool markdown_toc", "create and heal markdown_toc tool"],
         {"tool_name": "markdown_toc", "description": "Generate markdown TOC", "task_instructions": "Extract headings into markdown links"}),
        (["synthesize new python tool log_parser with auto pip dependencies", "build dynamic sandbox tool log_parser"],
         {"tool_name": "log_parser", "description": "Parse error timestamps", "task_instructions": "Extract error lines and timestamps"}),
    ])

    _emit_variants(items, "sandbox_exec", "execute_sandboxed_python", [
        (["execute sandboxed python computing numpy mean", "run python script in isolated sandbox with numpy"],
         {"code": "import numpy as np; print(np.mean([10, 20, 30]))", "auto_install_deps": True}),
        (["run sandboxed python using pandas dataframe", "execute isolated python sandbox script with pandas"],
         {"code": "import pandas as pd; print(pd.DataFrame({'a':[1,2]}))", "auto_install_deps": True}),
        (["run safe sandboxed python with requests check", "execute python inside isolated subprocess sandbox"],
         {"code": "import requests; print(requests.__version__)", "auto_install_deps": True}),
        (["test python snippet in sandbox without host access", "run isolated sandbox python fibonacci check"],
         {"code": "print([a+b for a,b in zip(range(5), range(1,6))])", "auto_install_deps": False}),
    ])

    # 2. Coding, Patching, Debugging, Git & Terminal
    _emit_variants(items, "auto_debug", "auto_debug_tests", [
        (["auto debug pytest failures in server.py", "run auto debug on pytest suite for server.py"],
         {"test_command": "pytest", "target_file": "server.py", "max_attempts": 3}),
        (["automatically debug failing tests in test_auth.py", "run auto_debug_tests on test_auth.py"],
         {"test_command": "pytest test_auth.py", "target_file": "auth.py"}),
        (["fix failing unit tests automatically using pytest", "auto debug my python unit tests"],
         {"test_command": "pytest -q"}),
        (["diagnose and auto repair failing tests in pipeline.py", "auto debug tests targeting pipeline.py"],
         {"test_command": "pytest tests/test_pipeline.py", "target_file": "pipeline.py"}),
    ])

    _emit_variants(items, "apply_patch", "apply_code_patch", [
        (["apply code patch in app.py changing DEBUG=True to DEBUG=False", "patch DEBUG flag in app.py to False"],
         {"file_path": "app.py", "target_snippet": "DEBUG = True", "replacement_snippet": "DEBUG = False"}),
        (["patch src/config.ts setting timeout to 5000", "replace timeout 1000 with 5000 in src/config.ts"],
         {"file_path": "src/config.ts", "target_snippet": "timeout: 1000", "replacement_snippet": "timeout: 5000"}),
        (["patch utils/cache.py updating TTL from 60 to 300", "apply surgical code edit in utils/cache.py for TTL 300"],
         {"file_path": "utils/cache.py", "target_snippet": "TTL = 60", "replacement_snippet": "TTL = 300"}),
        (["edit snippet in worker.py changing workers=2 to workers=4", "patch worker count to 4 in worker.py"],
         {"file_path": "worker.py", "target_snippet": "workers = 2", "replacement_snippet": "workers = 4"}),
    ])

    _emit_variants(items, "refactor_file", "refactor_code_file", [
        (["refactor backend/api.py to use async endpoints", "rewrite backend/api.py with async handlers"],
         {"file_path": "backend/api.py", "instruction": "Convert synchronous handlers to async"}),
        (["refactor utils/parser.py to extract helper functions", "clean up and modularize utils/parser.py"],
         {"file_path": "utils/parser.py", "instruction": "Extract reusable helper functions"}),
        (["refactor components/Modal.tsx to use React hooks cleanly", "clean up state hooks in components/Modal.tsx"],
         {"file_path": "components/Modal.tsx", "instruction": "Simplify React hook state logic"}),
        (["refactor db/queries.py to use parameterized SQL statements", "harden SQL queries in db/queries.py"],
         {"file_path": "db/queries.py", "instruction": "Use parameterized SQL queries"}),
    ])

    _emit_variants(items, "scaffold_proj", "scaffold_project", [
        (["scaffold a fastapi project named billing-service", "create new fastapi boilerplate billing-service"],
         {"project_name": "billing-service", "template_type": "fastapi"}),
        (["scaffold a react vite project called friday-dashboard", "bootstrap react_vite app named friday-dashboard"],
         {"project_name": "friday-dashboard", "template_type": "react_vite"}),
        (["scaffold a python cli project named log-analyzer", "initialize python_cli starter log-analyzer"],
         {"project_name": "log-analyzer", "template_type": "python_cli"}),
        (["generate new fastapi starter project orders-api", "scaffold project orders-api with fastapi template"],
         {"project_name": "orders-api", "template_type": "fastapi"}),
    ])

    _emit_variants(items, "open_editor", "open_project_in_editor", [
        (["open folder D:\\Friday in VS Code", "open project directory D:\\Friday in code editor"],
         {"directory_path": "D:\\Friday", "editor": "code"}),
        (["open D:\\Projects\\desktop-llm in Cursor", "launch Cursor editor for D:\\Projects\\desktop-llm"],
         {"directory_path": "D:\\Projects\\desktop-llm", "editor": "cursor"}),
        (["open D:\\Work\\backend in PyCharm", "edit D:\\Work\\backend project inside pycharm"],
         {"directory_path": "D:\\Work\\backend", "editor": "pycharm"}),
        (["open file C:\\scripts\\deploy.py in Sublime", "open C:\\scripts\\deploy.py in notepad++"],
         {"directory_path": "C:\\scripts\\deploy.py", "editor": "subl"}),
    ])

    _emit_variants(items, "create_code", "create_code_file", [
        (["create a new code file named routes.py", "make code file routes.py on disk"], {"filename": "routes.py"}),
        (["create code file utils/validator.py", "generate starter file utils/validator.py"], {"filename": "utils/validator.py"}),
        (["create new typescript file hooks/useVoice.ts", "save new code file hooks/useVoice.ts"], {"filename": "hooks/useVoice.ts"}),
        (["create test file tests/test_memory.py", "create python code file tests/test_memory.py"], {"filename": "tests/test_memory.py"}),
    ])

    _emit_variants(items, "exec_python", "execute_python_code", [
        (["execute python code printing hello world", "run python script to print hello world"],
         {"code": "print('hello world')"}),
        (["run python script calculating factorial of 10", "execute python snippet for 10 factorial"],
         {"code": "import math; print(math.factorial(10))"}),
        (["execute python script sorting numbers [5,1,9,2]", "run python snippet sorting a sample list"],
         {"code": "print(sorted([5, 1, 9, 2]))"}),
        (["evaluate python dictionary comprehension snippet", "execute quick python one liner for squares"],
         {"code": "print({x: x*x for x in range(1, 6)})"}),
    ])

    _emit_variants(items, "exec_multi_code", "execute_code", [
        (["run javascript snippet logging 2 to power 10", "execute js code 2**10"],
         {"code": "console.log(2 ** 10)", "language": "javascript"}),
        (["execute powershell snippet getting system uptime", "run powershell script showing top processes"],
         {"code": "Get-Process | Select-Object -First 5", "language": "powershell"}),
        (["run bash script echoing workspace ready", "execute shell bash snippet echoing ready"],
         {"code": "echo 'workspace ready'", "language": "bash"}),
        (["execute batch script echoing build done", "run windows batch snippet checking environment"],
         {"code": "@echo build done", "language": "batch"}),
    ])

    _emit_variants(items, "coding_task_auto", "run_coding_task", [
        (["run autonomous coding task to write a CSV to JSON converter", "build and verify a CLI CSV to JSON converter"],
         {"query": "Write a CLI script to convert CSV files to JSON and test it"}),
        (["run coding task implementing rate limiter middleware in Python", "write and test token bucket rate limiter in Python"],
         {"query": "Implement a token bucket rate limiter in Python with tests"}),
        (["start coding task building FastAPI health check endpoint", "create and verify FastAPI health endpoint with tests"],
         {"query": "Create a FastAPI health check endpoint with unit tests"}),
        (["use coding agent to write binary search with edge tests", "write and verify binary search algorithm in Python"],
         {"query": "Implement binary search in Python with edge case tests"}),
    ])

    _emit_variants(items, "install_pkg", "install_package", [
        (["install fastapi via pip", "pip install fastapi"], {"package_name": "fastapi", "manager": "pip"}),
        (["install requests package with pip", "pip install requests"], {"package_name": "requests", "manager": "pip"}),
        (["install axios using npm", "npm install axios"], {"package_name": "axios", "manager": "npm"}),
        (["install tailwindcss package with npm", "npm install tailwindcss"], {"package_name": "tailwindcss", "manager": "npm"}),
        (["install playwright package via pip", "pip install playwright"], {"package_name": "playwright", "manager": "pip"}),
    ])

    _emit_variants(items, "terminal_cmd", "run_terminal_command", [
        (["run adb devices in terminal", "check connected adb devices via shell"], {"command": "adb devices"}),
        (["run ipconfig in powershell", "execute ipconfig command"], {"command": "ipconfig"}),
        (["check nvidia-smi in terminal", "run nvidia-smi to inspect GPU memory"], {"command": "nvidia-smi"}),
        (["run pip list in terminal", "check installed pip packages using command line"], {"command": "pip list"}),
        (["execute netstat -ano in terminal", "run powershell command checking active ports"], {"command": "netstat -ano"}),
    ])

    _emit_variants(items, "git_commit_msg", "git_commit", [
        (["commit all git changes with message fix vad threshold", "create git commit saying fix vad threshold"],
         {"message": "fix vad threshold"}),
        (["run git commit with message add memory tools", "commit repository edits labeled add memory tools"],
         {"message": "add memory tools"}),
        (["stage and commit changes with message update docs", "git commit message update docs"],
         {"message": "update docs"}),
        (["make git commit labeled refactor echo filter", "commit changes with message refactor echo filter"],
         {"message": "refactor echo filter"}),
    ])

    _emit_variants(items, "git_quick_act", "git_quick_action", [
        (["git pull latest upstream changes", "pull recent commits with git quick action"], {"action": "pull"}),
        (["push local git commits to origin", "git push all commits"], {"action": "push"}),
        (["sync git repository with remote", "run git sync workflow"], {"action": "sync"}),
        (["stash my current uncommitted git changes", "git stash changes"], {"action": "stash"}),
        (["pop the latest git stash", "restore stashed git edits"], {"action": "pop_stash"}),
    ])

    _emit_variants(items, "git_quick_c", "git_quick_commit", [
        (["quick commit changes saying fix typo", "git quick commit fix typo"], {"message": "fix typo"}),
        (["do a quick git commit with message update config", "git quick commit update config"], {"message": "update config"}),
        (["quick commit repository edits as wip build", "git quick commit wip build"], {"message": "wip build"}),
        (["quick commit git work saying cleanup tests", "git quick commit cleanup tests"], {"message": "cleanup tests"}),
    ])

    _emit_variants(items, "git_branch_list", "git_branch", [
        (["list git branches", "which git branch is checked out?", "show all local git branches", "check current git branch"], {}),
    ])
    _emit_variants(items, "git_diff_view", "git_diff", [
        (["show git diff", "inspect uncommitted git diff", "what code changed in git diff?", "view unstaged git changes"], {}),
    ])
    _emit_variants(items, "git_log_view", "git_log", [
        (["show git commit log", "list recent git commits", "check last 10 git commits", "view repository commit history"], {"limit": 10}),
    ])
    _emit_variants(items, "docker_ctl", "docker_action", [
        (["list docker containers", "run docker ps"], {"action": "ps"}),
        (["restart docker container redis", "reboot redis container in docker"], {"action": "restart", "container": "redis"}),
        (["check docker logs for backend", "show docker container logs backend"], {"action": "logs", "container": "backend"}),
        (["show docker container resource stats", "check docker stats"], {"action": "stats"}),
    ])

    # 3. Files, Folders & Downloads
    _emit_variants(items, "copy_dir", "copy_directory", [
        (["copy directory C:\\src\\demo to D:\\backup\\demo", "recursively copy folder C:\\src\\demo to D:\\backup\\demo"],
         {"source_path": "C:\\src\\demo", "destination_path": "D:\\backup\\demo"}),
        (["duplicate folder D:\\assets to E:\\archive\\assets", "copy entire folder D:\\assets to E:\\archive\\assets"],
         {"source_path": "D:\\assets", "destination_path": "E:\\archive\\assets"}),
        (["back up folder C:\\Users\\demo\\notes to D:\\notes_backup", "copy folder C:\\Users\\demo\\notes into D:\\notes_backup"],
         {"source_path": "C:\\Users\\demo\\notes", "destination_path": "D:\\notes_backup"}),
        (["copy project folder D:\\Projects\\v1 to D:\\Projects\\v2", "clone directory D:\\Projects\\v1 to D:\\Projects\\v2"],
         {"source_path": "D:\\Projects\\v1", "destination_path": "D:\\Projects\\v2"}),
    ])

    _emit_variants(items, "del_dir", "delete_directory", [
        (["confirm delete directory C:\\temp\\old_cache", "yes delete folder C:\\temp\\old_cache recursively"],
         {"path": "C:\\temp\\old_cache", "recursive": True, "confirmed": True}),
        (["proceed deleting directory D:\\scratch\\stale", "yes remove folder D:\\scratch\\stale"],
         {"path": "D:\\scratch\\stale", "recursive": True, "confirmed": True}),
        (["confirm removing directory C:\\Users\\demo\\tmp_logs", "yes delete directory C:\\Users\\demo\\tmp_logs"],
         {"path": "C:\\Users\\demo\\tmp_logs", "recursive": True, "confirmed": True}),
        (["yes permanently delete folder D:\\builds\\old_dist", "confirm delete D:\\builds\\old_dist directory"],
         {"path": "D:\\builds\\old_dist", "recursive": True, "confirmed": True}),
    ])

    _emit_variants(items, "write_file_disk", "write_file", [
        (["write 'hello friday' to C:\\temp\\hello.txt", "save text 'hello friday' into C:\\temp\\hello.txt"],
         {"path": "C:\\temp\\hello.txt", "content": "hello friday"}),
        (["create text file D:\\notes\\todo.txt with 'ship v11'", "write 'ship v11' to file D:\\notes\\todo.txt"],
         {"path": "D:\\notes\\todo.txt", "content": "ship v11"}),
        (["save configuration text 'port=9999' to C:\\temp\\env.txt", "write file C:\\temp\\env.txt containing 'port=9999'"],
         {"path": "C:\\temp\\env.txt", "content": "port=9999"}),
        (["write 'meeting at 3pm' to D:\\notes\\agenda.txt", "write D:\\notes\\agenda.txt with content 'meeting at 3pm'"],
         {"path": "D:\\notes\\agenda.txt", "content": "meeting at 3pm"}),
    ])

    _emit_variants(items, "get_file_meta", "get_file_info", [
        (["get file info for C:\\Users\\demo\\report.pdf", "check file size and timestamps of C:\\Users\\demo\\report.pdf"],
         {"path": "C:\\Users\\demo\\report.pdf"}),
        (["inspect file metadata for D:\\Friday\\logs\\friday.log", "show file info for D:\\Friday\\logs\\friday.log"],
         {"path": "D:\\Friday\\logs\\friday.log"}),
        (["check mime type and size of C:\\temp\\archive.zip", "get details on file C:\\temp\\archive.zip"],
         {"path": "C:\\temp\\archive.zip"}),
        (["how big is file D:\\video\\demo.mp4", "get file info D:\\video\\demo.mp4"],
         {"path": "D:\\video\\demo.mp4"}),
    ])

    _emit_variants(items, "list_dir_contents", "list_directory", [
        (["list files in C:\\Users\\demo\\Downloads", "show contents of Downloads folder C:\\Users\\demo\\Downloads"],
         {"path": "C:\\Users\\demo\\Downloads"}),
        (["list directory D:\\Projects", "what files and folders are in D:\\Projects?"],
         {"path": "D:\\Projects"}),
        (["show files inside C:\\Users\\demo\\Desktop", "list items in Desktop directory C:\\Users\\demo\\Desktop"],
         {"path": "C:\\Users\\demo\\Desktop"}),
        (["list current directory contents", "show files in current folder"], {}),
    ])

    _emit_variants(items, "dl_file_url", "download_file", [
        (["download file from https://example.com/archive.zip", "fetch and save file https://example.com/archive.zip"],
         {"url": "https://example.com/archive.zip"}),
        (["download installer from https://example.com/setup.exe to Downloads", "save https://example.com/setup.exe locally"],
         {"url": "https://example.com/setup.exe"}),
        (["download json config from https://api.example.com/schema.json", "download file url https://api.example.com/schema.json"],
         {"url": "https://api.example.com/schema.json"}),
        (["download dataset csv from https://example.com/data.csv", "fetch https://example.com/data.csv into downloads"],
         {"url": "https://example.com/data.csv"}),
    ])

    _emit_variants(items, "dl_from_query", "download_from_query", [
        (["search and download pdf about transformer attention mechanism", "find and download PDF paper on attention mechanism"],
         {"query": "transformer attention mechanism", "file_ext": "pdf", "auto_download": True}),
        (["search and download pptx slides for kubernetes architecture", "download presentation pptx about kubernetes architecture"],
         {"query": "kubernetes architecture", "file_ext": "pptx", "auto_download": True}),
        (["find and download xlsx spreadsheet for budget template", "download excel sheet budget template from web"],
         {"query": "budget template", "file_ext": "xlsx", "auto_download": True}),
        (["find downloadable pdf manual for git branching", "download pdf guide on git branching"],
         {"query": "git branching manual", "file_ext": "pdf", "auto_download": True}),
    ])

    _emit_variants(items, "dl_from_cache", "download_from_cache", [
        (["download the first search candidate", "download result 1 from cache"], {"index": "1"}),
        (["download candidate 2 from search results", "download second file from cache"], {"index": "2"}),
        (["download candidate 3 from last file search", "fetch third cached download result"], {"index": "3"}),
        (["grab result 4 from download cache", "download index 4 from cache"], {"index": "4"}),
    ])

    _emit_variants(items, "open_file_app", "open_file_with_app", [
        (["open C:\\docs\\notes.txt in Notepad", "open C:\\docs\\notes.txt using notepad"],
         {"file_path": "C:\\docs\\notes.txt", "app_name_or_path": "notepad"}),
        (["open D:\\work\\budget.xlsx in Excel", "open spreadsheet D:\\work\\budget.xlsx with excel"],
         {"file_path": "D:\\work\\budget.xlsx", "app_name_or_path": "excel"}),
        (["open C:\\Projects\\main.py with VS Code", "open file C:\\Projects\\main.py using code"],
         {"file_path": "C:\\Projects\\main.py", "app_name_or_path": "code"}),
        (["open D:\\docs\\proposal.docx with Microsoft Word", "open D:\\docs\\proposal.docx in winword"],
         {"file_path": "D:\\docs\\proposal.docx", "app_name_or_path": "winword"}),
    ])

    # 4. Documents, Charts, Second Brain & Workspaces
    _emit_variants(items, "create_pdf", "create_pdf_document", [
        (["create PDF report titled Architecture Notes about microservices", "generate a PDF document named Architecture Notes"],
         {"title": "Architecture Notes", "content_markdown": "# Architecture Notes\nService boundaries and observability."}),
        (["make a PDF report called Sprint Summary covering bug fixes", "export a formatted PDF document titled Sprint Summary"],
         {"title": "Sprint Summary", "content_markdown": "# Sprint Summary\nCompleted voice echo and memory fixes."}),
        (["create PDF study guide on Python Asyncio", "generate PDF document titled Python Asyncio Guide"],
         {"title": "Python Asyncio Guide", "content_markdown": "# Python Asyncio\nEvent loops, tasks, and queues."}),
        (["build a PDF document titled Weekly Progress with milestone bullets", "create a PDF report called Weekly Progress"],
         {"title": "Weekly Progress", "content_markdown": "# Weekly Progress\n- Voice VAD\n- Memory Recall"}),
    ])

    _emit_variants(items, "draft_paste", "draft_and_paste_document", [
        (["draft a thank you note for the demo and paste it", "write and paste a polite demo follow up"],
         {"content": "Thank you for joining the demo today. Let us know any feedback!"}),
        (["draft a bug report summary and paste it into the active window", "draft and paste short bug triage notes"],
         {"content": "Issue reproduced on Windows 11, patch verified with regression suite."}),
        (["draft a standup status update and paste it", "write and paste my daily standup note"],
         {"content": "Yesterday: fixed STT echo gate. Today: building v11 dataset."}),
        (["draft a quick apology for missing the call and paste it", "write and paste short meeting reschedule note"],
         {"content": "Apologies for missing our call earlier. Can we reconnect tomorrow?"}),
    ])

    _emit_variants(items, "gen_chart", "generate_data_chart", [
        (["generate a bar chart of Q1 Q2 Q3 revenue", "plot bar chart titled Quarterly Revenue"],
         {"chart_type": "bar", "title": "Quarterly Revenue", "data": {"Q1": 120, "Q2": 155, "Q3": 190}, "theme": "dark"}),
        (["create a line chart showing latency trend v8 to v11", "plot line graph of model latency"],
         {"chart_type": "line", "title": "Model Latency", "data": {"v8": 340, "v9": 280, "v10": 210, "v11": 175}, "theme": "dark"}),
        (["generate a pie chart of memory usage by component", "plot pie chart for resource usage"],
         {"chart_type": "pie", "title": "Memory Split", "data": {"Voice": 30, "LLM": 45, "UI": 25}, "theme": "dark"}),
        (["make a donut chart of browser share", "plot donut chart titled Browser Share"],
         {"chart_type": "donut", "title": "Browser Share", "data": {"Brave": 55, "Chrome": 30, "Edge": 15}, "theme": "dark"}),
    ])

    _emit_variants(items, "read_docx", "read_docx_document", [
        (["read Word file C:\\Users\\demo\\contract.docx", "extract text from C:\\Users\\demo\\contract.docx"],
         {"file_path": "C:\\Users\\demo\\contract.docx"}),
        (["read docx document D:\\Reports\\annual.docx", "parse paragraphs from D:\\Reports\\annual.docx"],
         {"file_path": "D:\\Reports\\annual.docx"}),
        (["open and extract headings from C:\\docs\\spec.docx", "read Word document C:\\docs\\spec.docx"],
         {"file_path": "C:\\docs\\spec.docx"}),
        (["read Microsoft Word file D:\\notes\\brief.docx", "extract tables from D:\\notes\\brief.docx"],
         {"file_path": "D:\\notes\\brief.docx"}),
    ])

    _emit_variants(items, "sb_config", "configure_second_brain", [
        (["connect second brain vault at D:\\SecondBrain", "set second brain folder to D:\\SecondBrain"],
         {"folder_path": "D:\\SecondBrain", "create_structure": True}),
        (["configure obsidian second brain at C:\\Users\\demo\\Vault", "link second brain directory C:\\Users\\demo\\Vault"],
         {"folder_path": "C:\\Users\\demo\\Vault", "create_structure": True}),
        (["initialize second brain markdown vault in D:\\Notes\\Brain", "configure second brain folder D:\\Notes\\Brain"],
         {"folder_path": "D:\\Notes\\Brain", "create_structure": True}),
        (["point friday second brain to E:\\KnowledgeBase", "attach second brain folder E:\\KnowledgeBase"],
         {"folder_path": "E:\\KnowledgeBase", "create_structure": False}),
    ])

    _emit_variants(items, "sb_write", "write_second_brain", [
        (["append 'Tested Kokoro voice latency' to second brain note projects/friday.md", "write 'Tested Kokoro voice latency' in second brain projects/friday.md"],
         {"relative_path": "projects/friday.md", "content": "Tested Kokoro voice latency.", "append": True}),
        (["save research summary to second brain file _research/vad.md", "write second brain note _research/vad.md with VAD tuning details"],
         {"relative_path": "_research/vad.md", "content": "# VAD Tuning\nAwake pause threshold 720ms.", "append": False}),
        (["write note in second brain _context/infra.md saying Staging uses port 8443", "save staging port note to second brain _context/infra.md"],
         {"relative_path": "_context/infra.md", "content": "Staging uses port 8443.", "append": True}),
        (["update second brain daily/tasks.md adding Verify build", "append Verify build to second brain note daily/tasks.md"],
         {"relative_path": "daily/tasks.md", "content": "- Verify build", "append": True}),
    ])

    _emit_variants(items, "sb_read", "read_second_brain", [
        (["read second brain note _context/index.md", "open second brain file _context/index.md"],
         {"relative_path": "_context/index.md"}),
        (["read note projects/friday.md from second brain", "show contents of second brain projects/friday.md"],
         {"relative_path": "projects/friday.md"}),
        (["read _research/architecture.md from my second brain vault", "open second brain note _research/architecture.md"],
         {"relative_path": "_research/architecture.md"}),
        (["read second brain markdown file daily/standup.md", "display second brain note daily/standup.md"],
         {"relative_path": "daily/standup.md"}),
    ])

    _emit_variants(items, "sb_search", "search_second_brain", [
        (["search second brain for deployment checklist", "find deployment checklist in my second brain notes"],
         {"query": "deployment checklist"}),
        (["look up voice latency notes in second brain", "search second brain notes about voice latency"],
         {"query": "voice latency"}),
        (["search my second brain vault for sqlite WAL", "find sqlite WAL references in second brain"],
         {"query": "sqlite WAL"}),
        (["search second brain for onboarding guide", "look for onboarding guide in second brain markdown vault"],
         {"query": "onboarding guide"}),
    ])

    _emit_variants(items, "ws_create", "create_project_workspace", [
        (["create project workspace named telemetry-ui in vscode", "initialize workspace telemetry-ui in VS Code"],
         {"project_name": "telemetry-ui", "editor": "code", "init_git": True}),
        (["create a new workspace called audio-dsp in cursor", "make project workspace audio-dsp with cursor"],
         {"project_name": "audio-dsp", "editor": "cursor", "init_git": True}),
        (["create workspace billing-api", "set up new project workspace billing-api"],
         {"project_name": "billing-api", "init_git": True}),
        (["initialize new workstation workspace called model-eval", "create project workspace model-eval"],
         {"project_name": "model-eval", "init_git": True}),
    ])

    _emit_variants(items, "ws_open", "open_project_workspace", [
        (["open project workspace friday in vscode", "load workspace friday in code"],
         {"project_name": "friday", "editor": "code"}),
        (["switch to project workspace desktop-llm in cursor", "open desktop-llm workspace in cursor"],
         {"project_name": "desktop-llm", "editor": "cursor"}),
        (["open my portfolio project workspace", "launch workspace portfolio"],
         {"project_name": "portfolio"}),
        (["load project workspace voice-engine", "open project workspace voice-engine"],
         {"project_name": "voice-engine"}),
    ])

    # 5. Web Search, Deep Research, Crawling & Browser Automation
    _emit_variants(items, "crawl_url", "crawl_webpage", [
        (["crawl webpage https://docs.python.org/3/", "crawl https://docs.python.org/3/ and extract markdown"],
         {"url": "https://docs.python.org/3/"}),
        (["crawl https://fastapi.tiangolo.com/", "scrape markdown content from https://fastapi.tiangolo.com/"],
         {"url": "https://fastapi.tiangolo.com/"}),
        (["crawl page https://lancedb.github.io/lancedb/", "crawl https://lancedb.github.io/lancedb/ to clean markdown"],
         {"url": "https://lancedb.github.io/lancedb/"}),
        (["crawl website https://ollama.com/library", "extract structured markdown from https://ollama.com/library"],
         {"url": "https://ollama.com/library"}),
    ])

    _emit_variants(items, "extract_article", "extract_clean_article", [
        (["extract clean article text from https://arxiv.org/abs/1706.03762", "get main article body from https://arxiv.org/abs/1706.03762"],
         {"url": "https://arxiv.org/abs/1706.03762"}),
        (["strip ads and extract article from https://simonwillison.net/", "read clean article from https://simonwillison.net/"],
         {"url": "https://simonwillison.net/"}),
        (["extract article body from https://realpython.com/async-io-python/", "clean extract text from https://realpython.com/async-io-python/"],
         {"url": "https://realpython.com/async-io-python/"}),
        (["pull clean text from webpage https://docs.pydantic.dev/", "extract clean article from https://docs.pydantic.dev/"],
         {"url": "https://docs.pydantic.dev/"}),
    ])

    _emit_variants(items, "web_file_search", "file_search", [
        (["search the web for pdf papers about LoRA fine tuning", "find downloadable pdf about LoRA fine tuning"],
         {"query": "LoRA fine tuning", "file_ext": "pdf"}),
        (["search web for pptx presentations on distributed systems", "find pptx slides on distributed systems online"],
         {"query": "distributed systems", "file_ext": "pptx"}),
        (["search online for xlsx financial model template", "find downloadable excel xlsx financial model"],
         {"query": "financial model template", "file_ext": "xlsx"}),
        (["search the web for pdf manual of Git internals", "find Git internals pdf on web"],
         {"query": "Git internals manual", "file_ext": "pdf"}),
    ])

    _emit_variants(items, "web_img_search", "image_search", [
        (["search images of aurora borealis", "find web photos of aurora borealis"], {"query": "aurora borealis"}),
        (["search web images for cyberpunk terminal UI", "look up images of cyberpunk terminal UI"], {"query": "cyberpunk terminal UI"}),
        (["search pictures of Mount Fuji at sunrise", "find images of Mount Fuji sunrise"], {"query": "Mount Fuji sunrise"}),
        (["find web images for REST API sequence diagram", "image search REST API sequence diagram"], {"query": "REST API sequence diagram"}),
    ])

    _emit_variants(items, "web_search", "search_web", [
        (["search web for Python 3.13 release notes", "look up Python 3.13 release notes online"], {"query": "Python 3.13 release notes"}),
        (["search the web for Bengaluru traffic update", "check latest web results for Bengaluru traffic"], {"query": "Bengaluru traffic update"}),
        (["web search Playwright Python locator best practices", "search online for Playwright Python locators"], {"query": "Playwright Python locator best practices"}),
        (["search the internet for Qwen2.5 0.5B benchmark scores", "look up Qwen2.5 0.5B benchmarks on web"], {"query": "Qwen2.5 0.5B benchmark scores"}),
    ])

    _emit_variants(items, "open_web_res", "open_search_result", [
        (["open the first web search result", "open search result 1"], {"result_ref": "1"}),
        (["open search result 2", "visit the second search result"], {"result_ref": "2"}),
        (["open the third link from last web search", "open search result 3"], {"result_ref": "3"}),
        (["open result 4 from the web search", "visit search result 4"], {"result_ref": "4"}),
    ])

    _emit_variants(items, "deep_research", "conduct_deep_research", [
        (["conduct deep research on WebGPU browser inference", "do deep research about WebGPU browser inference and save PDF"],
         {"topic": "WebGPU browser inference", "depth": "comprehensive", "generate_pdf": True}),
        (["run exhaustive research on solid state battery tech", "deep research solid state batteries with charts"],
         {"topic": "solid state battery tech", "depth": "exhaustive", "generate_pdf": True, "generate_charts": True}),
        (["conduct deep research on Rust vs Go microservices", "research Rust vs Go microservices deeply"],
         {"topic": "Rust vs Go microservices", "depth": "comprehensive"}),
        (["research history of SpaceX Starship in depth and make PDF", "conduct deep research on SpaceX Starship"],
         {"topic": "SpaceX Starship development", "depth": "comprehensive", "generate_pdf": True}),
    ])

    _emit_variants(items, "browser_auto_task", "browse_interactive_task", [
        (["use browser agent to find top trending repositories on github", "autonomously browse github.com/trending and summarize top repos"],
         {"task_prompt": "Find top trending repositories and summarize them", "start_url": "https://github.com/trending"}),
        (["run interactive browser task checking Hacker News front page", "browse Hacker News interactively and get top 5 headlines"],
         {"task_prompt": "Extract top 5 story headlines", "start_url": "https://news.ycombinator.com"}),
        (["autonomously browse ollama.com and list Qwen model sizes", "interactive browser mission to check Qwen sizes on ollama.com"],
         {"task_prompt": "List available Qwen model sizes", "start_url": "https://ollama.com"}),
        (["browse documentation on fastapi.tiangolo.com for WebSockets", "interactive browser lookup for FastAPI WebSockets"],
         {"task_prompt": "Find WebSocket guide summary", "start_url": "https://fastapi.tiangolo.com"}),
    ])

    _emit_variants(items, "browser_typing", "browser_type", [
        (["type 'fastapi' into browser search box element 3", "type 'fastapi' into webpage element 3 and press enter"],
         {"target": 3, "text": "fastapi", "press_enter": True}),
        (["fill selector #email with 'user@test.com' in browser", "type 'user@test.com' into #email in active browser"],
         {"target": "#email", "text": "user@test.com", "press_enter": False}),
        (["enter 'qwen2.5' inside browser element 8", "type 'qwen2.5' in browser input 8"],
         {"target": 8, "text": "qwen2.5", "press_enter": True}),
        (["type 'bengaluru weather' into browser input[name=q]", "fill web search input[name=q] with 'bengaluru weather'"],
         {"target": "input[name=q]", "text": "bengaluru weather", "press_enter": True}),
    ])

    _emit_variants(items, "browser_keys", "browser_press_key", [
        (["press Enter inside the active webpage", "send Enter key to browser page"], {"key": "Enter"}),
        (["press Escape in the browser page", "send Escape key to active webpage"], {"key": "Escape"}),
        (["hit Tab key inside browser", "send Tab to active webpage"], {"key": "Tab"}),
        (["press ArrowDown inside webpage", "send ArrowDown key to browser"], {"key": "ArrowDown"}),
    ])

    _emit_variants(items, "browser_click_el", "browser_click", [
        (["click browser element 5", "click ID 5 in active browser"], {"target": 5}),
        (["click link selector a.next-page in browser", "click CSS selector a.next-page inside browser"], {"target": "a.next-page"}),
        (["click button #submit-order on webpage", "click element #submit-order on browser page"], {"target": "#submit-order"}),
    ])

    _emit_variants(items, "browser_nav_url", "browser_navigate", [
        (["navigate browser to https://github.com/trending", "open https://github.com/trending in playwright browser"],
         {"url": "https://github.com/trending"}),
        (["navigate to https://arxiv.org", "open https://arxiv.org in active browser"],
         {"url": "https://arxiv.org"}),
        (["browse URL https://localhost:9999", "navigate browser to http://localhost:9999"],
         {"url": "http://localhost:9999"}),
    ])

    _emit_variants(items, "close_tab_named", "close_browser_tab", [
        (["close the youtube tab", "close youtube browser tab"], {"title_or_url": "youtube"}),
        (["close the reddit tab", "shut down the reddit tab"], {"title_or_url": "reddit"}),
        (["close my github tab", "close the github browser tab"], {"title_or_url": "github"}),
        (["close the stackoverflow tab", "shut stackoverflow browser tab"], {"title_or_url": "stackoverflow"}),
    ])

    # 6. Media, Integrations, Scheduler, Calendar, Contacts, Email & Productivity
    _emit_variants(items, "media_meta", "get_media_metadata", [
        (["get metadata for video C:\\Videos\\clip.mp4", "inspect resolution and codec of C:\\Videos\\clip.mp4"],
         {"file_path": "C:\\Videos\\clip.mp4"}),
        (["check dimensions of image C:\\Images\\hero.png", "get media metadata for C:\\Images\\hero.png"],
         {"file_path": "C:\\Images\\hero.png"}),
        (["inspect duration and audio specs of D:\\audio\\voice.wav", "show media info for D:\\audio\\voice.wav"],
         {"file_path": "D:\\audio\\voice.wav"}),
        (["get image metadata for D:\\Screenshots\\screen1.jpg", "check exif metadata of D:\\Screenshots\\screen1.jpg"],
         {"file_path": "D:\\Screenshots\\screen1.jpg"}),
    ])

    _emit_variants(items, "proc_image", "process_image", [
        (["resize C:\\img\\banner.png to 1280 by 720", "scale image C:\\img\\banner.png to 1280x720"],
         {"input_path": "C:\\img\\banner.png", "operation": "resize", "width": 1280, "height": 720}),
        (["convert C:\\img\\photo.png to webp", "convert image C:\\img\\photo.png to output C:\\img\\photo.webp"],
         {"input_path": "C:\\img\\photo.png", "output_path": "C:\\img\\photo.webp", "operation": "convert"}),
        (["rotate image C:\\img\\scan.jpg by 90 degrees", "rotate C:\\img\\scan.jpg"],
         {"input_path": "C:\\img\\scan.jpg", "operation": "rotate"}),
        (["crop image D:\\pics\\avatar.png to 512x512", "crop D:\\pics\\avatar.png to square 512"],
         {"input_path": "D:\\pics\\avatar.png", "operation": "crop", "width": 512, "height": 512}),
    ])

    _emit_variants(items, "record_screen_mp4", "record_screen", [
        (["record desktop screen for 15 seconds", "capture 15 second MP4 screen recording"], {"duration_seconds": 15}),
        (["record my screen for 30 seconds at 30 fps", "save a 30 second screen recording video"], {"duration_seconds": 30, "fps": 30}),
        (["record screen video for 60 seconds", "capture a 1 minute MP4 screen capture"], {"duration_seconds": 60}),
        (["record desktop activity for 10 seconds to C:\\temp\\clip.mp4", "save 10s screen video to C:\\temp\\clip.mp4"],
         {"duration_seconds": 10, "output_path": "C:\\temp\\clip.mp4"}),
    ])

    _emit_variants(items, "spot_search_q", "spotify_search", [
        (["search spotify for Starboy by The Weeknd", "find Starboy on spotify"], {"query": "Starboy The Weeknd"}),
        (["search spotify for Instrumental Focus playlist", "look up Instrumental Focus in spotify"], {"query": "Instrumental Focus"}),
        (["find Linkin Park on spotify", "search spotify for Linkin Park songs"], {"query": "Linkin Park"}),
        (["search spotify for Ambient Synthwave", "look up Ambient Synthwave on spotify"], {"query": "Ambient Synthwave"}),
    ])

    _emit_variants(items, "steam_ctl", "steam_action", [
        (["open Steam and launch Dota 2", "launch Dota 2 on Steam"], {"action": "launch", "game": "Dota 2"}),
        (["launch Hollow Knight via Steam", "play Hollow Knight in Steam"], {"action": "launch", "game": "Hollow Knight"}),
        (["open Steam client", "launch Steam"], {"action": "open"}),
        (["search Steam store for Portal 2", "find Portal 2 on Steam"], {"action": "search", "game": "Portal 2"}),
    ])

    _emit_variants(items, "notion_task", "notion_create_task", [
        (["create high priority Notion task 'Finalize v11 blend'", "add high priority task 'Finalize v11 blend' to Notion"],
         {"title": "Finalize v11 blend", "priority": "high"}),
        (["create Notion task 'Fix TTS pause' with medium priority", "add Notion todo 'Fix TTS pause'"],
         {"title": "Fix TTS pause", "priority": "medium"}),
        (["add task 'Clean test artifacts' to Notion", "create low priority Notion task 'Clean test artifacts'"],
         {"title": "Clean test artifacts", "priority": "low"}),
        (["create Notion backlog task 'Benchmark Qwen3'", "add Notion task 'Benchmark Qwen3'"],
         {"title": "Benchmark Qwen3"}),
    ])

    _emit_variants(items, "slack_msg", "slack_dm", [
        (["send Slack DM to engineering saying 'Build passed'", "message engineering on Slack: Build passed"],
         {"recipient": "engineering", "text": "Build passed"}),
        (["DM Alex on Slack saying 'Reviewing your PR now'", "send direct message to Alex on Slack: Reviewing your PR now"],
         {"recipient": "Alex", "text": "Reviewing your PR now"}),
        (["message #deployments on Slack saying 'Deploying v2.1'", "send Slack message to #deployments: Deploying v2.1"],
         {"recipient": "#deployments", "text": "Deploying v2.1"}),
        (["send Slack DM to Maya saying 'Sync at 4 PM?'", "message Maya on Slack about sync at 4 PM"],
         {"recipient": "Maya", "text": "Sync at 4 PM?"}),
    ])

    _emit_variants(items, "hue_ctl", "hue_lights", [
        (["turn on desk hue lights", "switch on desk Philips Hue light"], {"room": "desk", "state": "on"}),
        (["turn off living room hue lights", "switch off Hue lights in living room"], {"room": "living room", "state": "off"}),
        (["set bedroom Philips Hue lights to warm blue", "change bedroom Hue lights color to blue"],
         {"room": "bedroom", "state": "on", "color": "blue"}),
        (["turn office hue lights soft white", "turn on office Philips Hue soft white"],
         {"room": "office", "state": "on", "color": "soft white"}),
    ])

    # Scheduler / Calendar / Contacts / Email / Notes
    _emit_variants(items, "cancel_rec", "cancel_recurring_task", [
        (["cancel recurring task morning_review", "stop recurring job morning_review"], {"target": "morning_review"}),
        (["cancel the hydration recurring reminder", "delete recurring task hydration"], {"target": "hydration"}),
        (["cancel recurring task eod_push", "remove recurring reminder eod_push"], {"target": "eod_push"}),
        (["cancel all recurring tasks", "stop every recurring scheduled task"], {"target": "all"}),
    ])

    _emit_variants(items, "cancel_rem", "cancel_reminder", [
        (["cancel active reminder", "cancel the reminder now"], {}),
        (["cancel reminder for dentist", "delete dentist reminder"], {"target": "dentist"}),
        (["cancel reminder for medicine", "remove take medicine reminder"], {"target": "medicine"}),
        (["cancel reminder job rem_102", "delete reminder ID rem_102"], {"job_id": "rem_102"}),
    ])

    _emit_variants(items, "sched_rec", "schedule_recurring_task", [
        (["schedule recurring reminder every day at 8am to check inbox", "remind me daily at 8am to check inbox"],
         {"schedule": "every day at 8am", "message": "Check inbox", "label": "check_inbox"}),
        (["create recurring task every 45 minutes to stand up", "set recurring task every 45 minutes saying Stand up and stretch"],
         {"schedule": "every 45 minutes", "message": "Stand up and stretch", "label": "posture_break"}),
        (["schedule weekly task every Friday at 5pm to back up code", "set recurring reminder every Friday 5pm for code backup"],
         {"schedule": "every Friday at 5pm", "message": "Back up code", "label": "weekly_backup"}),
    ])

    _emit_variants(items, "cal_ics", "export_calendar_ics", [
        (["export calendar events to ics", "save my calendar to iCalendar .ics file"], {}),
        (["export event Sprint Review as an ics file", "export Sprint Review calendar event to ics"],
         {"event_id": "Sprint Review"}),
        (["export calendar event evt_22 to D:\\calendar.ics", "save event evt_22 as D:\\calendar.ics"],
         {"event_id": "evt_22", "output_path": "D:\\calendar.ics"}),
    ])

    _emit_variants(items, "cal_get", "get_calendar_event", [
        (["show details for calendar event Sprint Planning", "get calendar event Sprint Planning"], {"event_id": "Sprint Planning"}),
        (["what are the details for Dentist appointment on calendar?", "check calendar event Dentist"], {"event_id": "Dentist"}),
        (["inspect calendar event evt_105", "get full calendar details for evt_105"], {"event_id": "evt_105"}),
        (["look up calendar event Launch Review", "get details of Launch Review event"], {"event_id": "Launch Review"}),
    ])

    _emit_variants(items, "contact_get", "get_contact", [
        (["get contact details for Arnab", "show Arnab's phone and email from contacts"], {"name_or_id": "Arnab"}),
        (["look up Darjeeting in contacts", "get full info for contact Darjeeting"], {"name_or_id": "Darjeeting"}),
        (["show contact card for Priya", "get Priya's contact details"], {"name_or_id": "Priya"}),
        (["get contact details for Mom", "look up Mom's contact information"], {"name_or_id": "Mom"}),
    ])

    _emit_variants(items, "email_get", "get_email_details", [
        (["read full details for email 101", "show full body of email ID 101"], {"email_id": "101"}),
        (["get email details and attachments for msg_55", "inspect email msg_55"], {"email_id": "msg_55"}),
        (["open email invoice_march from inbox", "read email invoice_march details"], {"email_id": "invoice_march", "folder": "inbox"}),
        (["check attachments and text of email thread_12", "get details for email thread_12"], {"email_id": "thread_12"}),
    ])

    _emit_variants(items, "notes_search", "search_notes", [
        (["search notes for postgres password hint", "find postgres in my saved notes"], {"query": "postgres"}),
        (["search quick notes for grocery items", "look up grocery in saved notes"], {"query": "grocery"}),
        (["find notes mentioning docker compose", "search notes for docker compose"], {"query": "docker compose"}),
        (["search my notes for interview questions", "check notes about interview questions"], {"query": "interview questions"}),
    ])

    # 7. Workspace Profiles, Settings, Window/Mouse Geometry & Overlay Extras
    _emit_variants(items, "ws_prof_del", "delete_workspace_profile", [
        (["delete workspace profile gaming", "remove saved layout profile gaming"], {"profile_name": "gaming"}),
        (["delete saved workspace layout coding_old", "remove workspace profile coding_old"], {"profile_name": "coding_old"}),
        (["erase custom workspace profile study", "delete workspace profile study"], {"profile_name": "study"}),
        (["remove layout profile presentation", "delete workspace profile presentation"], {"profile_name": "presentation"}),
    ])

    _emit_variants(items, "ws_prof_list", "list_workspace_profiles", [
        (["list workspace profiles", "show my saved desktop layout profiles", "what workspace layouts do I have saved?"], {}),
    ])

    _emit_variants(items, "win_move_px", "move_window", [
        (["move notepad window to coordinates x=100 y=200", "place notepad at (100, 200)"], {"title_keyword": "notepad", "x": 100, "y": 200}),
        (["move chrome window to x=0 y=0", "reposition chrome to pixel 0, 0"], {"title_keyword": "chrome", "x": 0, "y": 0}),
        (["move calculator window to x=500 y=300", "position calc window at 500, 300"], {"title_keyword": "calc", "x": 500, "y": 300}),
    ])

    _emit_variants(items, "win_resize", "resize_window", [
        (["resize notepad to 900x700", "set notepad window width 900 height 700"], {"title_keyword": "notepad", "width": 900, "height": 700}),
        (["resize chrome window to 1280 by 800", "change chrome window size to 1280x800"], {"title_keyword": "chrome", "width": 1280, "height": 800}),
        (["resize vscode to 1600 by 900", "set code window dimensions 1600x900"], {"title_keyword": "code", "width": 1600, "height": 900}),
    ])

    _emit_variants(items, "mouse_move_xy", "move_mouse", [
        (["move mouse pointer to 500 500", "move cursor to x=500 y=500"], {"x": 500, "y": 500}),
        (["move mouse cursor to 1200, 200", "position mouse at (1200, 200)"], {"x": 1200, "y": 200}),
        (["move cursor to top left 20 20", "move mouse to x=20 y=20"], {"x": 20, "y": 20}),
    ])

    _emit_variants(items, "mouse_drag_xy", "drag_mouse", [
        (["drag mouse from 200 200 to 600 200", "mouse drag from (200, 200) to (600, 200)"],
         {"start_x": 200, "start_y": 200, "end_x": 600, "end_y": 200}),
        (["drag slider from 400 500 to 700 500", "drag cursor 400,500 to 700,500"],
         {"start_x": 400, "start_y": 500, "end_x": 700, "end_y": 500}),
        (["drag and drop from 150 300 to 800 600", "mouse drag 150,300 to 800,600"],
         {"start_x": 150, "start_y": 300, "end_x": 800, "end_y": 600}),
    ])

    _emit_variants(items, "norm_coord", "normalize_screen_coordinates", [
        (["normalize coordinates 0.5, 0.5 on primary monitor", "convert relative coordinates 0.5 0.5 for monitor 0"],
         {"x": 0.5, "y": 0.5, "monitor_index": 0}),
        (["normalize screen coords 50, 50 on monitor 1", "convert 50% 50% coordinates to pixels on monitor 1"],
         {"x": 50, "y": 50, "monitor_index": 1}),
        (["normalize coordinates 0.25, 0.8 on screen 0", "get pixel coordinates for 0.25 0.8 on display 0"],
         {"x": 0.25, "y": 0.8, "monitor_index": 0}),
    ])

    _emit_variants(items, "clip_paste_hist", "paste_from_clipboard_history", [
        (["paste latest item from clipboard history", "paste clipboard history index 0"],
         {"index": 0, "paste_to_active_window": True}),
        (["paste the second item from clipboard history", "paste clipboard history item 1"],
         {"index": 1, "paste_to_active_window": True}),
        (["find 'Bearer' in clipboard history and paste it", "paste clipboard entry matching Bearer"],
         {"search_query": "Bearer", "paste_to_active_window": True}),
        (["paste the URL entry from my clipboard history", "search clipboard history for https and paste it"],
         {"search_query": "https", "paste_to_active_window": True}),
    ])

    _emit_variants(items, "vision_region_rect", "analyze_screen_region", [
        (["inspect screen region 0, 0 width 600 height 400", "analyze screen area x=0 y=0 w=600 h=400"],
         {"x": 0, "y": 0, "width": 600, "height": 400, "prompt": "Describe this region"}),
        (["analyze screen region 900 100 size 800x600 for error dialogs", "read text in rectangle 900,100 800x600"],
         {"x": 900, "y": 100, "width": 800, "height": 600, "prompt": "Check for error dialogs"}),
        (["inspect bottom bar region x=0 y=1000 w=1920 h=80", "analyze screen region at y=1000 height 80"],
         {"x": 0, "y": 1000, "width": 1920, "height": 80, "prompt": "Inspect taskbar items"}),
    ])

    _emit_variants(items, "overlay_hl_region", "highlight_screen_region", [
        (["highlight screen area 300 200 with a ring", "draw ring around x=300 y=200"],
         {"x": 300, "y": 200, "width": 180, "height": 100, "style": "ring"}),
        (["draw a highlight box at x=800 y=450 labeled Settings", "put glowing box at 800, 450 for Settings"],
         {"x": 800, "y": 450, "width": 200, "height": 120, "label": "Settings", "style": "box"}),
        (["point an overlay arrow at 1500, 80", "highlight coordinates 1500, 80 with arrow"],
         {"x": 1500, "y": 80, "style": "arrow"}),
    ])

    _emit_variants(items, "uia_guide_copilot", "guide_user_step", [
        (["guide me visually: highlight Save button saying Click Save to keep edits", "copilot point to Save button with instruction Click Save"],
         {"instruction": "Click Save to keep edits", "element_name": "Save"}),
        (["show co-pilot arrow on Settings saying Open Settings", "guide user step to click Settings"],
         {"instruction": "Click Settings to adjust audio", "element_name": "Settings"}),
        (["visually guide me to click Run Tests", "point at Run Tests and guide me"],
         {"instruction": "Click Run Tests to verify build", "element_name": "Run Tests"}),
    ])

    _emit_variants(items, "rules_list", "list_learned_rules", [
        (["list all learned rules", "show active behavioral rules", "what rules have you learned from me?",
          "display saved user preference rules", "check learned assistant rules"], {}),
    ])

    _emit_variants(items, "rules_remove", "remove_learned_rule", [
        (["remove learned rule always open links in Brave", "delete rule 'always open links in Brave'"],
         {"rule_id_or_text": "always open links in Brave"}),
        (["remove behavioral rule about dark charts", "forget learned rule dark theme charts"],
         {"rule_id_or_text": "always use dark theme when generating charts"}),
        (["delete learned rule id rule_101", "remove learned rule rule_101"],
         {"rule_id_or_text": "rule_101"}),
    ])

    # 8. Tail Boosts so ALL remaining active tools exceed 25+ examples cleanly
    _emit_variants(items, "rules_add_boost", "add_learned_rule", [
        (["always respond concisely without rambling", "save rule: always keep voice replies crisp"],
         {"rule": "Always respond concisely without rambling", "category": "style"}),
        (["never close Chrome without saving tabs first", "add behavioral rule: never force-close Chrome cleanly"],
         {"rule": "Never force-close Chrome without checking tabs", "category": "browser"}),
        (["always format summaries using markdown bullet points", "remember this preference rule: use bullet points"],
         {"rule": "Always format summaries using markdown bullet points", "category": "style"}),
        (["always confirm before deleting production backups", "learn rule: always ask confirmation before deleting backups"],
         {"rule": "Always confirm before deleting production backups", "category": "files"}),
    ])

    _emit_variants(items, "browser_pdf_boost", "browser_save_pdf", [
        (["print open browser tab to PDF", "save browser webpage as PDF in downloads", "export webpage PDF snapshot"], {}),
        (["save this browser page as docs.pdf", "export current webpage to downloads/docs.pdf"], {"save_path": "downloads/docs.pdf"}),
    ])
    _emit_variants(items, "browser_shot_boost", "browser_screenshot", [
        (["capture full page screenshot in playwright", "take full browser page screenshot"], {"full_page": True}),
        (["screenshot active browser viewport", "capture current browser view to image", "grab browser tab screenshot"], {}),
    ])
    _emit_variants(items, "browser_wait_boost", "browser_wait_media", [
        (["wait until active browser audio plays", "verify webpage video playback started",
          "wait 10 seconds for browser media to play", "confirm video started playing in browser"], {"timeout": 10}),
    ])
    _emit_variants(items, "browser_extract_boost", "browser_extract_text", [
        (["extract full article text from active browser tab", "dump visible text from current webpage",
          "copy readable text inside active browser page", "read webpage text content via browser"], {}),
    ])
    _emit_variants(items, "browser_dom_boost", "browser_get_dom_snapshot", [
        (["capture accessibility DOM tree of open browser page", "inspect interactive DOM elements in playwright",
          "fetch numeric link IDs on current browser page", "get browser element tree snapshot"], {}),
    ])

    _emit_variants(items, "forget_mem_boost", "forget_memory", [
        (["forget that my backup key alias is prod-east", "delete saved fact backup key alias prod-east"],
         {"query": "backup key alias prod-east"}),
        (["forget my hotel room number from memory", "erase hotel room number memory"], {"query": "hotel room number"}),
        (["forget what I said about the legacy VPN", "remove legacy VPN memory"], {"query": "legacy VPN"}),
    ])
    _emit_variants(items, "launch_search_boost", "launch_via_windows_search", [
        (["search start menu to launch PowerToys", "open PowerToys via Windows search bar"], {"app_name": "PowerToys"}),
        (["find Sticky Notes using Windows search and open it", "launch Sticky Notes through Windows start search"], {"app_name": "Sticky Notes"}),
        (["start Obsidian via Windows search", "launch Obsidian from Windows start menu search"], {"app_name": "Obsidian"}),
    ])
    _emit_variants(items, "locate_vis_boost", "locate_element_vision", [
        (["use vision model to find upload icon and click it", "visually detect upload button on screen and click"],
         {"element_description": "upload icon", "click": True}),
        (["visually locate dark mode toggle switch", "find dark mode toggle icon on screen with vision"],
         {"element_description": "dark mode toggle", "click": True}),
        (["find microphone mute icon on screen visually", "use VLM to locate microphone icon"],
         {"element_description": "microphone icon", "click": False}),
    ])
    _emit_variants(items, "point_text_boost", "point_at_text_on_screen", [
        (["point a glowing ring at Login on screen", "draw visual ring around Login text"],
         {"text_query": "Login", "style": "ring"}),
        (["visually point an arrow to Notifications", "highlight Notifications text with pointer arrow"],
         {"text_query": "Notifications", "style": "arrow"}),
        (["show me where Billing appears on screen", "draw box around Billing on screen"],
         {"text_query": "Billing", "style": "box"}),
    ])
    _emit_variants(items, "hotkey_boost", "press_hotkey", [
        (["press win plus d hotkey", "trigger hotkey ctrl shift t", "send win tab keyboard shortcut",
          "press alt space shortcut", "hit ctrl shift i shortcut"], {"keys": ["ctrl", "shift", "t"]}),
        (["run hotkey ctrl plus slash", "send keyboard chord ctrl plus space"], {"keys": ["ctrl", "space"]}),
    ])
    _emit_variants(items, "uia_field_boost", "set_ui_text_field", [
        (["fill UI field Password Hint with 'blue sky'", "set text box Password Hint to 'blue sky' via UIA"],
         {"field_name_or_id": "Password Hint", "text": "blue sky"}),
        (["set active window URL box to https://localhost:9999", "input https://localhost:9999 into URL UI field"],
         {"field_name_or_id": "URL", "text": "https://localhost:9999"}),
        (["type v11-blend into UIA Tag field", "fill UI text field Tag with v11-blend"],
         {"field_name_or_id": "Tag", "text": "v11-blend"}),
    ])
    _emit_variants(items, "double_click_boost", "double_click_mouse", [
        (["double left click current position", "double click mouse cursor now", "do two clicks here"], {}),
        (["double click pixel 640 360", "double click coordinates (640, 360)"], {"x": 640, "y": 360}),
    ])
    _emit_variants(items, "click_mouse_boost", "click_mouse", [
        (["single left click at current cursor", "click mouse button once now"], {"clicks": 1, "button": "left"}),
        (["middle click mouse here", "middle click at 500 500"], {"x": 500, "y": 500, "clicks": 1, "button": "middle"}),
    ])
    _emit_variants(items, "right_click_boost", "right_click_mouse", [
        (["open context menu with right click here", "right click current cursor location"], {}),
        (["right click coordinates 800 400", "right mouse click at 800, 400"], {"x": 800, "y": 400}),
    ])
    _emit_variants(items, "clipboard_get_boost", "get_clipboard_history", [
        (["fetch last 5 clipboard history entries", "retrieve recent clipboard clips", "read clipboard history log"], {"limit": 5}),
    ])
    _emit_variants(items, "tts_voice_boost", "get_current_tts_voice", [
        (["check active speech voice name", "tell me which voice you speak with currently", "inspect active TTS voice"], {}),
    ])
    _emit_variants(items, "uia_focus_boost", "get_focused_ui_control", [
        (["inspect currently focused UI element", "what active button or textbox has focus?", "check keyboard focus control info"], {}),
    ])
    _emit_variants(items, "mouse_pos_boost", "get_mouse_position", [
        (["check current cursor x y coordinates", "read mouse pointer location", "tell me where the mouse cursor is"], {}),
    ])
    _emit_variants(items, "git_status_boost", "git_status", [
        (["check repository working tree status", "show modified and untracked files with git status", "run git status check"], {}),
    ])
    _emit_variants(items, "notes_list_boost", "list_notes", [
        (["show my quick notes", "display recent saved notes", "list last 5 notes"], {"limit": 5}),
    ])
    _emit_variants(items, "ws_list_boost", "list_project_workspaces", [
        (["enumerate project folders inside D:\\Projects", "what workspaces exist right now?", "show project workspaces"], {}),
    ])
    _emit_variants(items, "rec_list_boost", "list_recurring_tasks", [
        (["check scheduled recurring tasks", "what recurring jobs are running?", "show active cron or recurring reminders"], {}),
    ])
    _emit_variants(items, "sandbox_list_boost", "list_sandboxed_tools", [
        (["show saved sandboxed dynamic tools", "list healed custom python tools", "check active sandboxed tools"], {}),
    ])
    _emit_variants(items, "settings_boost", "open_system_setting", [
        (["open sound settings in Windows", "launch Windows display settings page", "open battery usage settings"],
         {"setting_name": "display"}),
        (["open windows update settings page", "launch Windows storage settings"],
         {"setting_name": "windows_update"}),
    ])
    _emit_variants(items, "toggle_mute_boost", "toggle_mute", [
        (["flip speaker mute toggle", "switch mute status on audio", "mute or unmute audio toggle"], {}),
    ])
    _emit_variants(items, "mkdir_boost", "create_directory", [
        (["make folder C:\\temp\\exports", "create new directory C:\\temp\\exports"], {"path": "C:\\temp\\exports"}),
        (["create folder D:\\Projects\\v11_eval", "make directory D:\\Projects\\v11_eval"], {"path": "D:\\Projects\\v11_eval"}),
    ])
    _emit_variants(items, "morning_boost", "morning_brief", [
        (["start my day with a morning brief", "read morning brief summary", "morning brief overview please"], {}),
    ])
    _emit_variants(items, "uia_click_boost", "click_ui_element_by_name", [
        (["click Retry button via UIAutomation", "press Export button in active window UI"], {"element_name": "Export"}),
        (["click Cancel button in current dialog UI", "trigger Cancel UI control"], {"element_name": "Cancel"}),
    ])
    _emit_variants(items, "active_win_boost", "get_active_window_info", [
        (["check title and PID of foreground window", "get active window title and bounds"], {}),
    ])
    _emit_variants(items, "uia_inspect_boost", "inspect_active_window_controls", [
        (["enumerate UI controls inside foreground window", "inspect buttons and fields in active app"], {}),
    ])

    # 9. Ensure the 8 legacy tools + 4 validation-missing tools have abundant train + validation rows
    _emit_variants(items, "list_rem_boost", "list_reminders", [
        (["show my scheduled reminders", "what reminders do I have set?", "list all reminders",
          "check active reminders right now", "read out my upcoming reminders"], {}),
    ])
    _emit_variants(items, "obs_rec_boost", "obs_record", [
        (["start OBS studio recording", "begin recording screen with OBS"], {"action": "start"}),
        (["stop OBS studio recording", "end the active OBS recording"], {"action": "stop"}),
        (["open OBS studio", "launch OBS recorder"], {"action": "launch"}),
    ])
    _emit_variants(items, "set_alarm_boost", "set_alarm", [
        (["set an alarm for 6:30 AM", "wake me up at 6:30 AM tomorrow"], {"time_str": "6:30 AM", "message": "Wake up"}),
        (["set an alarm for 7:15 AM labeled Gym", "create alarm at 7:15 AM for Gym"], {"time_str": "7:15 AM", "message": "Gym"}),
        (["set evening alarm for 9:00 PM to Take medicine", "set 9:00 PM alarm for medicine"], {"time_str": "9:00 PM", "message": "Take medicine"}),
    ])
    _emit_variants(items, "net_status_boost", "get_network_status", [
        (["check wifi signal and network status", "what wifi network am I connected to?",
          "inspect internet and wifi connection status", "check current Wi-Fi SSID and connectivity"], {}),
    ])
    _emit_variants(items, "copy_file_boost", "copy_file", [
        (["copy C:\\docs\\summary.pdf to D:\\backup\\summary.pdf", "duplicate file C:\\docs\\summary.pdf into D:\\backup\\summary.pdf"],
         {"source_path": "C:\\docs\\summary.pdf", "destination_path": "D:\\backup\\summary.pdf"}),
        (["copy D:\\work\\schema.json to D:\\archive\\schema.json", "make a copy of D:\\work\\schema.json at D:\\archive\\schema.json"],
         {"source_path": "D:\\work\\schema.json", "destination_path": "D:\\archive\\schema.json"}),
        (["copy C:\\temp\\log.txt to C:\\Users\\demo\\Desktop\\log.txt", "copy file C:\\temp\\log.txt to Desktop"],
         {"source_path": "C:\\temp\\log.txt", "destination_path": "C:\\Users\\demo\\Desktop\\log.txt"}),
    ])
    _emit_variants(items, "cancel_alarm_boost", "cancel_alarm", [
        (["cancel the 6:30 AM alarm", "turn off my morning alarm", "cancel active alarm"], {}),
        (["cancel the Gym alarm", "delete alarm labeled Gym"], {"target": "Gym"}),
        (["cancel all scheduled alarms", "turn off every alarm"], {"target": "all"}),
    ])
    _emit_variants(items, "list_contacts_boost", "list_contacts", [
        (["list all saved contacts", "show my address book contacts",
          "who is in my saved contacts list?", "display all saved phone contacts"], {"limit": 50}),
    ])
    _emit_variants(items, "delete_file_boost", "delete_file", [
        (["yes, permanently delete file C:\\temp\\scratch_dump.txt", "confirm delete C:\\temp\\scratch_dump.txt"],
         {"path": "C:\\temp\\scratch_dump.txt", "confirmed": True}),
        (["yes, delete D:\\logs\\old_trace.log", "confirm deleting D:\\logs\\old_trace.log"],
         {"path": "D:\\logs\\old_trace.log", "confirmed": True}),
        (["proceed with deleting C:\\Users\\demo\\unused.tmp", "confirm remove file C:\\Users\\demo\\unused.tmp"],
         {"path": "C:\\Users\\demo\\unused.tmp", "confirmed": True}),
    ])
    _emit_variants(items, "clip_clear_boost", "clear_clipboard_history", [
        (["clear clipboard history", "wipe saved clipboard entries", "delete all entries in clipboard history"], {}),
    ])
    _emit_variants(items, "grep_files_boost", "grep_files", [
        (["grep for echo_filter across backend folder", "search files in backend matching echo_filter"],
         {"query": "echo_filter", "directory": "backend"}),
        (["grep for TODO across D:\\Projects", "search code text TODO inside D:\\Projects"],
         {"query": "TODO", "directory": "D:\\Projects"}),
        (["find regex class FridayAgent across python files", "grep files in . for FridayAgent"],
         {"query": "FridayAgent", "directory": ".", "file_pattern": "*.py"}),
    ])
    _emit_variants(items, "screen_act_boost", "inspect_screen_and_act", [
        (["look at screen and click the Dismiss error button", "inspect screen visually and click Dismiss"],
         {"instruction": "Find the Dismiss button and click it", "target_element": "Dismiss", "auto_act": True}),
        (["visually inspect screen and click Approve", "inspect active popup and press Approve"],
         {"instruction": "Locate Approve dialog button and click it", "target_element": "Approve", "auto_act": True}),
        (["check screen visually and click Skip Intro", "inspect video player screen and click Skip Intro"],
         {"instruction": "Find Skip Intro on screen and click it", "target_element": "Skip Intro", "auto_act": True}),
    ])
    _emit_variants(items, "save_ws_boost", "save_workspace_profile", [
        (["save current window layout as coding_desk", "save workspace profile coding_desk"],
         {"profile_name": "coding_desk", "description": "Dual monitor coding windows"}),
        (["save open windows into profile review_layout", "store current desktop arrangement as review_layout"],
         {"profile_name": "review_layout", "description": "PR review layout"}),
        (["save workspace profile research_mode", "snapshot current windows as research_mode layout"],
         {"profile_name": "research_mode", "description": "Research windows"}),
    ])

    return items
