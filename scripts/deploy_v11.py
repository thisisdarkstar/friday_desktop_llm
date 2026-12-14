"""Check, download, register, and verify friday:v11-allrounder from Kaggle GPU output."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
KERNEL_SLUG = "thisisdarkstar/friday-0-5b-v11-allrounder"
KAGGLE_BIN = ROOT / ".venv" / "Scripts" / "kaggle.exe"
DOWNLOAD_DIR = ROOT / "models" / "kaggle_v11_output"
GGUF_DEST = ROOT / "models" / "friday-v11-allrounder-q8.gguf"
MODELFILE_PATH = ROOT / "modelfiles" / "Modelfile.v11-allrounder"


def load_kaggle_env() -> dict[str, str]:
    env = dict(os.environ)
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "KAGGLE_API_TOKEN" in line and "=" in line:
                env["KAGGLE_API_TOKEN"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    return env


def run_kaggle(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(KAGGLE_BIN), *args], env=env, capture_output=True, text=True)


def check_status(env: dict[str, str]) -> str:
    res = run_kaggle(["kernels", "status", KERNEL_SLUG], env)
    out = (res.stdout or res.stderr).strip()
    print(out)
    return out


def pull_and_deploy(env: dict[str, str]) -> int:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading Kaggle outputs to {DOWNLOAD_DIR}...")
    res = run_kaggle(["kernels", "output", KERNEL_SLUG, "-p", str(DOWNLOAD_DIR)], env)
    if res.stdout:
        print(res.stdout.strip())
    if res.stderr:
        print(res.stderr.strip(), file=sys.stderr)
    if res.returncode != 0:
        return res.returncode

    ggufs = list(DOWNLOAD_DIR.rglob("*.gguf"))
    if not ggufs:
        print("[-] No .gguf file found in Kaggle output yet.", file=sys.stderr)
        return 1

    src_gguf = ggufs[0]
    GGUF_DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_gguf, GGUF_DEST)
    size_mb = GGUF_DEST.stat().st_size / (1024 ** 2)
    print(f"[+] Staged {GGUF_DEST} ({size_mb:.1f} MB)")

    print("[*] Registering friday:v11-allrounder in Ollama...")
    c_res = subprocess.run(
        ["ollama", "create", "friday:v11-allrounder", "-f", str(MODELFILE_PATH)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    print(c_res.stdout)
    if c_res.returncode != 0:
        print(c_res.stderr, file=sys.stderr)
        return c_res.returncode

    cp_res = subprocess.run(
        ["ollama", "cp", "friday:v11-allrounder", "friday:latest"],
        capture_output=True,
        text=True,
    )
    print(cp_res.stdout)
    if cp_res.returncode != 0:
        print(cp_res.stderr, file=sys.stderr)
        return cp_res.returncode

    print("[+] Successfully registered friday:v11-allrounder and updated friday:latest!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor/deploy v11 Kaggle output")
    parser.add_argument("--status", action="store_true", help="Only print Kaggle kernel status")
    args = parser.parse_args()

    env = load_kaggle_env()
    status = check_status(env)
    if args.status:
        return 0
    if "COMPLETE" not in status:
        print("[*] Kernel has not finished yet. Re-run once status is COMPLETE.")
        return 0
    return pull_and_deploy(env)


if __name__ == "__main__":
    raise SystemExit(main())
