#!/usr/bin/env python3
"""Find the best place to run the voice model on THIS machine, estimate the time, and remember the choice.

    python3 doctor.py [--lines lines.txt | -n 20] [--json]

narrate.py uses this for `--backend auto`; `narrate.py doctor` prints the same report. Backends, best first:

  cuda      local NVIDIA GPU (Linux/Windows)               fastest, free, automatic
  colab     Colab with compute units (Pro / pay-as-you-go)  fast, ~0.1 unit a run, automatic (colab CLI)
  kaggle    Kaggle notebook GPU (free weekly quota)         free, automatic (kaggle CLI), as fast as colab
  notebook  free Colab, a notebook YOU press Run all on     free, fast GPU, one manual step
  mac-mps   Apple Silicon GPU (32 GB+ Mac, ~14 GB free)     free, automatic
  mac-cpu   Apple Silicon CPU (bf16)                        free, automatic, 25-40 s a line
  cpu       any other CPU                                   free, automatic, about 1-2 min a line
  space     free Hugging Face Space (no install)            free, automatic, minutes a line, lines <= ~8 s
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ORDER = ["cuda", "colab", "kaggle", "notebook", "mac-mps", "mac-cpu", "cpu", "space"]
LABEL = {
    "cuda": "local NVIDIA GPU",
    "colab": "Colab GPU (compute units)",
    "kaggle": "Kaggle GPU (free weekly quota)",
    "notebook": "free Colab notebook (you press Run all)",
    "mac-mps": "this Mac's GPU (MPS)",
    "mac-cpu": "this Mac's CPU",
    "cpu": "this computer's CPU",
    "space": "free Hugging Face Space",
}
LOCAL = {"cuda", "mac-mps", "mac-cpu", "cpu"}
MANUAL = {"notebook"}
PAID = {"colab"}
# Seconds: fixed (start + install + model load) and per line. Measured where marked in the README, else estimates.
TIMING = {
    "cuda": (90, 6), "colab": (240, 6), "kaggle": (230, 6), "notebook": (360, 6),
    "mac-mps": (90, 6), "mac-cpu": (60, 40), "cpu": (90, 90), "space": (30, 300),
}
FIRST_RUN = 300  # local: one-time Python env (~2 GB) + model download (~5 GB), depends on the connection
MODEL_GB_FREE = {"mac-mps": 14, "mac-cpu": 8, "cpu": 8}  # free RAM the model needs, so the machine never swaps
# fp32 on MPS peaks near 10 GB: on an 18 GB Mac shared with other apps it filled swap in testing, so MPS also
# needs this much installed RAM.
MPS_MIN_RAM_GB = 32
MIN_VRAM_GB = 8
MIN_COLAB_UNITS = 0.5
ASK_AFTER_SECONDS = 15 * 60  # a slow automatic option this long earns a question about the faster manual one


def config_path() -> Path:
    if platform.system() == "Windows":
        return Path(os.environ.get("APPDATA", Path.home())) / "clean-voice" / "config.json"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "clean-voice" / "config.json"


def load_config() -> dict:
    try:
        return json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_config(**values) -> Path:
    cfg = load_config()
    cfg.update(values, saved=dt.date.today().isoformat())
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path


def _out(cmd: list[str], timeout: int = 20) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                           encoding="utf-8", errors="replace")
        return (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return ""


def memory_gb() -> tuple[float, float]:
    """(total, available) RAM in GB."""
    system = platform.system()
    if system == "Windows":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MemoryStatus()
        st.dwLength = ctypes.sizeof(st)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullTotalPhys / 2**30, st.ullAvailPhys / 2**30
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    # "Free" counts reclaimable memory, so subtract swap in use: swapped-out pages are demand that comes back.
    # Without this, a Mac already deep in swap reports plenty free and a model load tips it over.
    if system == "Darwin":
        m = re.search(r"free percentage: (\d+)%", _out(["memory_pressure"]))
        swap = re.search(r"used = ([\d.]+)M", _out(["sysctl", "vm.swapusage"]))
        free = total * int(m.group(1)) / 100 if m else 0.0
        return total, max(0.0, free - (float(swap.group(1)) / 1024 if swap else 0.0))
    try:
        info = {k: int(v.split()[0]) / 2**20 for k, v in
                (ln.split(":", 1) for ln in Path("/proc/meminfo").read_text().splitlines() if ":" in ln)}
        return total, max(0.0, info["MemAvailable"] - (info.get("SwapTotal", 0) - info.get("SwapFree", 0)))
    except (OSError, KeyError, ValueError):
        return total, 0.0


def cpu_name() -> str:
    system = platform.system()
    if system == "Darwin":
        name = _out(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    elif system == "Linux":
        m = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text(errors="replace")) \
            if Path("/proc/cpuinfo").exists() else None
        name = m.group(1).strip() if m else ""
    else:
        name = platform.processor()
    return name or platform.machine()


def apple_silicon() -> bool:
    if platform.system() != "Darwin":
        return False
    return platform.machine() == "arm64" or _out(["sysctl", "-n", "hw.optional.arm64"]).strip() == "1"


def nvidia() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    line = _out(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]).strip().splitlines()
    try:
        name, mem = [x.strip() for x in line[0].split(",")[:2]]
        return {"name": name, "vram_gb": round(float(mem) / 1024, 1)}
    except (IndexError, ValueError):
        return None


def colab_status() -> dict:
    if not shutil.which("colab"):
        return {"cli": False}
    # stdin closed: a signed-out CLI fails fast instead of waiting for a sign-in code.
    m = re.search(r"balance:\s*([\d.]+)", _out(["colab", "usage"], timeout=60))
    return {"cli": True, "signed_in": bool(m), "units": float(m.group(1)) if m else None}


def kaggle_status() -> dict:
    home = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    creds = bool(os.environ.get("KAGGLE_API_TOKEN")) or bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")) \
        or (home / "access_token").exists() or (home / "kaggle.json").exists() \
        or (Path.home() / ".config" / "kaggle" / "kaggle.json").exists()
    return {"cli": bool(shutil.which("kaggle")), "credentials": creds}


def python_for_env() -> str | None:
    """What can build the local model env: uv (preferred, fetches Python 3.12) or a Python 3.10-3.12."""
    if shutil.which("uv"):
        return "uv"
    for name in ("python3.12", "python3.11", "python3.10", "python3", "python"):
        exe = shutil.which(name)
        if exe and re.search(r"Python 3\.1[0-2]\.", _out([exe, "--version"])):
            return exe
    return None


def model_cached() -> bool:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return (hub / "models--openbmb--VoxCPM2" / "snapshots").exists()


def probe() -> dict:
    total, free = memory_gb()
    return {
        "os": platform.system(), "arch": platform.machine(), "cpu": cpu_name(), "cores": os.cpu_count(),
        "ram_gb": round(total, 1), "free_gb": round(free, 1), "apple_silicon": apple_silicon(),
        "nvidia": nvidia(), "colab": colab_status(), "kaggle": kaggle_status(),
        "ffmpeg": bool(shutil.which("ffmpeg") or os.environ.get("FFMPEG")), "env_builder": python_for_env(),
        "model_cached": model_cached(),
    }


def assess(f: dict) -> dict[str, dict]:
    """Each backend -> {status: ready|setup|no, why, fix}. 'setup' = one step away (install ffmpeg, sign in, ...)."""
    local_fix = []
    if not f["ffmpeg"]:
        local_fix.append("install ffmpeg")
    if not f["env_builder"]:
        local_fix.append("install uv (https://docs.astral.sh/uv/) or Python 3.10-3.12")
    a: dict[str, dict] = {}

    def put(name: str, ok: bool, why: str, fix: list[str] | None = None) -> None:
        a[name] = {"status": "no" if not ok else ("setup" if fix else "ready"), "why": why, "fix": "; ".join(fix or [])}

    gpu = f["nvidia"]
    put("cuda", bool(gpu and gpu["vram_gb"] >= MIN_VRAM_GB and f["os"] != "Darwin"),
        f"{gpu['name']}, {gpu['vram_gb']} GB" if gpu else "no NVIDIA GPU (nvidia-smi not found)", local_fix)
    if gpu and gpu["vram_gb"] < MIN_VRAM_GB:
        a["cuda"]["why"] += f" (needs {MIN_VRAM_GB} GB)"
    c = f["colab"]
    if not c["cli"]:
        put("colab", False, "colab CLI not installed (uv tool install google-colab-cli)")
    elif not c["signed_in"]:
        put("colab", True, "colab CLI not signed in", ["run `colab usage` once and approve the Google sign-in"])
    else:
        put("colab", c["units"] >= MIN_COLAB_UNITS, f"signed in, {c['units']:.1f} compute units")
    k = f["kaggle"]
    kaggle_fix = ([] if k["cli"] else ["uv tool install kaggle"]) + \
        ([] if k["credentials"] else ["a Kaggle account with a verified phone, then `kaggle auth login`"])
    put("kaggle", k["credentials"], "Kaggle credentials found (GPU needs a phone-verified account)"
        if k["credentials"] else "no Kaggle credentials (~/.kaggle)", kaggle_fix)
    put("notebook", True, "needs a Google account and a browser; the free tier may not always grant a GPU")
    free = f["free_gb"]
    put("mac-mps", f["apple_silicon"] and f["ram_gb"] >= MPS_MIN_RAM_GB and free >= MODEL_GB_FREE["mac-mps"],
        f"{free:.1f} GB free of {f['ram_gb']:.0f} GB (MPS needs a {MPS_MIN_RAM_GB} GB+ Mac with "
        f"{MODEL_GB_FREE['mac-mps']} GB free)" if f["apple_silicon"]
        else "not an Apple Silicon Mac", local_fix)
    put("mac-cpu", f["apple_silicon"] and free >= MODEL_GB_FREE["mac-cpu"],
        f"{free:.1f} GB free (needs {MODEL_GB_FREE['mac-cpu']})" if f["apple_silicon"] else "not an Apple Silicon Mac",
        local_fix)
    put("cpu", not f["apple_silicon"] and free >= MODEL_GB_FREE["cpu"],
        f"{f['cores']} cores, {free:.1f} GB free (needs {MODEL_GB_FREE['cpu']})" if not f["apple_silicon"]
        else "use mac-cpu on Apple Silicon", local_fix)
    # The Space needs a small local env (gradio_client) and ffmpeg for the clean chain.
    put("space", True, "shared free CPU queue; lines over ~8 s get cut", local_fix)
    return a


def estimate(backend: str, n: int, f: dict | None = None) -> int:
    fixed, per = TIMING[backend]
    if backend in LOCAL and f is not None and not f.get("model_cached"):
        fixed += FIRST_RUN
    return int(fixed + per * n)


def human(seconds: int) -> str:
    return f"~{max(1, round(seconds / 60))} min"


def decide(f: dict, a: dict, n: int, saved: str | None = None) -> dict:
    """{pick, question, ranked, paragraph}. pick is None when the user must answer `question` first."""
    usable = [b for b in ORDER if a[b]["status"] == "ready"]
    ranked = [{"backend": b, "label": LABEL[b], "status": a[b]["status"], "why": a[b]["why"], "fix": a[b]["fix"],
               "estimate_seconds": estimate(b, n, f), "manual": b in MANUAL} for b in ORDER]
    pick, question = None, None
    auto = [b for b in usable if b not in MANUAL]
    if saved and saved in usable:
        pick, reason = saved, "your saved choice"
    elif auto and auto[0] in ("cuda", "colab", "kaggle", "mac-mps"):
        pick, reason = auto[0], "the fastest option ready here"
        # A free option that is no slower beats spending Colab units (short jobs on a capable machine).
        free_fast = [b for b in auto if b not in PAID and estimate(b, n, f) <= estimate(pick, n, f)]
        if pick in PAID and free_fast:
            pick, reason = free_fast[0], f"free and no slower than {LABEL[auto[0]]} for {n} lines"
    else:
        best = auto[0] if auto else None
        slow = best is None or estimate(best, n, f) > ASK_AFTER_SECONDS
        if not slow:
            pick, reason = best, f"{n} lines finish quickly enough here"
        else:
            options = [{"backend": "notebook", "label": "Free Colab notebook: I write it, you open it in Colab and "
                        f"press Run all, I pick up the result ({human(estimate('notebook', n, f))}, free GPU)"}]
            if best:
                options.append({"backend": best, "label": f"Keep it on {LABEL[best]}: hands-off but slow "
                                f"({human(estimate(best, n, f))})"})
            if best != "space" and "space" in usable:
                options.append({"backend": "space", "label": "Free Hugging Face Space: no install, "
                                f"{human(estimate('space', n, f))}, lines must stay under ~8 s"})
            setup = next((b for b in ORDER if a[b]["status"] == "setup" and b not in MANUAL), None)
            if best is None and setup:
                options.append({"backend": setup, "label": f"First {a[setup]['fix']}, then use {LABEL[setup]} "
                                f"({human(estimate(setup, n, f))}, hands-off)"})
            ask = ("Free but one manual step, or slow but automatic?" if best
                   else "Nothing automatic is ready: the free notebook (one manual step), or a one-time setup first?")
            question = {"question": f"No fast automatic GPU here for {n} lines. {ask}", "options": options}
            reason = ""
    machine = (f"{f['cpu']}, {f['ram_gb']:.0f} GB RAM ({f['free_gb']:.0f} GB free)"
               + (f", {f['nvidia']['name']}" if f["nvidia"] else ", no NVIDIA GPU"))
    extras = []
    if f["colab"].get("signed_in"):
        extras.append(f"Colab signed in with {f['colab']['units']:.1f} units")
    if f["kaggle"]["credentials"]:
        extras.append("Kaggle credentials found")
    if pick:
        para = (f"{machine}{'; ' + ', '.join(extras) if extras else ''}. Best for {n} lines: {LABEL[pick]} "
                f"({human(estimate(pick, n, f))}), {reason}.")
        nxt = next((r for r in ranked if r["status"] == "ready" and r["backend"] != pick), None)
        if nxt:
            para += f" Next best: {nxt['label']} ({human(nxt['estimate_seconds'])})."
    else:
        para = f"{machine}{'; ' + ', '.join(extras) if extras else ''}. {question['question']}"
    # A better backend one step away (sign in, install ffmpeg, ...): say which step unlocks it.
    top = ORDER.index(pick) if pick else len(ORDER)
    unlock = next((b for b in ORDER[:top] if a[b]["status"] == "setup"), None)
    if unlock:
        para += f" One step unlocks {LABEL[unlock]} ({human(estimate(unlock, n, f))}): {a[unlock]['fix']}."
    return {"pick": pick, "question": question, "ranked": ranked, "paragraph": para, "lines": n, "facts": f}


def report(n: int, saved: str | None = None) -> dict:
    f = probe()
    return decide(f, assess(f), n, saved)


def print_report(d: dict) -> None:
    print(d["paragraph"], "\n")
    print(f"{'backend':9} {'status':6} {'time':>8}  details")
    for r in d["ranked"]:
        mark = "*" if r["backend"] == d["pick"] else " "
        detail = r["why"] + (f"  [to enable: {r['fix']}]" if r["fix"] else "")
        when = human(r["estimate_seconds"]) if r["status"] != "no" else "-"
        print(f"{mark}{r['backend']:8} {r['status']:6} {when:>8}  {detail}")
    if d["question"]:
        print("\nQUESTION:", d["question"]["question"])
        for o in d["question"]["options"]:
            print(f"  --backend {o['backend']:9} {o['label']}")
    print(f"\nsaved choice: {load_config().get('backend', 'none')} ({config_path()})")


def count_lines(path: Path) -> int:
    return sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rank the places this machine can run the voice model.")
    p.add_argument("--lines", type=Path, help="lines file, to estimate the time for it")
    p.add_argument("-n", type=int, default=10, help="number of lines to estimate for (default 10)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--choose", choices=ORDER, help="remember this backend for future runs")
    p.add_argument("--forget", action="store_true", help="drop the remembered backend")
    args = p.parse_args(argv)
    if args.choose:
        print(f"saved backend={args.choose} in {save_config(backend=args.choose)}")
    if args.forget:
        cfg = load_config()
        cfg.pop("backend", None)
        config_path().parent.mkdir(parents=True, exist_ok=True)
        config_path().write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    n = count_lines(args.lines) if args.lines else args.n
    d = report(n, load_config().get("backend"))
    if args.json:
        print(json.dumps(d, ensure_ascii=False, indent=2))
    else:
        print_report(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
