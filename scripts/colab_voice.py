#!/usr/bin/env python3
"""One command: narration in ONE fixed voice, generated and cleaned on a Colab GPU.

    python3 colab_voice.py --ref ref.wav --ref-text ref.txt --lines lines.txt --out out/

  --ref       10-20 s recording of the voice to clone (wav best; mp3/m4a/flac also work)
  --ref-text  file with the EXACT words spoken in --ref (or the words themselves)
  --lines     text file, one narration line per line (blank lines and lines starting with # are skipped)
  --out       folder for 01.wav, 02.wav, ... (cleaned), raw/ (model output) and report.json

Needs only Python 3.9+ and the signed-in `colab` CLI (`uv tool install google-colab-cli`). Everything heavy
(VoxCPM2, DeepFilterNet, ffmpeg) runs on the Colab VM. The VM is always stopped at the end, even on failure.
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def colab(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    # Not captured by default: the first command may print a Google sign-in URL and ask for a code.
    return subprocess.run(["colab", *args], text=True, capture_output=capture)


def balance() -> float | None:
    r = colab("usage", capture=True)
    m = re.search(r"balance:\s*([\d.]+)", r.stdout or "")
    return float(m.group(1)) if m else None


def read_lines(path: Path) -> list[str]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Clone one fixed voice on a Colab GPU and clean every line.")
    p.add_argument("--ref", required=True, type=Path, help="10-20 s reference recording of the voice")
    p.add_argument("--ref-text", required=True, help="file with the exact transcript of --ref, or the text itself")
    p.add_argument("--lines", required=True, type=Path, help="text file, one line of narration per line")
    p.add_argument("--out", required=True, type=Path, help="output folder")
    p.add_argument("--gpu", default="T4", help="Colab GPU: T4 (default, cheapest), L4, A100, H100")
    p.add_argument("--keep", action="store_true", help="leave the Colab session running (you must `colab stop` it)")
    args = p.parse_args(argv)

    if not shutil.which("colab"):
        p.error("`colab` CLI not found. Install it: uv tool install google-colab-cli")
    if not args.ref.is_file():
        p.error(f"--ref not found: {args.ref}")
    ref_text = Path(args.ref_text).read_text(encoding="utf-8") if Path(args.ref_text).is_file() else args.ref_text
    if not ref_text.strip():
        p.error("--ref-text is empty: it must be the exact words spoken in --ref")
    lines = read_lines(args.lines)
    if not lines:
        p.error(f"no lines to speak in {args.lines}")

    before = balance()
    if before is not None:
        print(f"Colab balance: {before:.2f} compute units")
    name = f"clean-voice-{secrets.token_hex(3)}"
    print(f"starting Colab session {name} ({args.gpu}) ...", flush=True)
    if colab("new", "-s", name, "--gpu", args.gpu).returncode:
        print("could not start a Colab GPU session (sign in, check `colab usage`, or try another --gpu)", file=sys.stderr)
        colab("stop", "-s", name, capture=True)  # in case it half-started
        return 1
    ok = False
    try:
        with tempfile.TemporaryDirectory(prefix="clean-voice-") as tmp:
            t = Path(tmp)
            (t / "ref.txt").write_text(ref_text.strip() + "\n", encoding="utf-8")
            (t / "lines.json").write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")
            uploads = [
                (args.ref, f"/content/ccv_ref{args.ref.suffix.lower() or '.wav'}"),
                (t / "ref.txt", "/content/ccv_ref.txt"),
                (t / "lines.json", "/content/ccv_lines.json"),
                (HERE / "clean_voice.py", "/content/clean_voice.py"),
            ]
            for local, remote in uploads:
                if colab("upload", "-s", name, str(local), remote).returncode:
                    raise RuntimeError(f"upload failed: {local}")
            # --timeout 0: pip install and model download print nothing for > 30 s, which trips the default.
            colab("exec", "-s", name, "--timeout", "0", "-f", str(HERE / "colab_job.py"))
            zipped = t / "out.zip"
            if colab("download", "-s", name, "/content/ccv_out.zip", str(zipped)).returncode or not zipped.exists():
                raise RuntimeError("the Colab job did not finish (no output zip): see its log above")
            args.out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zipped) as z:
                z.extractall(args.out)
        ok = True
    except (RuntimeError, OSError, zipfile.BadZipFile) as e:
        print(f"FAILED: {e}", file=sys.stderr)
    finally:
        if args.keep:
            print(f"session {name} left running: stop it with  colab stop -s {name}")
        else:
            colab("stop", "-s", name, capture=True)
            print(f"stopped Colab session {name}")

    after = balance()
    if before is not None and after is not None:
        used = before - after
        lag = "" if used >= 0.01 else " (the balance can lag a few minutes: check `colab usage` later)"
        print(f"Colab units used: {used:.2f}, balance {after:.2f}{lag}")
    if not ok:
        return 1
    report = json.loads((args.out / "report.json").read_text(encoding="utf-8"))
    for r in report["lines"]:
        print(f"  {r['file']}  {r['seconds']:5.2f}s  {r['lufs']:6.1f} LUFS  {r['text'][:60]}")
    print(f"{len(report['lines'])} cleaned lines in {args.out}/ (raw model output in {args.out}/raw/)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
