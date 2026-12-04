#!/usr/bin/env python3
"""Clean a voice recording: 48 kHz mono -> DeepFilterNet 0.5.6 -> two-pass loudnorm -> silence trim.

    python3 clean_voice.py in.wav                 # writes in.clean.wav beside it
    python3 clean_voice.py a.wav b.mp3 -o out/    # writes out/a.wav, out/b.wav
    python3 clean_voice.py in.wav --json          # machine-readable report

Needs only Python 3.9+ and ffmpeg (macOS, Linux or Windows; set $FFMPEG to use a specific binary). The
official `deep-filter` binary is downloaded once from the Rikorose/DeepFilterNet v0.5.6 GitHub release for
this platform, checked against a pinned SHA-256, and cached in ~/.cache/clean-voice/ (override with
$CLEAN_VOICE_HOME, or point $DEEP_FILTER at your own binary).

The chain (clean-voice method by Nuttapong Buttprom):
  1. ffmpeg: 48 kHz, mono, 16-bit PCM
  2. DeepFilterNet 0.5.6 at full strength (default attenuation limit), nothing else: no EQ, no high-pass
  3. two-pass loudnorm to I=-16 LUFS, TP=-1 dBTP, LRA=11 (pass 1 measures, pass 2 applies, linear=true)
  4. silence trim (silencedetect -40 dB / 0.12 s): keep 0.08 s before speech and 0.14 s after it,
     10 ms fade-in, 20 ms fade-out
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path

DF_VERSION = "0.5.6"
DF_URL = "https://github.com/Rikorose/DeepFilterNet/releases/download/v{v}/deep-filter-{v}-{triple}"
# SHA-256 of each official release asset, pinned so a swapped download is refused.
DF_ASSETS = {
    ("Darwin", "arm64"): ("aarch64-apple-darwin", "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081"),
    ("Darwin", "x86_64"): ("x86_64-apple-darwin", "d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f"),
    ("Linux", "x86_64"): ("x86_64-unknown-linux-musl", "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da"),
    ("Linux", "aarch64"): ("aarch64-unknown-linux-gnu", "14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166"),
    ("Linux", "armv7l"): ("armv7-unknown-linux-gnueabihf", "29feffdfacbaa30ff7811bd275f252d405d43ad6e5523ffcedeaf3ff5bb8335b"),
    ("Windows", "AMD64"): ("x86_64-pc-windows-msvc.exe", "75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915"),
}
# Other spellings of the same machine, mapped to the DF_ASSETS key.
ARCH_ALIASES = {
    ("Darwin", "aarch64"): "arm64",
    ("Linux", "arm64"): "aarch64",
    ("Linux", "amd64"): "x86_64",
    ("Windows", "amd64"): "AMD64",
    ("Windows", "x86_64"): "AMD64",
}

SILENCE = "silencedetect=n=-40dB:d=0.12"
LEAD, TAIL = 0.08, 0.14  # seconds kept before / after speech
FADE_IN, FADE_OUT = 0.010, 0.020
PCM = ["-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le"]

FFMPEG_HELP = {
    "Darwin": "brew install ffmpeg   (Homebrew: https://brew.sh)",
    "Linux": "sudo apt install ffmpeg   (Fedora: sudo dnf install ffmpeg; Arch: sudo pacman -S ffmpeg)",
    "Windows": "winget install Gyan.FFmpeg   (then open a new terminal)",
}


def ffmpeg_bin() -> str | None:
    """The ffmpeg to use: $FFMPEG, else ffmpeg on PATH."""
    return os.environ.get("FFMPEG") or shutil.which("ffmpeg")


def ffmpeg_hint() -> str:
    how = FFMPEG_HELP.get(platform.system(), "https://ffmpeg.org/download.html")
    return f"ffmpeg not found. Install it: {how}"


def _ff() -> list[str]:
    exe = ffmpeg_bin()
    if not exe:
        raise RuntimeError(ffmpeg_hint())
    return [exe, "-hide_banner", "-nostdin", "-y"]


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({r.returncode}):\n{r.stderr[-1500:]}")
    return r


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _platform_key() -> tuple[str, str]:
    system, machine = platform.system(), platform.machine()
    return system, ARCH_ALIASES.get((system, machine.lower()), machine)


def deep_filter() -> Path:
    """Path to the official deep-filter 0.5.6 binary; downloaded and verified on first use."""
    if os.environ.get("DEEP_FILTER"):
        return Path(os.environ["DEEP_FILTER"])
    key = _platform_key()
    if key not in DF_ASSETS:
        raise RuntimeError(f"no official deep-filter {DF_VERSION} build for {key}; set DEEP_FILTER=/path/to/deep-filter")
    triple, digest = DF_ASSETS[key]
    home = Path(os.environ.get("CLEAN_VOICE_HOME", Path.home() / ".cache" / "clean-voice"))
    binary = home / "bin" / f"deep-filter-{DF_VERSION}-{triple}"
    if binary.exists() and _sha256(binary) == digest:
        return binary
    binary.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading deep-filter {DF_VERSION} ({triple}) ...", file=sys.stderr, flush=True)
    part = binary.with_name(binary.name + ".part")
    with urllib.request.urlopen(DF_URL.format(v=DF_VERSION, triple=triple), timeout=120) as r, part.open("wb") as f:
        shutil.copyfileobj(r, f)
    got = _sha256(part)
    if got != digest:
        part.unlink()
        raise RuntimeError(f"deep-filter checksum mismatch: expected {digest}, got {got}")
    part.chmod(part.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    part.replace(binary)
    return binary


def duration(path: Path) -> float:
    """Seconds of a PCM wav (every intermediate file of the chain is one)."""
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def loudness(path: Path) -> dict:
    """loudnorm measurement pass: input_i (LUFS), input_tp, input_lra, input_thresh, target_offset."""
    log = _run(_ff() + ["-i", str(path), "-af", "loudnorm=I=-16:TP=-1:LRA=11:print_format=json", "-f", "null", "-"]).stderr
    return json.loads(log[log.rindex("{"): log.rindex("}") + 1])


def speech_bounds(path: Path, total: float) -> tuple[float, float]:
    """(start, end) of speech, from silencedetect. Missing leading/trailing silence -> file edge."""
    log = _run(_ff() + ["-i", str(path), "-af", SILENCE, "-f", "null", "-"]).stderr
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    head = ends[0] if starts and starts[0] <= 0.01 and ends else 0.0
    # ffmpeg >= 8 also prints a silence_end at EOF, so a trailing silence is one with no end
    # (ffmpeg < 8) or one whose end sits at the file end (ffmpeg >= 8).
    trailing = bool(starts) and (len(ends) < len(starts) or abs(ends[-1] - total) < 0.03)
    tail = starts[-1] if trailing and starts[-1] > head else total
    return head, tail


def clean(src: Path, out: Path, work: Path | None = None) -> dict:
    """src (any format ffmpeg reads) -> out (48 kHz mono 16-bit, denoised, -16 LUFS, trimmed). Returns a report."""
    tmp = None
    if work is None:
        tmp = tempfile.TemporaryDirectory(prefix="clean-voice-")
        work = Path(tmp.name)
    try:
        work.mkdir(parents=True, exist_ok=True)
        ff = _ff()
        mono = work / "mono.wav"
        _run(ff + ["-i", str(src)] + PCM + [str(mono)])  # 1. 48 kHz mono 16-bit

        df_dir = work / "df"  # 2. DeepFilterNet, full strength (default attenuation limit)
        df_dir.mkdir(exist_ok=True)
        _run([str(deep_filter()), "-o", str(df_dir), str(mono)])
        den = df_dir / "mono.wav"

        m = loudness(den)  # 3. two-pass loudnorm
        af = (f"loudnorm=I=-16:TP=-1:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
              f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
              f"offset={m['target_offset']}:linear=true")
        norm = work / "norm.wav"
        _run(ff + ["-i", str(den), "-af", af] + PCM + [str(norm)])

        total = duration(norm)  # 4. silence trim with short fades
        head, tail = speech_bounds(norm, total)
        a, b = max(0.0, head - LEAD), min(total, tail + TAIL)
        keep = b - a
        trim = (f"atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={FADE_IN},afade=t=out:st={max(0.0, keep - FADE_OUT):.3f}:d={FADE_OUT}")
        out.parent.mkdir(parents=True, exist_ok=True)
        _run(ff + ["-i", str(norm), "-af", trim] + PCM + [str(out)])

        final = loudness(out)
        return {
            "file": str(out),
            "seconds": round(duration(out), 2),
            "trimmed_seconds": round(total - keep, 2),
            "lufs": float(final["input_i"]),
            "true_peak_db": float(final["input_tp"]),
        }
    finally:
        if tmp is not None:
            tmp.cleanup()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Clean a voice file: 48 kHz mono, DeepFilterNet 0.5.6, -16 LUFS, trimmed.")
    p.add_argument("inputs", nargs="+", type=Path, help="audio files (any format ffmpeg reads)")
    p.add_argument("-o", "--out", type=Path, help="output folder (default: NAME.clean.wav beside each input)")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    args = p.parse_args(argv)
    if not ffmpeg_bin():
        p.error(ffmpeg_hint())
    reports = []
    for src in args.inputs:
        if not src.is_file():
            p.error(f"not a file: {src}")
        out = (args.out / f"{src.stem}.wav") if args.out else src.with_name(f"{src.stem}.clean.wav")
        if out.resolve() == src.resolve():
            p.error(f"output would overwrite the input: {src}")
        rep = clean(src, out)
        reports.append(rep)
        if not args.json:
            print(f"{rep['seconds']:6.2f}s  {rep['lufs']:6.1f} LUFS  TP {rep['true_peak_db']:5.1f}  "
                  f"-{rep['trimmed_seconds']:.2f}s silence  {rep['file']}", flush=True)
    if args.json:
        print(json.dumps(reports, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
