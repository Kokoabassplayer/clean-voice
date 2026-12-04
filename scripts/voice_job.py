#!/usr/bin/env python3
"""Generate every line in ONE fixed cloned voice, then clean it. The same code runs on every backend:
on this machine (CUDA, Apple MPS, CPU), inside a Colab or Kaggle VM, in a free Colab notebook, or against
the free Hugging Face Space. narrate.py prepares the job and calls this; you rarely run it by hand.

    python voice_job.py --job JOB --out OUT [--device auto|cuda|mps|cpu|space] [--install] [--zip OUT.zip]

JOB holds ref.<ext> (the voice), ref.txt (its exact transcript) and lines.json (list of strings).
OUT receives raw/NN.wav (model output), NN.wav (cleaned) and report.json.

Same voice everywhere: VoxCPM2 (voxcpm==2.0.3, openbmb/VoxCPM2) gets the same reference wav as the
continuation prompt AND the voice reference, plus its exact transcript, cfg 2.0, 10 steps, on every line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_voice  # noqa: E402

VOXCPM = "voxcpm==2.0.3"
MODEL_ID = "openbmb/VoxCPM2"
SPACE = "chenchenaoyang/VoxCPM"
SPACE_MAX_SECONDS = 7.8  # the Space cuts speech at about 8 s
GEN = {"cfg_value": 2.0, "inference_timesteps": 10}
T0 = time.time()


def say(*parts) -> None:
    print(f"[{time.time() - T0:6.1f}s]", *parts, flush=True)


def pip(*pkgs: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", *pkgs], check=True)


def ensure_ffmpeg(install: bool) -> None:
    """ffmpeg on PATH or $FFMPEG; on a cloud VM without one, fetch a static build with pip."""
    if clean_voice.ffmpeg_bin():
        return
    if not install:
        raise SystemExit(clean_voice.ffmpeg_hint())
    pip("imageio-ffmpeg")
    import imageio_ffmpeg

    os.environ["FFMPEG"] = imageio_ffmpeg.get_ffmpeg_exe()


def ensure_voxcpm(install: bool) -> None:
    try:
        from importlib.metadata import version

        if version("voxcpm") == VOXCPM.split("==")[1]:
            return
    except Exception:  # noqa: BLE001 - not installed
        pass
    if not install:
        raise SystemExit(f"{VOXCPM} is not installed in {sys.executable}")
    say("installing", VOXCPM, "(1-3 min)")
    pip(VOXCPM, "soundfile")


def line_key(ref: Path, prompt: str, text: str, engine: str) -> str:
    h = hashlib.sha1(ref.read_bytes())
    h.update(f"\n{prompt}\n{text}\n{engine}\n{GEN}".encode())
    return h.hexdigest()[:16]


def lean_mps_loader() -> None:
    """Load VoxCPM2 onto Apple MPS without the stock loader's ~14 GB CPU peak (by Nuttapong Buttprom):
    allocate parameters on MPS directly, then stream the checkpoint one tensor at a time into them."""
    import gc

    import torch
    from safetensors import safe_open
    from transformers import LlamaTokenizerFast
    from voxcpm.model import voxcpm2 as vm

    def from_local(cls, path, optimize=True, training=False, device=None, lora_config=None):
        config = vm.VoxCPMConfig.model_validate_json(Path(path, "config.json").read_text(encoding="utf-8"))
        tokenizer = LlamaTokenizerFast.from_pretrained(path)
        vae_cfg = getattr(config, "audio_vae_config", None)
        audio_vae = vm.AudioVAEV2(config=vae_cfg) if vae_cfg else vm.AudioVAEV2()
        ck = torch.load(os.path.join(path, "audiovae.pth"), map_location="cpu", weights_only=True)
        audio_vae.load_state_dict(ck.get("state_dict", ck), strict=False)
        del ck
        with torch.device(device or "mps"):
            model = cls(config, tokenizer, audio_vae, lora_config, device=device)
        model = model.to(vm.get_dtype(model.config.dtype))
        model.audio_vae = model.audio_vae.to(torch.float32)
        model = model.to(model.device)
        gc.collect()
        targets = dict(model.named_parameters())
        targets.update(dict(model.named_buffers()))
        with torch.no_grad(), safe_open(os.path.join(path, "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = targets.get(k)
                if t is not None:
                    t.copy_(f.get_tensor(k).to(t.dtype))
        gc.collect()
        torch.mps.empty_cache()
        return model.eval().optimize(disable=not optimize)

    vm.VoxCPM2Model.from_local = classmethod(from_local)


class ModelVoice:
    """VoxCPM2 loaded once, on cuda / mps / cpu."""

    def __init__(self, device: str) -> None:
        import torch
        from voxcpm import VoxCPM

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.hardware = torch.cuda.get_device_name(0) if device == "cuda" else f"{platform.machine()} {device}"
        if device == "cpu":
            say("no GPU: running on CPU (slow, about 25-120 s per line)")
        if device == "mps":
            lean_mps_loader()
        t = time.time()
        self.model = VoxCPM.from_pretrained(MODEL_ID, load_denoiser=False, optimize=False, device=device)
        self.sample_rate = self.model.tts_model.sample_rate
        say(f"model loaded on {self.hardware} in {time.time() - t:.0f}s")

    def speak(self, text: str, ref: Path, prompt: str, dst: Path) -> None:
        import soundfile as sf

        # Fixed reference wav + its exact transcript on every line = the same voice on every line.
        wav = self.model.generate(text=text, prompt_wav_path=str(ref), prompt_text=prompt,
                                  reference_wav_path=str(ref), **GEN)
        sf.write(str(dst), wav, self.sample_rate)


class SpaceVoice:
    """The same model on the free Hugging Face Space: no install, but a shared CPU queue (minutes per line)."""

    device = "space"
    hardware = f"Hugging Face Space {SPACE}"

    def __init__(self) -> None:
        from gradio_client import Client

        self.client = Client(SPACE, verbose=False)

    def speak(self, text: str, ref: Path, prompt: str, dst: Path, tries: int = 3) -> None:
        from gradio_client import handle_file

        for attempt in range(tries):
            try:
                path = self.client.predict(
                    text=text, control_instruction="", ref_wav=handle_file(str(ref)), use_prompt_text=True,
                    prompt_text_value=prompt, cfg_value=GEN["cfg_value"], do_normalize=False, denoise=False,
                    dit_steps=GEN["inference_timesteps"], api_name="/generate")
                shutil.copy(path, dst)
                return
            except Exception as e:  # noqa: BLE001 - queue full / timeout: wait and retry
                if attempt == tries - 1:
                    raise
                say(f"Space busy ({str(e)[:120]}); retrying in {30 * (attempt + 1)} s")
                time.sleep(30 * (attempt + 1))


def run(job: Path, out: Path, device: str = "auto", install: bool = False, zip_path: Path | None = None,
        backend: str = "") -> dict:
    ensure_ffmpeg(install)
    src = next(p for p in sorted(job.glob("ref.*")) if p.suffix != ".txt")
    prompt = (job / "ref.txt").read_text(encoding="utf-8").strip()
    lines = json.loads((job / "lines.json").read_text(encoding="utf-8"))
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "work").mkdir(exist_ok=True)
    ref = out / "work" / "ref-mono.wav"  # any input format -> the mono 16-bit wav the model reads
    clean_voice._run(clean_voice._ff() + ["-i", str(src), "-ac", "1", "-c:a", "pcm_s16le", str(ref)])

    clean_voice.deep_filter()  # fetch + verify the binary before the slow part
    engine = "space" if device == "space" else "model"
    keys = [line_key(ref, prompt, t, engine) for t in lines]

    def done(i: int, key: str) -> bool:  # raw line from an earlier, interrupted run with the same inputs
        stamp = out / "raw" / f"{i:02d}.key"
        return (out / "raw" / f"{i:02d}.wav").exists() and stamp.exists() and stamp.read_text(encoding="utf-8") == key

    todo = [i for i, k in enumerate(keys, 1) if not done(i, k)]
    voice = None
    if todo:
        if engine == "space":
            voice = SpaceVoice()
        else:
            ensure_voxcpm(install)
            voice = ModelVoice(device)
    report = []
    for i, text in enumerate(lines, 1):
        raw, stamp = out / "raw" / f"{i:02d}.wav", out / "raw" / f"{i:02d}.key"
        t = time.time()
        if i in todo:
            voice.speak(text, ref, prompt, raw)
            if getattr(voice, "device", "") == "mps":
                import torch

                torch.mps.synchronize()
            stamp.write_text(keys[i - 1], encoding="utf-8")
        gen_s = time.time() - t
        rep = clean_voice.clean(raw, out / f"{i:02d}.wav", out / "work" / f"{i:02d}")
        rep.update(line=i, text=text, file=f"{i:02d}.wav", generate_seconds=round(gen_s, 1), reused=i not in todo)
        if engine == "space" and rep["seconds"] > SPACE_MAX_SECONDS:
            rep["warning"] = "the Space may have cut this line at ~8 s: split it into shorter lines"
        report.append(rep)
        say(f"{i:02d}/{len(lines)}  {rep['seconds']:.2f}s  {rep['lufs']:.1f} LUFS  {text[:60]}")
    shutil.rmtree(out / "work", ignore_errors=True)
    result = {"backend": backend, "device": getattr(voice, "device", device), "hardware": getattr(voice, "hardware", ""),
              "model": MODEL_ID, "voxcpm": VOXCPM, "total_seconds": round(time.time() - T0, 1), "lines": report}
    (out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if zip_path:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob("*")):
                if f.is_file() and f.suffix in (".wav", ".json"):
                    z.write(f, f.relative_to(out))
    say("DONE")
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate lines in one fixed voice with VoxCPM2, then clean them.")
    p.add_argument("--job", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu", "space"])
    p.add_argument("--install", action="store_true", help="pip install voxcpm / ffmpeg if missing (cloud VMs)")
    p.add_argument("--zip", type=Path, help="also zip the results here")
    p.add_argument("--backend", default="", help="backend name recorded in report.json")
    args = p.parse_args(argv)
    run(args.job, args.out, args.device, args.install, args.zip, args.backend)
    return 0


if __name__ == "__main__":
    sys.exit(main())
