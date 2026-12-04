"""Runs ON the Colab VM (sent by colab_voice.py through `colab exec -f`). Not meant to be run locally.

Reads /content/ccv_ref.*, /content/ccv_ref.txt, /content/ccv_lines.json and /content/clean_voice.py (all
uploaded by colab_voice.py), clones the reference voice with VoxCPM2 for every line, runs the clean chain
on each raw line, and zips everything to /content/ccv_out.zip.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
OUT = "/content/ccv_out"
VOXCPM = "voxcpm==2.0.3"


def say(*parts):
    print(f"[{time.time() - T0:6.1f}s]", *parts, flush=True)


say("installing", VOXCPM, "(about 1-2 min)")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", VOXCPM, "soundfile"], check=True)
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from voxcpm import VoxCPM  # noqa: E402

sys.path.insert(0, "/content")
import clean_voice  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
say("device:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU only (slow: ask for --gpu T4)")

ref_src = glob.glob("/content/ccv_ref.*")
ref_src = [p for p in ref_src if not p.endswith(".txt")][0]
ref = "/content/ccv_ref_mono.wav"  # any input format -> mono 16-bit wav the model reads
subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", ref_src,
                "-ac", "1", "-c:a", "pcm_s16le", ref], check=True)
prompt = open("/content/ccv_ref.txt", encoding="utf-8").read().strip()
lines = json.load(open("/content/ccv_lines.json", encoding="utf-8"))

clean_voice.deep_filter()  # fetch + verify the binary before the slow part
t = time.time()
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device=device)
say(f"model loaded in {time.time() - t:.0f}s")

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/raw", exist_ok=True)
report = []
for i, text in enumerate(lines, 1):
    t = time.time()
    # Fixed reference wav + its exact transcript on every line = the same voice on every line.
    wav = model.generate(text=text, prompt_wav_path=ref, prompt_text=prompt, reference_wav_path=ref,
                         cfg_value=2.0, inference_timesteps=10)
    raw = f"{OUT}/raw/{i:02d}.wav"
    sf.write(raw, wav, model.tts_model.sample_rate)
    gen_s = time.time() - t
    rep = clean_voice.clean(clean_voice.Path(raw), clean_voice.Path(f"{OUT}/{i:02d}.wav"))
    rep.update(line=i, text=text, file=f"{i:02d}.wav", generate_seconds=round(gen_s, 1))
    report.append(rep)
    say(f"{i:02d}/{len(lines)}  {rep['seconds']:.2f}s  {rep['lufs']:.1f} LUFS  {text[:60]}")

json.dump({"device": device, "total_seconds": round(time.time() - T0, 1), "lines": report},
          open(f"{OUT}/report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
if os.path.exists("/content/ccv_out.zip"):
    os.remove("/content/ccv_out.zip")
shutil.make_archive("/content/ccv_out", "zip", OUT)
say("DONE")
