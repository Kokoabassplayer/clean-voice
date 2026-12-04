---
name: gpu-job
description: Run an AI job (TTS, transcription, image or LLM inference) on the best compute the user has: a local NVIDIA GPU, Colab compute units, Kaggle's free GPU, a free Colab notebook the user runs, an Apple Silicon Mac, or CPU. Use when a job needs a GPU, the machine has none, or the user mentions Colab, Kaggle, a T4 or compute units.
---

# Run an AI job on the best compute you have

Every user has different constraints: a gaming PC, a Colab subscription, only a laptop. Probe first, pick the best fit, run it with the matching recipe, and leave nothing running.

## 1. Probe

```bash
python3 scripts/doctor.py --json -n 1
```

`doctor.py` sits in the clean-voice skill's `scripts/` (installed) or the repository's `scripts/`. Read `facts` (OS, CPU, RAM and free RAM, `nvidia` name and VRAM, `apple_silicon`, `colab.signed_in` and `colab.units`, `kaggle.credentials`, `ffmpeg`) and each backend's `status` in `ranked`: `ready`, `setup` (one step away; `fix` says which) or `no`. Its time estimates are for the voice model; scale them for your job.

Done when you know which backends are `ready` for this machine.

## 2. Pick

Take the first row that fits the job, best first:

| Backend | Fits when | Cost | Recipe |
|---|---|---|---|
| local NVIDIA (`cuda`) | NVIDIA GPU with enough VRAM for the model | free | [local.md](local.md) |
| Colab units (`colab`) | colab CLI signed in, balance ≥ 0.5 unit | ~1.3 units/hour on a T4 | [colab.md](colab.md) |
| Kaggle (`kaggle`) | Kaggle credentials on this machine | free, ~30 GPU hours/week | [kaggle.md](kaggle.md) |
| free Colab notebook (`notebook`) | a GPU is needed and the user can press Run all once | free | [notebook.md](notebook.md) |
| Apple Silicon (`mac-mps`, `mac-cpu`) | MPS when free memory covers the model in fp32 plus margin, else CPU | free | [local.md](local.md) |
| CPU (`cpu`) | small model or few items | free | [local.md](local.md) |

- A free option that finishes no later than a paid one wins: a 2-line job on a capable Mac beats renting a Colab T4.
- Pick by yourself and tell the user in one sentence which backend and why, with the time estimate.
- **Ask one question** when the real choice is the user's: free but one manual step (the notebook) versus slow but automatic (CPU), or spending paid units on a long job. Give both options with their times. Remember the answer for next time (clean-voice: `doctor.py --choose BACKEND`).

Done when one backend is chosen and the user knows which and why.

## 3. Run

Follow the chosen recipe file. All recipes share one shape: package the job as one script that installs its own packages, prints progress with `flush=True`, writes every result into ONE zip, and prints `DONE`. The same script then runs unchanged on every backend, so results match whichever one ran.

Done when the zip is unpacked locally and its contents check out.

## 4. Clean up and report

- Nothing of yours still runs or bills: `colab sessions` lists none of your sessions; a Kaggle run has finished; a local process has exited.
- Report: backend used, wall time, and cost (Colab units before minus after; Kaggle GPU hours used).
