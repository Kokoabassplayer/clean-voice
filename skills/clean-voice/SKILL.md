---
name: clean-voice
description: Make narration or voiceover in ONE fixed cloned voice (VoxCPM2), then clean every line (DeepFilterNet, -16 LUFS, trimmed), on whatever compute the user has (NVIDIA GPU, Colab, Kaggle, free Colab notebook, Mac, CPU). Use when the user wants text spoken in a consistent voice, a voice cloned from a reference recording, or an existing voice file denoised and loudness-matched.
---

# Clean narrator voice

The scripts are in `scripts/` beside this file (installed skill) or at the repository root (cloned repo):

- `narrate.py`: lines of text → cleaned wavs in the cloned voice. `narrate.py doctor` ranks where this machine can run the model; `narrate.py run` runs it there.
- `clean_voice.py`: clean an existing audio file locally. Needs ffmpeg; fetches the `deep-filter` binary itself.

The **clean chain** (the clean-voice method by Nuttapong Buttprom), applied to every line: 48 kHz mono 16-bit → DeepFilterNet 0.5.6 at full strength → two-pass loudnorm to -16 LUFS / -1 dBTP / LRA 11 → silence trimmed to 0.08 s before and 0.14 s after speech, with 10 ms / 20 ms fades. The chain is fixed: keep every step and setting as written, so every file sounds like every other file the method has made. Every backend runs the same `voice_job.py`, so the voice and the sound match whichever backend ran.

## Make narration

1. **Collect the inputs.** All three are required:
   - **reference**: a 10–20 s recording of the voice, one speaker, quiet room, no music. The user records their own or brings one they have the right to use. Cloning someone's voice needs that person's consent.
   - **transcript**: the EXACT words spoken in the reference, as a text file, every word including fillers. The model uses the pair as a continuation prompt, so a wrong transcript makes the voice drift.
   - **lines**: a text file, one narration line per line, each one or two sentences.

   Done when all three files exist and the user has confirmed the transcript matches the recording word for word.

2. **Choose where it runs**: `python3 scripts/narrate.py doctor --lines lines.txt`. It probes the machine (NVIDIA GPU, Apple Silicon and free memory, a signed-in `colab` CLI with units, Kaggle credentials, ffmpeg), ranks the backends with a time estimate for these lines, and marks its pick with `*`.
   - It printed a pick: tell the user the one-paragraph summary and go on.
   - It printed `QUESTION:`: ask the user exactly that question with its options and times, then use their answer as `--backend X --save`.
   - A better backend is one step away (status `setup`, e.g. sign in to Colab, install ffmpeg): mention the step in one line; the user decides.

   Done when the backend is settled.

3. **Run** (allow up to 60 minutes; run it in the background for long jobs):

   ```bash
   python3 scripts/narrate.py run --ref ref.wav --ref-text ref.txt --lines lines.txt --out out/
   ```

   `--backend auto` (the default) takes the saved choice, else the doctor's pick; exit code 3 means it needs the user's answer to its printed question. Per backend:
   - **cuda / mac-mps / mac-cpu / cpu**: the first run builds a private Python env (~2 GB) and downloads the model (~5 GB); later runs start in seconds. It runs under `nice` and falls back from MPS to CPU when memory is short.
   - **colab**: starts a T4, runs, downloads and stops the session, on failure too. Done when it prints `stopped Colab session`; confirm `colab sessions` lists none of yours.
   - **kaggle**: pushes a private notebook (GPU T4 x2), polls, downloads, then deletes the notebook (it embeds the reference voice) and prints the GPU hours used. Needs a phone-verified Kaggle account with GPU quota left (details: the gpu-job skill's `kaggle.md`). Done when it prints `deleted the private Kaggle notebook`.
   - **notebook**: writes `out/clean-voice-XXXX.ipynb` and prints the user's steps (upload to Colab, Runtime → Run all). Relay them exactly, then let the command keep waiting: it picks up the zip from `~/Downloads` by itself. If it times out, run `narrate.py collect PATH/TO/clean-voice-XXXX.zip --out out/`.
   - **space**: no install, but minutes per line in a shared queue, and lines over ~8 s are cut; split long lines first.

   Done when it prints `N cleaned lines in out/`.

4. **Verify** `out/report.json`. Every line has `lufs` within -16 ± 1, no `warning`, and a plausible `seconds` for its text (roughly 0.05–0.1 s per Thai character, 0.3–0.5 s per English word). A line far too long or short usually means the model rambled or cut off: rerun just that line (a lines file with that one line). Two kinds of line read below target for known reasons; neither is fixed by changing the chain:
   - **peak-limited take**: `true_peak_db` at -1.0 with `lufs` below -17. The take has sharp peaks and the chain never compresses. Regenerate that line into a new `--out` folder (each run is a new take) and keep the take that lands on target.
   - **very short line** (under ~1.5 s): loudnorm has too little audio to measure. Merge it with its neighbour.

   Done when every line passes, or the user accepted the remaining lines knowing why.

5. **Report** to the user: the folder, one row per line (file, seconds, LUFS, text), the backend and time it took, Colab units used if any, and that `out/raw/` holds the uncleaned model output for before/after listening.

## Clean an existing file

```bash
python3 scripts/clean_voice.py recording.wav            # writes recording.clean.wav
python3 scripts/clean_voice.py a.wav b.m4a -o cleaned/  # many files
```

Report the printed seconds / LUFS / trimmed silence per file. The same chain works on any speech recording: podcast lines, voice memos, other TTS output. Missing ffmpeg: the error names the install command for this OS.

## Same voice on every line

Each line is generated from the same reference wav plus the same exact transcript (`prompt_wav_path` + `prompt_text` + `reference_wav_path` in VoxCPM2, cfg 2.0, 10 steps). Changing the reference between runs changes the voice. For a long project, keep one reference pair and reuse it for every batch.
