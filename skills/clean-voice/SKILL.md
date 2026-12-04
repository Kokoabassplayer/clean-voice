---
name: clean-voice
description: Make narration or voiceover in ONE fixed cloned voice (VoxCPM2 on a Colab GPU), then clean every line (DeepFilterNet, -16 LUFS, trimmed). Use when the user wants text spoken in a consistent voice, a voice cloned from a reference recording, or an existing voice file denoised and loudness-matched.
---

# Clean narrator voice

Two scripts do the work. Find them in `scripts/` beside this file (installed skill) or at the repository root (cloned repo):

- `colab_voice.py`: lines of text → cleaned wavs in the cloned voice. Runs the model AND the clean chain on a Colab GPU, so the machine only needs Python and the signed-in `colab` CLI.
- `clean_voice.py`: clean an existing audio file locally. Needs ffmpeg; fetches the `deep-filter` binary itself.

The **clean chain** (the clean-voice method by Nuttapong "Ko" Buttprom), applied to every line: 48 kHz mono 16-bit → DeepFilterNet 0.5.6 at full strength → two-pass loudnorm to -16 LUFS / -1 dBTP / LRA 11 → silence trimmed to 0.08 s before and 0.14 s after speech, with 10 ms / 20 ms fades. The chain is fixed: keep every step and setting as written, with no EQ, high-pass or other denoiser added, so every file sounds like every other file the method has made.

## Make narration

1. **Collect the inputs.** All three are required:
   - **reference**: a 10–20 s recording of the voice, one speaker, quiet room, no music. The user records their own or brings one they have the right to use. Cloning someone's voice needs that person's consent.
   - **transcript**: the EXACT words spoken in the reference, as a text file. Every word matches, including fillers. The model uses the pair as a continuation prompt, so a wrong transcript makes the voice drift.
   - **lines**: a text file, one narration line per line. Keep each line to one or two sentences; split longer ones.

   Done when all three files exist and the user has confirmed the transcript matches the recording word for word.

2. **Check the GPU budget**: `colab usage`. A run costs about 0.1–0.2 compute units (model load ~2–3 min, then a few seconds per line on a T4). If the CLI is missing or not signed in, follow the `colab-gpu` skill first.

3. **Run** (allow 10 minutes; do not set a short timeout):

   ```bash
   python3 scripts/colab_voice.py --ref ref.wav --ref-text ref.txt --lines lines.txt --out out/
   ```

   It starts a T4 session, uploads the inputs, generates and cleans every line, downloads the results and stops the session, on failure too. Done when it prints `N cleaned lines in out/` and `stopped Colab session`.

4. **Verify** `out/report.json`. Each line must have `lufs` within -16 ± 1 and a plausible `seconds` for its text (roughly 0.05–0.1 s per Thai character, 0.3–0.5 s per English word). A line far too long or short usually means the model rambled or cut off: rerun just that line (a lines file with that one line). Done when every line passes.

5. **Report** to the user: the folder, one row per line (file, seconds, LUFS, text), compute units used, and that `out/raw/` holds the uncleaned model output for before/after listening.

## Clean an existing file

```bash
python3 scripts/clean_voice.py recording.wav            # writes recording.clean.wav
python3 scripts/clean_voice.py a.wav b.m4a -o cleaned/  # many files
```

Report the printed seconds / LUFS / trimmed silence per file. The same chain works on any speech recording: podcast lines, voice memos, other TTS output.

## Same voice on every line

Each line is generated from the same reference wav plus the same exact transcript (`prompt_wav_path` + `prompt_text` + `reference_wav_path` in VoxCPM2). Changing the reference between runs changes the voice. For a long project, keep one reference pair and reuse it for every batch.
