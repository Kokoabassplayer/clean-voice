# clean-voice

[![Watch the 74-second clean-voice explainer (Thai narration, English subtitles)](docs/clean-voice-explainer.jpg)](https://github.com/Kokoabassplayer/clean-voice/releases/download/v1.0.0/clean-voice-explainer.mp4)

▶ **[Watch the explainer](https://github.com/Kokoabassplayer/clean-voice/releases/download/v1.0.0/clean-voice-explainer.mp4)** (74 s, Thai narration with English subtitles) · [9:16 cut for social](https://github.com/Kokoabassplayer/clean-voice/releases/download/v1.0.0/clean-voice-explainer-9x16.mp4). Its narration was made with this repo on Kaggle's free GPU.

Clean narration in one fixed voice, made on whatever computer you have: an NVIDIA GPU, Google Colab, Kaggle's free GPU, a Mac, or any CPU. Also packaged as two agent skills, so Claude Code (or any agent that reads `SKILL.md` skills) picks the best option for you and does the rest.

- **`clean-voice`**: give it a short recording of a voice, its exact transcript and your lines; get back one clean wav per line, all in that voice, denoised, loudness-matched and trimmed.
- **`gpu-job`**: run any AI job on the best compute you have: probe the machine, pick a backend, run it, leave nothing running.

[ภาษาไทยอยู่ด้านล่าง](#ภาษาไทย)

## Quick start

You need Python 3.9+. Running the model on your own machine also needs [ffmpeg](#install-ffmpeg) and [uv](https://docs.astral.sh/uv/getting-started/installation/) (it fetches the right Python by itself).

1. **Prepare three files**
   - `ref.wav`: 10–20 seconds of the voice you want, one speaker, quiet room, no music. Record your own; only clone a voice with its owner's consent.
   - `ref.txt`: the exact words spoken in `ref.wav`, word for word.
   - `lines.txt`: your narration, one line per line (see [`examples/lines.txt`](examples/lines.txt)).

2. **Ask what this machine can do**

   ```bash
   git clone https://github.com/Kokoabassplayer/clean-voice.git
   python3 clean-voice/scripts/narrate.py doctor --lines lines.txt
   ```

   It checks for an NVIDIA GPU, Apple Silicon and free memory, a signed-in Colab CLI with compute units, Kaggle credentials and ffmpeg, then ranks every option with a time estimate for your lines and marks the best one.

3. **Run**

   ```bash
   python3 clean-voice/scripts/narrate.py run --ref ref.wav --ref-text ref.txt --lines lines.txt --out out/
   ```

   `out/` then holds `01.wav`, `02.wav`, … (cleaned, 48 kHz mono, -16 LUFS), `raw/` (the model's uncleaned output, for comparison) and `report.json`.

   It uses the best option automatically. When the only choices are "free but one manual click" and "slow but automatic", it asks you which. `--backend NAME` forces one, `--save` remembers it (in `~/.config/clean-voice/config.json`).

Already have a recording? Clean it on any OS (needs ffmpeg; the denoiser downloads itself):

```bash
python3 clean-voice/scripts/clean_voice.py my-voice.wav      # writes my-voice.clean.wav
```

## Where it runs

Best first. Every option runs the same model with the same reference and settings, then the same clean chain, so the voice and the sound match whichever one ran.

| Backend | You need | Time for 10 lines | Cost |
|---|---|---|---|
| `cuda`: your NVIDIA GPU (Linux, Windows) | 8 GB+ VRAM, ffmpeg, uv | ~2–3 min (estimate) | free |
| `colab`: Colab GPU, headless | Colab Pro / pay-as-you-go units, the [colab CLI](#colab-cli) | ~5 min (2 lines measured: 4 min) | ~0.1 compute unit |
| `kaggle`: Kaggle GPU, headless | a Kaggle account with a verified phone, the kaggle CLI (see below) | ~5 min (10 lines measured: 4 min 56 s) | free, ~0.07 of ~30 GPU h/week |
| `notebook`: free Colab | a Google account and a browser; you press **Run all** once | ~7 min + your click | free |
| `mac-mps`: Apple Silicon GPU | a 32 GB+ Mac with ~14 GB free | ~2–3 min (estimate) | free |
| `mac-cpu`: Apple Silicon CPU | ~8 GB of free memory | ~5–7 min (24–42 s a line on an M3 Pro) | free |
| `cpu`: any other CPU | ~8 GB of free memory | ~15 min or more (estimate: 1–2 min a line) | free |
| `space`: free Hugging Face Space | nothing to install but ffmpeg | 40 min to an hour or more (1 line measured: 4 min; queue varies) | free |

Local backends build a private Python env (~2 GB) and download the model (~5 GB) on first use; later runs start in seconds. They run under `nice`, count swap in use against free memory, and refuse to load the model when memory is short, so a shared machine stays responsive.

**Why the free Colab tier is a notebook.** The [Colab FAQ](https://research.google.com/colaboratory/faq.html) disallows "bypassing the notebook UI" on runtimes running free of charge, and says GPU access there is "heavily restricted". So for free Colab the tool writes a self-contained notebook (your inputs embedded); you upload it at colab.research.google.com and press Runtime → Run all; it downloads `clean-voice-XXXX.zip`, which the tool picks up from your Downloads folder. With compute units, the `colab` backend drives the GPU from the terminal instead.

**Kaggle.** GPU and internet in Kaggle notebooks need a phone-verified account (kaggle.com → Settings). The free GPU quota is about 30 hours a week, floating with demand, reset weekly; one session runs at most 12 hours. Sign in with `kaggle auth login` (or put a token in `~/.kaggle/`), install the CLI with `uv tool install kaggle`. The run is a private notebook (GPU T4 x2, internet on) that embeds your reference voice, so the tool deletes it as soon as the result is downloaded; it reports the GPU hours used from `kaggle quota`. When `colab` and `kaggle` are both ready, `doctor` picks `kaggle`: free and no slower.

**The Space** ([chenchenaoyang/VoxCPM](https://huggingface.co/spaces/chenchenaoyang/VoxCPM)) runs the same model on a free shared CPU. It can queue for minutes per line and cuts speech at about 8 seconds, so keep lines short. It is the last resort when nothing else works.

## Tested

| Path | Machine | Date | Result |
|---|---|---|---|
| `doctor` | Mac, Apple M3 Pro, 18 GB, macOS, shared with other heavy work | 2026-12-05 | 5 GB truly free (free memory minus swap in use): refuses `mac-cpu` and `mac-mps`, picks `colab` for 2 and 30 lines, `notebook` next |
| `mac-cpu` | Apple M3 Pro CPU | earlier, in the owner's proof kit | 24–42 s a line (bf16). Not re-run here: this Mac was shared with other heavy work |
| `mac-mps` | same 18 GB Mac | 2026-12-05 | ran, but fp32 on MPS pushed the shared Mac deep into swap; MPS now needs a 32 GB+ Mac with 14 GB free |
| `colab`, 2 lines | T4 from the same Mac | 2026-12-05 | 3 min 51 s from session start to stop (model load 123 s, ~6 s a line), 0.09 compute unit, session stopped. Both takes came out peak-limited (true peak at the -1 dBTP ceiling, -18.1 / -17.4 LUFS); the same raw files give the same numbers through the Mac's ffmpeg, so the chain behaves identically on both machines, and `narrate.py` flags such lines for a new take |
| `clean_voice.py` on existing wavs | same Mac (ffmpeg 9) | 2026-12-05 | re-cleaned the Colab raw files: identical LUFS and true peak to the T4's own result |
| `notebook` generation | same Mac | 2026-12-05 | valid nbformat 4, every cell parses, embedded inputs byte-identical; Run all itself is a user step and was not pressed |
| `space`, 1 line | same Mac | 2026-12-05 | one Thai sentence: 3 min 50 s including the one-time client install; 4.34 s at -16.2 LUFS. A 0.7 s one-word line read -18.8 LUFS: too short for loudnorm to measure |
| `kaggle`, 10 lines | GPU T4 x2 notebook from the same Mac | 2026-12-05 | 4 min 56 s from push to cleaned files: running ~5 s after the push, `pip install voxcpm` 75 s, model download 35 s (~5 GB from Hugging Face) + load 23 s, lines 3.0 / 5.7 / 34.8 s (min / median / max; the first line includes CUDA warm-up, the rest 3.0–8.6 s), 0.07 GPU hour. Same per-line speed as the `colab` T4; 9 of 10 lines at -16 ±1 LUFS, one peak-limited take flagged. Only one of the two T4s is used. A second run with the fixed script: 4 min 24 s (15 s polling), 0.06 GPU hour, notebook deleted after download |
| `cuda`, `cpu` (non-Mac); a Windows or Linux machine as the local host | — | — | **not tested yet**: written to the same pattern (the Colab and Kaggle runs did exercise the job and clean chain on Linux x86_64) |

The clean chain's deep-filter binaries for macOS (arm64, x86_64), Linux (x86_64, aarch64, armv7) and Windows (x86_64) were checked against their pinned SHA-256 on 2026-12-05; only the macOS arm64 and Linux x86_64 (on Colab) binaries were run.

## The clean-voice method

The cleaning chain is the method of **Nuttapong Buttprom** ([@Kokoabassplayer](https://github.com/Kokoabassplayer)), shared here so anyone can make broadcast-ready narration. Voice-cloning models like [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) sound natural but often come out with hiss, room tone and uneven loudness. Nuttapong's chain fixes that on every line:

1. **48 kHz mono 16-bit** with ffmpeg, so every file starts from the same format.
2. **[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) 0.5.6 at full strength**, using the official `deep-filter` release binary for your OS (pinned by SHA-256). Nothing else: no EQ, no high-pass, no other denoiser. DeepFilterNet alone keeps the voice natural.
3. **Two-pass loudnorm** to -16 LUFS, -1 dBTP true peak, LRA 11: pass one measures, pass two applies the measured values linearly, so the voice is not compressed.
4. **Silence trim**: keep 0.08 s before speech and 0.14 s after it, with a 10 ms fade-in and a 20 ms fade-out, so lines butt together cleanly in an edit.

**Why the voice stays the same.** Every line is generated from the same reference wav plus its exact transcript. VoxCPM2 treats the pair as a prompt to continue, so it keeps the speaker, tone and pace on every line. A wrong or partial transcript makes the voice drift; a new reference makes a new voice.

## Setup notes

### Install ffmpeg

| OS | Command |
|---|---|
| macOS | `brew install ffmpeg` ([Homebrew](https://brew.sh)) |
| Ubuntu / Debian | `sudo apt install ffmpeg` |
| Fedora | `sudo dnf install ffmpeg` |
| Windows | `winget install Gyan.FFmpeg`, then open a new terminal |

Only local backends and `clean_voice.py` need it; Colab, Kaggle and the notebook clean on the cloud machine.

### Colab CLI

```bash
uv tool install google-colab-cli     # or: pipx install google-colab-cli
colab usage                          # first run prints a Google URL: approve it, paste the code back
```

With Colab Pro a T4 costs about 1.3 compute units per hour; a run takes 4–6 minutes, about 0.1 unit. The session is always stopped at the end, even on failure.

### Limits

- **Voice quality** depends on the reference: a clean, quiet 10–20 s recording works best. Thai and English both work well.
- **Consent.** Clone your own voice, or a voice whose owner agreed. This repo ships no voice.

## Install as agent skills

**Claude Code**

```bash
git clone https://github.com/Kokoabassplayer/clean-voice.git
cd clean-voice
mkdir -p ~/.claude/skills
cp -R skills/gpu-job skills/clean-voice ~/.claude/skills/
cp -R scripts ~/.claude/skills/clean-voice/
```

Then ask: *"Make narration of lines.txt in the voice of ref.wav"* or *"Run this model on the best GPU I have"*. The agent runs `doctor`, tells you what it picked and why, and asks only when the choice is yours.

**Other agents.** Agents that read `SKILL.md` skills: copy the same two folders (with `scripts/` inside `clean-voice/`) into that agent's skills folder. Agents without skill support: add a line to your `AGENTS.md` such as *"For GPU jobs follow `skills/gpu-job/SKILL.md`; for narration follow `skills/clean-voice/SKILL.md`."*

## Files

```
skills/clean-voice/SKILL.md   fixed-voice narration + cleaning (agent skill)
skills/gpu-job/SKILL.md       run any AI job on the best compute you have (agent skill)
skills/gpu-job/*.md           one recipe per backend: local, colab, kaggle, notebook
scripts/narrate.py            the one command: doctor, run (every backend), collect
scripts/doctor.py             probes the machine, ranks backends, estimates time, remembers the choice
scripts/voice_job.py          generation + cleaning; the same file runs on every backend
scripts/clean_voice.py        the clean chain; also a local CLI for any audio file
examples/lines.txt            sample lines
docs/clean-voice-explainer.jpg  video thumbnail (the videos are v1.0.0 release assets)
```

---

## ภาษาไทย

▶ [ดูวิดีโออธิบาย 74 วินาที](https://github.com/Kokoabassplayer/clean-voice/releases/download/v1.0.0/clean-voice-explainer.mp4) (บรรยายไทย ซับอังกฤษ) · [แนวตั้ง 9:16](https://github.com/Kokoabassplayer/clean-voice/releases/download/v1.0.0/clean-voice-explainer-9x16.mp4)

ทำเสียงบรรยายเสียงเดียวกันทุกบรรทัด เสียงสะอาด บนเครื่องที่คุณมีอยู่แล้ว ไม่ว่าจะเป็นการ์ดจอ NVIDIA, Google Colab, GPU ฟรีของ Kaggle, เครื่อง Mac หรือ CPU ธรรมดา และแพ็กเป็น agent skill สองตัว ให้ Claude Code (หรือ agent ที่อ่าน `SKILL.md` ได้) เลือกทางที่ดีที่สุดให้และทำต่อจนเสร็จ

- **`clean-voice`**: ให้ไฟล์เสียงต้นแบบสั้น ๆ คำพูดในไฟล์นั้นแบบตรงทุกคำ และบทที่จะพูด แล้วได้ไฟล์ wav สะอาดบรรทัดละไฟล์ เป็นเสียงเดียวกันหมด ลดเสียงรบกวน ปรับความดังเท่ากัน และตัดช่วงเงียบแล้ว
- **`gpu-job`**: รันงาน AI อะไรก็ได้บนเครื่องที่ดีที่สุดที่คุณมี: ตรวจเครื่อง เลือกทาง รัน แล้วปิดทุกอย่างให้เรียบร้อย

### เริ่มใช้ใน 3 ขั้น

ต้องมี Python 3.9 ขึ้นไป ถ้าจะรันโมเดลบนเครื่องตัวเอง ต้องมี [ffmpeg](#install-ffmpeg) และ [uv](https://docs.astral.sh/uv/getting-started/installation/) ด้วย (uv จะหา Python เวอร์ชันที่ใช้ได้ให้เอง)

1. **เตรียมไฟล์ 3 ไฟล์**
   - `ref.wav`: เสียงที่ต้องการ ยาว 10–20 วินาที คนพูดคนเดียว ห้องเงียบ ไม่มีดนตรี อัดเสียงตัวเอง และโคลนเสียงคนอื่นเฉพาะเมื่อเจ้าของเสียงยินยอม
   - `ref.txt`: คำพูดใน `ref.wav` แบบตรงทุกคำ
   - `lines.txt`: บทบรรยาย บรรทัดละประโยค (ดูตัวอย่างที่ [`examples/lines.txt`](examples/lines.txt))

2. **ถามว่าเครื่องนี้ทำอะไรได้บ้าง**

   ```bash
   git clone https://github.com/Kokoabassplayer/clean-voice.git
   python3 clean-voice/scripts/narrate.py doctor --lines lines.txt
   ```

   จะตรวจว่ามีการ์ดจอ NVIDIA ไหม เป็น Mac ชิป Apple และมีหน่วยความจำว่างพอไหม Colab CLI ล็อกอินและมี compute unit ไหม มีบัญชี Kaggle ในเครื่องไหม และมี ffmpeg ไหม แล้วเรียงทุกทางเลือกพร้อมเวลาโดยประมาณสำหรับบทของคุณ และทำเครื่องหมายทางที่ดีที่สุด

3. **รัน**

   ```bash
   python3 clean-voice/scripts/narrate.py run --ref ref.wav --ref-text ref.txt --lines lines.txt --out out/
   ```

   จะได้ `out/01.wav`, `02.wav`, … (สะอาดแล้ว 48 kHz mono -16 LUFS) โฟลเดอร์ `raw/` (เสียงดิบจากโมเดลไว้เทียบ) และ `report.json`

   ระบบเลือกทางที่ดีที่สุดให้เอง ถ้าเหลือแค่ "ฟรีแต่ต้องกดเองหนึ่งครั้ง" กับ "ช้าแต่อัตโนมัติ" จะถามคุณก่อน ใช้ `--backend ชื่อ` เพื่อบังคับเลือก และ `--save` เพื่อจำไว้ใช้ครั้งต่อไป

มีไฟล์เสียงอยู่แล้ว? ทำความสะอาดได้ทุกระบบปฏิบัติการ (ต้องมี ffmpeg ส่วนตัวลดเสียงรบกวนจะดาวน์โหลดเอง):

```bash
python3 clean-voice/scripts/clean_voice.py my-voice.wav      # ได้ไฟล์ my-voice.clean.wav
```

### รันได้ที่ไหนบ้าง

เรียงจากดีที่สุด ทุกทางใช้โมเดลเดียวกัน เสียงต้นแบบเดียวกัน ค่าเดียวกัน และทำความสะอาดแบบเดียวกัน เสียงที่ได้จึงเหมือนกันไม่ว่าจะรันที่ไหน

| ทางเลือก | ต้องมี | เวลาสำหรับ 10 บรรทัด | ค่าใช้จ่าย |
|---|---|---|---|
| `cuda`: การ์ดจอ NVIDIA ของคุณ (Linux, Windows) | VRAM 8 GB ขึ้นไป, ffmpeg, uv | ~2–3 นาที (ประมาณการ) | ฟรี |
| `colab`: GPU ของ Colab สั่งจาก terminal | Colab Pro หรือ compute unit แบบจ่ายตามใช้, [colab CLI](#colab-cli) | ~5 นาที | ~0.1 compute unit |
| `kaggle`: GPU ของ Kaggle สั่งจาก terminal | บัญชี Kaggle ที่ยืนยันเบอร์โทรแล้ว, kaggle CLI (ดูด้านล่าง) | ~5 นาที (วัดจริง 10 บรรทัด: 4 นาที 56 วินาที) | ฟรี ใช้ ~0.07 จากโควตา ~30 ชม./สัปดาห์ |
| `notebook`: Colab ฟรี | บัญชี Google และเบราว์เซอร์ คุณกด **Run all** เองหนึ่งครั้ง | ~7 นาที + เวลาที่คุณกด | ฟรี |
| `mac-mps`: GPU ของ Mac ชิป Apple | Mac แรม 32 GB ขึ้นไป และว่าง ~14 GB | ~2–3 นาที (ประมาณการ) | ฟรี |
| `mac-cpu`: CPU ของ Mac ชิป Apple | หน่วยความจำว่าง ~8 GB | ~5–7 นาที (บรรทัดละ 24–42 วินาทีบน M3 Pro) | ฟรี |
| `cpu`: CPU เครื่องอื่น | หน่วยความจำว่าง ~8 GB | ~15 นาทีขึ้นไป (ประมาณการ: บรรทัดละ 1–2 นาที) | ฟรี |
| `space`: Hugging Face Space ฟรี | ไม่ต้องติดตั้งอะไร นอกจาก ffmpeg | ชั่วโมงขึ้นไป (บรรทัดละหลายนาที คิวใช้ร่วมกัน) | ฟรี |

ทางที่รันในเครื่องจะสร้าง Python env ส่วนตัว (~2 GB) และดาวน์โหลดโมเดล (~5 GB) ในครั้งแรก ครั้งต่อไปเริ่มได้ในไม่กี่วินาที รันด้วย `nice` นับ swap ที่ใช้อยู่หักออกจากหน่วยความจำว่าง และไม่โหลดโมเดลถ้าหน่วยความจำไม่พอ เครื่องที่ใช้ร่วมกับงานอื่นจึงไม่ค้าง

**ทำไม Colab ฟรีต้องเป็น notebook** [Colab FAQ](https://research.google.com/colaboratory/faq.html) ห้าม "bypassing the notebook UI" (ข้ามหน้า notebook) บน runtime ที่ใช้ฟรี และบอกว่า GPU ในแบบฟรี "heavily restricted" (จำกัดมาก) เครื่องมือนี้จึงเขียน notebook ที่มีไฟล์ของคุณฝังอยู่ในตัว ให้คุณอัปโหลดที่ colab.research.google.com แล้วกด Runtime → Run all เมื่อเสร็จจะดาวน์โหลด `clean-voice-XXXX.zip` ให้ และเครื่องมือจะหยิบจากโฟลเดอร์ Downloads ไปใช้ต่อเอง ถ้ามี compute unit ทาง `colab` จะสั่ง GPU จาก terminal ได้เลย

**Kaggle** การเปิด GPU และอินเทอร์เน็ตใน notebook ของ Kaggle ต้องยืนยันเบอร์โทรศัพท์ก่อน (kaggle.com → Settings) โควตา GPU ฟรีประมาณ 30 ชั่วโมงต่อสัปดาห์ ขึ้นลงตามความต้องการใช้ รีเซ็ตทุกสัปดาห์ หนึ่ง session รันได้ไม่เกิน 12 ชั่วโมง ล็อกอินด้วย `kaggle auth login` (หรือวาง token ไว้ใน `~/.kaggle/`) และติดตั้ง CLI ด้วย `uv tool install kaggle` งานจะเป็น notebook ส่วนตัว (GPU T4 x2 เปิดอินเทอร์เน็ต) ที่ฝังเสียงต้นแบบของคุณไว้ เครื่องมือจึงลบ notebook ทิ้งทันทีที่ดาวน์โหลดผลเสร็จ และรายงานชั่วโมง GPU ที่ใช้จาก `kaggle quota` ถ้า `colab` และ `kaggle` พร้อมทั้งคู่ `doctor` จะเลือก `kaggle` เพราะฟรีและไม่ช้ากว่า

**Space** ([chenchenaoyang/VoxCPM](https://huggingface.co/spaces/chenchenaoyang/VoxCPM)) รันโมเดลเดียวกันบน CPU ฟรีที่ใช้ร่วมกัน อาจต้องรอคิวบรรทัดละหลายนาที และตัดเสียงที่ประมาณ 8 วินาที ให้เขียนบรรทัดสั้น ๆ ใช้เป็นทางสุดท้ายเมื่อทางอื่นใช้ไม่ได้

### ผลการทดสอบ

ดูตาราง [Tested](#tested) ด้านบน ทดสอบแล้วบน Mac ชิป M3 Pro (18 GB) เมื่อ 2026-12-05 ได้แก่ `doctor`, `colab` 2 บรรทัด, การสร้าง `notebook` (ตรวจไฟล์แล้ว แต่ไม่ได้กด Run all แทนผู้ใช้), `space` 1 บรรทัด และ `kaggle` 10 บรรทัด (4 นาที 56 วินาที, บรรทัดละ ~5.7 วินาทีเท่ากับ T4 ของ Colab, ใช้ 0.07 ชั่วโมง GPU)

- `mac-cpu`: ใช้ผลเดิมจาก proof kit ของเจ้าของ บรรทัดละ 24–42 วินาทีบน M3 Pro ไม่ได้รันซ้ำเพราะเครื่องใช้ร่วมกับงานหนักอื่น
- `mac-mps`: รันได้ แต่บน Mac 18 GB ที่ใช้ร่วมกับงานอื่นทำให้ swap เกือบเต็ม จึงกำหนดให้ใช้ได้เฉพาะ Mac แรม 32 GB ขึ้นไป
- **ยังไม่ได้ทดสอบ**: `cuda`, `cpu` บนเครื่องที่ไม่ใช่ Mac และการใช้ Windows หรือ Linux เป็นเครื่องหลัก

### วิธีทำเสียงให้สะอาด (clean-voice method)

ขั้นตอนทำความสะอาดเสียงชุดนี้เป็นวิธีของ **ณัฐพงษ์ บุตรพรหม (Nuttapong Buttprom)** ([@Kokoabassplayer](https://github.com/Kokoabassplayer)) ที่แบ่งปันไว้ให้ทุกคนทำเสียงบรรยายคุณภาพพร้อมใช้งานได้ โมเดลโคลนเสียงอย่าง [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) ให้เสียงเป็นธรรมชาติ แต่มักมีเสียงซ่า เสียงห้อง และความดังไม่เท่ากัน วิธีนี้แก้ทุกบรรทัดด้วย 4 ขั้น:

1. **แปลงเป็น 48 kHz mono 16-bit** ด้วย ffmpeg ให้ทุกไฟล์เริ่มจากรูปแบบเดียวกัน
2. **[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) 0.5.6 เต็มกำลัง** ใช้ไบนารี `deep-filter` ทางการตามระบบปฏิบัติการ (ตรวจ SHA-256) แค่ตัวเดียวพอ ไม่ใส่ EQ ไม่ตัดเสียงต่ำ ไม่ใช้ตัวลดเสียงอื่น เสียงจึงยังเป็นธรรมชาติ
3. **ปรับความดัง 2 รอบ (two-pass loudnorm)** ไปที่ -16 LUFS, true peak -1 dBTP, LRA 11 รอบแรกวัด รอบสองปรับแบบ linear ตามค่าที่วัดได้ เสียงจึงไม่ถูกบีบ
4. **ตัดช่วงเงียบ** เหลือ 0.08 วินาทีก่อนพูด และ 0.14 วินาทีหลังพูด พร้อม fade-in 10 ms และ fade-out 20 ms ต่อกันในงานตัดต่อได้เนียน

**ทำไมเสียงเหมือนเดิมทุกบรรทัด** ทุกบรรทัดสร้างจากไฟล์เสียงต้นแบบไฟล์เดียวกัน คู่กับคำพูดในไฟล์นั้นแบบตรงทุกคำ VoxCPM2 จะพูดต่อจากต้นแบบ จึงคงผู้พูด น้ำเสียง และจังหวะไว้ทุกบรรทัด ถ้าคำพูดใน `ref.txt` ไม่ตรง เสียงจะเพี้ยน ถ้าเปลี่ยนไฟล์ต้นแบบ เสียงก็จะเปลี่ยน

### ติดตั้ง ffmpeg และ Colab CLI

- ffmpeg: macOS `brew install ffmpeg` · Ubuntu/Debian `sudo apt install ffmpeg` · Fedora `sudo dnf install ffmpeg` · Windows `winget install Gyan.FFmpeg` แล้วเปิด terminal ใหม่ (ใช้เฉพาะตอนรันในเครื่องและ `clean_voice.py` ส่วน Colab, Kaggle และ notebook ทำความสะอาดบนเครื่องคลาวด์)
- Colab CLI: `uv tool install google-colab-cli` แล้ว `colab usage` ครั้งแรกจะขึ้นลิงก์ Google ให้กดอนุญาตแล้ววางโค้ดกลับมา กับ Colab Pro ใช้ T4 ประมาณ 1.3 compute unit ต่อชั่วโมง รันหนึ่งครั้ง 4–6 นาที ประมาณ 0.1 unit และ session จะถูกปิดให้เสมอแม้มีอะไรผิดพลาด

### ข้อจำกัด

- **คุณภาพเสียง** ขึ้นกับไฟล์ต้นแบบ ไฟล์ที่สะอาด เงียบ ยาว 10–20 วินาทีให้ผลดีที่สุด ใช้ได้ดีทั้งภาษาไทยและอังกฤษ
- **ความยินยอม** โคลนเสียงตัวเอง หรือเสียงที่เจ้าของอนุญาตเท่านั้น repo นี้ไม่มีไฟล์เสียงให้

### ติดตั้งเป็น agent skill

**Claude Code**

```bash
git clone https://github.com/Kokoabassplayer/clean-voice.git
cd clean-voice
mkdir -p ~/.claude/skills
cp -R skills/gpu-job skills/clean-voice ~/.claude/skills/
cp -R scripts ~/.claude/skills/clean-voice/
```

จากนั้นสั่งได้เลย เช่น *"ทำเสียงบรรยาย lines.txt ด้วยเสียงจาก ref.wav"* หรือ *"รันโมเดลนี้บน GPU ที่ดีที่สุดที่ฉันมี"* agent จะรัน `doctor` บอกว่าเลือกทางไหนเพราะอะไร และถามเฉพาะเมื่อเป็นเรื่องที่คุณต้องตัดสินใจ

**agent อื่น** ถ้าอ่าน skill แบบ `SKILL.md` ได้ ให้คัดลอกสองโฟลเดอร์เดียวกัน (โดยมี `scripts/` อยู่ใน `clean-voice/`) ไปไว้ในโฟลเดอร์ skill ของ agent นั้น ถ้าไม่รองรับ skill ให้เพิ่มบรรทัดใน `AGENTS.md` เช่น *"งาน GPU ให้ทำตาม `skills/gpu-job/SKILL.md` งานเสียงบรรยายให้ทำตาม `skills/clean-voice/SKILL.md`"*

---

MIT License. DeepFilterNet, VoxCPM2, the Colab CLI and the Kaggle CLI are separate projects under their own licenses.
