# colab-clean-voice

Clean narration in one fixed voice, made on a Google Colab GPU from your terminal. Also packaged as two agent skills, so Claude Code (or any agent that reads `SKILL.md` skills) can do it for you.

- **`colab-gpu`**: run any AI GPU job on Colab from the terminal: rent a T4, upload, run, download, always stop.
- **`clean-voice`**: give it a short recording of a voice, its exact transcript and your lines; get back one clean wav per line, all in that voice, denoised, loudness-matched and trimmed.

[ภาษาไทยอยู่ด้านล่าง](#ภาษาไทย)

## Quick start

You need Python 3.9+ and a Google account with Colab Pro (see [Costs and limits](#costs-and-limits)). Nothing else is installed locally: the model, the denoiser and ffmpeg all run on Colab.

1. **Install and sign in to the Colab CLI**

   ```bash
   uv tool install google-colab-cli     # or: pipx install google-colab-cli
   colab usage                          # first run prints a Google URL: approve it, paste the code back
   ```

2. **Prepare three files**
   - `ref.wav`: 10–20 seconds of the voice you want, one speaker, quiet room, no music. Record your own; only clone a voice with its owner's consent.
   - `ref.txt`: the exact words spoken in `ref.wav`, word for word.
   - `lines.txt`: your narration, one line per line (see [`examples/lines.txt`](examples/lines.txt)).

3. **Run one command**

   ```bash
   git clone https://github.com/Kokoabassplayer/colab-clean-voice.git
   python3 colab-clean-voice/scripts/colab_voice.py --ref ref.wav --ref-text ref.txt --lines lines.txt --out out/
   ```

   About 4–5 minutes later `out/` holds `01.wav`, `02.wav`, … (cleaned, 48 kHz mono, -16 LUFS), `raw/` (the model's uncleaned output, for comparison) and `report.json`. The Colab session is stopped at the end, even if something fails.

Already have a recording? Clean it locally (needs ffmpeg; the denoiser binary downloads itself):

```bash
python3 colab-clean-voice/scripts/clean_voice.py my-voice.wav      # writes my-voice.clean.wav
```

## The clean-voice method

The cleaning chain is the method of **Nuttapong "Ko" Buttprom** ([@Kokoabassplayer](https://github.com/Kokoabassplayer)), shared here so anyone can make broadcast-ready narration. Voice-cloning models like [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) sound natural but often come out with hiss, room tone and uneven loudness. Ko's chain fixes that on every line:

1. **48 kHz mono 16-bit** with ffmpeg, so every file starts from the same format.
2. **[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) 0.5.6 at full strength**, using the official `deep-filter` release binary (pinned by SHA-256). Nothing else: no EQ, no high-pass, no other denoiser. DeepFilterNet alone keeps the voice natural.
3. **Two-pass loudnorm** to -16 LUFS, -1 dBTP true peak, LRA 11: pass one measures, pass two applies the measured values linearly, so the voice is not compressed.
4. **Silence trim**: keep 0.08 s before speech and 0.14 s after it, with a 10 ms fade-in and a 20 ms fade-out, so lines butt together cleanly in an edit.

**Why the voice stays the same.** Every line is generated from the same reference wav plus its exact transcript. VoxCPM2 treats the pair as a prompt to continue, so it keeps the speaker, tone and pace on every line. A wrong or partial transcript makes the voice drift; a new reference makes a new voice.

## Costs and limits

- **Colab plan.** Colab's free tier heavily restricts GPUs, and per the [Colab FAQ](https://research.google.com/colaboratory/faq.html) may end runtimes with no compute units that are driven outside the notebook UI, which is what this tool does. Use **Colab Pro**, or a Google AI plan that includes it.
- **Price.** With Colab Pro a T4 costs about **1.3 compute units per hour**. A typical run (session start, ~40 s install, ~100 s model load, then a few seconds per line) takes 4–6 minutes: about **0.1 unit** for a short script. Check with `colab usage`.
- **Voice quality** depends on the reference: a clean, quiet 10–20 s recording works best. Thai and English both work well.
- **Consent.** Clone your own voice, or a voice whose owner agreed.
- This repo ships no voice. Record your own reference.

## Install as agent skills

**Claude Code**

```bash
git clone https://github.com/Kokoabassplayer/colab-clean-voice.git
cd colab-clean-voice
mkdir -p ~/.claude/skills
cp -R skills/colab-gpu skills/clean-voice ~/.claude/skills/
cp -R scripts ~/.claude/skills/clean-voice/
```

Then ask: *"Make narration of lines.txt in the voice of ref.wav"* or *"Run this script on a Colab T4"*.

**Other agents.** Agents that read `SKILL.md` skills: copy the same two folders (with `scripts/` inside `clean-voice/`) into that agent's skills folder. Agents without skill support: add a line to your `AGENTS.md` such as *"For GPU jobs follow `skills/colab-gpu/SKILL.md`; for narration follow `skills/clean-voice/SKILL.md`."*

## Files

```
skills/colab-gpu/SKILL.md     run any GPU job on Colab (agent skill)
skills/clean-voice/SKILL.md   fixed-voice narration + cleaning (agent skill)
scripts/colab_voice.py        the one command: Colab round trip, generate + clean on the GPU
scripts/colab_job.py          the job that runs on the Colab VM (sent by colab_voice.py)
scripts/clean_voice.py        the clean chain; also a local CLI for any audio file
examples/lines.txt            sample lines
```

---

## ภาษาไทย

ทำเสียงบรรยายเสียงเดียวกันทุกบรรทัด เสียงสะอาด บน GPU ของ Google Colab สั่งจาก terminal ได้เลย และแพ็กเป็น agent skill สองตัวให้ Claude Code (หรือ agent ที่อ่าน `SKILL.md` ได้) ทำแทนเรา

- **`colab-gpu`**: รันงาน AI ที่ต้องใช้ GPU บน Colab จาก terminal: เช่า T4, อัปโหลด, รัน, ดาวน์โหลด แล้วปิดเครื่องทุกครั้ง
- **`clean-voice`**: ให้ไฟล์เสียงต้นแบบสั้น ๆ คำพูดในไฟล์นั้นแบบตรงทุกคำ และบทที่จะพูด แล้วได้ไฟล์ wav สะอาดบรรทัดละไฟล์ เป็นเสียงเดียวกันหมด ลดเสียงรบกวน ปรับความดังเท่ากัน และตัดช่วงเงียบแล้ว

### เริ่มใช้ใน 3 ขั้น

ต้องมี Python 3.9 ขึ้นไป และบัญชี Google ที่มี Colab Pro (ดู [ค่าใช้จ่ายและข้อจำกัด](#ค่าใช้จ่ายและข้อจำกัด)) ไม่ต้องติดตั้งอะไรเพิ่มในเครื่อง เพราะโมเดล ตัวลดเสียงรบกวน และ ffmpeg รันบน Colab ทั้งหมด

1. **ติดตั้งและล็อกอิน Colab CLI**

   ```bash
   uv tool install google-colab-cli     # หรือ: pipx install google-colab-cli
   colab usage                          # ครั้งแรกจะขึ้นลิงก์ Google: กดอนุญาต แล้ววางโค้ดที่ได้กลับมา
   ```

2. **เตรียมไฟล์ 3 ไฟล์**
   - `ref.wav`: เสียงที่ต้องการ ยาว 10–20 วินาที คนพูดคนเดียว ห้องเงียบ ไม่มีดนตรี อัดเสียงตัวเอง และโคลนเสียงคนอื่นเฉพาะเมื่อเจ้าของเสียงยินยอม
   - `ref.txt`: คำพูดใน `ref.wav` แบบตรงทุกคำ
   - `lines.txt`: บทบรรยาย บรรทัดละประโยค (ดูตัวอย่างที่ [`examples/lines.txt`](examples/lines.txt))

3. **รันคำสั่งเดียว**

   ```bash
   git clone https://github.com/Kokoabassplayer/colab-clean-voice.git
   python3 colab-clean-voice/scripts/colab_voice.py --ref ref.wav --ref-text ref.txt --lines lines.txt --out out/
   ```

   ประมาณ 4–5 นาที จะได้ `out/01.wav`, `02.wav`, … (สะอาดแล้ว 48 kHz mono -16 LUFS) โฟลเดอร์ `raw/` (เสียงดิบจากโมเดลไว้เทียบ) และ `report.json` และ session บน Colab จะถูกปิดให้เสมอ แม้มีอะไรผิดพลาด

มีไฟล์เสียงอยู่แล้ว? ทำความสะอาดในเครื่องได้เลย (ต้องมี ffmpeg ส่วนตัวลดเสียงรบกวนจะดาวน์โหลดเอง):

```bash
python3 colab-clean-voice/scripts/clean_voice.py my-voice.wav      # ได้ไฟล์ my-voice.clean.wav
```

### วิธีทำเสียงให้สะอาด (clean-voice method)

ขั้นตอนทำความสะอาดเสียงชุดนี้เป็นวิธีของ **Nuttapong "Ko" Buttprom** ([@Kokoabassplayer](https://github.com/Kokoabassplayer)) ที่แบ่งปันไว้ให้ทุกคนทำเสียงบรรยายคุณภาพพร้อมใช้งานได้ โมเดลโคลนเสียงอย่าง [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) ให้เสียงเป็นธรรมชาติ แต่มักมีเสียงซ่า เสียงห้อง และความดังไม่เท่ากัน วิธีนี้แก้ทุกบรรทัดด้วย 4 ขั้น:

1. **แปลงเป็น 48 kHz mono 16-bit** ด้วย ffmpeg ให้ทุกไฟล์เริ่มจากรูปแบบเดียวกัน
2. **[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) 0.5.6 เต็มกำลัง** ใช้ไบนารี `deep-filter` ทางการ (ตรวจ SHA-256) แค่ตัวเดียวพอ ไม่ใส่ EQ ไม่ตัดเสียงต่ำ ไม่ใช้ตัวลดเสียงอื่น เสียงจึงยังเป็นธรรมชาติ
3. **ปรับความดัง 2 รอบ (two-pass loudnorm)** ไปที่ -16 LUFS, true peak -1 dBTP, LRA 11 รอบแรกวัด รอบสองปรับแบบ linear ตามค่าที่วัดได้ เสียงจึงไม่ถูกบีบ
4. **ตัดช่วงเงียบ** เหลือ 0.08 วินาทีก่อนพูด และ 0.14 วินาทีหลังพูด พร้อม fade-in 10 ms และ fade-out 20 ms ต่อกันในงานตัดต่อได้เนียน

**ทำไมเสียงเหมือนเดิมทุกบรรทัด** ทุกบรรทัดสร้างจากไฟล์เสียงต้นแบบไฟล์เดียวกัน คู่กับคำพูดในไฟล์นั้นแบบตรงทุกคำ VoxCPM2 จะพูดต่อจากต้นแบบ จึงคงผู้พูด น้ำเสียง และจังหวะไว้ทุกบรรทัด ถ้าคำพูดใน `ref.txt` ไม่ตรง เสียงจะเพี้ยน ถ้าเปลี่ยนไฟล์ต้นแบบ เสียงก็จะเปลี่ยน

### ค่าใช้จ่ายและข้อจำกัด

- **แพ็กเกจ Colab** Colab ฟรีจำกัด GPU มาก และตาม [Colab FAQ](https://research.google.com/colaboratory/faq.html) อาจปิด runtime ที่ไม่มี compute unit เมื่อสั่งงานจากนอกหน้า notebook ซึ่งเครื่องมือนี้ทำแบบนั้น จึงแนะนำ **Colab Pro** หรือแพ็กเกจ Google AI ที่รวม Colab Pro
- **ราคา** กับ Colab Pro ใช้ T4 ประมาณ **1.3 compute unit ต่อชั่วโมง** รันหนึ่งครั้ง (เปิดเครื่อง ติดตั้ง ~40 วินาที โหลดโมเดล ~100 วินาที แล้วบรรทัดละไม่กี่วินาที) ใช้ 4–6 นาที ประมาณ **0.1 unit** ต่อบทสั้น ๆ ดูยอดคงเหลือได้ด้วย `colab usage`
- **คุณภาพเสียง** ขึ้นกับไฟล์ต้นแบบ ไฟล์ที่สะอาด เงียบ ยาว 10–20 วินาทีให้ผลดีที่สุด ใช้ได้ดีทั้งภาษาไทยและอังกฤษ
- **ความยินยอม** โคลนเสียงตัวเอง หรือเสียงที่เจ้าของอนุญาตเท่านั้น
- repo นี้ไม่มีไฟล์เสียงให้ อัดเสียงต้นแบบของตัวเอง

### ติดตั้งเป็น agent skill

**Claude Code**

```bash
git clone https://github.com/Kokoabassplayer/colab-clean-voice.git
cd colab-clean-voice
mkdir -p ~/.claude/skills
cp -R skills/colab-gpu skills/clean-voice ~/.claude/skills/
cp -R scripts ~/.claude/skills/clean-voice/
```

จากนั้นสั่งได้เลย เช่น *"ทำเสียงบรรยาย lines.txt ด้วยเสียงจาก ref.wav"* หรือ *"รันสคริปต์นี้บน Colab T4"*

**agent อื่น** ถ้าอ่าน skill แบบ `SKILL.md` ได้ ให้คัดลอกสองโฟลเดอร์เดียวกัน (โดยมี `scripts/` อยู่ใน `clean-voice/`) ไปไว้ในโฟลเดอร์ skill ของ agent นั้น ถ้าไม่รองรับ skill ให้เพิ่มบรรทัดใน `AGENTS.md` เช่น *"งาน GPU ให้ทำตาม `skills/colab-gpu/SKILL.md` งานเสียงบรรยายให้ทำตาม `skills/clean-voice/SKILL.md`"*

---

MIT License. DeepFilterNet, VoxCPM2 and the Colab CLI are separate projects under their own licenses.
