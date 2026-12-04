---
name: colab-gpu
description: Run a GPU job on Google Colab headlessly with the `colab` CLI (rent a T4, upload inputs, run a Python script, download results, stop). Use when a job needs a GPU this machine lacks, or the user mentions Colab, a T4, or compute units.
---

# Run a GPU job on Colab

Google's `colab` CLI turns a Colab runtime into a rented GPU you drive from the terminal. Every job is the same round trip: **new → upload → exec → download → stop**. A running session burns compute units until it is stopped, so the round trip always ends with **stop**.

## Before the first job

- `colab version` works. If not: `uv tool install google-colab-cli` (or `pipx install google-colab-cli`).
- Sign-in: the first command prints a Google URL. Give the user that URL; they approve it and paste back the code Google shows. No local browser is needed. This happens once per machine.
- `colab usage` shows the balance and the burn rate. A balance near zero means the GPU request will fail; tell the user before starting.

## The round trip

Pick a unique session name per job (`job-<random>`) so parallel jobs never collide.

1. **new**: `colab new -s NAME --gpu T4`. T4 is the cheapest GPU and fits most inference (TTS, Whisper, 7B-class models in 4-bit). Use L4/A100 only when T4 memory or speed is not enough. Done when it prints `Session READY`.
2. **upload** each input: `colab upload -s NAME LOCAL /content/FILE`. Upload into `/content/` directly. Done when every input prints `Uploaded`.
3. **exec** the job: `colab exec -s NAME --timeout 0 -f job.py`.
   - `--timeout 0` is required. The default fails after 30 s without output, and `pip install` or a model download is silent for longer than that.
   - `job.py` runs in a Jupyter kernel: `sys.argv` is not yours. Pass inputs as uploaded files or `--env KEY=VALUE`.
   - Write the job to install its own packages (`subprocess.run([sys.executable, "-m", "pip", "-q", "install", ...], check=True)`), print progress with `flush=True`, and finish by zipping every result into ONE file (`/content/out.zip`) and printing `DONE`.
   - Done when the log ends with your `DONE` line.
4. **download** the zip: `colab download -s NAME /content/out.zip ./out.zip`, then unzip locally. A failed download means the job died before zipping: read the exec log for the traceback.
5. **stop**: `colab stop -s NAME`. Run it on every path, success or failure: in scripts, put it in `finally`. Done when `colab sessions` no longer lists NAME.

`colab run --gpu T4 job.py` does new + exec + stop in one call, but has no upload or download step; use it only for jobs that fetch their own inputs and need no files back.

## When something fails

| Symptom | Cause and fix |
|---|---|
| `new` fails or hangs | No GPU available on this plan right now, or balance is empty. Check `colab usage`; retry later or try `--gpu L4`. |
| exec ends with "no output" timeout | `--timeout 0` was missing. Stop, start again with it. |
| `HF_TOKEN` / "Secrets can only be fetched from the Colab UI" warning | Harmless for public models. For gated models pass `--env HF_TOKEN=...` (never print the token). |
| CUDA out of memory | Smaller batch, fp16/bf16, or a bigger GPU (`--gpu L4`). |
| Job crashed mid-way | Fix the script and rerun on the same session (packages stay installed) with another `exec`; stop when finished. |

Whatever happened, finish with `colab sessions` showing no session of yours. List any survivors and stop them.

## Cost

- Colab bills in compute units. With Colab Pro, a T4 costs about 1.3 units per hour, billed while the session runs, idle or not. A 5-minute job costs about 0.1 unit. The balance in `colab usage` can lag a few minutes behind.
- The free tier rarely gives GPUs and may end runtimes driven outside the notebook UI. Colab Pro, or a Google AI plan that includes it, is what makes this reliable.
- Report units used (balance before minus after) to the user after each job.
