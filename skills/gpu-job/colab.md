# Colab with compute units (headless)

Google's `colab` CLI turns a Colab runtime into a rented GPU you drive from the terminal. Every job is the same round trip: **new → upload → exec → download → stop**. A running session burns compute units until it is stopped, so the round trip always ends with **stop**.

Needs Colab Pro, Pro+, pay-as-you-go units, or a Google AI plan that includes Colab Pro. The free tier is the [notebook recipe](notebook.md): the [Colab FAQ](https://research.google.com/colaboratory/faq.html) disallows "bypassing the notebook UI" on runtimes running free of charge, and runtimes without compute units "may be terminated at any time without warning".

## Before the first job

- `colab version` works. If not: `uv tool install google-colab-cli` (or `pipx install google-colab-cli`).
- Sign-in: the first command prints a Google URL. Give the user that URL; they approve it and paste back the code Google shows. Once per machine.
- `colab usage` shows the balance. A balance near zero means the GPU request will fail; tell the user before starting.

## The round trip

Pick a unique session name per job (`job-<random>`) so parallel jobs never collide.

1. **new**: `colab new -s NAME --gpu T4`. T4 is the cheapest GPU and fits most inference (TTS, Whisper, 7B-class models in 4-bit). Use L4/A100 only when T4 memory or speed is not enough. Done when it prints `Session READY`.
2. **upload** each input: `colab upload -s NAME LOCAL /content/FILE`, or embed small inputs in the job script itself (base64), which skips this step. Done when every input prints `Uploaded`.
3. **exec**: `colab exec -s NAME --timeout 0 -f job.py`.
   - `--timeout 0` is required. The default fails after 30 s without output, and `pip install` or a model download is silent for longer.
   - `job.py` runs in a Jupyter kernel: `sys.argv` is not yours. Pass inputs as files or `--env KEY=VALUE`.
   - Done when the log ends with your `DONE` line.
4. **download**: `colab download -s NAME /content/out.zip ./out.zip`, then unzip. A failed download means the job died before zipping: read the exec log for the traceback.
5. **stop**: `colab stop -s NAME` on every path, success or failure (in scripts, in `finally`). Done when `colab sessions` no longer lists NAME.

`colab run --gpu T4 job.py` does new + exec + stop in one call, for jobs that fetch their own inputs and return no files.

## When something fails

| Symptom | Cause and fix |
|---|---|
| `new` fails or hangs | No GPU free on this plan now, or the balance is empty. Check `colab usage`; retry later or `--gpu L4`. |
| exec ends with a "no output" timeout | `--timeout 0` was missing. Stop, start again with it. |
| "Secrets can only be fetched from the Colab UI" | Harmless for public models. Gated models: `--env HF_TOKEN=...` (never print the token). |
| CUDA out of memory | Smaller batch, fp16/bf16, or `--gpu L4`. |
| Job crashed mid-way | Fix the script and `exec` again on the same session (packages stay installed); stop when finished. |

## Cost

A T4 costs about 1.3 units per hour, billed while the session runs, idle or not; a 5-minute job is about 0.1 unit. The balance in `colab usage` can lag a few minutes.
