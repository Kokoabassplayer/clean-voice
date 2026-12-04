# Kaggle notebooks (free weekly GPU, headless)

Kaggle runs a script on its GPU in the background: push it with the official `kaggle` CLI, poll the status, download the output. No browser needed after setup.

## What the user needs (say this honestly before relying on it)

- A Kaggle account with a **verified phone number**: without it the GPU and internet switches stay off (kaggle.com → Settings → Phone verification).
- **GPU quota**: about 30 hours a week, floating with demand, reset weekly; the remaining quota is shown in Kaggle's settings. A GPU session runs at most 12 hours.
- An API token on this machine, one of: `kaggle auth login`; `KAGGLE_API_TOKEN` in the environment; `~/.kaggle/access_token`; or a legacy `~/.kaggle/kaggle.json`. Never print or copy the token.
- The CLI: `uv tool install kaggle` (or `pipx install kaggle`); it needs Python 3.11+.

Sources: the [Kaggle CLI docs](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md) and [kernel metadata reference](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md); the quota and phone rules are from Kaggle's settings and docs pages, which change over time.

## The round trip

1. **Package** one self-contained `job.py` (embed small inputs as base64; larger ones go in a private dataset listed in `dataset_sources`). Write results under `/kaggle/working/` as ONE zip; that folder is what Kaggle returns.
2. **Metadata**: `kernel-metadata.json` beside it:

   ```json
   {"id": "USER/job-abc123", "title": "job-abc123", "code_file": "job.py", "language": "python",
    "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
    "machine_shape": "NvidiaTeslaT4"}
   ```

   `enable_internet` is needed for `pip install` and model downloads. Keep `is_private: true`.
3. **Push**: `kaggle kernels push -p DIR --accelerator NvidiaTeslaT4` (that is the GPU T4 x2). Done when it prints the kernel URL. Note `kaggle quota` (GPU hours used and left) before and after.
4. **Poll**: `kaggle kernels status USER/job-abc123` every 15 s until it says complete or error. `kaggle kernels logs -f USER/job-abc123` streams the job's output live.
5. **Download**: `kaggle kernels output USER/job-abc123 -p OUT -o`. Done when the zip is in `OUT/`. On error, the `.log` file there holds the traceback.

6. **Delete**: `kaggle kernels delete -y USER/job-abc123`. The notebook's source holds the embedded inputs (a private voice, say), and deleting also stops a run that overran your wait. Keep it only when it failed and you still need its log.

The run stops on its own when the script ends. Done when `kaggle kernels list --mine` no longer lists it.

## Measured (clean-voice, 10 Thai lines, 2026-12-05)

Push to cleaned files on the Mac: 4 min 56 s, 0.07 GPU hour. Running about 5 s after the push (no queue that day); `pip install voxcpm` 75 s; model download 35 s (~5 GB from Hugging Face) and load 23 s; lines 3–9 s each after a 35 s first line (CUDA warm-up); the same speed as a Colab T4. The job uses one of the two T4s.

**Model cache: not used, on purpose.** A private cache (a Kaggle dataset, model, or a notebook's output attached through `kernel_sources`) would only replace the 35 s download, while it keeps a 5 GB copy in the account that has to be maintained per model version, and reading it from `/kaggle/input` is not free either. The pip install (75 s) is the bigger cost and a cache does not remove it. Revisit if Hugging Face downloads become slow or rate-limited (the job downloads unauthenticated).
