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
3. **Push**: `kaggle kernels push -p DIR --accelerator NvidiaTeslaT4`. Done when it prints the kernel URL.
4. **Poll**: `kaggle kernels status USER/job-abc123` every 30 s until it says complete or error. Allow 5–10 minutes of start-up and install before the job's own work.
5. **Download**: `kaggle kernels output USER/job-abc123 -p OUT -o`. Done when the zip is in `OUT/`. On error, the `.log` file there holds the traceback.

The run stops on its own when the script ends. The private notebook stays in the user's account (kaggle.com/code); mention it so they can delete it.
