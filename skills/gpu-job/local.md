# On this machine: NVIDIA GPU, Apple Silicon, or CPU

- **Isolate**: one venv per job type (`uv venv --python 3.12`; most AI wheels lag the newest Python). Reuse it across runs.
- **PyTorch**: Linux wheels from PyPI include CUDA. On Windows, install `torch` and `torchaudio` from `https://download.pytorch.org/whl/cu128` first; PyPI's Windows build is CPU-only. On a Mac, PyPI's build includes MPS.
- **Device**: `cuda` when `torch.cuda.is_available()`. On Apple Silicon, `mps` runs fp32, so use it only on a Mac with plenty of RAM (32 GB+ for a ~2B-parameter model) and the fp32 size plus margin free; otherwise `cpu` in bf16, slower but gentle.
- **Real free memory** is free minus swap in use: macOS's `memory_pressure` free percentage counts reclaimable pages, and a Mac already deep in swap still reports plenty free. Check `sysctl vm.swapusage` too, right before loading, and stop when it is short; never let a model load push a shared machine into swap.
- **Be a good neighbour**: run under `nice -n 10` on macOS/Linux, one model process at a time; a shared machine stays responsive.
- **Model weights** download once into the Hugging Face cache (`~/.cache/huggingface`); the first run is slower by that download.
- Done when the process exited 0 and the outputs check out.
