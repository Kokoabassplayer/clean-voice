# Free Colab: a notebook the user runs

Free Colab gives a GPU only to notebooks driven in its own page. The [Colab FAQ](https://research.google.com/colaboratory/faq.html) lists "bypassing the notebook UI" among the things disallowed on runtimes running free of charge, and notes that "access to expensive resources like GPUs is heavily restricted" there. So you write the notebook and the user presses one button; never drive a free runtime with the CLI.

1. **Write one self-contained `.ipynb`**: the job script and its inputs embedded (base64), so the user uploads nothing else.
   - Notebook metadata `{"accelerator": "GPU", "colab": {"gpuType": "T4"}}` makes Colab open it with a T4 selected.
   - First cell: short instructions (English and the user's language): Runtime → Run all, how long to wait, what downloads.
   - Second cell: `!nvidia-smi -L` with a fallback message (no GPU granted → Runtime → Change runtime type → T4).
   - Last cell: `from google.colab import files; files.download("/content/<unique-name>.zip")`. A unique zip name per job lets you find the right file.
   - Done when the file is valid JSON (`nbformat` validates it) and every code cell parses.
2. **Hand over in plain steps**: open colab.research.google.com → File → Upload notebook → the file → Runtime → Run all. Say the expected wait.
3. **Pick up the result**: watch `~/Downloads` for the unique zip name (browsers may append ` (1)`), wait until its size stops changing, unzip. If the user downloads it elsewhere, ask for the path.

Done when the results are unpacked locally and checked.
