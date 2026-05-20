"""Execute all notebooks in the notebooks/ directory and save outputs.

Writes executed notebooks to results/notebooks_executed/ maintaining filenames.
"""
import os
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


def execute_notebooks(src_dir="notebooks", out_dir="results/notebooks_executed", timeout=600):
    os.makedirs(out_dir, exist_ok=True)
    for fname in sorted(os.listdir(src_dir)):
        if not fname.endswith(".ipynb"):
            continue
        src_path = os.path.join(src_dir, fname)
        out_path = os.path.join(out_dir, fname)
        print(f"Executing {src_path} -> {out_path}")
        with open(src_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        ep = ExecutePreprocessor(timeout=timeout, kernel_name="python3")
        try:
            # Execute with working dir = repository root so 'src' package is importable
            ep.preprocess(nb, {"metadata": {"path": os.getcwd()}})
        except Exception as e:
            print(f"Execution failed for {fname}: {e}")
        with open(out_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)


if __name__ == "__main__":
    execute_notebooks()
