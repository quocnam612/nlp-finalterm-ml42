# ML42 final project · Multi-hop knowledge graph QA

Given a natural-language question and a topic entity, predict answer entities and return the directed relation paths that support the answers. The starting paper is Li et al.'s Progressive Planning and Reinforced Reasoning (PPRR). [ACL Findings paper](https://aclanthology.org/2026.findings-acl.1147/)

## Local setup

Install uv and run these commands from the repository root. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv sync --locked --link-mode copy
uv run --locked python scripts/check_environment.py
uv run --locked python scripts/pq_pilot.py
uv run --locked python scripts/audit_midterm.py ../group1/out/corpus.jsonl
```

The pilot downloads two pinned, hash-verified PathQuestion files on first run and caches them under `data/local/`. The audit reads the sibling corpus in place. You can pass a different corpus path if the repositories are arranged differently.

On Linux x86-64 with an NVIDIA GPU, install the optional model dependencies and verify a small CUDA forward pass.

```sh
uv sync --locked --extra models --link-mode copy
uv run --locked --extra models python scripts/check_environment.py --cuda
```

The lockfile uses Python 3.11 and PyTorch 2.9.1 with CUDA 12.8 on this platform. The CUDA check creates a small randomly initialized Qwen2 model and requires no model checkpoint. [PyTorch wheel documentation](https://pytorch.org/get-started/previous-versions/)

## Notebook and Kaggle

Open [the development notebook](notebooks/pq_pilot.ipynb) with the repository's `.venv` Python kernel. The notebook runs the same public-data pilot as the CLI. Run the CPU pilot and small model experiments locally. Kaggle is an optional backup for a run that exceeds local GPU memory or needs longer uninterrupted GPU time. The assignment specifies a Google Drive link for the final package. [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)

For a hosted run, import the notebook into a private Kaggle notebook and make this checkout available through a private project-files input or a checkout you can access from the session. Point `ML42_ROOT` to the folder containing `scripts/`. Enable Internet for the first public data or model download, or attach the same pinned public files and point `ML42_PQ_DATA` at their directory. The pilot uses the notebook's installed Python and scikit-learn. For model runs, start with Kaggle's preinstalled GPU-compatible PyTorch and record its version, accelerator, and package versions. Save experiment outputs under `/kaggle/working/`. Kaggle quotas and GPU availability are shown in the notebook settings. [Kaggle GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage)

## Research and submission

- [Project plan](docs/project-plan.md) covers the rubric, the reference method, the corpus audit, and the planned experiments.
- [Reading list](docs/reading-list.md) links papers, implementations, and data with notes on what to use from each.

The official ACL template is available locally in `data/local/acl-style-files/` at revision `d5adc823`. Its unmodified pdfLaTeX example builds to `runs/acl-template/acl_latex.pdf`. This machine uses a project-local Inconsolata font installation for that build. [Official ACL style files](https://github.com/acl-org/acl-style-files)

```sh
(
  export TEXMFHOME="$PWD/data/local/texmf"
  export TEXMFCONFIG="$PWD/data/local/texmf-config"
  export TEXMFVAR="$PWD/data/local/texmf-var"
  cd data/local/acl-style-files &&
    latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../../../runs/acl-template acl_latex.tex
)
```
