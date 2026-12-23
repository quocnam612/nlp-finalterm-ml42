# ML42 · Multi-hop question answering over knowledge graphs

Some questions require connecting several facts. To answer “Where was the father of Sylvia Brett’s spouse born?”, a system must identify her spouse, follow the parental relation, and then find the birthplace. ML42 studies how to choose and verify those steps over a knowledge graph, so a reader can inspect the evidence behind an answer.

The task takes a natural-language question, a supplied topic entity, and a graph of directed facts. A relation plan describes which edges to follow in order. Executing it produces candidate answer entities and paths that connect them to the topic. For the PathQuestion example above, the graph gives this path. [PathQuestion data and code](https://github.com/zmtkeke/IRN)

```text
Sylvia Brett → spouse → Charles Vyner Brooke
             → parents → Charles Anthoni Johnson Brooke
             → place_of_birth → Burnham-on-Sea
```

## Research goal

The project asks whether explicit planning and one-step lookahead help answer two- and three-hop questions under a small compute budget. Lookahead checks what relations are available after a candidate move, which can reveal a dead end before the search commits to it. The project draws on **Progressive Planning and Reinforced Reasoning (PPRR)**, which uses LLM-generated subquestions during training to guide a reinforcement learning agent. The planned ML42 approach will compare a compact LLM planner and symbolic lookahead against the lightweight baselines in this repository. [PPRR paper](https://aclanthology.org/2026.findings-acl.1147/) · [Experiment plan](docs/project-plan.md)

## Data and current results

- **PathQuestion-3H** is the public English benchmark used by the runnable pilot. It has 5,198 questions and a graph of 2,839 triples. The pilot learns relation plans from topic-masked training questions using character TF–IDF and logistic regression, then executes the predicted plans on the graph. [Dataset source](https://github.com/zmtkeke/IRN/tree/32f70d311978bfc1b911c60dff3e9d291b9a2447/PathQuestion)
- **CV18 Hán–Việt corpus** is the basis for a planned Vietnamese evaluation on classical texts. Its 8,255 records align Hán text, Hán–Việt readings, and Vietnamese translations with source locations. The audit found 2,023 unflagged sentence records with all three fields and a literal translation. The Vietnamese evaluation will use reviewed questions and paths that connect works, quotations, and translations to their sources. The corpus is read from a separate checkout. [Corpus audit and source-checked example](docs/project-plan.md#midterm-corpus-and-vietnamese-evaluation)

The public pilot groups questions by topic to keep questions about the same entity in one split. With seed 42, it uses 4,202 training questions and 572 development questions, with 424 questions held back for testing.

| PathQuestion-3H development method | Hits@1 | Answer-set F1 | Answer coverage |
| --- | ---: | ---: | ---: |
| Execute the top predicted plan | 43.71% | 43.94% | 49.83% |
| Execute the first plan that works among the top five | **73.95%** | **73.89%** | **88.11%** |
| Execute the annotated plan (oracle) | 100.00% | 100.00% | 100.00% |

The gain from rejecting plans that reach no endpoint makes the five-plan baseline the main comparison for the proposed method. These are development results from this repository’s split, with topic entities supplied and endpoints ranked lexically. The oracle receives the annotated relation plan. [Evaluation details](docs/project-plan.md#verified-development-pilot)

## Run the pilot

The public pilot runs on CPU with Python 3.11. Install uv, then run these commands from the repository root. The first run downloads and verifies two pinned files and caches them under `data/local/`. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv sync --locked --link-mode copy
uv run --locked python scripts/check_environment.py
uv run --locked python scripts/pq_pilot.py
```

For an interactive run, open the notebook with the repository’s `.venv` Python kernel. If you have the CV18 corpus, pass the path to its JSONL export to the audit command. [Development notebook](notebooks/pq_pilot.ipynb)

```sh
uv run --locked python scripts/audit_midterm.py ../group1/out/corpus.jsonl
```

### Optional GPU and Kaggle setup

For model experiments on Linux x86-64 with an NVIDIA GPU, the optional dependencies include PyTorch 2.9.1 with CUDA 12.8. The smoke test runs a tiny Qwen2 forward pass without downloading weights. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/)

```sh
uv sync --locked --extra models --link-mode copy
uv run --locked --extra models python scripts/check_environment.py --cuda
```

Kaggle can run the same notebook. Make the checkout available to the session and set `ML42_ROOT` to the folder containing `scripts/`. Enable Internet for the first data download or set `ML42_PQ_DATA` to the folder containing the pinned files. The public pilot can use a CPU runtime. [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)

## Repository guide

| Path | Contents |
| --- | --- |
| [`scripts/pq_pilot.py`](scripts/pq_pilot.py) | Dataset download, topic-grouped split, relation-plan training, graph execution, and development metrics |
| [`scripts/audit_midterm.py`](scripts/audit_midterm.py) | CV18 corpus inventory by work, text completeness, and quality flags |
| [`notebooks/pq_pilot.ipynb`](notebooks/pq_pilot.ipynb) | Interactive run of the same CLI pilot |
| [`docs/project-plan.md`](docs/project-plan.md) | Method, experiments, Vietnamese annotation protocol, and submission checklist |
| [`docs/reading-list.md`](docs/reading-list.md) and [`papers/`](papers/) | Related papers, dataset and code links, and reference PDFs |

This is the ML42 final-term NLP project. The report uses the English ACL Short Paper format, with a four-page main-text limit. [Course requirements](LM-code_requirements.pdf) · [Official ACL template](https://github.com/acl-org/acl-style-files)
