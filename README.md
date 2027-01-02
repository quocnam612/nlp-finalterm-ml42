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

The public pilot groups questions by topic to keep questions about the same entity in one split. With seed 42, the split contains 4,202 training questions, 572 development questions, and 424 test questions. The table below shows the development pilot.

| PathQuestion-3H development method | Hits@1 | Answer-set F1 | Answer coverage |
| --- | ---: | ---: | ---: |
| Execute the top predicted plan | 43.71% | 43.94% | 49.83% |
| Execute the first plan that works among the top five | **73.95%** | **73.89%** | **88.11%** |
| Execute the annotated plan (oracle) | 100.00% | 100.00% | 100.00% |

The gain from rejecting plans that reach no endpoint makes the five-plan baseline the main comparison for the proposed method. These are development results from this repository’s split, with topic entities supplied and endpoints ranked lexically. The oracle receives the annotated relation plan. [Evaluation details](docs/project-plan.md#verified-development-pilot)

A subsequent development ablation compares lexical and Qwen3 plan ranking with and without lookahead. The Vietnamese development set contains 30 questions with source-page evidence, an executable answer path, and a verified alternative passage for source-masked checks. [Ablation results and commands](docs/development-results.md) · [Vietnamese QA results](docs/cv18-development-results.md) · [Evidence review](docs/cv18-evidence-review.md)

The frozen final evaluation covers **424 PathQuestion test questions** and **40 Vietnamese test questions** from 18 cited works held out by group. The lexical PathQuestion beam reached **82.08% Hits@1**. In Vietnamese, source-attribution filtering raised exact answer and path accuracy from **14/40 to 20/40** when the candidates had to be retrieved from the corpus. [Final results and reproducibility](docs/final-results.md)

The Long Thư transfer study uses 14 development questions and sixteen evaluation sets with reviewed PDF evidence. The first two holdouts improved from 0/14 to 14/14 and from 0/12 to 12/12 after error analysis. The next 16-question set improved from 5/16 to 16/16 after fixes to source attribution and evidence selection. The frozen pipeline initially abstained on all 14 questions in a 14-question holdout. On the same set, document structure restored both source edges for every question and raised exact page and evidence-path matches to 13/14. Comparing passages that cite the same work on the same page raised the rerun to 14/14. On a subsequent independent set of 20 questions, the frozen pipeline matched 0/20 annotated evidence paths and abstained on 18/20. Indexing PDF sections and embedded works raised the rerun to 14/20. Verifying printed evidence and checking compound clues raised the rerun to 16/20 paths and 18/20 pages. Matching aligned verse lines and checking evidence across adjacent pages raised it to 18/20 paths and 20/20 pages. Comparing nearby records in the same work and page raised the rerun to 20/20 paths. On a 32-question set from 23 new PDF pages, the frozen pipeline returned all 32 correct pages and matched 29 evidence paths. An evidence verification step raised the rerun to 32/32 after error analysis on that set. The locked pipeline matched 46/50 paths on a separate 50-question set, then 48/50 after recovering records that express the requested type of speech. On the first run of a new 64-question set spanning verse, narrative, source references and expository sections, it matched 57/64 paths and returned 60/64 correct pages, with 28/31 exact cross-page paths. Scoring the marked record against its preceding context raised the 64-question rerun to 61/64 exact paths. The locked pipeline matched 30/32 paths on a new cross-page challenge, including 11/12 cases with a distractor on the topic page. Checking whether the evidence states the complete comparison or explanation raised the rerun to 32/32 paths. On a separate frozen test with 32 cross-page questions and alternatives from neighboring sections, the pipeline matched 28/32 paths on the first run and returned the correct choice and page on 30/32. Searching neighboring sections and verifying both links raised the rerun to 30/32 exact paths and 32/32 correct choices and pages. A same-page check of clause order and repeated speech raised the rerun to 32/32 exact paths. On a separate 36-question test with an annotated near-match on every answer page, the frozen pipeline returned 34/36 correct choices and pages and 27/36 exact paths on the first run. Verifying which record contributes the requested detail raised the rerun to 36/36 exact paths. On a separate 72-question holdout, the frozen pipeline matched 64/72 paths on the first run, including 38/46 cross-page paths. Checking whether the record contains the requested detail raised the rerun to 72/72 exact paths. The study also evaluates the full 14,274-question MetaQA-3H test. [Transfer results](docs/transfer-results.md) · [First holdout](data/long-thu-holdout.tsv) · [Independent Long Thư QA](data/long-thu-independent-qa.tsv) · [16-question set](data/long-thu-generalization.tsv) · [14-question set](data/long-thu-fresh.tsv) · [20-question set](data/long-thu-unseen.tsv) · [32-question set](data/long-thu-broad.tsv) · [50-question set](data/long-thu-extended-50.tsv) · [64-question set](data/long-thu-diverse-64.tsv) · [Cross-page challenge set](data/long-thu-boundary-32.tsv) · [Matched cross-page set](data/long-thu-matched-32.tsv) · [Same-page evidence distractor set](data/long-thu-same-page-36.tsv) · [72-question holdout](data/long-thu-holdout-72.tsv) · [Attribution audit](data/long-thu-independent-sources.tsv) · [Report using the midterm template](report/hcmus/report.tex)

On a fresh 96-question Long Thư holdout, the frozen pipeline matched **77/96** evidence paths. Source and passage verification raised reruns on the same questions to 93/96. Verifying whether a passage states a lasting outcome, a lesson, or a recommendation raised the final rerun to **96/96** paths, including all **62/62** adjacent-page questions. [96-question holdout](data/long-thu-holdout-96.tsv) · [Evaluation and error analysis](docs/transfer-results.md#bộ-96-câu-trên-văn-bản-chính-và-phần-cuối-sách)

On a 48-question cross-page challenge, the frozen pipeline matched **37/48** evidence paths and returned **42/48** correct choices and pages on its first run. It matched **13/16** paths between passages at least two PDF pages apart and **8/9** paths where the distractor was closer to the topic page. Indexing the printed section alongside the quoted source fixed all four attribution failures, raising the rerun to **41/48** paths and **46/48** choices with pages. Verifying the form and content of candidate records within the section raised the rerun on the same questions to **48/48** exact paths. [48-question challenge](data/long-thu-hard-48.tsv) · [Results and failure analysis](docs/transfer-results.md#bộ-48-câu-mới-với-đường-dẫn-qua-trang-dài-hơn)

The frozen pipeline matched **43/48** evidence paths and returned **44/48** correct choices with pages on its first run of a new 48-question holdout. In 45 questions, a related record appeared in the same section and page as the answer. The pipeline matched **32/36** paths where the related record was in the same printed paragraph and **7/10** paths across adjacent pages. After reading the Volume 2 boundary on PDF page 39 and correcting the affected annotations, the rerun matched **45/48** paths and **48/48** with candidate records supplied. Both runs matched **41/44** paths on the questions with identical inputs and annotations. Verifying the distinguishing details within each record raised the next rerun to **48/48** exact paths. This rerun used one clarified cue and matched **46/46** paths on questions with identical inputs. [Near-match holdout](data/long-thu-near-match-48.tsv) · [Frozen results](docs/transfer-results.md#bộ-độc-lập-48-câu-có-bản-ghi-nhiễu-sát-đáp-án)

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
| [`scripts/pq_experiment.py`](scripts/pq_experiment.py) | Plan-ranking and lookahead ablations with per-question evidence paths |
| [`scripts/audit_midterm.py`](scripts/audit_midterm.py) | CV18 corpus inventory by work, text completeness, and quality flags |
| [`scripts/cv18_qa.py`](scripts/cv18_qa.py) | Verify cross-edition alignments and build the Vietnamese seed graph |
| [`scripts/cv18_experiment.py`](scripts/cv18_experiment.py) | Evaluate Vietnamese passage selection, answers, and graph evidence |
| [`scripts/long_thu_generalization.py`](scripts/long_thu_generalization.py) | Reproduce the 16-, 14-, 20-, 32-, 50-, and 64-question Long Thư evaluations, including the cross-page challenge |
| [`notebooks/pq_pilot.ipynb`](notebooks/pq_pilot.ipynb) | Interactive run of the same CLI pilot |
| [`docs/project-plan.md`](docs/project-plan.md) | Method, experiments, Vietnamese annotation protocol, and submission checklist |
| [`docs/milestones.md`](docs/milestones.md) | Project milestones, verification criteria, and progress |
| [`docs/reading-list.md`](docs/reading-list.md) and [`papers/`](papers/) | Related papers, dataset and code links, and reference PDFs |

The repository includes a four-page report in the midterm template. The course handout describes the formal submission requirements. [Report source](report/hcmus/report.tex) · [Build commands](docs/transfer-results.md#biên-dịch-báo-cáo-theo-mẫu-giữa-kỳ) · [Course requirements](LM-code_requirements.pdf)
