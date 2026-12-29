# CV18 question answering on the Vietnamese development set

The task supplies a Vi Chánh topic passage and two textual alternatives. The system selects a passage and returns its Vietnamese translation, quoted text, or PDF page, as requested. The graph executor also returns the three-edge evidence path and the PDF locators for each edge. In the linked-candidate condition the system receives the record ID for each alternative. In the retrieval condition the system must recover those IDs from the corpus. [Dataset and shortcut checks](cv18-shortcut-audit.md)

## Development results

All methods use the same 30 questions. The two Qwen conditions use the same checkpoint, instruction, and candidate texts, with the topic passage shown or masked. Both text rankers select a candidate and read its requested terminal field. The literal corpus join independently matches the raw Hán quotation or the raw Vietnamese work attribution. The graph executor uses the hand-checked CV18 edges, including the recorded character variant. [Qwen3-Reranker model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)

| Method | Correct choice and exact answer | Cross-edition | Shared citation | Exact path returned |
| --- | ---: | ---: | ---: | ---: |
| Bilingual TF–IDF, source masked | 15/30 | 10/18 | 5/12 | 0/30 |
| Qwen reranker, source masked | 14/30 | 10/18 | 4/12 | 0/30 |
| Qwen reranker, source visible | 18/30 | 11/18 | 7/12 | 0/30 |
| Literal corpus join | 29/30 | 17/18 | 12/12 | 0/30 |
| Execution on the curated graph | 30/30 | 18/18 | 12/12 | 30/30 |
| Retrieve records, then execute graph | 17/30 | 17/18 | 0/12 | 17/30 |
| Retrieve with attribution filtering, then execute graph | 23/30 | 17/18 | 6/12 | 23/30 |

The text rankers and literal join return the selected passage and its answer value. The graph executor emits the evidence chain. Its perfect score with linked candidates checks execution on the supplied, hand-checked graph.

The retrieval variants index the CV18 corpus and rank each cue against records in the requested edition. They prioritize exact Hán matches and use bilingual TF–IDF for lexical ranking. Attribution filtering limits the search for a Vietnamese cue to passages citing the work named in the supplied topic. The correct passage appears first on **17/30** questions before filtering and **25/30** after filtering. Top-five recall rises from **22/30** to **29/30**. The executor uses the first record per cue, so it can still abstain when both cues map to one record. On `cv18-dev-29`, both cues map to the Tả Truyện passage on PDF page 274. Evaluation on unseen topics remains a separate milestone.

- **Source swap.** In 28 cases with a verified alternative topic, switching the source changes the supported choice. The graph executor and literal join chose that alternative in 28/28 cases. Qwen with the source visible chose it in 19/28.
- **Missing bridge.** Removing the middle edge of each gold path caused the graph executor to abstain in all 30 cases. This checks evidence use under controlled removal of a specific edge.
- **Character variant.** The literal join abstained on `cv18-dev-17`. Vi Chánh prints 君子好仇, while Kinh Thi prints 君子好逑. The manually verified alignment edge lets the executor reach the Kinh Thi translation.
- **Wrong attribution.** On `cv18-dev-20`, Qwen selected a Lễ Ký passage about ritual instead of the Luận Ngữ passage about habits. The source explicitly attributes the starting quotation to Luận Ngữ and the graph follows that attribution.

## Reproduce

```sh
uv run --locked python scripts/cv18_qa.py ../group1/out/corpus.jsonl --pdf-root ../group1
uv run --locked python scripts/cv18_experiment.py ../group1/out/corpus.jsonl
uv run --locked --extra models python scripts/cv18_experiment.py ../group1/out/corpus.jsonl --llm
```

For a cached checkpoint, pass `--checkpoint` with the local snapshot directory. The verified GPU run used Qwen3-Reranker-0.6B revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`, batch size 32, and the repository's CUDA environment. The runner writes `metrics.json` and `predictions.jsonl` under `runs/cv18-experiment/`. Use a distinct `--output` directory to retain multiple runs.
