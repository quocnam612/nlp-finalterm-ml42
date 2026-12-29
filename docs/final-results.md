# ML42 final test results

The Vietnam-focused test set contains 40 questions from 18 cited works, with 20 paired prompts. Each pair uses the same two alternatives and opposite correct answers when the source passage changes. The 40 questions include 20 page locators and 20 quoted-text answers. Every source, answer, and alternative passage was checked against the source PDF. The labeled test records, PDF pages, and cited works are disjoint from development. The test covers shared-work attribution within Vi Chánh. The cross-edition results remain a development analysis. [Frozen protocol](final-evaluation-protocol.md) · [Reviewed test annotations](../data/cv18-test-passages.tsv)

## Vietnamese test

| Method | Correct option and exact answer | Exact evidence path | Abstentions |
| --- | ---: | ---: | ---: |
| Bilingual TF–IDF, source masked | 20/40 | 0/40 | 0/40 |
| Qwen reranker, source masked | 20/40 | 0/40 | 0/40 |
| Qwen reranker, source visible | 23/40 | 0/40 | 0/40 |
| Literal match with linked candidates | 40/40 | 0/40 | 0/40 |
| Curated graph with linked candidates | 40/40 | 40/40 | 0/40 |
| Retrieve passages, then execute graph | 14/40 | 14/40 | 26/40 |
| Filter retrieval by source attribution, then execute graph | **20/40** | **20/40** | 20/40 |

The paired input gives source-masked methods a 20/40 result under deterministic selection. For automatic retrieval, source attribution raises correct-passage retrieval at rank 1 from 14/40 to 36/40 and at rank 5 from 23/40 to 40/40. The executor uses the first result for each alternative and abstains when the paths are ambiguous. This explains why candidate recall and end-to-end accuracy differ. On `cv18-test-05`, both cues mapped to the same Viên Tử Chính Thư passage on PDF page 204 after filtering.

Qwen resolves 23/40 source swaps. The literal join and curated graph resolve 40/40 swaps. The graph abstains under removal of the critical bridge edge in all 40 cases. Linked-candidate scores describe execution with known candidate IDs and reviewed edges. Automatic linking is the more demanding comparison.

The same project authored and verified the annotations. The test is grouped by unseen cited works from one anthology. A corpus with additional books and a separate annotator would address those limits.

## PathQuestion-3H test

The frozen run fits on 4,202 training questions and scores 424 test questions from 85 topic groups. It uses the same five candidate plans, beam width two, and Qwen checkpoint as development. The supplied topic entities and lexical endpoint ordering are part of this protocol.

| Method | Hits@1 | Answer F1 | Exact top path | Mean plans tried |
| --- | ---: | ---: | ---: | ---: |
| Top lexical plan | 56.37% | 56.29% | 54.01% | 1.00 |
| First executable lexical plan, exhaustive | 82.08% | 82.00% | 77.83% | 1.90 |
| Lexical beam | 82.08% | 82.00% | 77.83% | 1.90 |
| Lexical beam + lookahead | 82.08% | 82.00% | 77.83% | 1.90 |
| Qwen-ranked beam | 81.84% | 81.68% | 77.59% | 2.64 |
| Qwen-ranked beam + lookahead | 81.84% | 81.68% | 77.59% | 2.64 |
| Annotated-plan oracle, exhaustive | 100.00% | 100.00% | 94.81% | 1.00 |

The five-plan lexical search raises Hits@1 by 25.71 percentage points over the top-plan baseline. Lookahead changes zero top paths on these test questions for either ranking. The lexical version adds 2.56 next-relation checks per question. Its 3.67-point gain on development therefore did not recur on this test split. The Qwen reranker yields nine gains and ten losses relative to lexical ranking with lookahead, a net difference of −0.24 percentage points. A descriptive 95% paired interval from 10,000 bootstrap resamples of whole topic groups is −2.53 to +2.09 points. The annotated plan is present in the five candidates on 85.38% of test questions.

The strongest economical English configuration here is lexical candidate ranking with a width-two beam. On the Vietnamese task, the useful structural intervention is filtering passage retrieval by the topic's cited work. Those conclusions apply to the measured dataset splits and configurations.

## Reproduce the frozen run

Point the checkpoint argument to the pinned snapshot in the protocol. The scorer verifies hashes for the local snapshot, corpus, test annotations, and evaluation code before running.

```sh
uv run --locked --extra models python scripts/cv18_final.py score \
  --checkpoint /path/to/Qwen3-Reranker-0.6B/snapshot
```

The scorer writes Vietnamese metrics and per-question traces to `runs/cv18-final-test/`, and PathQuestion metrics and traces to `runs/pq-final-test/`. [Evaluation lock](../data/cv18-test-lock.json)
