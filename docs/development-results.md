# PathQuestion development results

The run used all 572 PQ-3H development questions across 85 held-out topic groups. The model was Qwen3-Reranker-0.6B at revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`, with the same five lexical candidates in all four beam conditions. It scores compatibility between a question and an ordered relation chain. The graph supplies the edges and endpoints. Test questions were held back. [Model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)

| Method | Hits@1 | Answer F1 | Exact top path | Mean plans tried |
| --- | ---: | ---: | ---: | ---: |
| Top lexical plan, exhaustive | 43.71% | 43.94% | 35.14% | 1.00 |
| First executable lexical plan, exhaustive | 73.95% | 73.89% | 60.31% | 2.09 |
| Lexical beam | 70.28% | 67.55% | 56.82% | 2.23 |
| Lexical beam + lookahead | 73.95% | 73.89% | 60.31% | 2.09 |
| LLM-ranked beam | 70.10% | 67.14% | 57.34% | 2.90 |
| LLM-ranked beam + lookahead | 73.60% | 73.19% | 60.31% | 2.78 |
| Annotated-plan oracle, exhaustive | 100.00% | 100.00% | 86.36% | 1.00 |

- **Lookahead recovered answers lost to the width limit.** It raised lexical beam Hits@1 by 3.67 percentage points, recovering 21 questions with no losses. It also reduced the number of plans attempted. The lexical beam still inspected more edge candidates with lookahead (4.82 versus 4.40 per question) and added 3.46 next-relation checks on average. This is an accuracy result under a width budget.
- **The reranker scored slightly lower on development.** It changed the first candidate on 369 questions. With lookahead fixed, 18 answers improved and 20 regressed, for a net loss of two out of 572. Resampling the 85 topic groups with replacement for 10,000 paired replicates gave a 95% percentile interval of −3.05 to +2.32 percentage points for that difference. Loading the checkpoint and scoring the candidates together took about 34 seconds on the local RTX 4060.
- **Candidate recall limits the reranker.** An annotated relation plan appears in the five lexical candidates on 78.85% of questions. A reranker can only reorder those candidates. The exhaustive oracle's exact-path score is 86.36% even with perfect endpoint accuracy because multiple paths can share an accepted endpoint and only one path is annotated.

### Error examples

- **Correct endpoint through another plan.** For a question about the spouse of the father of Richard de Clare's children, the annotated order is `children → parents → spouse`. Lexical lookahead instead followed `spouse → children → parents` and still returned Eva MacMurrough. Checking the final answer alone would hide this disagreement.
- **Reranker on a noisy template.** A PQ-3H question uses the word “grandsex.” The lexical planner executes `parents → parents → gender` and returns the labeled answer `male`. The reranker puts an executable `parents → parents → children` plan first, which returns a person. This case motivates a target-type diagnostic on the same development split.
- **Ambiguous relation semantics.** Lookahead recovered an annotated religion path through `children → parents → religion`, but the graph's generic `parents` edge pointed to Maria II of Portugal in a question that said “father.” Execution and agreement with the annotated path are weaker criteria than human semantic fidelity.

### Reproduce

```sh
uv run --locked python scripts/pq_experiment.py --output runs/pq-lexical
uv run --locked --extra models python scripts/pq_experiment.py --llm --output runs/pq-llm
uv run --locked python scripts/cv18_qa.py ../group1/out/corpus.jsonl --pdf-root ../group1
```

For the existing local model snapshot, pass `--checkpoint` with the snapshot directory. Each public run writes `metrics.json` and `predictions.jsonl` under its output directory. The Vietnamese command verifies and exports 30 development questions across 16 quotation families. [PDF evidence for each question](cv18-evidence-review.md)
