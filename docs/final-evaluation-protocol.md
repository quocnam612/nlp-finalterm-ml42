# ML42 final evaluation protocol

The test settings are fixed before scoring. The Vietnamese evaluation contains 40 questions in 20 matched pairs, from 18 cited works absent from development. The 424 PathQuestion-3H questions use the existing seed-42 topic-grouped test split.

## Vietnamese test

- This test covers shared-work attribution in *Vi Chánh*. Two questions in each matched pair present identical alternatives, while their topic passages point to opposite answers. Each candidate passage occurs once as a positive and once as an alternative. Ten pairs request a PDF page and ten request a Vietnamese quote.
- Annotate and check the cited work and text on each source, target, and alternative PDF page before freezing. The two partitions use disjoint cited works, corpus records, and PDF pages as labeled evidence. The full unlabeled CV18 corpus remains searchable at inference.
- Keep the development versions of the Qwen prompts, bilingual TF–IDF, literal join, graph traversal, and both candidate-linking configurations. Use two alternatives and the top retrieved record per alternative for the retrieval pipelines. Score correct option and exact answer jointly and report exact evidence paths. Report candidate recall at 1 and 5 separately.
- Run the source-withheld and source-swap controls and remove the gold bridge edge for the missing-edge check. A source-blind deterministic method can answer at most one item in each matched pair from the displayed prompt alone.

## PathQuestion-3H

- Fit the lexical planner on the existing 4,202 training questions. Keep the five highest-ranked relation plans and a width-two intermediate beam. Reuse the development pipeline and seed 42.
- Run the fixed lexical and Qwen rankings with and without lookahead, the exhaustive lexical baselines, and the annotated-plan oracle. Report Hits@1, macro answer F1, exact annotated path, and search costs on the 424 test questions.

Both runs use the Qwen3-Reranker-0.6B checkpoint at revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`, with batch size 32. The lock binds the reviewed dataset, protocol, corpus, dependency lock, checkpoint snapshot, and evaluation code. [Test passage annotations](../data/cv18-test-passages.tsv)
