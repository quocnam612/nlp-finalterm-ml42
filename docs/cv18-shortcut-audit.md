# CV18 shortcut audit

The revised development export keeps 30 questions, each with two plausible target passages in the same answer edition. The task supplies a Vi Chánh topic passage. For cross-edition questions, its Hán quotation selects the corresponding line. For shared-citation questions, the attribution links it to a second Vi Chánh passage. The alternatives give Hán text or a short cue, and the answer is an edition-specific Vietnamese wording or PDF page.

The original wording often described the destination clearly enough to choose it without the supplied topic. The revised wording applies the same evidence condition to all 30 questions. Questions 05 and 07 also switched from asking for Vietnamese wording to asking for the corresponding Đạo Đức Kinh PDF page, because the original answers could be copied from Vi Chánh.

## Before and after

| Diagnostic | Original wording | Revised |
| --- | ---: | ---: |
| Bilingual target-only ranking chooses the correct passage | 26/30 | 15/30 |
| Vietnamese target-only ranking chooses the correct passage | 25/30 | 15/30 |
| Vietnamese TF–IDF retrieves an answer-bearing passage in the top five | 11/30 | 0/30 |
| Bilingual TF–IDF retrieves an answer-bearing passage in the top five | 10/30 | 10/30 |
| Gold answer can be copied verbatim from the supplied source passage | 2/30 | 0/30 |
| Gold answer appears verbatim in the question | 0/30 | 0/30 |
| Gold answer node can be reached within two graph edges | 0/30 | 0/30 |

The target-only ranking compares the same two answer passages on both versions, with the source withheld. The lexical indices cover 7,825 CV18 records with Vietnamese text. Both use titles and Vietnamese text. The bilingual index also includes Hán and Hán–Việt. Full-corpus retrieval measures answer exposure. The paired ranking measures how often retrieval scores alone favor the supported alternative. The correct label is A for 15 questions and B for 15.

With the topic restored, the Hán anchor or source attribution resolves the correct alternative for **30/30**. Swapping the supplied passage for a genuine citation of the alternative flips the supported choice in **28/28** verified swaps. The two Quan thư questions use visually checked adjacent lines as foils. Both foils are on the same Kinh Thi page and lack a corresponding checked Vi Chánh citation for a swap.

The scored diagnostics are lexical and structural checks on this development set. A stronger source-masked model and independent annotation review remain evaluation work.

## Reproduce

```sh
uv run --locked python scripts/cv18_qa.py ../group1/out/corpus.jsonl --pdf-root ../group1
uv run --locked python scripts/cv18_shortcuts.py ../group1/out/corpus.jsonl
uv run --locked python scripts/cv18_qa.py ../group1/out/corpus.jsonl \
  --pdf-root ../group1 --open-ended --output runs/cv18-qa-open-ended.json
uv run --locked python scripts/cv18_shortcuts.py ../group1/out/corpus.jsonl \
  --dataset runs/cv18-qa-open-ended.json --output runs/cv18-shortcuts-before.json
```

The two diagnostic JSON files report results by question ID. For model evaluation, provide the `topic` and `question` fields with the graph. The `answer`, `path`, `evidence`, `open_ended_question`, and `shortcut_control` fields belong to the evaluator.

[PDF evidence review](cv18-evidence-review.md) · [Shortcut test script](../scripts/cv18_shortcuts.py)
