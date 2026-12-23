# ML42 project plan

Study whether planning and graph lookahead improve two- and three-hop question answering under a small compute budget. Use public PathQuestion for a controlled comparison and build a Vietnamese evaluation from the CV18 Hán–Việt corpus. For both datasets, start from a supplied topic entity, predict answer entities, and return a graph path with evidence. Measure automatic entity linking separately if added.

## What the reference paper establishes

PPRR asks GPT-4 to decompose a question into ordered subquestions during training. It matches each subquestion to KG relations with a BERT-based cosine score, requests replanning when the match falls below 0.6, and shapes the REINFORCE reward with per-hop relation guidance and a terminal KG-embedding score. LEGAT adds a supervised lookahead signal from the relations available after each candidate action and propagates it through the neighborhood. Inference runs without GPT-4. Appendix B reports two NVIDIA A40 GPUs. [PPRR, §§3–4 and Appendices A–F](https://aclanthology.org/2026.findings-acl.1147/)

Table 1 reports 84.5 Hits@1 on WebQSP and 99.5 on MetaQA-3H. Table 2 reports 0.17 seconds for PPRR and higher WebQSP accuracy for PoG and Debate on Graph. Interpret latency with the paper's hardware and API setup. Table 3 reports a 6.6-point WebQSP drop when removing progressive planning and a 3.4-point drop when removing LEGAT. The PQ/PQL Mix values printed in Tables 1 and 3 differ. Cite the exact table and configuration if reporting them. The limitations section motivates missing-edge analysis and explicitly leaves unseen-relation generalization open. [PPRR results and limitations](https://aclanthology.org/2026.findings-acl.1147/)

## Midterm corpus and Vietnamese evaluation

The final CV18 export has 8,255 unique records and 7,215 sentence-level rows, including multiple translation types. The audit counts a complete literal sentence when the record is marked `sentence` and `dich_sat` and has Hán, Hán–Việt reading, and Vietnamese translation.

| Work | Total rows | Complete literal sentence rows | Complete and unflagged |
| --- | ---: | ---: | ---: |
| Kinh Thi I | 2,418 | 1,157 | 0 |
| Vi Chánh | 324 | 248 | 240 |
| Đạo Đức Kinh | 1,081 | 1,081 | 1,075 |
| Tăng Quảng Hiền Văn | 709 | 709 | 708 |
| Long Thư Tịnh Độ Văn | 3,723 | 2,826 | 0 |
| **Total** | **8,255** | **6,021** | **2,023** |

Start annotation from the three books with unflagged rows. The Kinh Thi and Long Thư zeroes reflect ubiquitous `ocr_disagreement` and `cross_edition_alignment` flags. Use flags for triage and source checks. The midterm report gives 91.52% alignment precision and 88.82% recall overall, with 64.71% on both for Long Thư. Part of the midterm Long Thư gold was used to tune the aligner. Create new gold QA labels for the final project.

Create a typed graph from source-backed facts such as `work_cites_work`, `work_contains_passage`, `passage_quotes_work`, and `passage_has_translation`, plus identifiers for editions, pages, and quoted spans. Assign a canonical ID per entity or passage, retain aliases across the three text representations, and attach source PDF, page, corpus record ID, and reviewer status to each edge. Preserve separate source pages for Hán and Vietnamese where the corpus records them. Keep text used for evidence separate from the answer field presented to the planner.

### A source-checked example

**Question** “Trong Vi Chánh, câu nói về dân là gốc của nước được dẫn từ sách nào?”

**Topic** Vi Chánh. **Answer** Thượng Thư. **Evidence** PDF page 10 (printed page 9), record `g1-vi-chanh-87e2445b9728`.

```mermaid
flowchart LR
  A["Vi Chánh"] -->|contains passage| B["Dân là gốc của nước…"]
  B -->|quotes work| C["Thượng Thư"]
```

This example illustrates the output and provenance schema. The single source passage contains the attribution and the quotation, so a direct text match could solve it. For the main evaluation, require separate supporting facts where practical and mark straightforward lookups for separate analysis.

### Annotation and split

1. Build a 30-question development pilot with independently sourced two- and three-hop chains. Expand to roughly 120–150 reviewed questions if the source graph supports the depth, reserving about 50–60 for held-out evaluation. These are planning targets. Count the questions and edge types the sources actually support.
2. Store `qid`, question, topic ID, accepted answer IDs and aliases, valid reasoning paths, source locators, hop count, and annotation decisions. Ask annotators to paraphrase independently from canonical relation names.
3. Split by source section or quotation family, including repeated Han lines, paraphrases, alternate editions, and overlapping path instances. Keep the KG available at inference and hide held-out QA labels and annotated plans. Check for single-edge shortcuts and validate at least one full gold path per question before freezing the test set.
4. Double-review a stratified subset for answer, relation order, and citations. Record agreement and adjudication. Flag unseen relations, aliases, OCR noise, and missing links separately when the sample is large enough.

## Experiments

| Run | Method | Question it answers |
| --- | --- | --- |
| Baseline | Train-only character TF–IDF and logistic regression over relation sequences, then execute the top plan | How much do question patterns alone recover? |
| Matched search baseline | Use the same ranked plans and execute the first valid one among five | How much comes from rejecting plans that cannot run? |
| Proposed | Cache one schema-constrained LLM plan per question, then score each candidate action with immediate plan fit and next-hop relation feasibility | Does explicit planning and one-step lookahead help on both graphs? |
| Ablation | Hold the candidate and traversal budgets fixed. Compare question-only scoring, planning only, lookahead only, and planning plus lookahead | Which component helps, and at which hop depths? |
| Oracle diagnostic | Execute the annotated relation plan | What errors remain when the plan is supplied? |
| Optional learned policy | Compare terminal-only REINFORCE with bounded per-hop reward shaping on public train examples, evaluating without an inference-time LLM | Do PPRR's training-time signals help a lightweight policy? |

The proposed search uses one inference-time planner call and symbolic lookahead. PPRR uses training-time decomposition, a learned LEGAT policy, and no LLM planner at inference. Report that design choice explicitly. A compact multilingual starting point is Qwen2.5-1.5B-Instruct with a bounded relation vocabulary and short prompts. Cache plans with model revision, prompt version, and decoding settings. Dev examples should decide whether to use multilingual E5 for relation scoring. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Multilingual E5](https://arxiv.org/abs/2402.05672)

Report Hits@1, macro per-question answer-set F1, relation-plan accuracy where labels exist, and evidence-path correctness including alternative valid paths. Track answer coverage, expansions, planner calls, latency, and peak VRAM. Report matched seeds and paired confidence intervals when test size permits. Analyze cases such as a valid wrong path, alias mismatch, dead-end plan, an answer reached through an unintended path, and an edge missing from the KG.

### Verified development pilot

The public IRN release contains 5,198 PQ-3H questions and 2,839 triples. The repository pilot uses a seeded split grouped by topic, with 4,202 train, 572 dev, and 424 held-back questions. The paper gives 4,163 / 535 / 520 for its PQ-3H split, so this pilot uses a different split and protocol. The known topic is supplied and the first answer is determined by lexical ordering of reachable endpoints.

| Dev method | Hits@1 | Answer F1 | Question coverage | Plan accuracy |
| --- | ---: | ---: | ---: | ---: |
| Top predicted plan | 43.71% | 43.94% | 49.83% | 42.66% |
| First executable of five | 73.95% | 73.89% | 88.11% | 71.68% |
| Annotated-plan oracle | 100.00% | 100.00% | 100.00% | 100.00% |

The increase from rejecting dead ends sets a strong comparison for a learned or LLM-based policy. The pilot uses templated English questions with supplied topics and annotated training plans. It provides no Vietnamese or PPRR result. [IRN data release](https://github.com/zmtkeke/IRN/tree/32f70d311978bfc1b911c60dff3e9d291b9a2447/PathQuestion)

## Submission checklist

- **Seminar.** Maximum 20 slides including title and references. Cover motivation, task and an illustrated input/output example, representative methods and their trade-offs, data, planned model and baseline, metrics and experiments, how you will analyze errors, extensions, and attributed visuals. Training results are optional for the seminar.
- **Report.** English, PDF, ACL Short Paper, maximum four main-text pages with the original typography and margins. References are outside the four pages. Use an appendix for supporting prompts and detailed results. Include abstract, task, related work, method, experiment setup, quantitative and qualitative analysis, conclusion and future work, and a summary of an alternative method when applicable. [Official ACL style files](https://github.com/acl-org/acl-style-files)
- **Reproducibility.** Package the code, permitted data and notebook in an archive, upload it to Google Drive for submission, and put the link in the report. Cite inherited datasets, model weights, code, figures, and results. Record dataset and model revisions, commands, split, seeds, and settings.
