# ML42 milestones

**Research question.** With the same candidate and search budgets, does LLM planning or one-step graph lookahead improve multi-hop QA over a lexical relation planner? Evaluate on public PathQuestion first. Use the CV18 corpus to test whether the same ideas carry over to source-backed Vietnamese questions.

| Milestone | Deliverable | Completion check | Status |
| --- | --- | --- | --- |
| 1. Reproduce and freeze the public benchmark | PathQuestion data revision, topic-grouped split, lexical baselines, and annotated-plan oracle | Reproduce the recorded development metrics and verify disjoint topic groups. Reserve test for the final comparison. | Complete. Reproduced 572 development results. |
| 2. Implement planning and search | Compact LLM relation-plan ranking and bounded graph traversal with optional one-step lookahead | Run lexical and LLM ordering with and without lookahead over the same candidate lists. Save graph paths and search costs. | First implementation and all four variants verified. |
| 3. Build Vietnamese QA data | Reviewed typed edges, Vietnamese questions, and PDF page citations from CV18 | Verify the development questions, run shortcut checks, and freeze a disjoint test split. | Thirty dev questions and 40 test questions verified. [Dev evidence review](cv18-evidence-review.md) · [Test protocol](final-evaluation-protocol.md) |
| 4. Evaluate and analyze | Development ablation, frozen final tests, and transfer evaluations | Measure answer and path quality on the public and Vietnamese benchmarks. | Completed the public benchmarks and the Long Thư transfer study. The frozen 64-question run matched 57 evidence paths. [Final results](final-results.md) · [Transfer results](transfer-results.md) |
| 5. Prepare submission | Seminar outline, report, and reproducibility package | Verify the English ACL Short Paper and its four-page main-text limit. Package code, notebook, and permitted data and add the Google Drive link. | Twelve-slide outline and four-page draft in the midterm template. The English ACL version, submission package and contribution details are pending. |

The public pilot uses supplied topic entities and a fixed graph. The comparison isolates plan ordering and next-hop feasibility. The Vietnamese evaluation uses separate development and test annotations.

## Next milestone gates

1. Independently review a sample of the Vietnamese annotations and record any disagreements.
2. Transfer the frozen results and failure examples into the seminar slides.
3. Package the report, code, notebook, annotations, and permitted data for submission.

[Research plan](project-plan.md) · [Development results](development-results.md) · [Seminar outline](seminar-outline.md) · [Report source](../report/hcmus/report.tex) · [Bibliography](../report/references.bib) · [Course requirements](../LM-code_requirements.pdf)

## Build the report draft

Build the report with XeLaTeX and latexmk. The generated PDF is `runs/report-hcmus/report.pdf`. [Build commands](transfer-results.md#biên-dịch-báo-cáo-theo-mẫu-giữa-kỳ)
