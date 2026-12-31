"""Evaluate Long Thư with locked alternatives from neighboring sections."""

import argparse
import json
from pathlib import Path

from long_thu_generalization import (
    ANNOTATIONS as GENERALIZATION,
    BOUNDARY_ANNOTATIONS,
    BROAD_ANNOTATIONS,
    DIVERSE_ANNOTATIONS,
    EXTENDED_ANNOTATIONS,
    FRESH_ANNOTATIONS,
    PREVIOUS,
    UNSEEN_ANNOTATIONS,
    cohort,
    page_control,
    validate_generalization,
)
from long_thu_independent import write_predictions
from long_thu_layout import LAYOUT_MODE
from long_thu_sources import read_page_texts
from long_thu_transfer import (
    ATTRIBUTION_LOCK,
    BOOK,
    LAYOUT_CANDIDATE_METHOD,
    LAYOUT_PROPOSITION_METHOD,
    PDF,
    TEST_LOCK,
    corpus_rows,
    read_annotations,
    run,
    sha256,
    validate_test_lock,
)


ANNOTATIONS = Path("data/long-thu-matched-32.tsv")
LOCK = Path("data/long-thu-matched-32-lock.json")
PIPELINE_COMMIT = "8df31b375c07e1c5455ca5baebc218d1ab005355"
EARLIER = (
    *PREVIOUS, GENERALIZATION, FRESH_ANNOTATIONS, UNSEEN_ANNOTATIONS, BROAD_ANNOTATIONS,
    EXTENDED_ANNOTATIONS, DIVERSE_ANNOTATIONS, BOUNDARY_ANNOTATIONS,
)
FILES = (
    Path("scripts/long_thu_matched.py"), ANNOTATIONS, *EARLIER, ATTRIBUTION_LOCK, TEST_LOCK,
    Path("scripts/long_thu_generalization.py"), Path("scripts/long_thu_independent.py"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--checkpoint", required=True, help="Local Qwen snapshot to check against the locked model")
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--page-text", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/long-thu-matched-32-candidate-recovery"))
    args = parser.parse_args()
    if not Path(args.checkpoint).is_dir():
        parser.error("--checkpoint must point to the local snapshot directory")
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    args.annotations = ANNOTATIONS
    args.attribution = LAYOUT_MODE
    args.question_wording = "natural"
    args.split = "test"
    args.llm = True
    frozen = json.loads(LOCK.read_text(encoding="utf-8"))
    if frozen != {"pipeline_commit": PIPELINE_COMMIT, "files": {str(file): sha256(file) for file in FILES}}:
        raise ValueError("Matched Long Thư benchmark files differ from the frozen manifest.")
    validate_test_lock(args)

    records = {row["id"]: row for row in corpus_rows(args.corpus) if row["book"] == BOOK}
    annotations = read_annotations(ANNOTATIONS)
    evidence_pages, earlier_works = validate_generalization(
        annotations, records, read_page_texts(args.page_text, PDF), EARLIER, shared_pages=True,
    )
    metrics, rows = run(args)
    method = LAYOUT_CANDIDATE_METHOD
    for row in rows:
        row["id"] = row["id"].replace("long-thu-test-", "long-thu-matched-32-", 1)
        topic, *candidates = row["pdf_evidence"]
        row["same_page_distractor"] = any(
            item["page"] == topic["page"] and item["record"] != row["path"][-1][0] for item in candidates
        )
        row["cross_page"] = row["answer"] != topic["page"]
    metrics.update(
        split="matched-32",
        primary_method=method,
        frozen_pipeline_commit=PIPELINE_COMMIT,
        baseline_method=LAYOUT_PROPOSITION_METHOD,
        evidence_pages=evidence_pages,
        cited_works=len({row["work"] for row in annotations}),
        new_works=len({row["work"] for row in annotations} - earlier_works),
        cohorts={
            "cross_page": cohort([row for row in rows if row["cross_page"]], method),
            "same_page_distractor": cohort([row for row in rows if row["same_page_distractor"]], method),
            "other_page_distractor": cohort([row for row in rows if not row["same_page_distractor"]], method),
        },
        topic_page_control_with_gold_candidate_pages=page_control(rows),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(metrics, indent=2, ensure_ascii=False) + "\n"
    (args.output / "metrics.json").write_text(summary, encoding="utf-8")
    write_predictions(args.output / "predictions.jsonl", rows)
    print(summary, end="")


if __name__ == "__main__":
    main()
