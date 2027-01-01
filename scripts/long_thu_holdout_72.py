"""Evaluate the fixed Long Thư pipeline on 72 new questions with reviewed PDF evidence."""

import argparse
import json
from pathlib import Path

from long_thu_generalization import cohort, page_control, validate_generalization
from long_thu_independent import write_predictions
from long_thu_layout import DocumentLayout, LAYOUT_MODE, section_scopes
from long_thu_same_page import ANNOTATIONS as SAME_PAGE, LOCK as SAME_PAGE_LOCK, PREVIOUS
from long_thu_sources import read_page_texts
from long_thu_transfer import (
    ATTRIBUTION_LOCK, BOOK, LAYOUT_DETAIL_METHOD, LAYOUT_ENDPOINT_METHOD, PDF, TEST_LOCK,
    corpus_rows, normalized, read_annotations, run, sha256, validate_test_lock,
)


ANNOTATIONS = Path("data/long-thu-holdout-72.tsv")
LOCK = Path("data/long-thu-holdout-72-lock.json")
PIPELINE_COMMIT = "b0d1f60220233f4cf268766384568dfd546d1354"
EARLIER = (*PREVIOUS, SAME_PAGE)
FILES = (
    Path("scripts/long_thu_holdout_72.py"), ANNOTATIONS, *EARLIER, SAME_PAGE_LOCK, ATTRIBUTION_LOCK, TEST_LOCK,
    Path("scripts/long_thu_generalization.py"), Path("scripts/long_thu_independent.py"),
    Path("scripts/long_thu_matched.py"), Path("scripts/long_thu_same_page.py"),
)


def validate_dataset(annotations, records, page_texts):
    headings = {
        (scope.source.heading_page, normalized(scope.source.marker))
        for scope in section_scopes(DocumentLayout(page_texts), list(records.values()))
    }
    for item in annotations:
        if item["source_heading"]:
            marker = int(item["source_heading_page"]), normalized(item["source_heading"])
            if marker not in headings:
                raise ValueError(f"Missing printed heading for {item['record']}")
        else:
            marker = normalized(item["attribution_marker"])
            credit = records[item["attribution_record"]]
            if not marker or not any(
                f" {marker} " in f" {page_texts[page].text} " for page in credit["extra"]["viet_pdf_pages"]
            ):
                raise ValueError(f"Missing printed attribution for {item['record']}")
    return validate_generalization(
        [{**item, "source_heading": ""} for item in annotations], records, page_texts, EARLIER,
        shared_pages=True, shared_anchors=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--checkpoint", required=True, help="Local snapshot of the locked Qwen checkpoint")
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--page-text", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/long-thu-holdout-72-detail-verified"))
    args = parser.parse_args()
    if not Path(args.checkpoint).is_dir():
        parser.error("--checkpoint must point to the local snapshot directory")
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    args.annotations, args.attribution, args.question_wording = ANNOTATIONS, LAYOUT_MODE, "natural"
    args.split, args.llm = "test", True
    expected = {"pipeline_commit": PIPELINE_COMMIT, "files": {str(file): sha256(file) for file in FILES}}
    if json.loads(LOCK.read_text(encoding="utf-8")) != expected:
        raise ValueError("The 72-question Long Thư benchmark differs from its frozen manifest.")
    validate_test_lock(args)
    records = {row["id"]: row for row in corpus_rows(args.corpus) if row["book"] == BOOK}
    annotations = read_annotations(ANNOTATIONS)
    pages, earlier_works = validate_dataset(annotations, records, read_page_texts(args.page_text, PDF))
    earlier_pages = {item["page"] for file in EARLIER for item in read_annotations(file)}

    metrics, rows = run(args)
    method = LAYOUT_DETAIL_METHOD
    for row in rows:
        row["id"] = row["id"].replace("long-thu-test-", "long-thu-holdout-72-", 1)
        topic, *options = row["pdf_evidence"]
        target = row["path"][-1][0]
        row["cross_page"] = topic["page"] != row["answer"]
        row["new_work"] = topic["work"] not in earlier_works
        row["foil_on_topic_page"] = any(item["page"] == topic["page"] and item["record"] != target for item in options)
        row["genre"] = next(item["genre"] for item in options if item["record"] == target)
    metrics.update(
        split="holdout-72", frozen_pipeline_commit=PIPELINE_COMMIT, primary_method=method,
        baseline_method=LAYOUT_ENDPOINT_METHOD, evidence_pages=pages,
        new_evidence_pages=sorted({item["page"] for item in annotations} - earlier_pages),
        cited_works=len({item["work"] for item in annotations}),
        new_works=len({item["work"] for item in annotations} - earlier_works),
        cohorts={
            "cross_page": cohort([row for row in rows if row["cross_page"]], method),
            "same_page": cohort([row for row in rows if not row["cross_page"]], method),
            "new_work": cohort([row for row in rows if row["new_work"]], method),
            "seen_work": cohort([row for row in rows if not row["new_work"]], method),
            "foil_on_topic_page": cohort([row for row in rows if row["foil_on_topic_page"]], method),
        },
        genres={
            genre: cohort([row for row in rows if row["genre"] == genre], method)
            for genre in sorted({item["genre"] for item in annotations})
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
