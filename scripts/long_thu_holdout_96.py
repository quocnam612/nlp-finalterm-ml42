"""Evaluate Long Thư on 96 locked questions, including printed back-matter headings."""

import argparse
import json
from pathlib import Path

from long_thu_generalization import cohort, page_control, validate_generalization
from long_thu_holdout_72 import ANNOTATIONS as HOLDOUT_72, EARLIER, FILES as EARLIER_FILES, LOCK as HOLDOUT_72_LOCK
from long_thu_independent import write_predictions
from long_thu_layout import LAYOUT_MODE
from long_thu_sources import paragraph_location, read_page_texts
from long_thu_transfer import (
    ATTRIBUTION_LOCK, BOOK, LAYOUT_ADJACENT_METHOD, LAYOUT_EXPLICIT_ROLE_METHOD, PDF, corpus_rows, normalized,
    read_annotations, run, sha256, validate_test_lock,
)


ANNOTATIONS = Path("data/long-thu-holdout-96.tsv")
LOCK = Path("data/long-thu-holdout-96-lock.json")
PIPELINE_COMMIT = "998b00732960035f6d0218932e9802db235304b1"
PREVIOUS = (*EARLIER, HOLDOUT_72)
FILES = (*EARLIER_FILES, HOLDOUT_72_LOCK, Path("scripts/long_thu_holdout_96.py"), ANNOTATIONS)


def validate_dataset(annotations, records, page_texts):
    for item in annotations:
        heading_page = int(item["source_heading_page"])
        marker = normalized(item["source_heading"])
        if not marker or f" {marker} " not in f" {page_texts[heading_page].text} " or heading_page > item["page"]:
            raise ValueError(f"Missing or misplaced heading for {item['record']}")
    return validate_generalization(
        [{**item, "source_heading": ""} for item in annotations], records, page_texts, PREVIOUS, shared_pages=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--checkpoint", required=True, help="Local snapshot of the locked Qwen checkpoint")
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--page-text", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/long-thu-holdout-96-explicit-roles"))
    args = parser.parse_args()
    if not Path(args.checkpoint).is_dir():
        parser.error("--checkpoint must point to the local snapshot directory")
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    args.annotations, args.attribution, args.question_wording = ANNOTATIONS, LAYOUT_MODE, "natural"
    args.split, args.llm = "test", True
    expected = {"pipeline_commit": PIPELINE_COMMIT, "files": {str(file): sha256(file) for file in FILES}}
    if json.loads(LOCK.read_text(encoding="utf-8")) != expected:
        raise ValueError("The 96-question Long Thư benchmark differs from its frozen manifest.")
    validate_test_lock(args)
    records = {row["id"]: row for row in corpus_rows(args.corpus) if row["book"] == BOOK}
    annotations = read_annotations(ANNOTATIONS)
    page_texts = read_page_texts(args.page_text, PDF)
    pages, earlier_works = validate_dataset(annotations, records, page_texts)
    earlier_pages = {item["page"] for file in PREVIOUS for item in read_annotations(file)}

    metrics, rows = run(args)
    method = LAYOUT_EXPLICIT_ROLE_METHOD
    for row in rows:
        row["id"] = row["id"].replace("long-thu-test-", "long-thu-holdout-96-", 1)
        topic, *options = row["pdf_evidence"]
        target = row["path"][-1][0]
        evidence = next(item for item in options if item["record"] == target)
        row["page_distance"] = abs(topic["page"] - evidence["page"])
        row["same_paragraph"] = paragraph_location(
            topic["checked_excerpt"], (topic["page"],), page_texts,
        ) == paragraph_location(evidence["checked_excerpt"], (evidence["page"],), page_texts)
        row["new_work_label"] = topic["work"] not in earlier_works
        row["foil_on_topic_page"] = any(item["page"] == topic["page"] and item["record"] != target for item in options)
        row["genre"] = evidence["genre"]
    metrics.update(
        split="holdout-96", frozen_pipeline_commit=PIPELINE_COMMIT, primary_method=method,
        attribution_manifest_sha256=sha256(ATTRIBUTION_LOCK),
        baseline_method=LAYOUT_ADJACENT_METHOD, evidence_pages=pages,
        new_evidence_pages=sorted({item["page"] for item in annotations} - earlier_pages),
        cited_works=len({item["work"] for item in annotations}),
        new_work_labels=len({item["work"] for item in annotations} - earlier_works),
        cohorts={
            "cross_page": cohort([row for row in rows if row["page_distance"]], method),
            "two_or_more_pages_apart": cohort([row for row in rows if row["page_distance"] >= 2], method),
            "same_page_different_paragraph": cohort([
                row for row in rows if not row["page_distance"] and not row["same_paragraph"]
            ], method),
            "same_paragraph": cohort([row for row in rows if row["same_paragraph"]], method),
            "foil_on_topic_page": cohort([row for row in rows if row["foil_on_topic_page"]], method),
            "new_work_label": cohort([row for row in rows if row["new_work_label"]], method),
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
