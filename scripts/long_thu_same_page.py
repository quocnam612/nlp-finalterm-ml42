"""Evaluate Long Thư retrieval with locked same-page evidence distractors."""

import argparse
import json
from pathlib import Path

from long_thu_generalization import cohort, page_control, validate_generalization
from long_thu_independent import write_predictions
from long_thu_layout import DocumentLayout, LAYOUT_MODE, section_scopes
from long_thu_matched import ANNOTATIONS as MATCHED, EARLIER, LOCK as MATCHED_LOCK
from long_thu_sources import read_page_texts
from long_thu_transfer import (
    ATTRIBUTION_LOCK, BOOK, LAYOUT_DISCOURSE_METHOD, LAYOUT_ENDPOINT_METHOD, PDF, TEST_LOCK,
    corpus_rows, normalized, read_annotations, run, sha256, validate_test_lock,
)


ANNOTATIONS = Path("data/long-thu-same-page-36.tsv")
LOCK = Path("data/long-thu-same-page-36-lock.json")
PIPELINE_COMMIT = "3fe56b394d89a9a1380c24198d9be442bad49c22"
PREVIOUS = (*EARLIER, MATCHED)
FILES = (
    Path("scripts/long_thu_same_page.py"), ANNOTATIONS, *PREVIOUS, MATCHED_LOCK, ATTRIBUTION_LOCK, TEST_LOCK,
    Path("scripts/long_thu_matched.py"), Path("scripts/long_thu_generalization.py"),
    Path("scripts/long_thu_independent.py"),
)


def validate_dataset(annotations, records, page_texts):
    # Compare headings over consecutive printed lines, including headings broken into separate blocks.
    headings = {
        (scope.source.heading_page, normalized(scope.source.marker))
        for scope in section_scopes(DocumentLayout(page_texts), list(records.values()))
    }
    for item in annotations:
        record = item["record"]
        if (int(item["source_heading_page"]), normalized(item["source_heading"])) not in headings:
            raise ValueError(f"Missing printed heading for {record}")
        decoy = records[item["decoy_record"]]
        phrase = normalized(item["decoy_excerpt"])
        if (
            decoy["id"] == record or item["page"] not in decoy["extra"]["viet_pdf_pages"]
            or not phrase or f" {phrase} " not in f" {normalized(decoy['viet'])} "
            or f" {phrase} " not in f" {page_texts[item['page']].text} " or not item["decoy_note"]
        ):
            raise ValueError(f"Invalid same-page distractor for {record}")
    return validate_generalization(
        [{**item, "source_heading": ""} for item in annotations],
        records, page_texts, PREVIOUS, shared_pages=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--checkpoint", required=True, help="Local snapshot of the locked Qwen checkpoint")
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--page-text", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/long-thu-same-page-36-endpoint-verified"))
    args = parser.parse_args()
    if not Path(args.checkpoint).is_dir():
        parser.error("--checkpoint must point to the local snapshot directory")
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    args.annotations, args.attribution, args.question_wording = ANNOTATIONS, LAYOUT_MODE, "natural"
    args.split, args.llm = "test", True
    frozen = json.loads(LOCK.read_text(encoding="utf-8"))
    if frozen != {"pipeline_commit": PIPELINE_COMMIT, "files": {str(file): sha256(file) for file in FILES}}:
        raise ValueError("Same-page benchmark files differ from the frozen manifest.")
    validate_test_lock(args)
    records = {row["id"]: row for row in corpus_rows(args.corpus) if row["book"] == BOOK}
    annotations = read_annotations(ANNOTATIONS)
    pages, earlier_works = validate_dataset(annotations, records, read_page_texts(args.page_text, PDF))

    metrics, rows = run(args)
    method = LAYOUT_ENDPOINT_METHOD
    for row in rows:
        row["id"] = row["id"].replace("long-thu-test-", "long-thu-same-page-36-", 1)
        topic, *options = row["pdf_evidence"]
        target = row["path"][-1][0]
        evidence = next(item for item in options if item["record"] == target)
        row["cross_page"] = topic["page"] != row["answer"]
        row["foil_on_topic_page"] = any(item["page"] == topic["page"] and item["record"] != target for item in options)
        row["selected_annotated_decoy"] = row["methods"][method].get("record") == evidence["decoy_record"]
    metrics.update(
        split="same-page-36",
        frozen_pipeline_commit=PIPELINE_COMMIT,
        primary_method=method,
        baseline_method=LAYOUT_DISCOURSE_METHOD,
        evidence_pages=pages,
        cited_works=len({item["work"] for item in annotations}),
        new_works=len({item["work"] for item in annotations} - earlier_works),
        selected_annotated_decoy=sum(row["selected_annotated_decoy"] for row in rows),
        cohorts={
            "cross_page": cohort([row for row in rows if row["cross_page"]], method),
            "foil_on_topic_page": cohort([row for row in rows if row["foil_on_topic_page"]], method),
            "other_foil": cohort([row for row in rows if not row["foil_on_topic_page"]], method),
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
