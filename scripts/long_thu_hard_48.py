"""Evaluate the frozen Long Thư pipeline on new cross-page evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

from long_thu_generalization import cohort, page_control, validate_generalization
from long_thu_holdout_96 import ANNOTATIONS as HOLDOUT_96, FILES as EARLIER_FILES, LOCK as HOLDOUT_96_LOCK
from long_thu_holdout_96 import PREVIOUS as EARLIER
from long_thu_independent import write_predictions
from long_thu_layout import LAYOUT_MODE
from long_thu_sources import read_page_texts
from long_thu_transfer import (
    ATTRIBUTION_LOCK, BOOK, INTENT_GRAPH_METHOD, LAYOUT_EXPLICIT_ROLE_METHOD, LAYOUT_SECTION_METHOD,
    PDF, corpus_rows, load_reviewed,
    read_annotations, run, sha256, validate_test_lock,
)


ANNOTATIONS = Path("data/long-thu-hard-48.tsv")
LOCK = Path("data/long-thu-hard-48-lock.json")
PIPELINE_COMMIT = "dfa68332f47caefecb7b41fe7cf314b82dd913a8"
PREVIOUS = (*EARLIER, HOLDOUT_96)
FILES = (*EARLIER_FILES, HOLDOUT_96_LOCK, Path("scripts/long_thu_hard_48.py"), ANNOTATIONS)


def mark_distances(row):
    topic, *options = row["pdf_evidence"]
    target = row["path"][-1][0]
    foil = next(item for item in options if item["record"] != target)
    row["page_distance"] = abs(topic["page"] - row["answer"])
    row["foil_distance"] = abs(topic["page"] - foil["page"])
    row["genre"] = next(item["genre"] for item in options if item["record"] == target)


def validate_dataset(annotations, records, page_texts, pdf):
    pages, _ = validate_generalization(annotations, records, page_texts, PREVIOUS, shared_pages=True)
    questions = load_reviewed(ANNOTATIONS, pdf, records, "test", question_wording="natural")
    for row in questions:
        mark_distances(row)
    if Counter(row["page_distance"] for row in questions) != {1: 32, 2: 12, 3: 4}:
        raise ValueError("The Long Thư challenge differs from its frozen cross-page design.")
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--checkpoint", required=True, help="Local snapshot of the locked Qwen checkpoint")
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--page-text", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/long-thu-hard-48-section-contained"))
    args = parser.parse_args()
    if not Path(args.checkpoint).is_dir():
        parser.error("--checkpoint must point to the local snapshot directory")
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    args.annotations, args.attribution, args.question_wording = ANNOTATIONS, LAYOUT_MODE, "natural"
    args.split, args.llm = "test", True
    expected = {"pipeline_commit": PIPELINE_COMMIT, "files": {str(file): sha256(file) for file in FILES}}
    if json.loads(LOCK.read_text(encoding="utf-8")) != expected:
        raise ValueError("The Long Thư challenge differs from its frozen manifest.")
    validate_test_lock(args)
    records = {row["id"]: row for row in corpus_rows(args.corpus) if row["book"] == BOOK}
    annotations = read_annotations(ANNOTATIONS)
    pages = validate_dataset(annotations, records, read_page_texts(args.page_text, PDF), args.pdf)

    metrics, rows = run(args)
    method = LAYOUT_SECTION_METHOD
    for row in rows:
        row["id"] = row["id"].replace("long-thu-test-", "long-thu-hard-48-", 1)
        mark_distances(row)
    def section_cohort(group):
        return {
            **cohort(group, method),
            "intent_graph_exact_with_known_candidates": sum(
                row["methods"][INTENT_GRAPH_METHOD]["correct"] and row["methods"][INTENT_GRAPH_METHOD]["path_exact"]
                for row in group
            ),
        }

    metrics.update(
        split="hard-48", frozen_pipeline_commit=PIPELINE_COMMIT, primary_method=method,
        attribution_manifest_sha256=sha256(ATTRIBUTION_LOCK),
        baseline_method=LAYOUT_EXPLICIT_ROLE_METHOD, evidence_pages=pages,
        cited_works=len({item["work"] for item in annotations}),
        cohorts={
            "adjacent_pages": section_cohort([row for row in rows if row["page_distance"] == 1]),
            "two_or_more_pages_apart": section_cohort([row for row in rows if row["page_distance"] >= 2]),
            "closer_foil": section_cohort([row for row in rows if row["foil_distance"] < row["page_distance"]]),
            "equal_distance_foil": section_cohort([row for row in rows if row["foil_distance"] == row["page_distance"]]),
        },
        genres={
            genre: section_cohort([row for row in rows if row["genre"] == genre])
            for genre in sorted({item["genre"] for item in annotations})
        },
        topic_page_control_with_gold_candidate_pages=page_control(rows),
        nearest_page_control_with_gold_candidate_pages={
            "correct": sum(row["page_distance"] < row["foil_distance"] for row in rows),
            "abstained": sum(row["page_distance"] == row["foil_distance"] for row in rows),
        },
    )
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(metrics, indent=2, ensure_ascii=False) + "\n"
    (args.output / "metrics.json").write_text(summary, encoding="utf-8")
    write_predictions(args.output / "predictions.jsonl", rows)
    print(summary, end="")


if __name__ == "__main__":
    main()
