"""Evaluate Long Thư on the fixed PDF-disjoint test samples."""

import argparse
import json
from pathlib import Path

from long_thu_holdout import FROZEN_FILES as HOLDOUT_FILES, HOLDOUT, HOLDOUT_LOCK
from long_thu_independent import (
    FILES as INDEPENDENT_FILES,
    LOCK as INDEPENDENT_LOCK,
    QUESTIONS as INDEPENDENT_QUESTIONS,
    SOURCES as INDEPENDENT_SOURCES,
    evidence_locations,
    validate_annotations,
    write_predictions,
)
from long_thu_layout import LAYOUT_MODE
from long_thu_sources import LOCAL_REFERENCE_MODES, paragraph_location, read_page_texts
from long_thu_transfer import (
    BOOK, DEVELOPMENT, LAYOUT_CONTRAST_METHOD, MODEL, PDF, TEST, corpus_rows, normalized, read_annotations,
    run, sha256, validate_test_lock,
)


ANNOTATIONS = Path("data/long-thu-generalization.tsv")
LOCK = Path("data/long-thu-generalization-lock.json")
FILES = (ANNOTATIONS, INDEPENDENT_LOCK, Path("scripts/long_thu_generalization.py"))
PREVIOUS = (DEVELOPMENT, TEST, HOLDOUT, INDEPENDENT_QUESTIONS, INDEPENDENT_SOURCES)
FRESH_ANNOTATIONS = Path("data/long-thu-fresh.tsv")
FRESH_LOCK = Path("data/long-thu-fresh-lock.json")
FRESH_FILES = (FRESH_ANNOTATIONS, LOCK)
UNSEEN_ANNOTATIONS = Path("data/long-thu-unseen.tsv")
UNSEEN_LOCK = Path("data/long-thu-unseen-lock.json")
UNSEEN_FILES = (UNSEEN_ANNOTATIONS, FRESH_LOCK)
BROAD_ANNOTATIONS = Path("data/long-thu-broad.tsv")
BROAD_LOCK = Path("data/long-thu-broad-lock.json")
BROAD_FILES = (BROAD_ANNOTATIONS, UNSEEN_LOCK)
EXTENDED_ANNOTATIONS = Path("data/long-thu-extended-50.tsv")
EXTENDED_LOCK = Path("data/long-thu-extended-50-lock.json")
EXTENDED_FILES = (EXTENDED_ANNOTATIONS, BROAD_LOCK)


def validate_generalization(annotations, records, page_layers, previous=PREVIOUS, *, shared_pages=False):
    pages = validate_annotations(annotations, [], records, shared_pages=shared_pages)["qa"]
    earlier = [row for path in previous for row in read_annotations(path)]
    used_ids, used_pages = evidence_locations(earlier, records)
    ids, raw_pages = evidence_locations(annotations, records)
    if ids & used_ids or (not shared_pages and raw_pages & used_pages):
        raise ValueError("Generalization evidence overlaps with earlier Long Thư annotations.")
    prior_paragraphs = set()
    if shared_pages:
        for row in earlier:
            for record, excerpt in (
                (row["record"], row.get("printed_citation")), (row["excerpt_record"], row["checked_excerpt"]),
                (row.get("attribution_record"), row.get("attribution_marker")),
            ):
                if record and (text := normalized(excerpt or "")):
                    prior_paragraphs.update(
                        (page, index)
                        for page in records[record]["extra"]["viet_pdf_pages"]
                        for index, paragraph in enumerate(page_layers[page].paragraphs)
                        if f" {text} " in f" {paragraph} "
                    )
    for field in ("checked_excerpt", "cue"):
        current = {normalized(row[field]) for row in annotations}
        prior = {normalized(row[field]) for row in earlier if row.get(field)}
        if current & prior:
            raise ValueError(f"Generalization {field} occurs in an earlier set.")
    for row in annotations:
        page = row["page"]
        printed_page = f" {page_layers[page].text} "
        if any(f" {normalized(row[field])} " not in printed_page for field in ("printed_citation", "checked_excerpt")):
            raise ValueError(f"Evidence text is missing from the stated PDF page: {row['record']}")
        if shared_pages:
            for field in ("printed_citation", "checked_excerpt"):
                location = paragraph_location(row[field], (page,), page_layers)
                if location is None or location in prior_paragraphs:
                    raise ValueError(f"Evidence paragraph is ambiguous or previously annotated: {row['record']}")
        if heading := row.get("source_heading"):
            heading_page = int(row["source_heading_page"])
            if (heading_page not in raw_pages and not shared_pages) or not any(
                f" {normalized(heading)} " in f" {paragraph} "
                for paragraph in page_layers[heading_page].paragraphs
            ):
                raise ValueError(f"Source heading is missing from the split's PDF evidence: {row['record']}")
    return pages, {row["work"] for row in earlier if row["work"]}


def cohort(rows, method):
    return {
        "questions": len(rows),
        "correct": sum(row["methods"][method]["correct"] for row in rows),
        "answer_and_path": sum(
            row["methods"][method]["correct"] and row["methods"][method]["path_exact"] for row in rows
        ),
        "abstained": sum(row["methods"][method]["choice"] is None for row in rows),
        "automatic_graph_exact_with_known_candidates": sum(
            row["methods"]["adapted_graph_linked"]["correct"]
            and row["methods"]["adapted_graph_linked"]["path_exact"] for row in rows
        ),
    }


def page_control(rows):
    """Use gold candidate pages as a check on page proximity as a shortcut."""
    correct = abstained = 0
    for row in rows:
        topic, *candidates = row["pdf_evidence"]
        matching = [candidate for candidate in candidates if candidate["page"] == topic["page"]]
        if len(matching) == 1:
            correct += matching[0]["record"] == row["path"][-1][0]
        else:
            abstained += 1
    return {"correct": correct, "abstained": abstained}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--page-text", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--dataset", choices=("generalization", "fresh", "unseen", "broad", "extended-50"), default="generalization",
    )
    parser.add_argument("--question-wording", choices=("original", "natural"))
    parser.add_argument(
        "--attribution", choices=("scoped", "cross-page", "local-references", "document-structure", LAYOUT_MODE),
    )
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--checkpoint", default=MODEL)
    args = parser.parse_args()
    args.attribution = args.attribution or {
        "generalization": "local-references", "fresh": "document-structure",
        "unseen": LAYOUT_MODE, "broad": LAYOUT_MODE, "extended-50": LAYOUT_MODE,
    }[args.dataset]
    args.annotations, previous = {
        "generalization": (ANNOTATIONS, PREVIOUS),
        "fresh": (FRESH_ANNOTATIONS, (*PREVIOUS, ANNOTATIONS)),
        "unseen": (UNSEEN_ANNOTATIONS, (*PREVIOUS, ANNOTATIONS, FRESH_ANNOTATIONS)),
        "broad": (BROAD_ANNOTATIONS, (*PREVIOUS, ANNOTATIONS, FRESH_ANNOTATIONS, UNSEEN_ANNOTATIONS)),
        "extended-50": (
            EXTENDED_ANNOTATIONS, (*PREVIOUS, ANNOTATIONS, FRESH_ANNOTATIONS, UNSEEN_ANNOTATIONS, BROAD_ANNOTATIONS),
        ),
    }[args.dataset]
    args.split = "test"
    args.question_wording = args.question_wording or (
        "natural" if args.dataset in {"unseen", "broad", "extended-50"} else "original"
    )
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    suffix = "" if args.attribution == "scoped" else f"-{args.attribution}"
    if args.llm and args.attribution == "local-references":
        suffix += "-evidence"
    if args.llm and args.attribution == "document-structure":
        suffix += "-reference-verified"
    if args.llm and args.attribution == LAYOUT_MODE:
        suffix += "-contrast-verified"
    if args.dataset == "fresh" and args.attribution == "local-references":
        suffix = ""
    if args.question_wording == "natural":
        suffix += "-natural"
    device = "" if args.llm else "-cpu"
    args.output = args.output or Path(f"runs/long-thu-{args.dataset}{suffix}{device}")

    manifests = ((LOCK, FILES), (INDEPENDENT_LOCK, INDEPENDENT_FILES), (HOLDOUT_LOCK, HOLDOUT_FILES))
    if args.dataset in {"fresh", "unseen", "broad", "extended-50"}:
        manifests += ((FRESH_LOCK, FRESH_FILES),)
    if args.dataset in {"unseen", "broad", "extended-50"}:
        manifests += ((UNSEEN_LOCK, UNSEEN_FILES),)
    if args.dataset in {"broad", "extended-50"}:
        manifests += ((BROAD_LOCK, BROAD_FILES),)
    if args.dataset == "extended-50":
        manifests += ((EXTENDED_LOCK, EXTENDED_FILES),)
    for lock, files in manifests:
        if {str(file): sha256(file) for file in files} != json.loads(lock.read_text(encoding="utf-8")):
            raise ValueError(f"Generalization inputs differ from the frozen manifest: {lock}")
    validate_test_lock(args)
    records = {row["id"]: row for row in corpus_rows(args.corpus) if row["book"] == BOOK}
    annotations = read_annotations(args.annotations)
    extended = args.dataset == "extended-50"
    pages, used_works = validate_generalization(
        annotations, records, read_page_texts(args.page_text, PDF), previous, shared_pages=extended,
    )
    metrics, rows = run(args)
    method = "joint_context_qwen_opening_verified" if args.llm else "joint_context"
    if args.llm and args.attribution in LOCAL_REFERENCE_MODES:
        method = "joint_context_qwen_evidence_verified"
    if args.llm and args.attribution == "document-structure":
        method = "joint_context_qwen_reference_verified"
    if args.llm and args.attribution == LAYOUT_MODE:
        method = LAYOUT_CONTRAST_METHOD
    if extended:
        previous_rows = [annotation for file in previous for annotation in read_annotations(file)]
        _, previous_pages = evidence_locations(previous_rows, records)
    for row in rows:
        row["id"] = row["id"].replace("long-thu-test-", f"long-thu-{args.dataset}-", 1)
        row["work_previously_annotated"] = row["pdf_evidence"][0]["work"] in used_works
        row["same_page_as_topic"] = row["answer"] == row["pdf_evidence"][0]["page"]
        if extended:
            row["previously_annotated_pages"] = sorted(
                {item["page"] for item in row["pdf_evidence"]} & previous_pages,
            )
    metrics.update(
        split=args.dataset, question_wording=args.question_wording, primary_method=method, evidence_pages=pages,
        cited_works=len({row["work"] for row in annotations}),
        new_works=len({row["work"] for row in annotations} - used_works),
        cohorts={
            "new_work": cohort([row for row in rows if not row["work_previously_annotated"]], method),
            "seen_work": cohort([row for row in rows if row["work_previously_annotated"]], method),
            "cross_page": cohort([row for row in rows if not row["same_page_as_topic"]], method),
            "same_page": cohort([row for row in rows if row["same_page_as_topic"]], method),
        },
        topic_page_control_with_gold_candidate_pages=page_control(rows),
    )
    if extended:
        metrics["cohorts"].update(
            new_pages=cohort([row for row in rows if not row["previously_annotated_pages"]], method),
            shared_pages=cohort([row for row in rows if row["previously_annotated_pages"]], method),
        )
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(metrics, indent=2, ensure_ascii=False) + "\n"
    (args.output / "metrics.json").write_text(summary, encoding="utf-8")
    write_predictions(args.output / "predictions.jsonl", rows)
    print(summary, end="")


if __name__ == "__main__":
    main()
