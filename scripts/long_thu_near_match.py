"""Evaluate Long Thư on matched passages and nearby record distractors."""

import argparse
from collections import Counter
import json
from pathlib import Path

from long_thu_generalization import cohort, page_control, validate_generalization
from long_thu_hard_48 import ANNOTATIONS as HARD_48, LOCK as HARD_48_LOCK, PREVIOUS as EARLIER, mark_distances
from long_thu_independent import evidence_locations, write_predictions
from long_thu_layout import LAYOUT_MODE
from long_thu_sources import paragraph_location, read_page_texts
from long_thu_transfer import (
    ATTRIBUTION_LOCK, BOOK, INTENT_GRAPH_METHOD, LAYOUT_SECTION_CUE_METHOD, LAYOUT_SECTION_RECORD_METHOD,
    PDF, TEST_LOCK, corpus_rows, load_reviewed, normalized, read_annotations, run, sha256, validate_test_lock,
)


ANNOTATIONS = Path("data/long-thu-near-match-48.tsv")
LOCK = Path("data/long-thu-near-match-48-lock.json")
PIPELINE_COMMIT = "b305b37dd1f36ce08bf95d570222eb1f3f68fc19"
PREVIOUS = (*EARLIER, HARD_48)
FILES = (
    Path("scripts/long_thu_near_match.py"), ANNOTATIONS, *PREVIOUS, HARD_48_LOCK, TEST_LOCK, ATTRIBUTION_LOCK,
    *(Path(path) for path in (
        "scripts/long_thu_hard_48.py", "scripts/long_thu_generalization.py", "scripts/long_thu_independent.py",
        "scripts/long_thu_transfer.py", "scripts/long_thu_evidence.py", "scripts/long_thu_layout.py",
        "scripts/long_thu_sources.py", "scripts/pq_experiment.py", "scripts/cv18_experiment.py",
        "scripts/cv18_qa.py", "scripts/cv18_shortcuts.py", "uv.lock",
    )),
)


def validate_dataset(annotations, records, pages, pdf):
    evidence_pages, _ = validate_generalization(annotations, records, pages, PREVIOUS, shared_pages=True)
    earlier = [item for file in PREVIOUS for item in read_annotations(file)]
    used, _ = evidence_locations(earlier, records)
    previous_decoys = {item["decoy_record"] for item in earlier if item.get("decoy_record")}
    decoys = [item for item in annotations if item["decoy_record"]]
    decoy_ids = {item["decoy_record"] for item in decoys}
    targets = {item["record"] for item in annotations}
    if len(decoys) != len(decoy_ids) or decoy_ids & (used | previous_decoys | targets) or targets & previous_decoys:
        raise ValueError("An annotated distractor overlaps with other benchmark evidence.")
    decoy_entries = [
        {**item, "record": item["decoy_record"], "excerpt_record": item["decoy_record"],
         "printed_citation": item["decoy_excerpt"], "checked_excerpt": item["decoy_excerpt"]}
        for item in decoys
    ]
    validate_generalization(decoy_entries, records, pages, PREVIOUS, shared_pages=True)
    previous_decoy_locations = {
        paragraph_location(item["decoy_excerpt"], (item["page"],), pages)
        for item in earlier if item.get("decoy_excerpt")
    } - {None}
    locations = {}
    for item in annotations:
        record, page = item["record"], item["page"]
        target_location = paragraph_location(item["checked_excerpt"], (page,), pages)
        decoy_location = None
        if decoy_id := item["decoy_record"]:
            decoy = records[decoy_id]
            decoy_location = paragraph_location(item["decoy_excerpt"], (page,), pages)
            if (
                decoy["extra"]["viet_file"] != PDF or page not in decoy["extra"]["viet_pdf_pages"]
                or normalized(item["decoy_excerpt"]) not in normalized(decoy["viet"])
                or decoy["extra"]["section_viet"] != records[record]["extra"]["section_viet"]
                or not item["decoy_note"]
            ):
                raise ValueError(f"Missing or invalid distractor for {record}")
        if {target_location, decoy_location} & previous_decoy_locations:
            raise ValueError(f"Previously annotated distractor paragraph for {record}")
        locations[record] = decoy_location is not None and target_location == decoy_location
    questions = load_reviewed(ANNOTATIONS, pdf, records, "test", question_wording="natural")
    for row in questions:
        mark_distances(row)
    if (
        Counter(row["page_distance"] for row in questions) != {0: 40, 1: 8}
        or len(decoys) != 44 or sum(locations.values()) != 35
        or Counter(Counter(item["pair"] for item in annotations).values()) != {2: 24}
    ):
        raise ValueError("The test sample differs from the frozen matched design.")
    return evidence_pages, {normalized(item["work"]) for item in earlier}, locations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--checkpoint", required=True, help="Local snapshot of the frozen Qwen model")
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--page-text", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/long-thu-near-match-48-cue-verified"))
    args = parser.parse_args()
    if not Path(args.checkpoint).is_dir():
        parser.error("--checkpoint must point to the local snapshot directory")
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    args.annotations, args.attribution, args.question_wording = ANNOTATIONS, LAYOUT_MODE, "natural"
    args.split, args.llm = "test", True
    manifest = {"pipeline_commit": PIPELINE_COMMIT, "files": {str(file): sha256(file) for file in FILES}}
    if json.loads(LOCK.read_text(encoding="utf-8")) != manifest:
        raise ValueError("The near-match holdout differs from its frozen manifest.")
    validate_test_lock(args)
    records = {row["id"]: row for row in corpus_rows(args.corpus) if row["book"] == BOOK}
    annotations = read_annotations(ANNOTATIONS)
    pages = read_page_texts(args.page_text, PDF)
    evidence_pages, earlier_works, same_paragraph = validate_dataset(annotations, records, pages, args.pdf)

    metrics, rows = run(args)
    method = LAYOUT_SECTION_CUE_METHOD
    exact_by_pair = Counter()
    for row in rows:
        row["id"] = row["id"].replace("long-thu-test-", "long-thu-near-match-48-", 1)
        mark_distances(row)
        target = next(item for item in row["pdf_evidence"] if item["record"] == row["path"][-1][0])
        chosen = row["methods"][method]
        row["annotated_decoy"] = target["decoy_record"] or None
        row["same_paragraph_as_decoy"] = same_paragraph[target["record"]]
        row["selected_annotated_decoy"] = bool(row["annotated_decoy"] and chosen.get("record") == row["annotated_decoy"])
        row["new_work_label"] = normalized(target["work"]) not in earlier_works
        exact_by_pair[target["pair"]] += chosen["correct"] and chosen["path_exact"]

    work_labels = {normalized(item["work"]) for item in annotations}
    groups = {
        "cross_page": [row for row in rows if row["page_distance"]],
        "same_page": [row for row in rows if not row["page_distance"]],
        "annotated_decoy": [row for row in rows if row["annotated_decoy"]],
        "same_paragraph_as_decoy": [row for row in rows if row["same_paragraph_as_decoy"]],
        "new_work_label": [row for row in rows if row["new_work_label"]],
    }
    metrics.update(
        split="near-match-48", frozen_pipeline_commit=PIPELINE_COMMIT, primary_method=method,
        baseline_method=LAYOUT_SECTION_RECORD_METHOD, evidence_pages=evidence_pages,
        annotation_manifest_sha256=sha256(LOCK),
        cited_works=len(work_labels), new_work_labels=len(work_labels - earlier_works),
        exact_pairs=sum(exact == 2 for exact in exact_by_pair.values()),
        selected_annotated_decoy=sum(row["selected_annotated_decoy"] for row in rows),
        cohorts={name: cohort(group, method) for name, group in groups.items()},
        intent_graph_exact_with_known_candidates=metrics["methods"][INTENT_GRAPH_METHOD]["answer_and_path"],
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
