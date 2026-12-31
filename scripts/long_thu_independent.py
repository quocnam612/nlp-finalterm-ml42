"""Evaluate the fixed Long Thư independent set with the selected attribution mode."""

import argparse
import json
from pathlib import Path

from long_thu_holdout import HOLDOUT, HOLDOUT_LOCK
from long_thu_layout import LAYOUT_MODE
from long_thu_sources import ATTRIBUTION_MODES, extract_sources, read_page_texts
from long_thu_transfer import (
    ALIASES, ATTRIBUTION_LOCK, BOOK, DEVELOPMENT, MODEL, PDF, TEST, TEST_LOCK,
    corpus_rows, normalized, read_annotations, run, sha256, validate_test_lock,
)


QUESTIONS = Path("data/long-thu-independent-qa.tsv")
SOURCES = Path("data/long-thu-independent-sources.tsv")
LOCK = Path("data/long-thu-independent-lock.json")
FILES = (
    QUESTIONS, SOURCES, TEST_LOCK, HOLDOUT_LOCK, ATTRIBUTION_LOCK,
    Path("scripts/long_thu_independent.py"),
)


def evidence_locations(annotations, records, *, include_attributions=True):
    ids = {row[field] for row in annotations for field in ("record", "excerpt_record")}
    if include_attributions:
        ids.update(row["attribution_record"] for row in annotations if row.get("attribution_record"))
    pages = {page for record in ids for page in records[record]["extra"]["viet_pdf_pages"]}
    return ids, pages


def validate_annotations(questions, sources, records, *, shared_pages=False, shared_anchors=False):
    earlier = [row for path in (DEVELOPMENT, TEST, HOLDOUT) for row in read_annotations(path)]
    prior_ids, prior_pages = evidence_locations(earlier, records)
    qa_ids, qa_pages = evidence_locations(questions, records, include_attributions=not shared_anchors)
    audit_ids, audit_pages = evidence_locations(sources, records)
    if (qa_ids | audit_ids) & prior_ids or (not shared_pages and (qa_pages | audit_pages) & prior_pages):
        raise ValueError("Independent evidence overlaps with an earlier Long Thư set.")
    if qa_ids & audit_ids or qa_pages & audit_pages:
        raise ValueError("QA and attribution-audit evidence must use separate pages.")
    for field in ("cue", "checked_excerpt"):
        annotations = questions if field == "cue" else questions + sources
        values = {normalized(row[field]) for row in annotations}
        if len(values) != len(annotations) or values & {normalized(row[field]) for row in earlier}:
            raise ValueError(f"Independent {field} repeats an annotation.")
    for row in questions:
        if row["attribution_record"]:
            source = records[row["attribution_record"]]
            if normalized(row["attribution_marker"]) not in normalized(source["viet"]):
                raise ValueError(f"Independent attribution marker mismatch: {row['record']}")
    for row in sources:
        record = records[row["record"]]
        if (
            row["page"] not in record["extra"]["viet_pdf_pages"]
            or normalized(row["checked_excerpt"]) not in normalized(record["viet"])
        ):
            raise ValueError(f"Independent source-audit evidence mismatch: {row['record']}")
    return {"qa": len(qa_pages), "attribution_audit": len(audit_pages)}


def audit_sources(annotations, records, page_text, attribution):
    indexed = extract_sources(list(records.values()), ALIASES, page_text, mode=attribution)
    predictions = []
    for row in annotations:
        citation, page = indexed.get(row["record"], (None, None))
        expected = row["work"] or None
        identified = citation.work if citation else None
        predictions.append({
            **row, "identified_work": identified, "identified_page": page,
            "exact": identified == expected and (expected is None or page == row["page"]),
        })
        if citation and citation.credit_record:
            predictions[-1].update(credit_record=citation.credit_record, credit_pdf_page=citation.credit_page)
        if citation and citation.antecedent and citation.kind == "continued_passage":
            predictions[-1]["antecedent_record"] = citation.antecedent
    positive = [row for row in predictions if row["work"]]
    negative = [row for row in predictions if not row["work"]]
    return {
        "positive_exact": sum(row["exact"] for row in positive), "positive_total": len(positive),
        "negative_exact": sum(row["exact"] for row in negative), "negative_total": len(negative),
    }, predictions


def write_predictions(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--page-text", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--attribution", choices=(*ATTRIBUTION_MODES, LAYOUT_MODE), default="scoped")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--checkpoint", default=MODEL)
    args = parser.parse_args()
    args.annotations = QUESTIONS
    args.split = "test"
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    if args.output is None:
        suffix = {"extended": "", "scoped": "-scoped-opening"}.get(args.attribution, f"-{args.attribution}")
        if args.attribution == LAYOUT_MODE:
            suffix += "-proposition-verified" if args.llm else "-cpu"
        args.output = Path(f"runs/long-thu-independent{suffix}")

    frozen = json.loads(LOCK.read_text(encoding="utf-8"))
    if {str(file): sha256(file) for file in FILES} != frozen:
        raise ValueError("Independent Long Thư annotations or evaluation files changed.")
    validate_test_lock(args)
    records = {row["id"]: row for row in corpus_rows(args.corpus) if row["book"] == BOOK}
    questions, sources = read_annotations(QUESTIONS), read_annotations(SOURCES)
    evidence_pages = validate_annotations(questions, sources, records)
    # This audit checks named citations. Section containment is evaluated on the QA set.
    audit_mode = "document-structure" if args.attribution == LAYOUT_MODE else args.attribution
    audit, audit_predictions = audit_sources(sources, records, read_page_texts(args.page_text, PDF), audit_mode)
    metrics, predictions = run(args)
    metrics.update(
        split="independent", evidence_pages=evidence_pages, source_audit=audit,
        topic_and_answer_on_same_page=sum(row["pdf_evidence"][0]["page"] == row["answer"] for row in predictions),
    )
    if args.attribution == LAYOUT_MODE:
        metrics["source_audit_attribution_mode"] = audit_mode
    for row in predictions:
        row["id"] = row["id"].replace("long-thu-test-", "long-thu-independent-", 1)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(metrics, indent=2, ensure_ascii=False) + "\n"
    (args.output / "metrics.json").write_text(summary, encoding="utf-8")
    write_predictions(args.output / "predictions.jsonl", predictions)
    write_predictions(args.output / "source-predictions.jsonl", audit_predictions)
    print(summary, end="")


if __name__ == "__main__":
    main()
