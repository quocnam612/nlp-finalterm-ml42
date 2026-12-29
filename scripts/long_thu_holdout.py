"""Score the fixed Long Thư holdout with the selected attribution mode."""

import argparse
import json
from pathlib import Path

from long_thu_transfer import (
    ATTRIBUTION_LOCK, BOOK, DEVELOPMENT, MODEL, PDF, TEST, TEST_LOCK,
    corpus_rows, normalized, read_annotations, run, sha256, validate_test_lock,
)


HOLDOUT = Path("data/long-thu-holdout.tsv")
HOLDOUT_LOCK = Path("data/long-thu-holdout-lock.json")
FROZEN_FILES = (HOLDOUT, Path("scripts/long_thu_holdout.py"), TEST_LOCK, ATTRIBUTION_LOCK)


def validate_holdout(corpus):
    holdout = read_annotations(HOLDOUT)
    earlier = read_annotations(DEVELOPMENT) + read_annotations(TEST)
    records = {row["id"]: row for row in corpus_rows(corpus) if row["book"] == BOOK}

    for field in ("cue", "checked_excerpt"):
        fresh = {normalized(row[field]) for row in holdout}
        if fresh & {normalized(row[field]) for row in earlier} or len(fresh) != len(holdout):
            raise ValueError(f"Holdout {field} repeats another annotation.")

    def evidence(rows):
        ids = {row[field] for row in rows for field in ("record", "excerpt_record")}
        pages = {row["page"] for row in rows}
        for record in ids:
            pages.update(records[record]["extra"]["viet_pdf_pages"])
        return ids, pages

    old_ids, old_pages = evidence(earlier)
    fresh_ids, fresh_pages = evidence(holdout)
    if fresh_ids & old_ids or fresh_pages & old_pages:
        raise ValueError("Holdout evidence overlaps with earlier Long Thư records or pages.")
    if {row["form"] for row in holdout} != {"quote", "reference"}:
        raise ValueError("Holdout forms must include quotes and references.")
    return holdout, len(fresh_pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--page-text", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--attribution", choices=("structured", "extended"), default="extended")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--checkpoint", default=MODEL)
    args = parser.parse_args()
    args.annotations = HOLDOUT
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    args.split = "test"
    if args.output is None:
        suffix = "-extended" if args.attribution == "extended" else ""
        args.output = Path(f"runs/long-thu-holdout{suffix}")

    frozen = json.loads(HOLDOUT_LOCK.read_text(encoding="utf-8"))
    if {str(file): sha256(file) for file in FROZEN_FILES} != frozen:
        raise ValueError("Long Thư holdout inputs differ from the frozen evaluation.")
    validate_test_lock(args)
    annotations, pages = validate_holdout(args.corpus)
    metrics, traces = run(args)
    metrics.update(
        split="holdout", evidence_pages=pages, cited_works=len({row["work"] for row in annotations}),
        annotations_sha256=frozen[str(HOLDOUT)],
    )
    for row in traces:
        row["id"] = row["id"].replace("long-thu-test-", "long-thu-holdout-", 1)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(metrics, ensure_ascii=False, indent=2) + "\n"
    (args.output / "metrics.json").write_text(summary, encoding="utf-8")
    (args.output / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in traces), encoding="utf-8"
    )
    print(summary, end="")


if __name__ == "__main__":
    main()
