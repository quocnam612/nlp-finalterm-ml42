"""Inventory the CV18 corpus and its evidence before constructing a QA graph."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def audit(path):
    counts = {}
    ids = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            row = json.loads(line)
            if row["id"] in ids:
                raise ValueError(f"Duplicate record ID on line {line_number}: {row['id']}")
            ids.add(row["id"])
            book = counts.setdefault(row["book"], {
                "records": 0,
                "sentence_rows": 0,
                "complete_literal_sentence_rows": 0,
                "unflagged_complete_literal_sentence_rows": 0,
                "flags": Counter(),
            })
            book["records"] += 1
            book["flags"].update(row["flags"])
            if row["level"] == "sentence":
                book["sentence_rows"] += 1
                fields = ("han", "phien_am", "viet")
                if row["viet_type"] == "dich_sat" and all((row.get(key) or "").strip() for key in fields):
                    book["complete_literal_sentence_rows"] += 1
                    book["unflagged_complete_literal_sentence_rows"] += not row["flags"]

    with path.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    return {"sha256": fingerprint, "records": len(ids), "books": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.corpus), ensure_ascii=False, indent=2))
