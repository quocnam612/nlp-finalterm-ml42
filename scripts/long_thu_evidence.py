"""Build record-level evidence views from printed sentences and verse lines."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from cv18_qa import normalized
from long_thu_layout import TRANSLATION_LABELS
from long_thu_sources import paragraph_location


SENTENCE_END = tuple(".!?…;。！？")
CLAUSE_BOUNDARY = re.compile(r"[,;]|\s+(?:và|với|mà|nhưng)\s+")
CLAUSE_INSTRUCTION = (
    "Xác định đoạn văn có nêu rõ nội dung gợi ý không. "
    "Đối chiếu sự việc và đối tượng, đồng thời nhận cách nói đồng nghĩa trong văn cổ."
)


@dataclass(frozen=True)
class EvidenceView:
    text: str
    continuation: tuple[tuple[str, str], ...] = ()
    reference_paragraph: str = ""
    gloss: tuple[str, ...] = ()
    role: str = ""


def clue_clauses(cue):
    """Keep only clues with at least two independently readable parts."""
    parts = [part.strip() for part in CLAUSE_BOUNDARY.split(cue)]
    return parts if len(parts) >= 2 and all(len(part.split()) >= 4 for part in parts) else []


def clause_document(view, *, include_continuation=True):
    text = f"{view.role or 'Bản ghi'}: {view.text}"
    if view.gloss:
        text += "\nDịch dòng tương ứng: " + " ".join(view.gloss)
    if include_continuation and view.continuation:
        text += "\nPhần nối: " + " ".join(value for _, value in view.continuation)
    return text


def verify_clauses(choices, shortlist, scores, anchor_scores, views, sources):
    """Prefer direct evidence that supports all parts of an otherwise partial match."""
    revised = []
    for choice in choices:
        selected, cue = choice["record"], choice["text"]
        support = scores.get(cue, {})
        missing = [index for index, score in enumerate(support.get(selected, ())) if score <= 0]
        if missing:
            candidates = (
                record for record in shortlist[choice["label"]]
                if record in support
                and sources[record][1] == sources[selected][1]
                # Keep the evidence already supported by the selected record.
                and all(
                    new > 0 and new >= old
                    for new, old in zip(support[record], support[selected], strict=True)
                )
                and (
                    all(item != selected for item, _ in views[record].continuation)
                    or all(anchor_scores[cue][record][index] > 0 for index in missing)
                )
            )
            record = max(candidates, key=lambda item: min(support[item]), default=selected)
            choice = {**choice, "record": record}
        revised.append(choice)
    return revised


def verse_views(layout, scopes, positions, sources):
    """Describe each verse record and pair gloss lines only in a balanced printed block."""
    by_work = defaultdict(list)
    for record, (citation, _) in sources.items():
        if record in positions:
            by_work[citation.work].append(record)
    views = {}
    for scope in scopes:
        start = scope.verse_start
        stop = layout.line_at(scope.end)
        separators = [
            index for index in range(start, stop)
            if normalized(layout.lines[index].text) in TRANSLATION_LABELS
        ]
        originals_end = separators[0] if len(separators) == 1 else stop
        translation_start = originals_end + 1
        parallel = originals_end - start == stop - translation_start and originals_end > start
        for record in by_work[scope.source.work]:
            left, right = positions[record]
            if left < scope.start or right > scope.end:
                continue
            if right <= layout.starts[start]:
                role = "Lời dẫn trước bài"
            elif left >= layout.starts[originals_end]:
                role = "Bản dịch"
            elif left <= layout.starts[start] < right:
                role = "Dòng mở đầu của bài"
            else:
                role = "Vế trong bài"
            gloss = tuple(
                layout.lines[translation_start + index - start].text
                for index in range(start, originals_end)
                if parallel and left <= layout.starts[index] and layout.starts[index + 1] - 1 <= right
            )
            views[record] = (role, gloss)
    return views


def evidence_views(rows, layout, positions, verse_scopes, pages, sources):
    """Keep the evidence anchor distinct from surrounding text and inherited metadata."""
    verses = verse_views(layout, verse_scopes, positions, sources)
    raw = {row["id"]: unicodedata.normalize("NFC", row["viet"]) for row in rows}
    views = {}
    for index, row in enumerate(rows):
        record = row["id"]
        if record not in sources:
            continue
        citation, page = sources[record]
        anchor = raw[record]
        role, gloss = verses.get(record, ("", ()))
        continuation = []
        reference_paragraph = ""
        location = paragraph_location(anchor, (page,), pages)
        if location is not None and not role:
            if citation.kind == "self_reference":
                context = pages[page].paragraphs[location[1]]
                mention = f" {normalized(citation.marker)} "
                reference_paragraph = f" {context} ".replace(mention, " quyển sách này ").strip()
            elif record in positions:
                tail = anchor
                for following in rows[index + 1:index + 5]:
                    if tail.rstrip().endswith(SENTENCE_END):
                        break
                    other = sources.get(following["id"])
                    if (
                        not other or other[0].work != citation.work or other[1] != page
                        or paragraph_location(following["viet"], (page,), pages) != location
                    ):
                        break
                    tail = raw[following["id"]]
                    continuation.append((following["id"], tail))
        views[record] = EvidenceView(anchor, tuple(continuation), reference_paragraph, gloss, role)
    return views
