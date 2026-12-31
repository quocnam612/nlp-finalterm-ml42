"""Ground document units in the reading order of the Vietnamese PDF."""

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

from cv18_qa import normalized
from long_thu_sources import Citation


LAYOUT_MODE = "layout"
LAYOUT_KINDS = {"layout_section", "layout_verse", "layout_story"}
SECTION_NUMBER = re.compile(r"^\s*\d{1,2}\s*[.)]\s*")
TRANSLATION_LABELS = {"nghĩa là", "dịch nghĩa", "dịch là"}
VERSE_LEAD = re.compile(
    r"\b(?:bài kệ(?: (?:niệm|tụng|đọc) (?:một|\d+) biến)? (?:như (?:vầy|sau)|nói|rằng)"
    r"|kệ rằng|làm bài (?:thi|thơ)(?: \w+){0,8}? như (?:vầy|sau))\b"
)
STORY_CREDIT = re.compile(
    r"\b(?:sự tích|câu chuyện|truyện|chuyện) (?:này|ấy|trên) do\b"
    r".{1,160}\b(?:thuật|kể)(?: lại)?[.!?]?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Line:
    page: int
    text: str
    left: float
    paragraph: tuple


@dataclass(frozen=True)
class Scope:
    start: int
    end: int
    source: Citation
    verse_start: int | None = None


class DocumentLayout:
    def __init__(self, pages):
        self.lines, self.starts, self.page_ranges, self.margins = [], [], {}, {}
        parts = []
        offset = 1
        for page, contents in sorted(pages.items()):
            page_start = offset
            page_lines = []
            for raw in contents.lines:
                if not (text := normalized(raw["text"])):
                    continue
                line = Line(page, raw["text"], raw["left"], tuple(raw.get("paragraph") or ()))
                self.lines.append(line)
                self.starts.append(offset)
                page_lines.append(line)
                parts.append(text)
                offset += len(text) + 1
            self.page_ranges[page] = (page_start, offset)
            if page_lines:
                self.margins[page] = min(line.left for line in page_lines)
        self.text = " " + " ".join(parts) + " "
        self.starts.append(offset)

    def locate(self, row):
        pages = row["extra"]["viet_pdf_pages"]
        text = normalized(row["viet"])
        if not pages or not text or any(page not in self.page_ranges for page in pages):
            return None
        start = self.page_ranges[min(pages)][0] - 1
        end = self.page_ranges[max(pages)][1]
        match = self.text.find(f" {text} ", start, end)
        if match >= 0 and self.text.find(f" {text} ", match + 1, end) < 0:
            return match + 1, match + 1 + len(text)
        return None

    def centered(self, line):
        return line.left - self.margins[line.page] >= 60 and len(line.text.split()) <= 18

    def line_at(self, offset):
        return bisect_right(self.starts, offset) - 1


def uppercase_heading(text):
    letters = [char for char in text if char.isalpha()]
    return len(letters) >= 3 and sum(char.isupper() for char in letters) / len(letters) >= .87


def section_scopes(layout, rows):
    """Verify corpus headings in the PDF and end each scope at the next heading."""
    catalog = defaultdict(set)
    for row in rows:
        if heading := row["extra"].get("section_viet"):
            catalog[normalized(heading)].update(row["extra"]["viet_pdf_pages"])
    headings = []
    index = 0
    while index < len(layout.lines):
        first = layout.lines[index]
        if not uppercase_heading(first.text):
            index += 1
            continue
        parts = []
        best = None
        for offset, line in enumerate(layout.lines[index:index + 3]):
            if line.page != first.page or not uppercase_heading(line.text):
                break
            parts.append(line.text)
            printed = " ".join(parts)
            title = SECTION_NUMBER.sub("", printed)
            pages = catalog.get(normalized(title))
            if pages and (first.page in pages or first.page + 1 in pages):
                best = (index + offset + 1, printed, title)
        if best is None:
            index += 1
            continue
        stop, printed, title = best
        source = Citation(
            f"{title.capitalize()} [tr. {first.page}]", printed, 0, 0, False,
            kind="layout_section", heading_page=first.page,
        )
        headings.append((layout.starts[index], layout.starts[stop], source))
        index = stop
    ends = [heading[0] for heading in headings]
    ends.append(layout.starts[-1])
    return [Scope(start, end, source) for (_, start, source), end in zip(headings, ends[1:], strict=True)]


def verse_scopes(layout, located, sections, inherited):
    """Use the printed shape of verse and its translation to delimit each quotation."""
    by_intro = {
        citation.antecedent: citation.work for citation, _ in inherited.values()
        if citation.kind == "verse" and citation.antecedent
    }
    starts = [section.start for section in sections]
    for row, (start, _) in located:
        if not (marker := VERSE_LEAD.search(normalized(row["viet"]))):
            continue
        first_index = bisect_left(layout.starts, start + marker.end())
        if first_index >= len(layout.lines):
            continue
        first = layout.lines[first_index]
        if not layout.centered(first):
            continue
        section_index = bisect_right(starts, start) - 1
        limit = sections[section_index].end if section_index >= 0 else layout.starts[-1]
        # A side-by-side original and translation can share one printed block.
        parallel = (
            first.left - layout.margins[first.page] >= 220
            and first_index + 1 < len(layout.lines)
            and (layout.lines[first_index + 1].page, layout.lines[first_index + 1].paragraph)
            == (first.page, first.paragraph)
            and not layout.centered(layout.lines[first_index + 1])
        )
        stop = first_index
        while stop < len(layout.lines) and layout.starts[stop] < limit:
            line = layout.lines[stop]
            if parallel:
                if (line.page, line.paragraph) != (first.page, first.paragraph):
                    break
            elif line.page > layout.lines[stop - 1].page + 1 or not (
                layout.centered(line) or normalized(line.text) in TRANSLATION_LABELS
            ):
                break
            stop += 1
        if stop - first_index < 2:
            continue
        record = row["id"]
        work = by_intro.get(record, f"Bài {first.text.strip(' ,.!?')} [tr. {first.page}]")
        marker_line = layout.line_at(start + marker.start())
        yield Scope(
            start, layout.starts[stop],
            Citation(
                work, marker[0], 0, 0, False, kind="layout_verse",
                antecedent=record, antecedent_page=layout.lines[marker_line].page,
            ),
            first_index,
        )


def index_layout_sources(rows, pages, inherited):
    """Index named units, with specific quotations taking precedence over containment."""
    layout = DocumentLayout(pages)
    located = [(row, span) for row in rows if (span := layout.locate(row)) is not None]
    sections = section_scopes(layout, rows)
    starts = [section.start for section in sections]
    verses = list(verse_scopes(layout, located, sections, inherited))
    nested = list(verses)
    for row, (start, end) in located:
        if not (marker := STORY_CREDIT.search(row["viet"])):
            continue
        index = bisect_right(starts, start) - 1
        if index < 0 or end > sections[index].end:
            continue
        section = sections[index]
        if normalized(SECTION_NUMBER.sub("", section.source.marker)) != normalized(
            row["extra"].get("section_viet") or ""
        ):
            continue
        nested.append(Scope(
            section.start, end,
            Citation(
                f"{section.source.work} (lời thuật)", marker[0], 0, 0, False, kind="layout_story",
                credit_record=row["id"], credit_page=row["extra"]["viet_pdf_pages"][-1],
            ),
        ))

    sources = dict(inherited)
    for row, (start, end) in located:
        record = row["id"]
        pages = row["extra"]["viet_pdf_pages"]
        if record in sources or len(pages) != 1:
            continue
        index = bisect_right(starts, start) - 1
        candidates = [scope for scope in nested if scope.start <= start and end <= scope.end]
        if candidates:
            scope = min(candidates, key=lambda item: item.end - item.start)
        elif index >= 0 and end <= sections[index].end:
            scope = sections[index]
            heading = normalized(SECTION_NUMBER.sub("", scope.source.marker))
            if heading != normalized(row["extra"].get("section_viet") or ""):
                continue
        else:
            continue
        sources[record] = scope.source, pages[0]
    return sources, layout, dict((row["id"], span) for row, span in located), verses


def matches_annotated_source(citation, evidence):
    """Compare verifiable source anchors when a heading or introduction names a unit."""
    if citation is None:
        return False
    if citation.kind == "layout_section":
        return (
            bool(evidence.get("source_heading"))
            and normalized(evidence["source_heading"]) == normalized(citation.marker)
            and int(evidence["source_heading_page"]) == citation.heading_page
        )
    if citation.kind == "layout_verse" and evidence["form"] in {"verse_credit", "verse_translation"}:
        return citation.antecedent == (evidence.get("attribution_record") or evidence["record"])
    if citation.kind == "layout_story" and evidence["form"] == "reported_story":
        return citation.credit_record == evidence.get("attribution_record")
    return citation.work == evidence["work"]
