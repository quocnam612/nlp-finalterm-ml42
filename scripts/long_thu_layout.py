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
VOLUME_NUMBER = r"(?:\d+|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín|mười)"
VOLUME_END = re.compile(rf"\bhết quyển {VOLUME_NUMBER}$")
VOLUME_HEADING = re.compile(rf"^(?:[ivxlcdm]+ )?quyển {VOLUME_NUMBER} chức quốc học tấn sĩ\b")
VOLUME_CREDIT = re.compile(r"^(?:(?:\w+ ){1,6})?soạn(?: lời)?$")
HEADING_QUALIFIER = re.compile(r"\s+\([^()]+\)\s*$")
PARAGRAPH_GAP = 28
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
    top: float | None = None


@dataclass(frozen=True)
class Scope:
    start: int
    end: int
    source: Citation
    verse_start: int | None = None
    printed_only: bool = False


class DocumentLayout:
    def __init__(self, pages):
        self.lines, self.starts, self.page_ranges, self.margins = [], [], {}, {}
        self.section_sources = {}
        parts = []
        offset = 1
        for page, contents in sorted(pages.items()):
            page_start = offset
            page_lines = []
            for raw in contents.lines:
                if not (text := normalized(raw["text"])):
                    continue
                line = Line(page, raw["text"], raw["left"], tuple(raw.get("paragraph") or ()), raw.get("top"))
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


def spaced_lines(first, second):
    return first.page != second.page or (
        first.top is not None and second.top is not None and second.top - first.top >= PARAGRAPH_GAP
    )


def printed_end_heading(layout, index):
    """Read a prose heading after the last volume's closing line, including wrapped titles."""
    lines = layout.lines
    first = lines[index]
    indent = first.left - layout.margins[first.page]
    if not 15 <= indent <= 45 or not spaced_lines(lines[index - 1], first):
        return None
    stop = index + 1
    while stop < min(index + 3, len(lines)):
        previous, line = lines[stop - 1:stop + 1]
        if (
            line.page != first.page or line.paragraph != first.paragraph or spaced_lines(previous, line)
            or not uppercase_heading(HEADING_QUALIFIER.sub("", line.text))
        ):
            break
        stop += 1
    if stop == len(lines) or not spaced_lines(lines[stop - 1], lines[stop]):
        return None
    printed = " ".join(line.text for line in lines[index:stop])
    return stop, printed, SECTION_NUMBER.sub("", printed)


def section_scopes(layout, rows):
    """Ground printed sections, volume introductions, and back matter."""
    catalog = defaultdict(set)
    for row in rows:
        if heading := row["extra"].get("section_viet"):
            catalog[normalized(heading)].update(row["extra"]["viet_pdf_pages"])
    headings = []
    closings = [index for index, line in enumerate(layout.lines) if VOLUME_END.search(normalized(line.text))]
    volume_end = closings[-1] if closings else len(layout.lines)
    index = 0
    while index < len(layout.lines):
        first = layout.lines[index]
        if index > volume_end:
            heading_text = HEADING_QUALIFIER.sub("", first.text)
        else:
            heading_text = first.text
        if not uppercase_heading(heading_text):
            index += 1
            continue
        previous_close = bisect_left(closings, index) - 1
        if (
            previous_close >= 0 and first.page <= layout.lines[closings[previous_close]].page + 1
            and VOLUME_HEADING.match(normalized(first.text))
        ):
            stop = index + 1
            if stop < len(layout.lines):
                line = layout.lines[stop]
                if (line.page, line.paragraph) == (first.page, first.paragraph) and VOLUME_CREDIT.fullmatch(
                    normalized(line.text),
                ):
                    stop += 1
            printed = " ".join(line.text for line in layout.lines[index:stop])
            source = Citation(
                f"{printed.capitalize()} [tr. {first.page}]", printed, 0, 0, False,
                kind="layout_section", heading_page=first.page,
            )
            headings.append((layout.starts[index], layout.starts[stop], source, True))
            index = stop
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
        printed_only = best is None and index > volume_end
        if printed_only:
            best = printed_end_heading(layout, index)
        if best is None:
            index += 1
            continue
        stop, printed, title = best
        if printed_only and headings:
            _, _, previous, _ = headings[-1]
            if previous.heading_page == first.page and normalized(previous.marker) == normalized(printed):
                index = stop
                continue
        source = Citation(
            f"{title.capitalize()} [tr. {first.page}]", printed, 0, 0, False,
            kind="layout_section", heading_page=first.page,
        )
        start = index if printed_only else stop
        headings.append((layout.starts[index], layout.starts[start], source, printed_only))
        index = stop
    ends = [heading[0] for heading in headings]
    ends.append(layout.starts[-1])
    boundaries = [layout.starts[index] for index in closings]
    scopes = []
    for (_, start, source, printed_only), end in zip(headings, ends[1:], strict=True):
        next_close = bisect_left(boundaries, start)
        if next_close < len(boundaries):
            end = min(end, boundaries[next_close])
        if start < end:
            scopes.append(Scope(start, end, source, printed_only=printed_only))
    return scopes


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
        if len(pages) != 1:
            continue
        index = bisect_right(starts, start) - 1
        section = sections[index] if index >= 0 and end <= sections[index].end else None
        if section:
            heading = normalized(SECTION_NUMBER.sub("", section.source.marker))
            if section.printed_only or heading == normalized(row["extra"].get("section_viet") or ""):
                layout.section_sources[record] = section.source, pages[0]
        if record in sources and not (
            section and section.printed_only and sources[record][0].kind == "self_reference"
        ):
            continue
        candidates = [scope for scope in nested if scope.start <= start and end <= scope.end]
        if candidates:
            scope = min(candidates, key=lambda item: item.end - item.start)
        elif record in layout.section_sources:
            scope = section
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
