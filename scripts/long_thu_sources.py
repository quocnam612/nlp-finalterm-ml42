"""Identify named works and their passage boundaries in the Vietnamese PDF."""

import json
import re
import unicodedata
from dataclasses import dataclass, replace
from itertools import groupby, islice, takewhile

from cv18_qa import normalized


WORD = r"[^\W\d_]+"
NAME = rf"{WORD}(?:[- \t]+{WORD}){{0,7}}?"
OPEN = r'["“‘«]?'
CLOSE = r'["”’»]?'
LOCATOR = r"\s*,?\s*(?i:quyển|đoạn|phẩm|chương)\s+\d+"
LEAD = (
    rf"(?:(?:{LOCATOR})?(?:\s*,?\s+(?i:nhà nho|đã|có|lại|đức phật|phật))*"
    r"(?:\s+(?i:nói|dạy|chép|ghi)\b(?:\s+(?i:rằng|câu|chỗ đại ý)\b)?\s*:?"
    rf")|{LOCATOR}\s*:)"
)
PREFIXED = re.compile(rf"\b(?i:kinh|sách)\s+{OPEN}(?P<name>{NAME}){CLOSE}(?P<lead>{LEAD})")
SUFFIXED = re.compile(rf"\b(?i:kinh){CLOSE}{LEAD}")
NAME_BEFORE_SUFFIX = re.compile(rf"({WORD})(?:[- \t]+|$)")
INTRODUCTIONS = {"lại", "trong", "như", "xét", "theo"}
COORDINATED = re.compile(
    r"\b(?:kinh|sách)\s+[^.!?;:]{1,85}?\s+(?:và|cùng|hay|hoặc|lẫn|với)\s+(?:cả\s+)?(?:kinh|sách)\b",
    re.IGNORECASE,
)
NONSPECIFIC = {"phật", "đạo phật", "tạng", "đại tạng", "sách", "kinh", "nho", "nho gia"}
TITLE_ALIASES = {"châu dịch": "Kinh Dịch", "dịch": "Kinh Dịch", "bát nhã tâm kinh": "Bát Nhã Tâm Kinh"}
TITLE_LABEL = re.compile(rf"\b(?:kinh|sách)\s+{OPEN}", re.IGNORECASE)
TITLE_WORD = re.compile(rf"[- \t]*(?P<word>{WORD})")
CLOSE_TITLE = re.compile(CLOSE)
QUOTE_INTRO = re.compile(r"\b(?:trong|theo|xét)\s+$", re.IGNORECASE)
REPORTED_SPEECH = re.compile(
    rf",[^.!?;:“]{{1,120}}?\b(?:bảo|nói|dạy|chép|ghi)(?:\s+{WORD}){{0,4}}\s+rằng\s*:",
    re.IGNORECASE,
)
BOOK_ACTION = r"tụng|tả|chép|đọc|mượn|in|tin|trao|đưa|lấy|giảng|tu theo"
BOOK_REFERENCE = re.compile(
    rf"\b(?:{BOOK_ACTION})\s+(?:(?:quyển|bộ|quyển sách)\s+)?$", re.IGNORECASE,
)
BOOK_IDENTIFICATION = re.compile(
    rf"\b(?:{BOOK_ACTION})\b[^.!?;:]*\b(?:kinh|sách)\s*,?\s+tức\s+$", re.IGNORECASE,
)
ANAPHORIC = re.compile(
    rf"\b(?i:(?:(?:trong|theo)\s+)?(?:kinh|sách)\s+(?:ấy|đó|này))(?P<lead>{LEAD})",
)
TRAILING_CREDIT = re.compile(
    rf"(?P<parenthesis>\(\s*)?(?P<intro>(?:sự tích|câu chuyện|đoạn|bài|lời)\s+(?:này|ấy|trên)\s+)?"
    rf"(?:được\s+)?(?:rút|trích|chép|dẫn)\s+(?:trong|từ|theo)\s+"
    rf"(?:(?:bộ|quyển|cuốn)\s+)?(?:sách\s+)?{OPEN}(?P<name>{NAME}){CLOSE}"
    r"(?(parenthesis)\s*\)|(?=\s*[.!?;]|\s*$))",
    re.IGNORECASE,
)
NARRATIVE_START = re.compile(r"^\s*(?:nhắc lại|chuyện kể|tương truyền|xưa có)\b", re.IGNORECASE)
TRAILING_TITLE_LIST = re.compile(r"\b(?:và|cùng|hoặc|hay|lẫn)\s+(?:kinh|sách|truyện|chú|bộ)\b", re.IGNORECASE)
MAX_CREDIT_RECORDS = 12
ATTRIBUTION_MODES = (
    "structured", "extended", "trailing", "scoped", "cross-page", "local-references", "document-structure",
)
LOCAL_REFERENCE_MODES = {"local-references", "document-structure"}
REFERENCE_MODES = {"cross-page", *LOCAL_REFERENCE_MODES}
SCOPED_MODES = {"scoped", *REFERENCE_MODES}
SCOPED_ALIASES = {"kinh thơ": "Kinh Thơ"}
MANTRA_ALIASES = {"đại bi": "Đại Bi", "đại bi đà la ni": "Đại Bi"}
MANTRA_NAME = re.compile(r"(?:" + "|".join(sorted(MANTRA_ALIASES, key=len, reverse=True)) + r")\b", re.IGNORECASE)
MANTRA = re.compile(r"\b(?i:tụng|đọc|trì|chép)\s+(?P<label>(?i:chú))\s+")
WORK_CONTEXT = re.compile(
    r"\b(?i:trong|theo)\s+(?:(?P<volume>(?i:bộ|quyển|cuốn))\s+)?"
)
NAMED_WORK = re.compile(
    rf"{OPEN}(?P<name>{NAME}){CLOSE}"
    rf"(?:\s+(?i:của\s+(?:ngài|ông|bà))\s+{NAME})?"
    r"(?=\s*(?:[,;.!?]|$|(?i:(?:(?:có|lại|đã)\s+)?(?:nói|chép|dạy|ghi|dẫn))\b))"
)
WORK_TYPE = re.compile(r"\b(?:kinh|truyện|luận|tập|sách)\b", re.IGNORECASE)
WORK_REPORT = re.compile(r"\s*,?\s*(?:(?:có|lại|đã)\s+)?(?:nói|chép|dạy|ghi|dẫn)\b", re.IGNORECASE)
WORK_QUOTE_END = re.compile(r"\s*(?:rằng\s*)?:", re.IGNORECASE)
COMMENTARY_START = re.compile(
    r"^\s*(?:(?:do đây (?:suy|xét|tôi)|đây là lời|xét ra|xem thế|bởi vậy"
    r"|thế là|kế đến|cho nên quyển này|còn chúng ta|hay là có lẽ ta)\b|(?:ta|tôi)\s*\()",
    re.IGNORECASE,
)
QUOTE_ENDS = {"“": "”", "«": "»"}
STORY_REFERENCE = re.compile(
    rf"\b(?i:xem(?:\s+như)?\s+trong\s+(?:truyện|tích))\s+(?P<title>{NAME})"
    r"(?=\s*(?:[.!?;,(]|$|(?i:khá\s+thấy\s+vậy|thì\s+biết\s+vậy|đã\s+nói)\b))"
)
STORY_VOLUME = re.compile(
    r"\b(?:sự tích|tích|truyện|chuyện)\s+(?:này|ấy|đó)\s+ở\s+quyển\s+(?:thứ\s+)?(\d+)\b",
    re.IGNORECASE,
)
RECITATION = r"\b(?i:tụng|đọc|trì|chép)\s+(?:(?i:lời)\s+)?"
NAMED_FORMULA = re.compile(
    rf"{RECITATION}(?P<marker>(?i:chú\s+chân\s+ngôn)\s+(?P<name>{NAME}))(?=\s*(?:[,.;!?()]|$))"
)
FORMULA_ANAPHOR = re.compile(
    rf"{RECITATION}(?P<marker>(?i:(?:chú\s+)?chân\s+ngôn\s+(?:này|ấy|đó)))\b"
)
COMPOSITION = re.compile(
    rf"\b(?i:(?:làm|soạn|viết)\s+(?:ra\s+)?(?:bài\s+văn|(?:bộ|quyển)\s+sách|tác\s+phẩm))"
    rf"\s+{OPEN}(?P<title>{NAME}){CLOSE}(?=\s*[,;:])"
)
NUMBERED_PART = re.compile(
    r"^\s*\d+\s+(?:bài|chương|thiên|quyển)\s+(?:trước|sau|đầu|cuối|tiếp)\b", re.IGNORECASE
)
GLOSS_HEAD = re.compile(rf"^\s*(?P<term>{NAME})\s+(?i:là|nghĩa\s+là)\s*:")
BOOK_INTRODUCTION = re.compile(r"\b(?:một\s+(?:cuốn|quyển)|(?:cuốn|quyển)\s+sách)\s+", re.IGNORECASE)
BOOK_REPORTED_TEXT = re.compile(
    rf"\b(?i:trong|theo)\s+{OPEN}(?P<title>{NAME}){CLOSE}"
    r"\s+(?i:(?:(?:có|lại|đã)\s+)?(?:nói|chép|ghi)(?:\s+rằng)?)\s*:?\s*(?=[“‘«\"])"
)
AUTHOR_INTRODUCTION = re.compile(
    rf"\btôi là họ (?P<family>{WORD}) tên (?P<given>{NAME})\s+ở về quận (?P<place>{NAME})(?=\s*\()",
    re.IGNORECASE,
)
TITLE_DECLARATION = re.compile(
    rf"\bnhan đề(?:\s+đầu\s+quyển)?(?:\s+(?:hiệu|tên))?\s+là\s*:\s*(?P<title>{NAME})(?=\s*[,.;]|$)",
    re.IGNORECASE,
)
AFTERWORD_SIGNATURE = re.compile(
    rf"\b(?:(?:tên (?P<name>{NAME}), biệt hiệu (?P<alias>{NAME}))|"
    rf"(?:ngài (?P<author>{NAME}) hiệu {NAME}))\s+viết lời bạt này\b",
    re.IGNORECASE,
)
AUTHORED_BOOK = re.compile(
    rf"\b(?i:(?:quyển|bộ)\s+(?:văn|sách)\s+của\s+(?:ông|bà|ngài|thầy))\s+"
    rf"(?P<author>{NAME})\s+(?i:viết|soạn)\s+để\s+(?P<purpose>[^,.;!?]+)",
    re.IGNORECASE,
)
UNNAMED_BOOK = re.compile(r"\bmột\s+(?:cuốn|quyển)\s+(?:kinh|sách|văn)\b", re.IGNORECASE)
BOOK_ANAPHOR = re.compile(r"\b(?:cuốn|quyển|bộ)\s+(?:này|ấy|đó)\b", re.IGNORECASE)
VERSE_INTRO = re.compile(
    r"\b(?:bài kệ(?:\s+(?:niệm|tụng|đọc)\s+(?:một|\d+)\s+biến)?\s+như (?:vầy|sau)|kệ rằng)\s*:?",
    re.IGNORECASE,
)
NAMED_VERSE = re.compile(rf"\b(?i:niệm|tụng|đọc)\s+(?i:bài)\s+(?P<author>{NAME})\s+(?P<theme>khen\s+{WORD})\b")
VERSE_SPEAKER = re.compile(rf'\b(?:tên|ông|bà|ngài)\s+{OPEN}(?P<name>{NAME}){CLOSE}\s*$', re.IGNORECASE)
VERSE_END = re.compile(
    r"\b(?:viết kệ xong|đọc (?:bài )?kệ rồi|đọc xong|lạy đảnh lễ rồi lui|bài kệ này (?:oai lực|truyền bá))\b",
    re.IGNORECASE,
)
VERSE_COPY = re.compile(r"\b(?:viết dùm|chép|sao chép)\s+bài kệ\b", re.IGNORECASE)


@dataclass(frozen=True)
class Citation:
    work: str
    marker: str
    start: int
    end: int
    retrospective: bool
    kind: str = "quote"
    antecedent: str | None = None
    credit_record: str | None = None
    credit_page: int | None = None
    antecedent_page: int | None = None
    preceding_text: str = ""
    heading_page: int | None = None


@dataclass(frozen=True)
class PageText:
    text: str
    paragraphs: tuple[str, ...]
    lines: tuple[dict, ...] = ()


def find_citation(text, known_aliases):
    text = unicodedata.normalize("NFC", text)
    if COORDINATED.search(text):
        return None

    matches = []
    for match in PREFIXED.finditer(text):
        name = match["name"]
        key = normalized(name)
        known = known_aliases.get(normalized(text[match.start():match.start("lead")]))
        if key in NONSPECIFIC or (not known and not all(word[0].isupper() for word in re.findall(WORD, name))):
            continue
        before = text[:match.start()]
        after = text[match.end():].strip()
        # A character can mention handing over a book and then start speaking.
        if re.search(r"\b(?:trao|đưa|lấy)\b[^.!?;:]*\bquyển\s*$", before, re.IGNORECASE):
            continue
        if re.search(r"\b(?:bộ|quyển)\s*$", before, re.IGNORECASE) and normalized(match["lead"]) == "dạy":
            continue
        if normalized(after) in {"đủ", "rồi", "trên"}:
            continue
        matches.append((match.start(), match.end(), known or TITLE_ALIASES.get(key) or name))

    for match in SUFFIXED.finditer(text):
        end = match.start()
        words = list(NAME_BEFORE_SUFFIX.finditer(text, 0, end))
        # The title is the capitalized run immediately before «kinh».
        start = end
        for word in reversed(words):
            if word.end() != start or not word[1][0].isupper():
                break
            start = word.start()
        offset = re.match(r"[^\W\d_]+\s+", text[start:end])
        while offset and normalized(offset[0]) in INTRODUCTIONS:
            start += offset.end()
            offset = re.match(r"[^\W\d_]+\s+", text[start:end])
        name = text[start:end].strip()
        if not name or name.isupper() or normalized(name) in NONSPECIFIC:
            continue
        key = normalized(f"{name} kinh")
        work = known_aliases.get(key) or TITLE_ALIASES.get(key) or name
        matches.append((start, match.end(), work))

    # Lăng Nghiêm sometimes occurs without the Vietnamese word «kinh».
    bare = re.search(r"\b(?:trong|xét)\s+(?P<name>Lăng Nghiêm)" + LEAD, text, re.IGNORECASE)
    if bare:
        matches.append((bare.start(), bare.end(), "Lăng Nghiêm"))
    if len({work for _, _, work in matches}) != 1:
        return None

    start, end, work = matches[0]
    before = text[:start]
    after = text[end:].strip()
    retrospective = bool(re.search(r"\bnhư\s+trong\s*$", before, re.IGNORECASE) and after == ".")
    return Citation(work, text[start:end].strip(), start, end, retrospective)


def capital_name_end(text, start):
    end = start
    for _ in range(8):
        word = TITLE_WORD.match(text, end)
        if word is None or not word["word"][0].isupper():
            break
        end = word.end()
    return end


def find_extended_citation(text, known_aliases):
    """Recognize a reported speech introduction or an explicit reference to a text."""
    if COORDINATED.search(text):
        return None
    candidates = []
    for label in TITLE_LABEL.finditer(text):
        end = capital_name_end(text, label.end())
        name = text[label.end():end].strip()
        if not name or normalized(name) in NONSPECIFIC:
            continue
        end = CLOSE_TITLE.match(text, end).end()
        marker = text[label.start():end]
        key = normalized(name)
        work = known_aliases.get(normalized(marker)) or TITLE_ALIASES.get(key) or name
        before = text[:label.start()]
        report = REPORTED_SPEECH.match(text, end)
        if report and QUOTE_INTRO.search(before):
            candidates.append(Citation(work, text[label.start():report.end()], label.start(), report.end(), False))
        elif BOOK_REFERENCE.search(before) or BOOK_IDENTIFICATION.search(before):
            candidates.append(Citation(work, marker, label.start(), end, False, kind="reference"))
    if len({citation.work for citation in candidates}) == 1:
        return candidates[0]
    return None


def find_named_reference(text, works):
    """Find references introduced by a book container or a recitation verb."""
    if COORDINATED.search(text):
        return None
    candidates = []
    for intro in WORK_CONTEXT.finditer(text):
        match = NAMED_WORK.match(text, intro.end())
        if match is None:
            continue
        name = match["name"]
        key = normalized(name)
        if key in NONSPECIFIC or key in {"đại tạng kinh", "kinh điển", "kinh điển đại thừa"}:
            continue
        work = works.get(key)
        report = WORK_REPORT.match(text, match.end())
        if not work:
            if not name[0].isupper() or TRAILING_TITLE_LIST.search(name):
                continue
            if not report or not (intro["volume"] or WORK_TYPE.search(name)):
                continue
            work = name
        if intro["volume"] or report:
            quote = WORK_QUOTE_END.match(text, report.end()) if report else None
            start = match.start()
            end = quote.end() if quote else match.end()
            candidates.append(Citation(work, text[start:end], start, end, False, kind="quote" if quote else "reference"))

    for intro in MANTRA.finditer(text):
        alias = MANTRA_NAME.match(text, intro.end())
        end = alias.end() if alias else capital_name_end(text, intro.end())
        name = MANTRA_ALIASES[normalized(alias[0])] if alias else text[intro.end():end].strip()
        if name:
            start = intro.start("label")
            candidates.append(Citation(f"Chú {name}", text[start:end], start, end, False, kind="reference"))
    if len({citation.work for citation in candidates}) == 1:
        return candidates[0]
    return None


def resolve_anaphor(text, row, preceding, sources):
    marker = ANAPHORIC.search(text)
    if marker is None:
        return None
    pages = row["extra"]["viet_pdf_pages"]
    section = row["extra"].get("section_viet")
    for prior in reversed(preceding):
        if (
            prior["extra"].get("section_viet") != section
            or COORDINATED.search(prior["viet"])
        ):
            break
        previous = sources.get(prior["id"])
        if previous is None:
            if not set(pages).intersection(prior["extra"]["viet_pdf_pages"]):
                break
            continue
        citation, page = previous
        if page not in pages:
            break
        return Citation(
            citation.work, marker[0].strip(), marker.start(), marker.end(), False,
            kind="anaphoric", antecedent=citation.antecedent or prior["id"],
        )
    return None


def read_page_texts(path, edition):
    with path.open(encoding="utf-8") as stream:
        pages = {}
        for entry in stream:
            row = json.loads(entry)
            if row["file"] != edition or row["pdf_page"] in pages:
                raise ValueError(f"Unexpected or repeated edition page in {path}")
            pages[row["pdf_page"]] = PageText(
                normalized(" ".join(line["text"] for line in row["lines"])),
                tuple(
                    normalized(" ".join(line["text"] for line in lines))
                    for block, lines in groupby(row["lines"], key=lambda line: line.get("paragraph"))
                    if block is not None
                ),
                tuple(row["lines"]),
            )
    return pages


def citation_page(record, citation, page_texts):
    pages = record["extra"].get("viet_pdf_pages", [])
    if len(pages) == 1:
        return pages[0]
    marker = f" {normalized(citation.marker)} "
    matches = [page for page in pages if page in page_texts and marker in f" {page_texts[page].text} "]
    return matches[0] if len(matches) == 1 else None


def find_trailing_credit(text, known_aliases):
    matches = [
        match for match in TRAILING_CREDIT.finditer(text)
        if match["parenthesis"] or match["intro"]
    ]
    if len(matches) != 1:
        return None
    match, = matches
    name = match["name"].strip()
    key = normalized(name)
    if (
        key in NONSPECIFIC or TRAILING_TITLE_LIST.search(name)
        or not any(word[0].isupper() for word in re.findall(WORD, name))
    ):
        return None
    title = known_aliases.get(key) or TITLE_ALIASES.get(key) or name
    return Citation(title, match[0].strip(), match.start(), match.end(), True, kind="trailing_credit")


def opening_page(record, page_texts):
    pages = record["extra"]["viet_pdf_pages"]
    if len(pages) == 1:
        return pages[0]
    words = normalized(record["viet"]).split()[:8]
    for length in range(len(words), 2, -1):
        prefix = f" {' '.join(words[:length])} "
        found = [page for page in pages if page in page_texts and prefix in f" {page_texts[page].text} "]
        if len(found) == 1:
            return found[0]
    return None


def add_trailing_credits(rows, known_aliases, page_texts, sources):
    """Link credits to preceding records in the same bounded narrative."""
    for index, row in enumerate(rows):
        record = row["id"]
        citation = find_trailing_credit(unicodedata.normalize("NFC", row["viet"]), known_aliases)
        if record in sources or citation is None:
            continue
        page = citation_page(row, citation, page_texts)
        if page is None:
            continue
        citation = replace(citation, credit_record=record, credit_page=page)
        sources[record] = citation, page
        segment = row["extra"].get("segment")
        if not segment:
            continue
        for prior in reversed(rows[max(0, index - MAX_CREDIT_RECORDS):index]):
            prior_id = prior["id"]
            if (
                prior["extra"].get("segment") != segment or prior_id in sources
                or COORDINATED.search(prior["viet"])
            ):
                break
            prior_page = opening_page(prior, page_texts)
            if prior_page not in (page, page - 1):
                break
            sources[prior_id] = (
                replace(citation, start=0, end=0, retrospective=False, kind="credited_passage"),
                prior_page,
            )
            if NARRATIVE_START.search(prior["viet"]):
                break


def paragraph_location(text, pages, page_texts):
    key = normalized(text)
    if not key:
        return None
    locations = [
        (page, index)
        for page in pages if page in page_texts
        for index, paragraph in enumerate(page_texts[page].paragraphs)
        if f" {key} " in f" {paragraph} "
    ]
    return locations[0] if len(locations) == 1 else None


def add_quote_continuations(rows, page_texts, sources):
    """Carry a quotation into aligned records in its printed paragraph."""
    active = None
    for row in rows:
        record = row["id"]
        segment = row["extra"].get("segment")
        pages = row["extra"]["viet_pdf_pages"]
        text = unicodedata.normalize("NFC", row["viet"])
        if record in sources:
            citation, page = sources[record]
            active = None
            if citation.kind in {"quote", "anaphoric"} and not citation.retrospective:
                location = paragraph_location(text[citation.start:], (page,), page_texts)
                body = text[citation.end:].lstrip()
                closing = QUOTE_ENDS.get(body[:1])
                if location and segment and (closing is None or closing not in body):
                    active = (record, segment, location, citation, closing, not body)
            continue
        if active is None or not text.strip():
            continue
        anchor, anchor_segment, location, citation, closing, at_body_start = active
        if (
            segment != anchor_segment or COORDINATED.search(text) or COMMENTARY_START.search(text)
            or paragraph_location(text, pages, page_texts) != location
        ):
            active = None
            continue
        sources[record] = (
            replace(citation, start=0, end=0, kind="continued_passage", antecedent=anchor),
            location[0],
        )
        if at_body_start:
            closing = QUOTE_ENDS.get(text.lstrip()[:1])
            active = (anchor, anchor_segment, location, citation, closing, False)
        if closing and closing in text:
            active = None


def link_story_references(rows, page_texts, sources):
    """Resolve named references to unique verified section headings."""
    first_records = {}
    for row in rows:
        segment = row["extra"].get("segment")
        if segment and row["viet"].strip() and row["extra"].get("section_viet"):
            first_records.setdefault(segment, row)
    headings = []
    for target in first_records.values():
        page = opening_page(target, page_texts)
        heading = target["extra"]["section_viet"]
        if page is not None and paragraph_location(heading, (page,), page_texts):
            headings.append((target, page, f" {normalized(heading)} "))

    for index, row in enumerate(rows):
        text = unicodedata.normalize("NFC", row["viet"])
        matches = list(STORY_REFERENCE.finditer(text))
        if row["id"] in sources or len(matches) != 1:
            continue
        match, = matches
        title = match["title"]
        if sum(word[0].isupper() for word in re.findall(WORD, title)) < 2:
            continue
        segment = row["extra"].get("segment")
        locator = STORY_VOLUME.search(text)
        following = rows[index + 1:index + 2]
        if locator is None and following and following[0]["extra"].get("segment") == segment:
            locator = STORY_VOLUME.search(following[0]["viet"])
        volume = int(locator[1]) if locator else None
        key = f" {normalized(title)} "
        candidates = [
            (target, page) for target, page, heading in headings
            if key in heading and target["extra"].get("segment") != segment
            and (volume is None or volume == target["extra"].get("volume"))
        ]
        if len(candidates) != 1:
            continue
        (target, target_page), = candidates
        linked = sources.get(target["id"])
        if linked and linked[0].kind != "story_opening":
            continue
        work = linked[0].work if linked else f"truyện {title}"
        reference = Citation(
            work, match[0], match.start(), match.end(), False, kind="internal_reference",
            antecedent=target["id"], antecedent_page=target_page,
        )
        if (page := citation_page(row, reference, page_texts)) is None:
            continue
        sources[row["id"]] = reference, page
        if linked is None:
            sources[target["id"]] = Citation(
                work, target["extra"]["section_viet"], 0, 0, False, kind="story_opening",
                antecedent=row["id"], antecedent_page=page,
            ), target_page


def link_formula_references(rows, page_texts, sources):
    """Resolve explicit formula anaphors within their volume and across adjacent pages."""
    antecedent = None
    for row in rows:
        text = unicodedata.normalize("NFC", row["viet"])
        record = row["id"]
        volume = row["extra"].get("volume")
        names = [m for m in NAMED_FORMULA.finditer(text) if m["name"][0].isupper()]
        if names:
            antecedent = None
            if len(names) != 1 or record in sources:
                continue
            match, = names
            citation = Citation(
                f'Chú chân ngôn {match["name"]}', match["marker"],
                match.start("marker"), match.end("marker"), False, kind="formula_reference",
            )
            if (page := citation_page(row, citation, page_texts)) is not None:
                sources[record] = citation, page
                antecedent = (record, citation.work, volume, page)
            continue
        if record in sources and normalized(sources[record][0].work).startswith("chú "):
            antecedent = None
        if antecedent is None or record in sources:
            continue
        anchor, work, anchor_volume, anchor_page = antecedent
        pages = row["extra"]["viet_pdf_pages"]
        if volume != anchor_volume or (pages and min(pages) > anchor_page + 1):
            antecedent = None
            continue
        match = FORMULA_ANAPHOR.search(text)
        if match is None:
            continue
        citation = Citation(
            work, match["marker"], match.start("marker"), match.end("marker"), False, kind="formula_anaphor",
            antecedent=anchor, antecedent_page=anchor_page,
        )
        if (page := citation_page(row, citation, page_texts)) in (anchor_page, anchor_page + 1):
            sources[record] = citation, page


def paragraph_followers(rows, index, location, page_texts, sources):
    """Read adjacent unattributed records within one verified printed paragraph."""
    segment = rows[index]["extra"].get("segment")
    if location is None or not segment:
        return
    for row in islice(rows, index + 1, None):
        if (
            row["id"] in sources or row["extra"].get("segment") != segment
            or paragraph_location(row["viet"], row["extra"]["viet_pdf_pages"], page_texts) != location
        ):
            break
        yield row


def link_composition_parts(rows, page_texts, sources):
    """Attribute an enumerated description of a named work to its title."""
    for index, row in enumerate(rows):
        text = unicodedata.normalize("NFC", row["viet"])
        if row["id"] in sources or not text.rstrip().endswith(":"):
            continue
        matches = list(COMPOSITION.finditer(text))
        if len(matches) != 1:
            continue
        match, = matches
        title = match["title"]
        if not title[0].isupper() or normalized(title) in NONSPECIFIC:
            continue
        pages = row["extra"]["viet_pdf_pages"]
        location = paragraph_location(text[match.start():], pages, page_texts)
        if location is None:
            continue
        followers = paragraph_followers(rows, index, location, page_texts, sources)
        parts = list(takewhile(lambda part: NUMBERED_PART.match(part["viet"]), followers))
        if not parts:
            continue
        page, _ = location
        sources[row["id"]] = Citation(title, match[0], match.start(), match.end(), False, kind="reference"), page
        for part in parts:
            sources[part["id"]] = Citation(
                title, match[0], 0, 0, False, kind="composition_part",
                antecedent=row["id"], antecedent_page=page,
            ), page


def link_quote_glosses(rows, page_texts, sources):
    """Link definitions of terms actually present inside a closed quotation."""
    for index, row in enumerate(rows):
        attributed = sources.get(row["id"])
        if attributed is None:
            continue
        citation, page = attributed
        if citation.kind != "quote":
            continue
        text = unicodedata.normalize("NFC", row["viet"])
        body = text[citation.end:].lstrip()
        closing = QUOTE_ENDS.get(body[:1])
        if not closing or closing not in body:
            continue
        quoted = f" {normalized(body[1:body.index(closing)])} "
        location = paragraph_location(text[citation.start:], (page,), page_texts)
        for gloss in paragraph_followers(rows, index, location, page_texts, sources):
            match = GLOSS_HEAD.match(unicodedata.normalize("NFC", gloss["viet"]))
            term = normalized(match["term"]) if match else ""
            if len(term.split()) < 2 or f" {term} " not in quoted:
                break
            sources[gloss["id"]] = (
                replace(citation, start=0, end=0, kind="quote_gloss", antecedent=row["id"], antecedent_page=page),
                page,
            )


def link_books_in_narratives(rows, page_texts, sources):
    """Ground a reported quote in a book introduced by name earlier in the same section."""
    for segment, passages in groupby(rows, key=lambda row: row["extra"].get("segment")):
        if not segment:
            continue
        books = {}
        for row in passages:
            record = row["id"]
            if record in sources:
                continue
            text = unicodedata.normalize("NFC", row["viet"])
            matches = list(BOOK_REPORTED_TEXT.finditer(text))
            if len(matches) == 1 and (book := books.get(normalized(matches[0]["title"]))):
                match, = matches
                introduction, intro_citation, intro_page = book
                if introduction in sources and sources[introduction][0].work != intro_citation.work:
                    continue
                citation = Citation(
                    intro_citation.work, match[0].strip(), match.start(), match.end(), False, kind="narrative_quote",
                    antecedent=introduction, antecedent_page=intro_page,
                )
                if (page := citation_page(row, citation, page_texts)) is not None:
                    sources.setdefault(introduction, (intro_citation, intro_page))
                    sources[record] = citation, page
                continue
            for intro in BOOK_INTRODUCTION.finditer(text):
                end = capital_name_end(text, intro.end())
                name = text[intro.end():end].strip()
                if len(name.split()) < 2 or normalized(name) in NONSPECIFIC:
                    continue
                citation = Citation(name, text[intro.start():end], intro.start(), end, False, kind="reference")
                if (page := citation_page(row, citation, page_texts)) is not None:
                    books.setdefault(normalized(name), (record, citation, page))


def link_self_references(rows, page_texts, sources):
    """Derive the book's title and author from an explicit first-person declaration."""
    declarations = []
    for row in rows:
        text = unicodedata.normalize("NFC", row["viet"])
        if (author := AUTHOR_INTRODUCTION.search(text)) and (title := TITLE_DECLARATION.search(text)):
            declarations.append((row, author, title))
    if len(declarations) != 1:
        return
    row, author, title = declarations[0]
    work = title["title"]
    name = f'{author["family"]} {author["given"]}'
    place = author["place"]
    statement = Citation(work, title[0], title.start(), title.end(), False, kind="reference")
    if (page := citation_page(row, statement, page_texts)) is None:
        return
    sources.setdefault(row["id"], (statement, page))
    forms = [rf"(?:bộ|sách|quyển)\s+{re.escape(work)}"]
    title_parts = work.split()
    place_length = len(place.split())
    if normalized(work).startswith(normalized(place) + " ") and len(title_parts) > place_length:
        theme = re.escape(" ".join(title_parts[place_length:]))
        forms.extend((
            rf"văn\s+{theme}\s+của\s+(?:ông|bà|ngài)\s+{re.escape(name)}",
            rf"(?:quyển|bộ)\s+văn\s+(?:ông|bà|ngài)\s+{re.escape(place)}\s+(?:này|ấy|đó)",
        ))
    mention = re.compile(r"\b(?:" + "|".join(forms) + r")\b", re.IGNORECASE)
    for index, reference in enumerate(rows):
        if reference["id"] in sources:
            continue
        text = unicodedata.normalize("NFC", reference["viet"])
        if match := mention.search(text):
            pages = reference["extra"]["viet_pdf_pages"]
            location = paragraph_location(text, pages, page_texts)
            preceding = []
            if location is not None:
                for prior in reversed(rows[max(0, index - 2):index]):
                    if paragraph_location(prior["viet"], prior["extra"]["viet_pdf_pages"], page_texts) != location:
                        break
                    preceding.append(prior["viet"])
            citation = Citation(
                work, match[0], match.start(), match.end(), False, kind="self_reference",
                antecedent=row["id"], antecedent_page=page,
                preceding_text=" ".join(reversed(preceding)),
            )
            if (ref_page := citation_page(reference, citation, page_texts)) is not None:
                sources[reference["id"]] = citation, ref_page


def link_signed_afterwords(rows, page_texts, sources):
    """Connect a closing signature to its own printed afterword heading and body."""
    by_page = {}
    for row in rows:
        if len(row["extra"]["viet_pdf_pages"]) == 1:
            page, = row["extra"]["viet_pdf_pages"]
            by_page.setdefault(page, []).append(row)
    for page, passages in by_page.items():
        if page not in page_texts:
            continue
        paragraphs = page_texts[page].paragraphs
        headings = [i for i, paragraph in enumerate(paragraphs) if paragraph.startswith("lời bạt ")]
        if not headings:
            continue
        for signature in passages:
            text = unicodedata.normalize("NFC", signature["viet"])
            match = AFTERWORD_SIGNATURE.search(text)
            if not match or not (location := paragraph_location(text, (page,), page_texts)):
                continue
            boundary = max((i for i in headings if i < location[1]), default=None)
            name = match["name"] or match["author"]
            alias = normalized(match["alias"] or name)
            if boundary is None or f" {alias} " not in f" {paragraphs[boundary]} ":
                continue
            work = f"Lời bạt của {name}"
            anchor = Citation(work, match[0], match.start(), match.end(), False, kind="afterword")
            sources.setdefault(signature["id"], (anchor, page))
            for part in passages:
                if part["id"] in sources:
                    continue
                if (body := paragraph_location(part["viet"], (page,), page_texts)) and boundary < body[1] <= location[1]:
                    sources[part["id"]] = (
                        replace(anchor, start=0, end=0, antecedent=signature["id"], antecedent_page=page), page,
                    )


def link_authored_books(rows, page_texts, sources):
    """Resolve a book identified by author and purpose in a story."""
    for index, row in enumerate(rows):
        text = unicodedata.normalize("NFC", row["viet"])
        match = AUTHORED_BOOK.search(text)
        segment = row["extra"].get("segment")
        if not match or not segment or row["id"] in sources:
            continue
        author = match["author"]
        if not all(word[0].isupper() for word in re.findall(WORD, author)):
            continue
        purpose = re.sub(r"\s+vậy$", "", match["purpose"], flags=re.IGNORECASE)
        purpose = re.sub(r"^((?:khuyên|dạy|bảo))\s+người\s+", r"\1 ", purpose, flags=re.IGNORECASE)
        work = f"Văn {purpose} của {author}"
        citation = Citation(work, match[0], match.start(), match.end(), False, kind="reference")
        if (page := citation_page(row, citation, page_texts)) is None:
            continue
        sources[row["id"]] = citation, page
        neighbors = (
            (rows[max(0, index - 1):index], UNNAMED_BOOK),
            (rows[index + 1:index + 2], BOOK_ANAPHOR),
        )
        for adjacent, pattern in neighbors:
            for reference in adjacent:
                if reference["id"] in sources or reference["extra"].get("segment") != segment:
                    continue
                body = unicodedata.normalize("NFC", reference["viet"])
                if found := pattern.search(body):
                    inherited = Citation(
                        work, found[0], found.start(), found.end(), False, kind="book_reference",
                        antecedent=row["id"], antecedent_page=page,
                    )
                    ref_page = citation_page(reference, inherited, page_texts)
                    if ref_page is not None and abs(ref_page - page) <= 1:
                        sources[reference["id"]] = inherited, ref_page


def link_verse_blocks(rows, page_texts, sources):
    """Attribute delimited verse and its translation within the same section."""
    for index, row in enumerate(rows):
        text = unicodedata.normalize("NFC", row["viet"])
        intro = VERSE_INTRO.search(text)
        segment = row["extra"].get("segment")
        if not intro or not segment or row["id"] in sources:
            continue
        named = NAMED_VERSE.search(text[:intro.start()])
        if named:
            work = f'Kệ {named["theme"]} của {named["author"]}'
        else:
            speaker = VERSE_SPEAKER.search(row["extra"].get("section_viet") or "")
            if not speaker or len(speaker["name"].split()) < 2:
                continue
            work = f'Kệ của {speaker["name"].title()}'
        cue = Citation(work, intro[0].strip(), intro.start(), intro.end(), False, kind="reference")
        if (page := citation_page(row, cue, page_texts)) is None:
            continue
        verse = []
        for part in islice(rows, index + 1, None):
            pages = part["extra"]["viet_pdf_pages"]
            if (
                not pages or min(pages) < page or max(pages) > page + 1
                or part["extra"].get("segment") != segment or part["id"] in sources
                or VERSE_INTRO.search(part["viet"])
            ):
                break
            end = VERSE_END.search(part["viet"])
            words = normalized(part["viet"][:end.start()] if end else part["viet"]).split()
            if len(pages) == 1 and words:
                verse.append((part, pages[0]))
            if end:
                for content, content_page in verse:
                    sources[content["id"]] = (
                        replace(cue, start=0, end=0, kind="verse", antecedent=row["id"], antecedent_page=page),
                        content_page,
                    )
                for reference in rows[max(0, index - 2):index]:
                    if (
                        reference["extra"].get("segment") == segment
                        and reference["extra"]["viet_pdf_pages"] == [page]
                        and (copy := VERSE_COPY.search(reference["viet"]))
                    ):
                        citation = Citation(
                            work, copy[0], copy.start(), copy.end(), False, kind="book_reference",
                            antecedent=row["id"], antecedent_page=page,
                        )
                        sources.setdefault(reference["id"], (citation, page))
                break


def extract_sources(rows, known_aliases, page_texts, *, mode="structured"):
    sources = {}
    if mode in SCOPED_MODES:
        known_aliases = known_aliases | SCOPED_ALIASES
    for index, row in enumerate(rows):
        text = unicodedata.normalize("NFC", row["viet"])
        citation = find_citation(text, known_aliases)
        if mode != "structured" and citation is None:
            citation = find_extended_citation(text, known_aliases)
            if citation is None and not COORDINATED.search(text):
                citation = resolve_anaphor(text, row, rows[max(0, index - 2):index], sources)
        if citation is not None and (page := citation_page(row, citation, page_texts)) is not None:
            sources[row["id"]] = citation, page
    if mode in SCOPED_MODES or mode == "trailing":
        add_trailing_credits(rows, known_aliases, page_texts, sources)
    if mode in SCOPED_MODES:
        works = {normalized(citation.work): citation.work for citation, _ in sources.values()}
        works.update(known_aliases)
        for row in rows:
            if row["id"] not in sources:
                text = unicodedata.normalize("NFC", row["viet"])
                citation = find_named_reference(text, works)
                if citation is not None and (page := citation_page(row, citation, page_texts)) is not None:
                    sources[row["id"]] = citation, page
        add_quote_continuations(rows, page_texts, sources)
    if mode in REFERENCE_MODES:
        link_story_references(rows, page_texts, sources)
        link_formula_references(rows, page_texts, sources)
    if mode in LOCAL_REFERENCE_MODES:
        link_composition_parts(rows, page_texts, sources)
        link_quote_glosses(rows, page_texts, sources)
        link_books_in_narratives(rows, page_texts, sources)
    if mode == "document-structure":
        link_self_references(rows, page_texts, sources)
        link_signed_afterwords(rows, page_texts, sources)
        link_authored_books(rows, page_texts, sources)
        link_verse_blocks(rows, page_texts, sources)
    return sources
