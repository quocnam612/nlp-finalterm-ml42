"""Build record-level evidence views from printed sentences and verse lines."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from cv18_qa import normalized
from long_thu_layout import TRANSLATION_LABELS, VERSE_LEAD
from long_thu_sources import paragraph_location


SENTENCE_END = tuple(".!?…;。！？")
CLAUSE_BOUNDARY = re.compile(r"[,;]|\s+(?:và|với|mà|nhưng)\s+")
ORIGINAL_VERSE_CUE = re.compile(r"\b(?:(?:câu|dòng|vế) kệ|nguyên văn|bản gốc)\b")
TRANSLATED_VERSE_CUE = re.compile(r"\b(?:bản dịch|lời dịch|dịch nghĩa|dịch kệ)\b")
ORDERED_CUE = re.compile(r"\b(?:nối tiếp|tiếp nối|ngay sau|theo sau|sau (?:khi|lời|đoạn))\b")
TRAILING_SPEECH_CONTEXT = re.compile(
    r"[,;]\s*(?:ngay )?sau khi (?:nói(?: về| rằng)?|nhắc(?: đến| rằng)?|mô tả|giải thích)\s+",
    re.IGNORECASE,
)
VOW_CUE = re.compile(r"^lời (?:phát )?(?:nguyện|thề)\b")
REPLY_START = re.compile(r"^\s*(?:đáp|trả lời)(?:\s+rằng)?\s*:", re.IGNORECASE)
VERSE_CLAIM = re.compile(
    r"^(?:câu|dòng|vế) kệ(?: (?:nhắc rằng|nói rằng|cho rằng|nói|nhắc|cầu|khuyên|than|hỏi))? ", re.IGNORECASE,
)
ANALOGY_CUE = re.compile(r"\bví .+ với\b")
VERSE_LINE_ROLES = {"Dòng mở đầu của bài", "Vế trong bài"}
SPEECH_CUES = (
    (r"\blời (?:sám hối|ăn năn|hối lỗi)\b", r"\b(?:sám hối|ăn năn|hối lỗi)\b"),
    (r"\blời (?:nguyện|thề)\b", r"\b(?:nguyện|thề)\b"),
    (r"\b(?:lời cổ|cổ ngữ|lời người xưa)\b", r"\b(?:cổ ngữ|người xưa nói|xưa có câu|cổ nhân nói)\b"),
)
SPEECH_ROLES = tuple((re.compile(cue), re.compile(marker)) for cue, marker in SPEECH_CUES)
SPEECH_INSTRUCTION = (
    "Xác định bản ghi được đánh dấu có thực hiện đúng vai trò mà gợi ý mô tả không. "
    "Nếu gợi ý nói đến một lời nguyện, lời giải, lời chất vấn hoặc lời trích dẫn, bản ghi phải "
    "thực sự chứa hành động lời nói đó. Dùng ngữ cảnh chỉ để làm rõ các thực thể và cách nói cổ."
)
VERSE_COMPARISON = (
    "Which line directly states the proposition in the Vietnamese query? "
    "The first line is the current selection and the second line is another candidate. "
    "Return yes if the second line more directly matches the specific subject and observation in the query. "
    "Return no for ties or weaker evidence."
)
PROPOSITION_INSTRUCTION = (
    "Does the candidate line express the same proposition as the Vietnamese query? "
    "The query can paraphrase old Vietnamese. A related idea or shared topic is insufficient. "
    "Check the specific subject, action or state, and any contrast."
)
ANALOGY_INSTRUCTION = (
    "Does the candidate itself connect the two situations or concepts named in the Vietnamese query? "
    "A passage about only one of the two situations or setting up the analogy is insufficient."
)
CLAUSE_INSTRUCTION = (
    "Xác định đoạn văn có nêu rõ nội dung gợi ý không. "
    "Đối chiếu sự việc và đối tượng, đồng thời nhận cách nói đồng nghĩa trong văn cổ."
)
ANCHOR_INSTRUCTION = (
    "Đoạn sau có chứa đúng chi tiết mà gợi ý mô tả không? Chỉ trả lời yes khi nội dung cụ thể của gợi ý "
    "được chứng minh trong đoạn. Trùng chủ đề hay trùng vài từ là chưa đủ."
)
PARAGRAPH_INSTRUCTION = (
    "Does the marked Vietnamese record itself express the specific event, claim or question in the query? "
    "Use the rest of the printed paragraph only to resolve references. Do not credit the record for statements made elsewhere."
)
PREFIX_INSTRUCTION = (
    "Đối chiếu gợi ý với riêng bản ghi được đánh dấu. Dùng đoạn in chỉ để hiểu từ thay thế và tình huống. "
    "Bản ghi phải chứa chi tiết chính của gợi ý, kể cả khi gợi ý mô tả một ví dụ, lời giải hay câu hỏi."
)
ORDERED_EVIDENCE_INSTRUCTION = (
    "Đối chiếu gợi ý với bản ghi được đánh dấu trong dòng văn bản. "
    "Nếu gợi ý chỉ việc xảy ra sau một lời nói hay sự việc khác thì cần đúng cả thứ tự. "
    "Chọn bản ghi chứa chi tiết chính, kể cả khi đó là vế tiếp theo của câu."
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


def ordered_details(parts):
    """Separate a preceding-event cue from the details requested at the endpoint."""
    if parts and ORDERED_CUE.search(normalized(parts[0])):
        return parts[1:]
    return []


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


def anchor_checks(view, row, preceding, sources, pages):
    """Pair the marked record with optional reading context and a masked-record control."""
    citation, page = sources[row["id"]]
    anchor = view.reference_paragraph or view.text
    if view.gloss:
        anchor += "\nBản dịch của vế này: " + " ".join(view.gloss)
    paragraph = anchor
    location = paragraph_location(view.text, (page,), pages)
    if location is not None and not view.gloss and not view.reference_paragraph:
        printed = pages[page].paragraphs[location[1]][:1800]
        paragraph = f"Bản ghi: {anchor}\nĐoạn in chứa bản ghi: {printed}"
    earlier = []
    for prior in reversed(preceding):
        other = sources.get(prior["id"])
        if other is None or (other[0].work, other[1]) != (citation.work, page):
            break
        earlier.append(prior["viet"])
    prefix = " ".join(reversed(earlier))[-700:]
    section = row["extra"].get("section_viet") or ""
    context = f"Mục trong sách: {section}\nPhần trước: {prefix}"
    return (
        (ANCHOR_INSTRUCTION, anchor),
        (PARAGRAPH_INSTRUCTION, paragraph),
        (PREFIX_INSTRUCTION, f"{context}\nBản ghi: {anchor}"),
        (PREFIX_INSTRUCTION, f"{context}\nBản ghi: [đã ẩn]"),
    )


def verify_anchor(candidates, scores):
    """Move the path endpoint only when the marked record adds specific evidence."""
    selected, *alternatives = candidates
    if not alternatives:
        return selected
    selected_direct, selected_paragraph, selected_prefix, _ = scores[selected]
    best = selected
    best_gain = 2
    for record in alternatives:
        direct, paragraph, prefix, masked = scores[record]
        if direct <= 0:
            continue
        gain = max(
            direct - max(0, selected_direct),
            paragraph - max(0, selected_paragraph),
            prefix - max(0, selected_prefix, masked),
        )
        if gain > best_gain:
            best, best_gain = record, gain
    return best


def prefer_aligned_verse(cue, selected, candidates, views, sources):
    """Resolve a request for a verse to the original when its translation is aligned."""
    view = views[selected]
    cue = normalized(cue)
    if view.role != "Bản dịch" or not ORIGINAL_VERSE_CUE.search(cue) or TRANSLATED_VERSE_CUE.search(cue):
        return selected
    citation, page = sources[selected]
    translation = normalized(view.text)
    if not translation:
        return selected
    originals = [
        record for record in candidates
        if sources[record][0].work == citation.work and sources[record][1] != page
        and f" {translation} " in f" {normalized(' '.join(views[record].gloss))} "
    ]
    return originals[0] if len(originals) == 1 else selected


def ordered_evidence_checks(view, record, preceding, sources):
    """Check the endpoint with the preceding text from the same source."""
    citation, page = sources[record]
    earlier = []
    for prior in reversed(preceding):
        if not prior["viet"].strip():
            continue
        other = sources.get(prior["id"])
        if other is None or other[0].work != citation.work or other[1] not in (page - 1, page):
            break
        earlier.append(prior["viet"])
        if len(earlier) == 6:
            break
    lead = " ".join(reversed(earlier))[-850:]
    context = f"Phần văn bản đứng trước: {lead}\nBản ghi cần đối chiếu: "
    return (
        (ORDERED_EVIDENCE_INSTRUCTION, context + view.text),
        (ORDERED_EVIDENCE_INSTRUCTION, context + "[đã ẩn]"),
    )


def verify_ordered_page(selected, candidates, scores, sources):
    """Move to an adjacent page if the new record supports the detail in sequence."""
    if selected not in scores:
        return selected
    selected_source, page = sources[selected]
    selected_full = scores[selected][0]
    best, best_gain = selected, 2
    for record in candidates:
        citation, other_page = sources[record]
        if record not in scores or citation.work != selected_source.work or abs(page - other_page) != 1:
            continue
        full, masked, *details = scores[record]
        gain = full - max(0, masked, selected_full)
        if details and gain > best_gain and all(score > 0 for score in details):
            best, best_gain = record, gain
    return best


def contrast_checks(cue, current, alternative):
    """Ask about the specific proposition or the connection expressed by an analogy."""
    claim = VERSE_CLAIM.sub("", cue)
    if claim != cue and current.role in VERSE_LINE_ROLES and alternative.role in VERSE_LINE_ROLES:
        # Aligned translations already have a separate comparison against the original.
        if current.gloss or alternative.gloss:
            return ()
        return tuple(
            (VERSE_COMPARISON, query, f"Bản ghi 1: {first}\nBản ghi 2: {second}")
            for query in (cue, claim)
            for first, second in ((current.text, alternative.text), (alternative.text, current.text))
        )
    if not current.role and not alternative.role and ANALOGY_CUE.search(normalized(cue)):
        return tuple(
            (instruction, cue, view.text)
            for instruction in (PROPOSITION_INSTRUCTION, ANALOGY_INSTRUCTION)
            for view in (current, alternative)
        )
    return ()


def contrast_gain(cue, scores):
    """Require both comparisons to favor the alternative before changing the record."""
    if VERSE_CLAIM.match(cue):
        forward, reverse, claim_forward, claim_reverse = scores
        return min(forward, claim_forward, -reverse, -claim_reverse)
    current, alternative, current_relation, alternative_relation = scores
    return min(alternative - max(0, current) - 2, alternative_relation - max(0, current_relation))


def speech_role(cue):
    normalized_cue = normalized(cue)
    return next((marker for pattern, marker in SPEECH_ROLES if pattern.search(normalized_cue)), None)


def speech_context(record, index, rows, sources, views):
    """Find local prose context without crossing a work or page boundary."""
    citation, page = sources[record]
    neighbors = []
    for direction in (-1, 1):
        ordered = []
        for distance in range(1, 5):
            other_index = index + direction * distance
            if not 0 <= other_index < len(rows):
                break
            other = rows[other_index]
            if not other["viet"]:
                continue
            source = sources.get(other["id"])
            if source is None or (source[0].work, source[1]) != (citation.work, page):
                break
            ordered.append(other["viet"])
        neighbors.append(ordered)
    before, after = neighbors
    text = views[record].text
    marked_context = f"Trước đó: {' '.join(reversed(before))}\nBản ghi: {text}\nSau đó: {' '.join(after)}"
    return before, text, marked_context


def speech_gain(current, alternative):
    direct, context = alternative
    if direct <= 0:
        return 0
    return max(direct - max(0, current[0]), context - max(0, current[1]) - 1)


VERSE_RECORD_CUE = re.compile(r"^(?:vế|dòng (?:kệ|thơ)|câu kệ)\b")
COLLECTIVE_CUE = re.compile(r"\b(?:cả|cùng|đều|mỗi)\b")
COLLECTIVE_REFERENCE = re.compile(
    r"^(?:(?:song|mà|vậy|nay) )?(?:(?:hai|ba|bốn|năm|sáu|các|những) \w+ (?:này|ấy|kia)|(?:cả|cùng|đều))\b"
)
PRECEDING_INSTRUCTIONS = (
    "Does the marked Vietnamese record express the specific action, relationship, or claim asked for? "
    "Read the preceding lines to resolve references and identify parallel clauses. "
    "Only the marked record can establish the key detail.",
    "Đối chiếu riêng bản ghi với gợi ý. Phần trước chỉ để xác định các đối tượng đã được nhắc đến. "
    "Chọn đúng câu nêu nhận xét, hành động hoặc kết quả cụ thể được mô tả, "
    "kể cả khi câu dùng từ hồi chỉ hay diễn đạt cổ.",
    "Does the marked line assert the whole proposition in the query, including the relationship between "
    "the named entities? A preceding example, an introduction, a related claim, or the converse of "
    "the requested relationship is insufficient.",
)
PRECEDING_LABELS = {
    "Lời dẫn trước bài": "Lời dẫn trước bài",
    "Vế trong bài": "Dòng kệ",
    "Dòng mở đầu của bài": "Dòng kệ",
    "Bản dịch": "Dòng dịch",
}


def preceding_comparison(cue, current, alternative, current_source, alternative_source):
    """Choose comparisons with identifiable boundaries in the printed source."""
    source, page = current_source
    other, other_page = alternative_source
    if source.work != other.work:
        return None
    cue = normalized(cue)
    if page == other_page:
        if (
            VERSE_RECORD_CUE.match(cue) and alternative.role in VERSE_LINE_ROLES
            and (current.role in VERSE_LINE_ROLES or current.role == "Lời dẫn trước bài")
        ):
            return "verse"
        if (
            source.kind == other.kind == "continued_passage" and COLLECTIVE_CUE.search(cue)
            and COLLECTIVE_REFERENCE.match(normalized(alternative.text))
        ):
            return "collective_reference"
    if abs(page - other_page) == 1 and not current.role and not alternative.role and not alternative.reference_paragraph:
        return "adjacent_page"
    return None


def preceding_documents(view, record, preceding, sources):
    """Mark the candidate and keep its earlier text fixed in a masked comparison."""
    source, page = sources[record]
    earlier = []
    for row in reversed(preceding):
        if not row["viet"].strip():
            continue
        other = sources.get(row["id"])
        if other is None or other[0].work != source.work or other[1] not in (page - 1, page):
            break
        earlier.append(row["viet"])
        if len(earlier) == 4:
            break
    prefix = " ".join(reversed(earlier))[-700:]
    anchor = view.text
    if view.gloss:
        anchor += "\nDịch dòng tương ứng: " + " ".join(view.gloss)
    context = f"Phần trước: {prefix}\n{PRECEDING_LABELS.get(view.role, 'Bản ghi cần đối chiếu')}: "
    return anchor, context + anchor, context + "[đã ẩn]"


def preceding_gain(comparison, current, alternative):
    """Measure better support for the marked words relative to background alone."""
    differences = [
        alternative[index] - max(0, current[index], alternative[index + 1])
        for index in (0, 2, 4)
    ]
    if comparison == "verse":
        return min(differences[0], differences[2]) - 1
    if alternative[-1] <= 0:
        return 0
    if comparison == "adjacent_page":
        return min(differences[0] - 1, differences[1] - 2.5)
    if min(alternative[index] - current[index] for index in (0, 2, 4)) <= -1:
        return 0
    return min(
        alternative[index] - alternative[index + 1] - max(0, current[index] - current[index + 1])
        for index in (0, 2, 4)
    ) - 1


COMPARISON_CUE = re.compile(r"\b(?:phân biệt|so sánh|đối chiếu)\b")
EXPLANATION_CUE = re.compile(r"^lời giải(?: thích)?(?: rằng)? ", re.IGNORECASE)
COMPLETE_COMPARISON_INSTRUCTION = (
    "Does the candidate give the complete answer to the Vietnamese clue? When the clue asks to distinguish "
    "two things or their outcomes, both sides must be stated and the requested outcomes or differences must be given. "
    "Merely naming the topic, mentioning one side, or asserting that something exists is not sufficient."
)
EXPLANATION_COMPARISON_INSTRUCTION = (
    "Does the second excerpt contribute the specific proposition sought by the Vietnamese clue, "
    "with the first excerpt serving only as a lead-in? Answer yes only when the key predicate is stated "
    "in the second excerpt. If the first excerpt already asserts that predicate, answer no."
)


def proposition_check(cue):
    """Identify comparisons and explanations that need a complete statement."""
    if COMPARISON_CUE.search(normalized(cue)):
        return "comparison", cue
    claim = EXPLANATION_CUE.sub("", cue)
    if claim == cue:
        return None, cue
    # A locative phrase can identify the subject without stating the requested detail.
    detail = re.split(r" (?:trong|ở) ", claim, maxsplit=1)[0]
    return "explanation", detail if len(detail.split()) >= 3 else claim


def comparison_prompts(cue, current, alternative):
    return tuple(
        (instruction, cue, text)
        for instruction in (PROPOSITION_INSTRUCTION, COMPLETE_COMPARISON_INSTRUCTION)
        for text in (current, alternative)
    )


def explanation_prompts(detail, current, documents):
    anchor, full, masked = documents
    return (
        (EXPLANATION_COMPARISON_INSTRUCTION, detail, f"Bản ghi 1: {current}\nBản ghi 2: {anchor}"),
        (EXPLANATION_COMPARISON_INSTRUCTION, detail, f"Bản ghi 1: {anchor}\nBản ghi 2: {current}"),
        (PROPOSITION_INSTRUCTION, detail, current),
        (PROPOSITION_INSTRUCTION, detail, anchor),
        (PRECEDING_INSTRUCTIONS[1], detail, full),
        (PRECEDING_INSTRUCTIONS[1], detail, masked),
    )


def proposition_gain(check, scores):
    """Require support for the requested content as well as its role in the passage."""
    if check == "comparison":
        current, alternative, current_complete, alternative_complete = scores
        return min(alternative - max(0, current), alternative_complete - max(0, current_complete)) - 1
    forward, reverse, current, alternative, full, masked = scores
    return min(forward - reverse - 1, alternative - current - 2, full, full - masked - 2)


def discourse_checks(cue, current, alternative, offset, intervening):
    """Check directional clues and a vow reiterated in a subsequent reply."""
    if offset == 1:
        parts = TRAILING_SPEECH_CONTEXT.split(cue, maxsplit=1)
        if len(parts) == 2 and all(len(part.split()) >= 4 for part in parts):
            return "sequence", tuple(
                (CLAUSE_INSTRUCTION, part, excerpt)
                for part in parts for excerpt in (current, alternative)
            )
    if (
        offset < -1 and VOW_CUE.match(normalized(cue)) and REPLY_START.match(current)
        and not REPLY_START.match(alternative) and intervening[-1].rstrip().endswith("?")
        and not any(REPLY_START.match(text) for text in intervening)
    ):
        return "vow", tuple(
            (instruction, cue, excerpt)
            for instruction in (PROPOSITION_INSTRUCTION, SPEECH_INSTRUCTION)
            for excerpt in (current, alternative)
        )
    return None


def discourse_gain(check, scores):
    if check == "sequence":
        main_current, main_next, context_current, context_next = scores
        # The current record supplies the background and the following record supplies the claim.
        return min(main_next - max(0, main_current) - 0.5, context_current - max(0, context_next) - 0.5)
    current, earlier, current_role, earlier_role = scores
    # Prefer the earlier occurrence within the same exchange when both express the same intention.
    return min(current, earlier, current_role, earlier_role, earlier + 2 - current, earlier_role + 2 - current_role)


PROSE_ENDPOINT_CUE = re.compile(r"^(?:vế|lời giải(?: thích)?)\b", re.IGNORECASE)
ENDPOINT_BACKGROUND = re.compile(
    r"(?:[,;]?\s+)(?:tiếp (?:ngay )?sau|ngay sau|sau khi|trước khi|sau (?:lời|đoạn|vế))\b",
    re.IGNORECASE,
)
PRINTED_ORDER_CUE = re.compile(r"[,;]\s*(?:tiếp (?:ngay )?sau|ngay sau|sau khi (?:nói|nêu|nhắc))\s+", re.IGNORECASE)
TRANSLATION_REQUEST = re.compile(r"\b(?:giải|dịch)\b.*\bsang tiếng việt\b")
GLOSS_PREFIX = re.compile(r"^\s*(?:nghĩa là|dịch nghĩa|dịch là|có nghĩa là)\b", re.IGNORECASE)
IMPOSSIBILITY_CUE = re.compile(r"\b(?:chưa từng xảy ra|không (?:bao giờ|thể) xảy ra)\b")
IMPOSSIBILITY_RECORD = re.compile(r"\b(?:chưa (?:có khi nào|từng)|không (?:bao giờ|thể nào|hề))\b")
ENDPOINT_INSTRUCTION = (
    "Does the highlighted record contain the specific assertion asked for by the Vietnamese query? "
    "Distinguish the specific result, direction, qualification or example asked about from its setup or consequences. "
    "Accept older Vietnamese paraphrases."
)
ENDPOINT_CONTEXT_INSTRUCTION = (
    "Does the highlighted record itself express the core requested detail? Only use the preceding words "
    "to resolve references or connect the clause. Verify the requested claim, including its direction, negation or contrast."
)
ENDPOINT_CONFIRMATION = (
    "Does the marked Vietnamese record itself supply the precise information asked for? "
    "The text before the record is provided to resolve what the record refers to. "
    "Do not count facts available only in that earlier text. Pay attention to negation and which way a relation goes."
)
ENDPOINT_DETAIL_INSTRUCTION = (
    "Đoạn cần tìm có chứa chính lời giải nghĩa, mệnh đề hoặc kết quả được diễn đạt lại trong gợi ý không? "
    "Chấp nhận văn cổ. Chọn đúng ý chính, không dựa vào các phần dẫn chuyện."
)


def endpoint_clue(cue):
    """Separate the proposition sought from context supplied for locating the clause."""
    if not PROSE_ENDPOINT_CUE.match(cue):
        return None
    main = ENDPOINT_BACKGROUND.split(cue, maxsplit=1)[0]
    order = PRINTED_ORDER_CUE.split(cue, maxsplit=1)
    return (main if len(main.split()) >= 5 else cue), (order[1] if len(order) == 2 else "")


def endpoint_prompts(cue, clue, anchor, prefix):
    main, earlier = clue
    marked = f"Phần trước: {prefix}\nBản ghi: "
    detail = (
        "đoạn diễn giải hoặc dịch nghĩa tên gọi bằng tiếng Việt, có thể bắt đầu bằng Nghĩa là"
        if TRANSLATION_REQUEST.search(normalized(cue)) else main
    )
    return (
        (ENDPOINT_INSTRUCTION, main, anchor),
        (ENDPOINT_CONTEXT_INSTRUCTION, cue, marked + anchor),
        (ENDPOINT_CONTEXT_INSTRUCTION, cue, marked + "[đã ẩn]"),
        (ENDPOINT_DETAIL_INSTRUCTION, detail, anchor),
        (CLAUSE_INSTRUCTION, earlier, prefix or "[không có]") if earlier else None,
        (ENDPOINT_CONFIRMATION, main, f"Phần trước: {prefix}\nBản ghi cần đối chiếu: {anchor}"),
    )


def endpoint_gain(cue, current, candidate, old_support, support, *, same_page, consecutive):
    """Accept direct support or a contextual gain traceable to the marked record."""
    old_direct, old_full, _, old_detail, old_order, old_confirmation = old_support
    direct, full, masked, detail, order, confirmation = support
    contextual = min(
        direct + 2, full - max(0, old_full) - (0.9 if consecutive else 1.8), full - masked - 1.5,
    )
    focused = min(
        direct - max(0, old_direct) - (1.25 if consecutive else 1.75), full - old_full + 1,
    ) if same_page else 0
    confirmed = (
        min(direct + 2, full, full - masked - 2, confirmation - max(0, old_confirmation) - 1.5)
        if same_page and consecutive and old_full < 0 else 0
    )
    ordered = (
        min(direct - 0.5, order + 1, order - old_order - 1.5)
        if order is not None and consecutive else 0
    )
    cue = normalized(cue)
    translation = (
        min(detail, detail - max(0, old_detail) - 1)
        if consecutive and TRANSLATION_REQUEST.search(cue) and GLOSS_PREFIX.match(candidate)
        and not GLOSS_PREFIX.match(current) else 0
    )
    negative = (
        detail - 0.5
        if IMPOSSIBILITY_CUE.search(cue) and IMPOSSIBILITY_RECORD.search(normalized(candidate))
        and not IMPOSSIBILITY_RECORD.search(normalized(current)) else 0
    )
    return max(contextual, focused, confirmed, ordered, translation, negative)


DETAIL_SLOTS = (
    (re.compile(r"\b(?:số|bao nhiêu) người\b"), re.compile(
        r"\b(?:(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|vài|nhiều) người|một mình)\b",
    )),
    (re.compile(r"\b(?:được gọi|mang tên|có tên) (?:là )?gì\b"), re.compile(
        r"\b(?:gọi|mang tên|có tên|đặt tên|tức|danh hiệu)\b",
    )),
    (re.compile(r"\b(?:bậc|phẩm) vãng sanh\b"), re.compile(r"\b(?:bậc|phẩm)\b")),
)
FOLLOW_UP_DETAIL = re.compile(r"[,;]\s*nối (?:sau|với)\s+", re.IGNORECASE)
TURN_START = re.compile(r"^\s*(?:[\wÀ-ỹ]+ ){0,8}(?:thưa|bạch|đáp|trả lời)\s*:", re.IGNORECASE)
BARE_QUESTIONS = {"vì sao", "tại sao", "làm sao", "thế nào", "sao vậy"}
EXPLICIT_QUESTION_CUE = re.compile(r"^câu (?:hỏi|phản vấn|chất vấn)\b", re.IGNORECASE)
CAUSE_DETAIL = re.compile(r"^lời giải(?: thích)? vì sao ", re.IGNORECASE)
SPEAKER_DETAIL = re.compile(r"^lời .+? giải thích vì sao ", re.IGNORECASE)
ADVICE_PURPOSE = re.compile(r"^lời khuyên .+? để ", re.IGNORECASE)
TRANSLATED_PASSAGE_CUE = re.compile(r"^(?:(?:lời|vế|câu|dòng)(?: bản)? dịch|bản dịch)\b")
REPORTED_VIEW_CUE = re.compile(r"^(?:lời|câu|đoạn) nêu (?:quan niệm|quan điểm|chủ trương)\b")
VIEW_ATTRIBUTION = re.compile(r"\b(?:người|kẻ|họ)\b.{0,120}\b(?:nói|cho rằng|cho là|nghĩ rằng|nghĩ là)\b")
VIEW_REJECTION = re.compile(r"[,;.!?]\s*(?:ấy|đó) là không phải\b", re.IGNORECASE)
DETAIL_FORMS = {"translation", "reported_view"}
NARRATED_EVENT_CUE = re.compile(r"^(?:(?:lời|câu|đoạn|vế) kể|chuyện)\b")
DIALOGUE_OPENING = re.compile(r"^\s*[-–—]\s*")
NARRATION_RESUMES = re.compile(
    r"^(?:bấy giờ|lúc (?:ấy|đó|bấy giờ)|khi (?:ấy|đó)|(?:sáng|chiều|tối|đêm|ngày) hôm sau|sau đó)\b",
)
DETAIL_RESPONSE_INSTRUCTION = (
    "Can the marked Vietnamese excerpt answer the specific question implicit in the clue? "
    "Look for the requested number, name, result, reason, or other precise detail in the marked record itself. "
    "An introduction, condition, topic or a question about the detail does not supply the answer. "
    "For a question quoted in the clue, the marked passage should ask that particular question."
)
DETAIL_CONTEXT_INSTRUCTION = (
    "Does the marked record contain the distinguishing part of the Vietnamese clue, including the role of "
    "the speaker, the specific effect, or the exact item being asked for? "
    "Judge what this record adds even if a nearby record discusses the same thing."
)
COMPLETE_DETAIL_INSTRUCTION = (
    "Does the marked Vietnamese record itself supply every specific part of the clue? "
    "Look for the named comparison and both sides, or the claim and its qualification. "
    "An explanation on the same topic, a contrast, or a refutation is insufficient. Accept paraphrases in older Vietnamese."
)

RECORD_RETRIEVAL_INSTRUCTION = (
    "Retrieve the single Vietnamese excerpt that states all the concrete details in the description. "
    "A passage that just mentions the general topic or expresses only one of the details does not match. "
    "Distinguish opposing or reversed statements. Accept archaic phrasing and Sino-Vietnamese terms."
)
MARKED_RECORD_RETRIEVAL_INSTRUCTION = (
    "Does the marked excerpt itself contain the assertion, list, verse line, or signature described? "
    "Use the earlier text only to resolve references and identify the kind of passage. "
    "Credit the record only if the marked words convey the requested details."
)
RECORD_FORM_INSTRUCTION = (
    "Đoạn được đánh dấu có trực tiếp chứa loại bằng chứng và chi tiết trong gợi ý không? "
    "Phân biệt lời định nghĩa, câu kệ, lời so sánh, danh sách và dòng ký tên với đoạn kể liên quan. "
    "Chấp nhận từ Hán Việt và cách nói cổ, chú ý cụm chỉ thời gian và phủ định."
)

SIGNATURE_CUE = re.compile(r"\b(?:tên|danh tính) (?:của )?người\b.*\b(?:ghi|chép|ký|viết)\b")
SIGNATURE_END = re.compile(r"\b(?:kính|kỉnh|cẩn)(?: cẩn)? (?:ghi|ký|chép|viết|đề)(?: .{1,55})?$")
VERSE_RECORD_CUE = re.compile(r"\b(?:vế|dòng|câu)(?: mở)? (?:lời |bài )?kệ\b")
LIST_START_CUE = re.compile(r"\bliệt kê\b.*\b(?:mở đầu|phân loại|các loại|thứ nhất)\b")
DEFINITION_CUE = re.compile(r"\b(?:giải(?: thích)?|định nghĩa) (?:về )?(?:loại|dạng|kiểu|hạng|bậc)\b")
NUMBERED_ITEM = re.compile(r"(?:^|[:;,]|\s)\s*(?:\+\s*)?(?:\d+\s*[-.)]|(?:một|hai|ba|bốn|năm|sáu) là\b)", re.I)
FORMAL_CONTRAST = re.compile(
    r"\b(?:không những|chẳng những|không chỉ|chẳng phải chỉ)\b.{0,150}\bmà\b"
    r"|\b(?:một là|một loại|một bên)\b.{0,150}\b(?:hai là|loại kia|bên kia)\b"
)
PRESENT_LIFE = r"(?:đời|kiếp) (?:này|nay|hiện tại)"
LATER_LIFE = r"(?:đời|kiếp) (?:sau|kế tiếp|tới)"
NEGATIVE_TERM = re.compile(r"\b(?:bất|không|chưa|chẳng|thiếu|chớ)\b")
QUOTED_OPENING = re.compile(
    r'\bmở (?:đầu )?bằng (?:cụm(?: từ)? |lời |câu )?[“"]([^”"]+)[”"]', re.IGNORECASE,
)
RECURRENCE = re.compile(r"\b(?:mỗi|hằng|hàng) (ngày|đêm|tuần|tháng|năm|bữa|buổi)\b")
INITIAL_DETAIL = re.compile(r"\bbắt đầu (?:từ|bằng|với) (.+)$", re.IGNORECASE)


def section_detail_request(cue):
    """Extract a detail that distinguishes otherwise similar records in one section."""
    if phrase := QUOTED_OPENING.search(cue):
        return "opening", normalized(phrase[1])
    if frequency := RECURRENCE.search(normalized(cue)):
        return "frequency", frequency[1]
    if focus := INITIAL_DETAIL.search(cue):
        return "initial_detail", focus[1]
    return None


def matches_section_detail(kind, detail, text):
    anchor = normalized(text)
    if kind == "opening":
        return bool(detail) and f"{anchor} ".startswith(f"{detail} ")
    if kind == "frequency":
        return any(match[1] == detail for match in RECURRENCE.finditer(anchor)) or bool(
            re.search(rf"\b{re.escape(detail)} nào (?:cũng|đều)\b", anchor)
        )
    return True


def requested_record_form(cue):
    key = normalized(cue)
    if SIGNATURE_CUE.search(key):
        return "signature"
    if VERSE_RECORD_CUE.search(key):
        return "verse"
    if LIST_START_CUE.search(key):
        return "list"
    if DEFINITION_CUE.search(key):
        return "definition"
    if re.match(r"^(?:lời|vế|câu|đoạn)(?: đáp)? phân biệt .+ với ", key):
        return "contrast"
    return None


def matches_record_form(form, cue, text, han, source_kind, earlier):
    """Check structure that must be present in the marked record itself."""
    anchor = normalized(text)
    if form == "signature":
        if "quê quán" in cue and not re.search(r"\b(?:quê|quán|đất|người|ở)\b", anchor):
            return False
        return bool(SIGNATURE_END.search(anchor))
    if form == "verse":
        if NEGATIVE_TERM.search(cue) and not NEGATIVE_TERM.search(anchor):
            return False
        if source_kind in {"verse", "layout_verse"}:
            return True
        # Some couplets run across the page boundary or are printed inline.
        return bool(
            4 <= len(han.strip("。！？；、 ")) <= 8 and len(anchor.split()) <= 18
            and VERSE_LEAD.search(earlier[-180:]) and not VERSE_LEAD.search(anchor)
        )
    if form == "list":
        return len(NUMBERED_ITEM.findall(text)) >= 2
    if form == "definition":
        if not NUMBERED_ITEM.search(text):
            return False
        if re.search(PRESENT_LIFE, cue) and re.search(LATER_LIFE, cue):
            return bool(re.search(rf"\b{PRESENT_LIFE}\b.{{0,90}}\b{LATER_LIFE}\b", anchor))
        return True
    return form == "contrast" and text.rstrip().endswith(SENTENCE_END) and bool(FORMAL_CONTRAST.search(anchor))


def section_record_gain(current, alternative, *, preceding):
    """Require an unsupported endpoint or evidence that leaked from the previous record."""
    direct, context, masked, form = alternative
    old_direct, old_context, old_masked, old_form = current
    if old_direct < 1.5 and old_context < 0:
        return min(direct - 2, direct - old_direct - 1.5, context - old_context,
                   context - masked - 0.75, form + 0.5)
    if preceding:
        return min(old_direct - 1.5, old_masked - old_context + 0.75, direct - old_direct - 1.5,
                   form - old_form - 1, context - 2, context - masked - 2)
    return 0


def preceding_in_paragraph(layout, start):
    """Return the printed text before the record in its own paragraph."""
    first = layout.line_at(start)
    line = layout.lines[first]
    if not line.paragraph:
        return ""
    while first:
        prior = layout.lines[first - 1]
        if (prior.page, prior.paragraph) != (line.page, line.paragraph):
            break
        first -= 1
    return layout.text[layout.starts[first]:start]


def has_requested_form(kind, text, preceding=""):
    """Distinguish a printed gloss or a reported opinion from the surrounding commentary."""
    if kind == "translation":
        return bool(GLOSS_PREFIX.match(text) or re.search(r"[“”\"(]\s*nghĩa là\s*:", text, re.IGNORECASE))
    return not VIEW_REJECTION.search(text) and bool(VIEW_ATTRIBUTION.search(normalized(f"{preceding} {text}")))


def narrated_outcome(cue, layout, dialogue_span, outcome_span):
    """Recognize when the next printed paragraph narrates the action just stated in dialogue."""
    if not NARRATED_EVENT_CUE.match(normalized(cue)):
        return False
    start, end = dialogue_span
    outcome_start, outcome_end = outcome_span
    outcome_line = layout.line_at(outcome_start)
    if end + 1 != outcome_start or layout.starts[outcome_line] != outcome_start:
        return False

    previous, following = layout.lines[outcome_line - 1:outcome_line + 1]
    if previous.page != following.page or not previous.paragraph or previous.paragraph == following.paragraph:
        return False
    first = outcome_line - 1
    while first:
        line = layout.lines[first - 1]
        if (line.page, line.paragraph) != (previous.page, previous.paragraph):
            break
        first -= 1
    if start < layout.starts[first] or not DIALOGUE_OPENING.match(layout.lines[first].text):
        return False

    outcome = layout.text[outcome_start:outcome_end]
    if not NARRATION_RESUMES.match(outcome):
        return False
    dialogue = layout.text[start:end].split()
    required = max(5, (2 * len(dialogue) + 2) // 3)
    return len(dialogue) >= required and dialogue[-required:] == outcome.split()[-required:]


def detail_request(cue, current):
    """Identify explicit evidence requirements that a related opening clause can omit."""
    cue_key, current_key = normalized(cue), normalized(current)
    if EXPLICIT_QUESTION_CUE.match(cue) and "?" not in current:
        return "question", EXPLICIT_QUESTION_CUE.sub("", cue).strip(), None
    if current_key in BARE_QUESTIONS and CAUSE_DETAIL.match(cue):
        return "explanation", CAUSE_DETAIL.sub("", cue), None
    if SPEAKER_DETAIL.match(cue) and not TURN_START.match(current):
        return "speaker", cue, None
    main = FOLLOW_UP_DETAIL.split(cue, maxsplit=1)
    for request, answer in DETAIL_SLOTS:
        if request.search(cue_key) and not answer.search(current_key):
            return "slot", main[0], answer
    if len(main) == 2:
        return "sequence", main[0], None
    if ADVICE_PURPOSE.match(cue):
        return "purpose", ADVICE_PURPOSE.sub("", cue), None
    if TRANSLATED_PASSAGE_CUE.match(cue_key):
        return "translation", cue, None
    if REPORTED_VIEW_CUE.match(cue_key):
        return "reported_view", cue, None
    return None


def detail_prompts(kind, cue, query, anchor, prefix):
    marked = f"Phần trước: {prefix}\nBản ghi: {anchor}"
    if kind == "explanation":
        return tuple((instruction, query, anchor) for instruction in (CLAUSE_INSTRUCTION, PROPOSITION_INSTRUCTION))
    if kind == "question":
        return ((PROPOSITION_INSTRUCTION, query, anchor), (DETAIL_CONTEXT_INSTRUCTION, cue, anchor))
    if kind == "purpose":
        return ((PROPOSITION_INSTRUCTION, query, marked), (DETAIL_RESPONSE_INSTRUCTION, cue, marked))
    if kind in DETAIL_FORMS:
        return ((PROPOSITION_INSTRUCTION, cue, anchor), (COMPLETE_DETAIL_INSTRUCTION, cue, anchor))
    return (
        (ENDPOINT_INSTRUCTION, query, anchor),
        (DETAIL_RESPONSE_INSTRUCTION, query, f"Earlier text: {prefix}\nMarked record: {anchor}"),
        (DETAIL_CONTEXT_INSTRUCTION, query, marked),
    )


def detail_gain(kind, current, alternative):
    """Compare role-compatible candidates without rewarding a question or topic match alone."""
    if kind == "explanation":
        return min(min(alternative) + 3, min(new - old for new, old in zip(alternative, current)) - 2)
    if kind == "question":
        return min(alternative[0] - 1, max(alternative[1], alternative[0] - 1) - 0.5)
    if kind == "purpose":
        return min(alternative[0] - 0.5, alternative[0] - current[0] - 2, alternative[1] - 1)
    if kind == "sequence":
        return min(alternative[0] - 1, alternative[0] - current[0] - 2, alternative[2] - 1)
    if kind in DETAIL_FORMS:
        return min(alternative[0], alternative[1], alternative[1] - current[1] - 0.5)
    return min(alternative[1] - 1, alternative[2] - 1, alternative[1] - current[1] + 1)


ADJACENT_CUE = re.compile(r"^(?:vế|lời rút ra|bài học)\b", re.IGNORECASE)
RESULT_OR_ADVICE_CUE = re.compile(r"^vế (?:(?:bản dịch )?(?:nêu|kể) (?:kết quả|quả báo|phước)|khuyên)\b")
RESULT_BACKGROUND = re.compile(r"\s+(?:của người|khi|sau khi|vì)\s+")
NEXT_POINT = re.compile(r"[,;]\s*(?:mở sang|chuyển sang|dẫn sang)\s+")
LESSON_LEAD = re.compile(r"^lời rút ra\b.*?,\s*")
MARKED_CLAUSE_INSTRUCTION = (
    "Kiểm tra chính phần được đánh dấu có nêu thông tin mà gợi ý yêu cầu hay không. "
    "Phân biệt vế nêu sự việc, kết quả, lời khuyên, câu điều kiện, lời giải thích và vế dẫn vào. "
    "Nếu thông tin nằm ở phần trước hoặc phần sau thì trả lời no. Chấp nhận lối nói cổ và cách diễn đạt lại."
)


def adjacent_request(cue):
    """Isolate the requested clause and detect when it should lead into the next clause."""
    if not ADJACENT_CUE.match(cue):
        return None
    parts = NEXT_POINT.split((endpoint_clue(cue) or (cue, ""))[0], maxsplit=1)
    focus = parts[0]
    if RESULT_OR_ADVICE_CUE.match(normalized(cue)):
        focus = RESULT_BACKGROUND.split(focus, maxsplit=1)[0]
    return LESSON_LEAD.sub("", focus), len(parts) == 2


def adjacent_prompts(focus, anchor, before, after):
    document = f"Phần trước: {before}\nBản ghi: {anchor}\nPhần sau: {after}"
    return (
        (ENDPOINT_INSTRUCTION, focus, anchor),
        (COMPLETE_DETAIL_INSTRUCTION, focus, anchor),
        (MARKED_CLAUSE_INSTRUCTION, focus, document),
    )


def adjacent_gain(current, alternative):
    """Require better standalone support plus corroboration from another evidence check."""
    current_direct, current_complete, current_marked = current
    direct, complete, marked = alternative
    return min(
        complete + 1,
        complete - current_complete - 1.5,
        max(direct - current_direct, marked - current_marked) - 1.5,
    )


SUSTAINED_OUTCOME_CUE = re.compile(r"\b(?:kết quả|hiệu quả|tác dụng) (?:lâu dài|bền lâu|kéo dài|về lâu dài)\b")
DIRECT_ADVICE_CUE = re.compile(r"^(?:lời|vế|câu|đoạn) khuyên\b")
LESSON_CUE = re.compile(r"^(?:lời rút ra|bài học)\b")
LESSON_TOPIC = re.compile(r"^(?:nhắc )?(?:phải )?(?:dè chừng|cẩn thận với|tránh|đề phòng)\s+")
PERSISTENT_TIME = re.compile(
    r"^(?:từ (?:đây|đó|bấy giờ|hôm ấy)|kể từ (?:đó|ngày ấy)|về sau|suốt đời)\b",
)
DIRECT_ADVICE = re.compile(r"^(?:(?:vậy )?(?:ta|chúng ta|người ta) )?(?:nên|phải(?! chi)|cần|hãy|chớ|đừng)\b")
CAUSAL_LEAD = re.compile(r"^(?:vì|bởi|sở dĩ)\b")
INFERENCE_LEAD = re.compile(
    r"^(?:do|từ|bởi) (?:đây|đó) (?:mà )?(?:(?:xem|xét|suy) (?:đây|đó)|(?:ta )?(?:thấy|biết)(?: rằng)?)\b",
)
ROLE_CONTENT_INSTRUCTION = (
    "Does the marked record reflect the Vietnamese clue? Use preceding words to identify the person, situation, "
    "or cause. Accept old Vietnamese and indirect paraphrases. For a lesson, distinguish the general lesson from "
    "an example. For advice, distinguish the action recommended from the reason for it."
)
SUSTAINED_OUTCOME_INSTRUCTION = (
    "Does the Vietnamese record state a continuing result or condition from that time onward? "
    "Answer no for a single occurrence, a condition, or a description of the action that led to the result."
)
DIRECT_ADVICE_INSTRUCTION = (
    "Does the passage recommend the action in the clue? A directive that one should or must act counts as advice. "
    "A causal explanation of why someone acts does not count as a recommendation. "
    "Accept different wording with the same meaning."
)
LESSON_TOPIC_INSTRUCTION = (
    "Does the Vietnamese sentence concern the kind of action, object or state in the query? Match meaning even "
    "if it names a general principle without explaining it. Accept literary and classical Vietnamese wording."
)


def explicit_role_request(cue):
    """Identify cues whose requested discourse role can be verified in the printed prose."""
    key = normalized(cue)
    if SUSTAINED_OUTCOME_CUE.search(key):
        return "outcome", "kết quả duy trì về sau"
    if DIRECT_ADVICE_CUE.match(key):
        return "advice", (adjacent_request(cue) or (cue, False))[0]
    if LESSON_CUE.match(key):
        return "lesson", LESSON_TOPIC.sub("", LESSON_LEAD.sub("", cue))
    return None


def should_verify_role(kind, text, before):
    """Revisit an action, explanation, or narrative detail that lacks the requested role."""
    if kind == "outcome":
        return text.rstrip().endswith(",") and not PERSISTENT_TIME.match(normalized(text))
    if kind == "advice":
        return bool(CAUSAL_LEAD.match(normalized(text)))
    return not fulfills_explicit_role(kind, text, before)


def fulfills_explicit_role(kind, text, before):
    key = normalized(text)
    if kind == "outcome":
        return bool(PERSISTENT_TIME.match(key))
    if kind == "advice":
        return bool(DIRECT_ADVICE.match(key))
    if marker := INFERENCE_LEAD.match(key):
        return len(key[marker.end():].split()) >= 3
    return before.rstrip().endswith((",", ":")) and bool(INFERENCE_LEAD.fullmatch(normalized(before)))


def explicit_role_prompts(kind, cue, focus, anchor, before):
    if kind == "lesson":
        return ((LESSON_TOPIC_INSTRUCTION, focus, anchor),)
    document = f"Phần trước: {before[-400:]}\nBản ghi: {anchor}"
    instruction = SUSTAINED_OUTCOME_INSTRUCTION if kind == "outcome" else DIRECT_ADVICE_INSTRUCTION
    return ((instruction, focus, document), (ROLE_CONTENT_INSTRUCTION, cue, document))


def explicit_role_gain(kind, current, alternative):
    if kind == "lesson":
        return min(alternative[0] + 3, alternative[0] - current[0] - 2)
    return min(alternative)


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
