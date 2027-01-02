"""Transfer the CV18 citation QA executor to the Vietnamese Long Thư edition."""

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from itertools import chain, islice
from pathlib import Path

from cv18_experiment import graph_choice, prediction, qwen_choices, work_attribution
from cv18_qa import normalized
from cv18_shortcuts import corpus_rows, lexical_choice, lexical_similarities
from long_thu_evidence import (
    CLAUSE_INSTRUCTION, COMPLETE_DETAIL_INSTRUCTION, DETAIL_FORMS, adjacent_gain, adjacent_prompts, adjacent_request,
    anchor_checks, clause_document, clue_clauses, contrast_checks, contrast_gain,
    detail_gain, detail_prompts, detail_request, discourse_checks, discourse_gain,
    endpoint_clue, endpoint_gain, endpoint_prompts, evidence_views, explicit_role_gain, explicit_role_prompts,
    explicit_role_request, fulfills_explicit_role, has_requested_form, narrated_outcome, should_verify_role, TURN_START,
    ordered_details, ordered_evidence_checks, prefer_aligned_verse, verify_anchor, verify_clauses, verify_ordered_page,
    PRECEDING_INSTRUCTIONS, PROPOSITION_INSTRUCTION, SENTENCE_END, SPEECH_INSTRUCTION,
    comparison_prompts, explanation_prompts, matches_record_form, preceding_comparison, preceding_documents,
    preceding_gain, preceding_in_paragraph, requested_record_form,
    matches_section_detail, proposition_check, proposition_gain, section_detail_request,
    section_record_gain, speech_context, speech_gain, speech_role,
    MARKED_RECORD_RETRIEVAL_INSTRUCTION, RECORD_FORM_INSTRUCTION, RECORD_RETRIEVAL_INSTRUCTION,
)
from long_thu_layout import LAYOUT_KINDS, LAYOUT_MODE, index_layout_sources, matches_annotated_source
from long_thu_sources import (
    ATTRIBUTION_MODES, INTRODUCTIONS, NARRATIVE_START, SCOPED_MODES, extract_sources, paragraph_location,
    read_page_texts,
)
from pq_experiment import MODEL, MODEL_REVISION, score_compatibility


BOOK = "Long Thư Tịnh Độ Văn"
PDF = "mo_rong/LongThuTinhDo (txt Việt).pdf"
PDF_SHA256 = "f5b2c44ba8a269fe175edf855857330b9b3d78932b204ae6ee7a02d079a05005"
DEVELOPMENT = Path("data/long-thu-transfer.tsv")
TEST = Path("data/long-thu-test.tsv")
TEST_LOCK = Path("data/long-thu-test-lock.json")
ATTRIBUTION_LOCK = Path("data/long-thu-attribution-lock.json")
LAYOUT_VERIFIED_METHOD = "joint_context_qwen_layout_anchor_verified"
LAYOUT_PAGE_METHOD = "joint_context_qwen_layout_page_verified"
LAYOUT_CONTRAST_METHOD = "joint_context_qwen_layout_contrast_verified"
LAYOUT_RECOVERY_METHOD = "joint_context_qwen_layout_role_recovery"
LAYOUT_PRECEDING_METHOD = "joint_context_qwen_layout_preceding_verified"
LAYOUT_PROPOSITION_METHOD = "joint_context_qwen_layout_proposition_verified"
LAYOUT_CANDIDATE_METHOD = "joint_context_qwen_layout_candidate_recovery"
LAYOUT_DISCOURSE_METHOD = "joint_context_qwen_layout_discourse_verified"
LAYOUT_ENDPOINT_METHOD = "joint_context_qwen_layout_endpoint_verified"
LAYOUT_DETAIL_METHOD = "joint_context_qwen_layout_detail_verified"
LAYOUT_ADJACENT_METHOD = "joint_context_qwen_layout_adjacent_verified"
LAYOUT_EXPLICIT_ROLE_METHOD = "joint_context_qwen_layout_explicit_role_verified"
LAYOUT_SECTION_METHOD = "joint_context_qwen_layout_section_verified"
LAYOUT_SECTION_RECORD_METHOD = "joint_context_qwen_layout_section_record_verified"
LAYOUT_SECTION_CUE_METHOD = "joint_context_qwen_layout_section_cue_verified"
INTENT_GRAPH_METHOD = "intent_graph_linked"
SECTION_EVIDENCE_INSTRUCTION = (
    "Given a Vietnamese paraphrase, retrieve the original passage that directly supports it. "
    "The passage may use older spellings, classical Buddhist terms, or Sino-Vietnamese equivalents of modern words."
)
CHECKPOINT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors")
ORIGINAL_QUESTION_STEM = (
    "Hai đoạn dưới đây trong Long Thư Tịnh Độ Văn dẫn hai kinh khác nhau. "
    "Đoạn nào dẫn cùng kinh với đoạn chủ đề? Ghi số trang PDF của đoạn đó."
)
FOCUSED_PASSAGES = {
    "credited_passage", "continued_passage", "formula_anaphor", "composition_part", "quote_gloss",
    "afterword", "self_reference", "book_reference", "verse",
    *LAYOUT_KINDS,
}
REFERENCE_PASSAGES = {"reference", "internal_reference", "story_opening", "formula_reference"}
REFERENCE_PARAGRAPH_INSTRUCTION = (
    "Một bạn đọc diễn đạt lại nội dung bằng tiếng Việt hiện đại. "
    "Hãy tìm đoạn văn gốc trong sách cổ mà bạn đó đang diễn giải. "
    "Ưu tiên đúng nội dung nhận xét cụ thể, kể cả khi đoạn gốc dùng từ cổ hoặc diễn đạt gián tiếp."
)
OPENING_CUE = re.compile(
    r"\b(?:mở đầu|phần đầu (?:của )?(?:câu chuyện|lời kể|đoạn trích)"
    r"|(?:câu chuyện|lời kể|đoạn trích) (?:bắt đầu|khởi đầu))\b"
)
CITATION_NAMES = {
    "Đại A Di Đà": ("Đại Di Đà Kinh", "Kinh Đại A Di Đà"),
    "A Di Đà": ("Kinh A Di Đà", "A Di Đà Kinh"),
    "Lăng Nghiêm": ("Kinh Lăng Nghiêm", "Lăng Nghiêm"),
    "Hoa Nghiêm": ("Kinh Hoa Nghiêm", "Hoa Nghiêm Kinh"),
    "Thập Lục Quán": ("Kinh Thập Lục Quán", "Thập Lục Quán Kinh"),
}
ALIASES = {normalized(alias): title for title, aliases in CITATION_NAMES.items() for alias in aliases}
CITATION = re.compile(
    r"\b(" + "|".join(map(re.escape, sorted(ALIASES, key=len, reverse=True)))
    + r")(?: có| lại| đức phật| phật){0,3} (?:nói|dạy|chép)\b"
)


def adapted_attribution(record):
    titles = {ALIASES[match[1]] for match in CITATION.finditer(normalized(record["viet"]))}
    return next(iter(titles)) if len(titles) == 1 else None


def read_annotations(annotations):
    with annotations.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for row in rows:
        row["page"] = int(row["page"])
        row["excerpt_record"] = row.get("excerpt_record") or row["record"]
    return rows


def validate_test_split(reviewed):
    development = read_annotations(DEVELOPMENT)
    for field in ("page", "checked_excerpt", "cue"):
        test_values = {normalized(row[field]) if field != "page" else row[field] for row in reviewed}
        dev_values = {normalized(row[field]) if field != "page" else row[field] for row in development}
        if test_values & dev_values or (field != "page" and len(test_values) != len(reviewed)):
            raise ValueError(f"Test {field} overlaps with development or repeats where uniqueness is required.")
    test_records = {row[field] for row in reviewed for field in ("record", "excerpt_record")}
    dev_records = {row[field] for row in development for field in ("record", "excerpt_record")}
    if test_records & dev_records or len({row["record"] for row in reviewed}) != len(reviewed):
        raise ValueError("Test citation and excerpt records overlap with development or repeat across annotations.")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test_inputs(corpus, pdf):
    files = (
        DEVELOPMENT, TEST, Path("scripts/long_thu_transfer.py"), Path("uv.lock"),
        Path("scripts/cv18_qa.py"), Path("scripts/cv18_shortcuts.py"),
        Path("scripts/cv18_experiment.py"), Path("scripts/pq_experiment.py"), Path("scripts/long_thu_sources.py"),
        Path("scripts/long_thu_layout.py"),
        Path("scripts/long_thu_evidence.py"),
    )
    return {
        "corpus_sha256": sha256(corpus), "pdf_sha256": sha256(pdf), "model_revision": MODEL_REVISION,
        "files": {str(file): sha256(file) for file in files},
    }


def validate_test_lock(args):
    lock = json.loads(TEST_LOCK.read_text(encoding="utf-8"))
    revision = json.loads(ATTRIBUTION_LOCK.read_text(encoding="utf-8"))
    expected = {**lock["inputs"], "files": {**lock["inputs"]["files"], **revision["files"]}}
    if test_inputs(args.corpus, args.pdf) != expected:
        raise ValueError("Long Thư test inputs differ from the frozen evaluation protocol.")
    if args.attribution != "legacy" and sha256(args.page_text) != revision["page_text_sha256"]:
        raise ValueError("The Vietnamese page-text layer differs from the evaluation revision.")
    if args.llm and args.checkpoint != MODEL:
        checkpoint = Path(args.checkpoint)
        if {name: sha256(checkpoint / name) for name in CHECKPOINT_FILES} != lock["checkpoint_files"]:
            raise ValueError("The checkpoint differs from the frozen Qwen snapshot.")


def natural_question_stem(first, second):
    """Phrase the question for both choices so the wording stays fixed within a pair."""
    forms = {first.get("form"), second.get("form")}
    if forms <= {"verse_credit", "verse_translation"}:
        match = "thuộc cùng bài kệ"
    elif forms <= {"section", "section_continuation"}:
        match = "nằm trong cùng mục"
    elif forms == {"reported_story"}:
        match = "thuộc cùng câu chuyện"
    else:
        match = "có cùng nguồn"
    return (
        f"Mỗi gợi ý dưới đây mô tả một đoạn trong sách. Đoạn nào {match} với đoạn đã cho? "
        "Cho biết số trang PDF của đoạn đó."
    )


def load_reviewed(annotations, pdf, records, split="dev", *, question_wording="original"):
    if sha256(pdf) != PDF_SHA256:
        raise ValueError("The Long Thư PDF differs from the visually reviewed edition.")
    reviewed = read_annotations(annotations)
    if split == "test":
        validate_test_split(reviewed)
    pairs = defaultdict(list)
    works = defaultdict(list)
    record_index = {record: index for index, record in enumerate(records)}
    for row in reviewed:
        for field, record_id in (("printed_citation", row["record"]), ("checked_excerpt", row["excerpt_record"])):
            record = records[record_id]
            if record["extra"]["viet_file"] != PDF or row["page"] not in record["extra"]["viet_pdf_pages"]:
                raise ValueError(f"Vietnamese-edition evidence mismatch: {record_id}")
            if not normalized(row[field]) or normalized(row[field]) not in normalized(record["viet"]):
                raise ValueError(f"Reviewed {field} differs from corpus: {record_id}")
        if abs(record_index[row["excerpt_record"]] - record_index[row["record"]]) > 2:
            raise ValueError(f"Evidence must be within two records of the citation: {row['record']}")
        works[row["work"]].append(row)
        pairs[row["pair"]].append(row)

    previous = {}
    for rows in works.values():
        if len(rows) < 2:
            raise ValueError("Each work needs a second verified citation.")
        for source, target in zip(rows, rows[1:] + rows[:1], strict=True):
            previous[target["record"]] = source
    questions = []
    generator = random.Random(73)
    prefix = "long-thu-test" if split == "test" else "long-thu"
    for pair, rows in pairs.items():
        if len(rows) != 2:
            raise ValueError(f"Each contrastive pair needs exactly two passages: {pair}")
        first, second = generator.sample(rows, k=2)
        if first["work"] == second["work"] or first["page"] == second["page"]:
            raise ValueError(f"Matched choices must cite different works and use different pages: {pair}")
        choices = [
            {"label": label, "text": row["cue"], "record": row["record"]}
            for label, row in zip("AB", (first, second), strict=True)
        ]
        stem = natural_question_stem(first, second) if question_wording == "natural" else ORIGINAL_QUESTION_STEM
        text = stem + "\n" + "\n".join(f"{choice['label']}. {choice['text']}" for choice in choices)
        for choice, row in zip(choices, (first, second), strict=True):
            source = previous[row["record"]]
            topic, work, target = source["record"], f"work:{row['work']}", row["record"]
            questions.append({
                "id": f"{prefix}-{pair}-{choice['label']}",
                "topic": topic, "question": text, "question_stem": stem, "choices": choices,
                "answer": row["page"], "correct_choice": choice["label"],
                "path": (
                    (topic, "attributes_to_work", work), (work, "quoted_in_passage", target),
                    (target, "on_pdf_page", f"{PDF}#page={row['page']}"),
                ),
                "pdf_evidence": [
                    {**item, "file": PDF, "method": "visual_review_of_pinned_pdf"}
                    for item in (source, first, second)
                ],
            })
    return questions


def build_graph(rows, extractor, reviewed_pages=None):
    graph = defaultdict(set)
    labels = {}
    locators = {}
    attributions = {}
    for row in rows:
        pages = row["extra"].get("viet_pdf_pages", [])
        record = row["id"]
        if reviewed_pages and record in reviewed_pages:
            pages = [reviewed_pages[record]]
        if row["extra"].get("viet_file") != PDF or len(pages) != 1:
            continue
        page, = pages
        page_id = f"{PDF}#page={page}"
        labels[page_id] = page
        evidence = [{"record": record, "file": PDF, "pdf_pages": pages}]
        triples = [(record, "on_pdf_page", page_id)]
        if title := extractor(row):
            attributions[record] = title
            work = f"work:{title}"
            triples.extend(((record, "attributes_to_work", work), (work, "quoted_in_passage", record)))
        for head, relation, tail in triples:
            graph[head, relation].add(tail)
            locators[head, relation, tail] = evidence
    return graph, labels, locators, attributions


def build_source_graph(rows, sources):
    graph, labels, locators, titles = build_graph(
        rows, lambda row: sources[row["id"]][0].work if row["id"] in sources else None,
        {record: page for record, (_, page) in sources.items()},
    )
    for record, (citation, _) in sources.items():
        work = f"work:{citation.work}"
        for edge in ((record, "attributes_to_work", work), (work, "quoted_in_passage", record)):
            evidence = locators[edge][0]
            evidence["printed_citation"] = citation.marker
            if citation.kind != "quote":
                evidence["citation_kind"] = citation.kind
            if citation.antecedent:
                evidence["antecedent_record"] = citation.antecedent
            if citation.antecedent_page is not None:
                evidence["antecedent_pdf_pages"] = [citation.antecedent_page]
            if citation.credit_record:
                evidence["credit_record"] = citation.credit_record
                evidence["credit_pdf_pages"] = [citation.credit_page]
            if citation.heading_page is not None:
                evidence["heading_pdf_page"] = citation.heading_page
    return graph, labels, locators, titles


def passage_windows(rows, titles, sources=None):
    """Index the cited record with up to two neighbors on each side."""
    windows = []
    for index, row in enumerate(rows):
        if row["id"] not in titles:
            continue
        section = row["extra"].get("section_viet")
        pages = row["extra"]["viet_pdf_pages"]
        citation, page = sources[row["id"]] if sources is not None else (None, None)
        if citation and citation.kind == "trailing_credit" and not normalized(row["viet"][:citation.start]):
            # The source-only note belongs in the graph, while retrieval ranks the credited text.
            continue
        neighbors = []
        for direction in (-1, 1):
            side = []
            for distance in (1, 2):
                offset = index + direction * distance
                if not 0 <= offset < len(rows):
                    break
                neighbor = rows[offset]
                neighbor_pages = neighbor["extra"].get("viet_pdf_pages", [])
                same_page = page in neighbor_pages if citation else neighbor_pages == pages
                if not same_page or neighbor["extra"].get("section_viet") != section:
                    break
                if citation and citation.credit_record:
                    nearby = sources.get(neighbor["id"])
                    if not nearby or nearby[0].credit_record != citation.credit_record or nearby[0].retrospective:
                        break
                elif citation and citation.kind in LAYOUT_KINDS:
                    nearby = sources.get(neighbor["id"])
                    if not nearby or nearby[0].work != citation.work:
                        break
                elif neighbor["id"] in titles:
                    if citation and direction == 1:
                        next_citation, _ = sources[neighbor["id"]]
                        if next_citation.kind == "continued_passage" and next_citation.antecedent == row["id"]:
                            side.append(neighbor["viet"])
                            continue
                        if next_citation.kind not in REFERENCE_PASSAGES:
                            prefix = unicodedata.normalize("NFC", neighbor["viet"])[:next_citation.start]
                            if prefix.strip():
                                side.append(prefix.strip())
                    break
                side.append(neighbor["viet"])
            neighbors.append(side)
        before, after = neighbors
        anchor = row["viet"]
        if citation:
            anchor = unicodedata.normalize("NFC", anchor)
            if citation.kind in REFERENCE_PASSAGES:
                quoted = [anchor, *after]
            elif citation.kind == "credited_passage":
                continuation = after[:1] if anchor.rstrip().endswith((",", ":")) else []
                quoted = [anchor, *continuation]
            elif citation.kind in FOCUSED_PASSAGES:
                quoted = [citation.preceding_text, anchor] if citation.preceding_text else [anchor]
            elif citation.retrospective:
                quoted = [*reversed(before), anchor[:citation.start]]
                if citation.credit_record:
                    anchor = anchor[:citation.end]
            else:
                quoted = [normalized(anchor[citation.end:]), *after]
            if len(pages) > 1 and citation.kind not in REFERENCE_PASSAGES | FOCUSED_PASSAGES:
                anchor = anchor[citation.start:]
        else:
            normalized_anchor = normalized(anchor)
            marker = CITATION.search(normalized_anchor)
            quoted = [normalized_anchor[marker.end():].strip().removeprefix("rằng "), *after]
        context = [*reversed(before), anchor, *after]
        if citation and citation.kind in FOCUSED_PASSAGES - LAYOUT_KINDS:
            context = quoted
        windows.append({**row, "viet": " ".join(context), "citation_text": " ".join(quoted).strip()})
    return windows


def qwen_passage_scores(windows, cues, checkpoint, instruction, field, label=""):
    prefix = f"{label}: " if label else ""
    examples = ((instruction, cue, prefix + row[field]) for cue in cues for row in windows)
    scores = iter(score_compatibility(examples, checkpoint, 32))
    records = [row["id"] for row in windows]
    return {cue: dict(zip(records, islice(scores, len(records)), strict=True)) for cue in cues}


def contextual_scores(windows, cues, checkpoint):
    records = [row["id"] for row in windows]
    similarities = lexical_similarities(windows, cues)
    lexical = {
        cue: dict(zip(records, scores, strict=True))
        for cue, scores in zip(cues, similarities, strict=True)
    }
    if checkpoint is None:
        return lexical, None, {}, {}

    instruction = (
        "Xác định đoạn trích trong sách có diễn đạt cùng nội dung với gợi ý tiếng Việt hay không. "
        "Chú ý chi tiết chủ đề, nhân vật và hành động. Dùng phần văn bản lân cận để hiểu câu trích."
    )
    context_support = qwen_passage_scores(windows, cues, checkpoint, instruction, "viet", "Câu trích")
    focus_instruction = (
        "Gợi ý mô tả lời dẫn từ một kinh. Xác định nội dung lời dẫn có khớp với gợi ý không. "
        "Đối chiếu nhân vật, hành động, hình ảnh so sánh và quan hệ giữa chúng."
    )
    citation_support = qwen_passage_scores(windows, cues, checkpoint, focus_instruction, "citation_text", "Lời dẫn")
    combined = {}
    for cue in cues:
        lexical_order = sorted(records, key=lexical[cue].get, reverse=True)
        semantic_order = sorted(records, key=context_support[cue].get, reverse=True)
        # Fuse ranks instead of adding scores on incompatible scales.
        reciprocal_rank = {record: 1 / (10 + rank) for rank, record in enumerate(lexical_order, 1)}
        combined[cue] = {
            record: reciprocal_rank[record] + 1 / (10 + rank)
            for rank, record in enumerate(semantic_order, 1)
        }
    return lexical, combined, context_support, citation_support


def layout_rerank(windows, questions, lexical, anchor_lexical, records, titles, views, checkpoint):
    """Rank source candidates in context, then score the text of their evidence records."""
    topic_works = defaultdict(set)
    by_work = defaultdict(list)
    texts = {}
    for row in windows:
        record = row["id"]
        by_work[titles[record]].append(record)
        texts[record] = (
            f"Đoạn cần đối chiếu: {row['citation_text']}\n"
            f"Nguồn: {titles[record]}\nNgữ cảnh: {row['viet']}"
        )
    for question in questions:
        if work := titles.get(question["topic"]):
            for choice in question["choices"]:
                topic_works[choice["text"]].add(work)

    candidates = {}
    for cue, scores in lexical.items():
        ranked = sorted(scores, key=scores.get, reverse=True)[:16]
        exact_scores = anchor_lexical[cue]
        for work in sorted(topic_works[cue]):
            ranked.extend(sorted(by_work[work], key=scores.get, reverse=True)[:10])
        source_pool = list(dict.fromkeys(ranked))
        ranked.extend(sorted(exact_scores, key=exact_scores.get, reverse=True)[:12])
        for work in sorted(topic_works[cue]):
            ranked.extend(sorted(by_work[work], key=exact_scores.get, reverse=True)[:8])
        evidence_pool = list(dict.fromkeys(ranked))
        # Keep the source-ranking pool distinct from the exact-evidence pool.
        candidates[cue] = source_pool, evidence_pool
    instruction = (
        "Tìm đoạn trong sách diễn đạt đúng gợi ý tiếng Việt. "
        "Đoạn cần đối chiếu phải chứa ý chính của gợi ý. "
        "Dùng nguồn và ngữ cảnh để làm rõ chủ thể, từ cổ hoặc quan hệ giữa các câu."
    )
    exact_instruction = (
        "Xác định đoạn văn gốc có trực tiếp chứa ý chính hoặc chi tiết của gợi ý tiếng Việt hay không. "
        "Đối chiếu hành động, đối tượng và kết quả; chấp nhận cách diễn đạt cổ hoặc gián tiếp."
    )
    evidence_instruction = (
        "Chọn bản ghi trực tiếp chứng minh ý chính trong gợi ý. "
        "Đối chiếu hành động, chủ thể và kết quả. "
        "Dùng phần tiếp của câu và bản dịch in kèm để hiểu đoạn gốc."
    )
    continuation_instruction = (
        "Kiểm tra xem chính bản ghi có nêu sự việc hoặc nhận xét chính trong gợi ý hay không. "
        "Phần nối chỉ làm rõ hành động hoặc đối tượng đã nêu trong bản ghi."
    )
    grounded_documents = {}
    for record in texts:
        view = views[record]
        if view.reference_paragraph:
            grounded_documents[record] = (REFERENCE_PARAGRAPH_INSTRUCTION, view.reference_paragraph)
            continue
        evidence = f"{view.role or 'Đoạn bằng chứng'}: {view.text}"
        if view.gloss:
            evidence += "\nBản dịch của vế này: " + " ".join(view.gloss)
        if view.continuation:
            evidence += "\nPhần nối của câu: " + " ".join(text for _, text in view.continuation)
        grounded_documents[record] = (
            continuation_instruction if view.continuation else evidence_instruction, evidence,
        )
    examples = (
        (prompt, cue, doc)
        for cue, (pool, evidence_pool) in candidates.items()
        for prompt, documents in (
            (instruction, (texts[record] for record in pool)),
            (exact_instruction, (records[record]["viet"] for record in evidence_pool)),
        )
        for doc in documents
    )
    grounded_examples = (
        (grounded_documents[record][0], cue, grounded_documents[record][1])
        for cue, (_, pool) in candidates.items() for record in pool
    )
    scores = iter(score_compatibility(chain(examples, grounded_examples), checkpoint, 32))
    reranked, evidence_ranks, grounded_support = {}, {}, {}
    for cue, (pool, evidence_pool) in candidates.items():
        support = dict(zip(pool, islice(scores, len(pool)), strict=True))
        exact_support = dict(zip(evidence_pool, islice(scores, len(evidence_pool)), strict=True))
        reranked[cue] = fuse_passage_ranks(pool, lexical[cue], support)
        evidence_ranks[cue] = fuse_passage_ranks(evidence_pool, anchor_lexical[cue], exact_support)
    for cue, (_, pool) in candidates.items():
        grounded_support[cue] = dict(zip(pool, islice(scores, len(pool)), strict=True))
    return reranked, evidence_ranks, grounded_support


def fuse_passage_ranks(pool, lexical, support):
    lexical_order = sorted(pool, key=lexical.get, reverse=True)
    semantic_order = sorted(pool, key=support.get, reverse=True)
    lexical_term = {record: 1 / (10 + rank) for rank, record in enumerate(lexical_order, 1)}
    return {
        record: lexical_term[record] + 2 / (10 + rank)
        for rank, record in enumerate(semantic_order, 1)
    }


def localize_layout_evidence(linked, sources, evidence_ranks):
    """Refine the evidence record within the source and page selected in context."""
    choices, ranked = [], {}
    for choice in linked["choices"]:
        citation, page = sources[choice["record"]]
        ranks = evidence_ranks[choice["text"]]
        candidates = sorted(
            (
                item for item in ranks if item != linked["topic"]
                and sources[item][0].work == citation.work and sources[item][1] == page
            ),
            key=ranks.get, reverse=True,
        )
        ranked[choice["label"]] = candidates[:5]
        choices.append({**choice, "record": candidates[0]})
    return ranked, {**linked, "choices": choices}


def ground_layout_evidence(linked, sources, views, anchor_ranks, support):
    """Verify candidate text and revise its page when another page has stronger evidence."""
    choices, ranked = [], {}
    for choice in linked["choices"]:
        selected = choice["record"]
        citation, page = sources[selected]
        cue = choice["text"]
        scores = support[cue]
        candidates = sorted(
            (
                item for item in scores if item != linked["topic"] and sources[item][0].work == citation.work
            ),
            key=scores.get, reverse=True,
        )
        page_winner = next(item for item in candidates if sources[item][1] == page)
        best = candidates[0]
        if sources[best][1] == page or scores[best] < max(0, scores[page_winner]) + 2:
            best = page_winner if scores[page_winner] >= scores[selected] + 0.5 else selected
        shared_evidence = (
            any(record == selected for record, _ in views[best].continuation)
            or any(record == best for record, _ in views[selected].continuation)
        )
        if shared_evidence and anchor_ranks[cue][best] <= anchor_ranks[cue][selected]:
            best = selected
        ranked[choice["label"]] = [best, *(item for item in candidates if item != best)][:5]
        choices.append({**choice, "record": best})
    return ranked, {**linked, "choices": choices}


def evaluate_layout_verification(
    traces, views, sources, graph, labels, records, locators, rows, page_texts, checkpoint, evidence_ranks, lexical,
):
    """Check clause coverage, refine the record, and resolve selected cross-page evidence."""
    grounded = "joint_context_qwen_layout_grounded"
    clauses = "joint_context_qwen_layout_clauses"
    compound, anchor_pairs, ordered_pairs, shortlists = {}, {}, {}, []
    for row in traces:
        shortlist = {}
        shortlists.append(shortlist)
        if grounded not in row["linked_records"]:
            continue
        for choice in row["choices"]:
            cue, label = choice["text"], choice["label"]
            selected = row["linked_records"][grounded][label]
            citation, page = sources[selected]
            candidates = row["retrieved"][grounded][label]
            same_page = [
                item for item in candidates
                if sources[item][0].work == citation.work and sources[item][1] == page
            ]
            shortlist[label] = same_page
            if len(same_page) > 1:
                anchor_pairs.update(dict.fromkeys((cue, item) for item in same_page))
            if parts := clue_clauses(cue):
                compound.update({(cue, record): parts for record in candidates})
                if (details := ordered_details(parts)) and any(abs(sources[item][1] - page) == 1 for item in candidates):
                    ordered_pairs.update({
                        (cue, item): details for item in candidates
                        if not views[item].role and not views[item].reference_paragraph
                    })

    def prompts(include_continuation):
        for (_, record), parts in compound.items():
            if include_continuation or views[record].continuation:
                document = clause_document(views[record], include_continuation=include_continuation)
                yield from ((CLAUSE_INSTRUCTION, part, document) for part in parts)

    anchors = {record for _, record in anchor_pairs}
    checks = {
        row["id"]: anchor_checks(
            views[row["id"]], row, rows[max(0, index - 4):index], sources, page_texts,
        )
        for index, row in enumerate(rows) if row["id"] in anchors
    }
    anchor_prompts = (
        (instruction, cue, document)
        for cue, record in anchor_pairs for instruction, document in checks[record]
    )
    ordered_ids = {record for _, record in ordered_pairs}
    ordered_checks = {
        row["id"]: ordered_evidence_checks(
            views[row["id"]], row["id"], rows[max(0, index - 9):index], sources,
        )
        for index, row in enumerate(rows) if row["id"] in ordered_ids
    }

    def ordered_prompts():
        for (cue, record), details in ordered_pairs.items():
            yield from ((instruction, cue, document) for instruction, document in ordered_checks[record])
            yield from ((CLAUSE_INSTRUCTION, detail, views[record].text) for detail in details)

    support, clause_anchors, anchor_scores = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    ordered_scores = defaultdict(dict)
    if compound or anchor_pairs:
        examples = chain(prompts(True), prompts(False), anchor_prompts, ordered_prompts())
        logits = iter(score_compatibility(examples, checkpoint, 32))
        for (cue, record), parts in compound.items():
            support[cue][record] = tuple(islice(logits, len(parts)))
        for (cue, record), parts in compound.items():
            if views[record].continuation:
                clause_anchors[cue][record] = tuple(islice(logits, len(parts)))
        for cue, record in anchor_pairs:
            anchor_scores[cue][record] = tuple(islice(logits, len(checks[record])))
        for (cue, record), details in ordered_pairs.items():
            ordered_scores[cue][record] = tuple(islice(logits, len(ordered_checks[record]) + len(details)))
    for row, shortlist in zip(traces, shortlists, strict=True):
        for method in (clauses, LAYOUT_VERIFIED_METHOD, LAYOUT_PAGE_METHOD):
            row["methods"][method] = row["methods"][grounded]
            row["retrieved"][method] = row["retrieved"][grounded]
        if grounded not in row["linked_records"]:
            continue
        choices = [
            {**choice, "record": row["linked_records"][grounded][choice["label"]]}
            for choice in row["choices"]
        ]
        revised = verify_clauses(choices, shortlist, support, clause_anchors, views, sources)
        save_layout_revision(row, grounded, clauses, choices, revised, graph, labels, records, locators, sources)
        verified = []
        for item in revised:
            selected = item["record"]
            candidates = [selected, *(other for other in shortlist[item["label"]] if other != selected)]
            verified.append({**item, "record": verify_anchor(candidates, anchor_scores.get(item["text"], {}))})
        save_layout_revision(
            row, clauses, LAYOUT_VERIFIED_METHOD, revised, verified, graph, labels, records, locators, sources,
        )
        pages_verified = []
        for item in verified:
            cue, selected = item["text"], item["record"]
            candidates = row["retrieved"][LAYOUT_VERIFIED_METHOD][item["label"]]
            record = prefer_aligned_verse(cue, selected, candidates, views, sources)
            record = verify_ordered_page(record, candidates, ordered_scores.get(cue, {}), sources)
            pages_verified.append({**item, "record": record})
        save_layout_revision(
            row, LAYOUT_VERIFIED_METHOD, LAYOUT_PAGE_METHOD, verified, pages_verified,
            graph, labels, records, locators, sources,
        )

    contrast_prompts = {}
    for row in traces:
        for item in row["choices"]:
            cue, label = item["text"], item["label"]
            selected = row["linked_records"].get(LAYOUT_PAGE_METHOD, {}).get(label)
            if selected is None:
                continue
            source, page = sources[selected]
            for candidate in row["retrieved"][LAYOUT_PAGE_METHOD][label]:
                other, other_page = sources[candidate]
                if candidate == selected or (other.work, other_page) != (source.work, page):
                    continue
                key = cue, selected, candidate
                if key not in contrast_prompts:
                    contrast_prompts[key] = contrast_checks(cue, views[selected], views[candidate])
    gains = defaultdict(dict)
    if any(contrast_prompts.values()):
        logits = iter(score_compatibility(chain.from_iterable(contrast_prompts.values()), checkpoint, 32))
        for (cue, selected, candidate), checks in contrast_prompts.items():
            if checks:
                gains[cue, selected][candidate] = contrast_gain(cue, list(islice(logits, len(checks))))
    for row in traces:
        row["methods"][LAYOUT_CONTRAST_METHOD] = row["methods"][LAYOUT_PAGE_METHOD]
        row["retrieved"][LAYOUT_CONTRAST_METHOD] = row["retrieved"][LAYOUT_PAGE_METHOD]
        if LAYOUT_PAGE_METHOD not in row["linked_records"]:
            continue
        choices = [
            {**item, "record": row["linked_records"][LAYOUT_PAGE_METHOD][item["label"]]} for item in row["choices"]
        ]
        revised = []
        for item in choices:
            selected = item["record"]
            preferences = gains[item["text"], selected]
            candidate = max(preferences, key=preferences.get, default=selected)
            revised.append({**item, "record": candidate if preferences.get(candidate, 0) > 0 else selected})
        save_layout_revision(
            row, LAYOUT_PAGE_METHOD, LAYOUT_CONTRAST_METHOD, choices, revised,
            graph, labels, records, locators, sources,
        )

    evaluate_role_recovery(traces, rows, sources, views, evidence_ranks, graph, labels, records, locators, checkpoint)
    evaluate_preceding_verification(traces, rows, sources, views, graph, labels, records, locators, checkpoint)
    evaluate_propositions(traces, rows, sources, views, lexical, graph, labels, records, locators, checkpoint)


def evaluate_role_recovery(traces, rows, sources, views, ranks, graph, labels, records, locators, checkpoint):
    """Recover explicit matches for the requested speech act from the exact-record pool."""
    previous, method = LAYOUT_CONTRAST_METHOD, LAYOUT_RECOVERY_METHOD
    positions = {row["id"]: index for index, row in enumerate(rows)}
    contexts, candidates, prompts = {}, {}, {}
    for row in traces:
        for choice in row["choices"]:
            cue, label = choice["text"], choice["label"]
            selected = row["linked_records"].get(previous, {}).get(label)
            marker = speech_role(cue)
            if selected is None or marker is None or views[selected].role:
                continue
            citation, page = sources[selected]
            if selected not in contexts:
                contexts[selected] = speech_context(selected, positions[selected], rows, sources, views)
            before, text, _ = contexts[selected]
            # A split clause can inherit a speech act from an unfinished preceding clause.
            lead = before[0] if before and not before[0].rstrip().endswith(SENTENCE_END) else ""
            if marker.search(normalized(f"{lead} {text}")):
                continue
            scores = ranks[cue]
            matching = [
                record for record in scores if record not in {selected, row["topic"]}
                and (sources[record][0].work, sources[record][1]) == (citation.work, page)
                and not views[record].role and marker.search(normalized(views[record].text))
            ]
            ranked = sorted(matching, key=scores.get, reverse=True)[:3]
            candidates[row["id"], label] = ranked
            if ranked:
                for record in (selected, *ranked):
                    if record not in contexts:
                        contexts[record] = speech_context(record, positions[record], rows, sources, views)
                    _, anchor, context = contexts[record]
                    prompts[cue, record] = (
                        (PROPOSITION_INSTRUCTION, cue, anchor), (SPEECH_INSTRUCTION, cue, context),
                    )
    support = {}
    if prompts:
        logits = iter(score_compatibility(chain.from_iterable(prompts.values()), checkpoint, 32))
        support = {key: tuple(islice(logits, len(pair))) for key, pair in prompts.items()}
    for row in traces:
        row["methods"][method] = row["methods"][previous]
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        choices = [
            {**item, "record": row["linked_records"][previous][item["label"]]} for item in row["choices"]
        ]
        revised = []
        for item in choices:
            cue, selected = item["text"], item["record"]
            ranked = candidates.get((row["id"], item["label"]), ())
            gains = {record: speech_gain(support[cue, selected], support[cue, record]) for record in ranked}
            best = max(gains, key=gains.get, default=selected)
            revised.append({**item, "record": best if gains.get(best, 0) > 0 else selected})
        save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sources)


def evaluate_preceding_verification(traces, rows, sources, views, graph, labels, records, locators, checkpoint):
    """Check that the chosen record contributes the requested detail when read in order."""
    previous, method = LAYOUT_RECOVERY_METHOD, LAYOUT_PRECEDING_METHOD
    comparisons, pairs = {}, {}
    for row in traces:
        linked = row["linked_records"].get(previous, {})
        for choice in row["choices"]:
            cue, label = choice["text"], choice["label"]
            selected = linked.get(label)
            if selected is None:
                continue
            for candidate in row["retrieved"][previous][label]:
                if candidate == selected:
                    continue
                comparison = preceding_comparison(
                    cue, views[selected], views[candidate], sources[selected], sources[candidate],
                )
                if comparison:
                    comparisons.setdefault((cue, selected), {})[candidate] = comparison
                    pairs.setdefault((cue, selected), None)
                    pairs.setdefault((cue, candidate), None)
    candidate_ids = {record for _, record in pairs}
    documents = {
        row["id"]: preceding_documents(views[row["id"]], row["id"], rows[max(0, index - 8):index], sources)
        for index, row in enumerate(rows) if row["id"] in candidate_ids
    }

    def prompts():
        for cue, record in pairs:
            anchor, full, masked = documents[record]
            for instruction in PRECEDING_INSTRUCTIONS:
                yield instruction, cue, full
                yield instruction, cue, masked
            yield PROPOSITION_INSTRUCTION, cue, anchor

    scores = {}
    if pairs:
        logits = iter(score_compatibility(prompts(), checkpoint, 32))
        scores = {key: tuple(islice(logits, 2 * len(PRECEDING_INSTRUCTIONS) + 1)) for key in pairs}
    for row in traces:
        row["methods"][method] = row["methods"][previous]
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        choices = [
            {**item, "record": row["linked_records"][previous][item["label"]]} for item in row["choices"]
        ]
        revised = []
        for item in choices:
            cue, selected = item["text"], item["record"]
            gains = {
                record: preceding_gain(comparison, scores[cue, selected], scores[cue, record])
                for record, comparison in comparisons.get((cue, selected), {}).items()
            }
            best = max(gains, key=gains.get, default=selected)
            revised.append({**item, "record": best if gains.get(best, 0) > 0 else selected})
        save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sources)


def evaluate_propositions(traces, rows, sources, views, lexical, graph, labels, records, locators, checkpoint):
    """Recover complete comparisons and explicit explanations within the selected source and page."""
    previous, method = LAYOUT_PRECEDING_METHOD, LAYOUT_PROPOSITION_METHOD
    by_source_page = defaultdict(list)
    positions = {row["id"]: index for index, row in enumerate(rows)}
    for record, (citation, page) in sources.items():
        if not views[record].role and not views[record].reference_paragraph:
            by_source_page[citation.work, page].append(record)
    checks, shortlists = {}, {}
    for row in traces:
        links = row["linked_records"].get(previous, {})
        for choice in row["choices"]:
            cue, label = choice["text"], choice["label"]
            selected = links.get(label)
            if selected is None or views[selected].role or views[selected].reference_paragraph:
                continue
            check, detail = proposition_check(cue)
            if check is None:
                continue
            citation, page = sources[selected]
            view = views[selected]
            if check == "comparison":
                scores = lexical[cue]
                ranked = sorted(
                    (record for record in by_source_page[citation.work, page] if record in scores),
                    key=scores.get, reverse=True,
                )
                candidates = [record for record in ranked if record not in (row["topic"], selected)][:8]
            else:
                candidates = [record for record, _ in view.continuation if record != row["topic"]]
            shortlists[row["id"], label] = candidates
            for record in candidates:
                key = cue, selected, record
                if key in checks:
                    continue
                if check == "comparison":
                    examples = comparison_prompts(cue, view.text, views[record].text)
                else:
                    index = positions[record]
                    documents = preceding_documents(views[record], record, rows[max(0, index - 8):index], sources)
                    examples = explanation_prompts(detail, view.text, documents)
                checks[key] = (check, examples)
    gains = {}
    if checks:
        examples = chain.from_iterable(prompts for _, prompts in checks.values())
        logits = iter(score_compatibility(examples, checkpoint, 32))
        gains = {
            key: proposition_gain(check, tuple(islice(logits, len(prompts))))
            for key, (check, prompts) in checks.items()
        }
    for row in traces:
        row["methods"][method] = row["methods"][previous]
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        choices = [
            {**item, "record": row["linked_records"][previous][item["label"]]} for item in row["choices"]
        ]
        revised = []
        for item in choices:
            cue, selected = item["text"], item["record"]
            candidates = shortlists.get((row["id"], item["label"]), ())
            ranked = {record: gains[cue, selected, record] for record in candidates}
            best = max(ranked, key=ranked.get, default=selected)
            revised.append({**item, "record": best if ranked.get(best, 0) > 0 else selected})
        save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sources)


def save_layout_revision(
    row, previous_method, method, choices, revised, graph, labels, records, locators, sources, *, recompute_path=False,
):
    row["linked_records"][method] = {choice["label"]: choice["record"] for choice in revised}
    row["methods"][method] = row["methods"][previous_method]
    row["retrieved"][method] = row["retrieved"][previous_method]
    if revised == choices and not recompute_path:
        return
    linked = {**row, "choices": revised}
    choice, path = graph_choice(linked, row["topic"], graph)
    result = prediction(linked, choice, path, graph, labels, records, locators)
    score_layout_prediction(result, row, path, sources)
    row["methods"][method] = result
    row["retrieved"][method] = {
        item["label"]: [item["record"], *(
            record for record in row["retrieved"][previous_method][item["label"]] if record != item["record"]
        )][:5]
        for item in revised
    }


def recover_section_candidates(traces, rows, sources, graph, labels, records, locators, checkpoint):
    """Reconsider both links when global retrieval assigns a clue to a distant section."""
    previous, method = LAYOUT_PROPOSITION_METHOD, LAYOUT_CANDIDATE_METHOD
    sections = defaultdict(list)
    for row in rows:
        if (source := sources.get(row["id"])) and source[0].kind == "layout_section":
            sections[source[0].work].append(row["id"])
    ordered = list(sections)
    adjacent = {work: ordered[max(0, index - 1):index + 2] for index, work in enumerate(ordered)}
    documents = {}
    for index, row in enumerate(rows):
        record = row["id"]
        if record not in sources:
            continue
        anchor = row["viet"]
        documents[record] = [anchor + "\nNguyên văn: " + row["han"] if row.get("han") else anchor]
        if index == 0 or not (before_source := sources.get(rows[index - 1]["id"])):
            continue
        source, page = sources[record]
        before = rows[index - 1]["viet"]
        if (
            before_source[0].work == source.work and before_source[1] in (page - 1, page)
            and not before.rstrip().endswith(SENTENCE_END)
        ):
            documents[record].append(f"Phần trước: {before}\nBản ghi: {anchor}")

    pools, pairs = {}, {}
    for row in traces:
        linked = row["linked_records"].get(previous)
        topic = row["topic"]
        source = sources.get(topic)
        if not linked or not source or source[0].kind != "layout_section":
            continue
        work = source[0].work
        nearby = adjacent[work]
        if all(sources[record][0].work in nearby for record in linked.values()):
            continue
        # Score the opposite assignment, with one leg in the topic section and one in a neighbor.
        for choice in row["choices"]:
            cue, label = choice["text"], choice["label"]
            selected = linked[label]
            candidate_works = [other for other in nearby if (other == work) != (sources[selected][0].work == work)]
            pool = [
                record for other in candidate_works for record in sections[other] if record != topic
            ]
            pools[row["id"], label] = pool
            for record in (selected, *pool):
                pairs[cue, record] = documents[record]

    scores = {}
    if pairs:
        logits = iter(score_compatibility(
            ((SECTION_EVIDENCE_INSTRUCTION, cue, document) for (cue, _), docs in pairs.items() for document in docs),
            checkpoint, 32,
        ))
        scores = {key: max(islice(logits, len(docs))) for key, docs in pairs.items()}
    for row in traces:
        row["methods"][method] = row["methods"][previous]
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        choices = [{**item, "record": row["linked_records"][previous][item["label"]]} for item in row["choices"]]
        revised, gains = [], []
        for item in choices:
            cue, selected = item["text"], item["record"]
            pool = pools.get((row["id"], item["label"]), ())
            if not pool:
                break
            best = max(pool, key=lambda record: scores[cue, record])
            gains.append(scores[cue, best] - max(0, scores[cue, selected]))
            revised.append({**item, "record": best})
        # Both semantic links must improve. Page proximity alone cannot flip the answer.
        if len(revised) != 2 or min(gains) < 0.5 or sum(gains) < 3:
            revised = choices
        save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sources)


def evaluate_discourse_evidence(traces, rows, sources, views, graph, labels, records, locators, checkpoint):
    """Refine the endpoint within the selected work and page using the order of the prose."""
    previous, method = LAYOUT_CANDIDATE_METHOD, LAYOUT_DISCOURSE_METHOD
    positions = {row["id"]: index for index, row in enumerate(rows)}
    checks = {}
    for row in traces:
        links = row["linked_records"].get(previous, {})
        for choice in row["choices"]:
            cue, label = choice["text"], choice["label"]
            selected = links.get(label)
            if selected is None or views[selected].role or views[selected].reference_paragraph:
                continue
            source, page = sources[selected]
            index = positions[selected]
            for candidate in row["retrieved"][previous][label]:
                offset = positions[candidate] - index
                other, other_page = sources[candidate]
                if (
                    candidate == row["topic"] or offset == 0 or not -5 <= offset <= 1
                    or (other.work, other_page) != (source.work, page)
                    or views[candidate].role or views[candidate].reference_paragraph
                ):
                    continue
                first, last = sorted((index, positions[candidate]))
                intervening = rows[first + 1:last]
                if any(
                    item["id"] not in sources
                    or (sources[item["id"]][0].work, sources[item["id"]][1]) != (source.work, page)
                    for item in intervening
                ):
                    continue
                check = discourse_checks(
                    cue, views[selected].text, views[candidate].text, offset,
                    [item["viet"] for item in intervening],
                )
                if check:
                    checks[cue, selected, candidate] = check

    gains = defaultdict(dict)
    if checks:
        examples = chain.from_iterable(prompts for _, prompts in checks.values())
        logits = iter(score_compatibility(examples, checkpoint, 32))
        for (cue, selected, candidate), (check, prompts) in checks.items():
            gains[cue, selected][candidate] = discourse_gain(check, tuple(islice(logits, len(prompts))))
    for row in traces:
        row["methods"][method] = row["methods"][previous]
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        choices = [{**item, "record": row["linked_records"][previous][item["label"]]} for item in row["choices"]]
        revised = []
        for item in choices:
            selected = item["record"]
            ranked = gains[item["text"], selected]
            best = max(ranked, key=ranked.get, default=selected)
            revised.append({**item, "record": best if ranked.get(best, 0) > 0 else selected})
        save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sources)


def evaluate_record_endpoints(traces, rows, sources, views, graph, labels, records, locators, checkpoint):
    """Recover the prose record that contributes the specific detail within the chosen work."""
    previous, method = LAYOUT_DISCOURSE_METHOD, LAYOUT_ENDPOINT_METHOD
    positions = {row["id"]: index for index, row in enumerate(rows)}
    prompts, pools = {}, {}
    for row in traces:
        linked = row["linked_records"].get(previous, {})
        for choice in row["choices"]:
            cue, label = choice["text"], choice["label"]
            selected = linked.get(label)
            clue = endpoint_clue(cue)
            if selected is None or clue is None or sources[selected][0].kind != "layout_section":
                continue
            if views[selected].role or views[selected].reference_paragraph:
                continue
            source, page = sources[selected]
            index = positions[selected]
            # Include neighbors even when their phrasing missed the original lexical cutoff.
            candidates = dict.fromkeys(chain(
                (item["id"] for item in rows[max(0, index - 2):index + 3]),
                row["retrieved"][previous][label],
                row["retrieved"]["joint_context_qwen_layout_evidence"][label],
            ))
            pool = []
            for candidate in candidates:
                if candidate in (row["topic"], selected) or candidate not in sources:
                    continue
                citation, candidate_page = sources[candidate]
                view = views[candidate]
                if (
                    citation.work == source.work and abs(candidate_page - page) <= 1
                    and not view.role and not view.reference_paragraph
                ):
                    pool.append(candidate)
            if not pool:
                continue
            pools[row["id"], label] = pool
            for record in (selected, *pool):
                if (cue, record) in prompts:
                    continue
                record_index = positions[record]
                document = sources[record]
                prefix = ""
                if record_index:
                    earlier = rows[record_index - 1]
                    prior = sources.get(earlier["id"])
                    if prior and prior[0].work == document[0].work and prior[1] in (document[1] - 1, document[1]):
                        prefix = earlier["viet"][-450:]
                prompts[cue, record] = endpoint_prompts(cue, clue, views[record].text, prefix)

    support = {}
    if prompts:
        examples = (prompt for checks in prompts.values() for prompt in checks if prompt is not None)
        logits = iter(score_compatibility(examples, checkpoint, 32))
        support = {key: tuple(next(logits) if prompt is not None else None for prompt in checks)
                   for key, checks in prompts.items()}
    for row in traces:
        row["methods"][method] = row["methods"][previous]
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        choices = [{**item, "record": row["linked_records"][previous][item["label"]]} for item in row["choices"]]
        revised = []
        for item in choices:
            cue, selected = item["text"], item["record"]
            gains = {
                candidate: endpoint_gain(
                    cue, views[selected].text, views[candidate].text, support[cue, selected], support[cue, candidate],
                    same_page=sources[candidate][1] == sources[selected][1],
                    consecutive=abs(positions[candidate] - positions[selected]) == 1,
                )
                for candidate in pools.get((row["id"], item["label"]), ())
            }
            best = max(gains, key=gains.get, default=selected)
            revised.append({**item, "record": best if gains.get(best, 0) > 0 else selected})
        save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sources)


def evaluate_requested_details(traces, rows, sources, graph, labels, records, locators, checkpoint, layout, spans):
    """Resolve explicit answer slots and discourse roles inside the selected source."""
    previous, method = LAYOUT_ENDPOINT_METHOD, LAYOUT_DETAIL_METHOD
    positions = {row["id"]: index for index, row in enumerate(rows)}

    def form_matches(kind, record):
        span = spans.get(record)
        prefix = preceding_in_paragraph(layout, span[0]) if span and kind == "reported_view" else ""
        return has_requested_form(kind, records[record]["viet"], prefix)

    pools, prompts = {}, {}
    for row in traces:
        linked = row["linked_records"].get(previous, {})
        for choice in row["choices"]:
            cue, label = choice["text"], choice["label"]
            selected = linked.get(label)
            if selected is None or sources[selected][0].kind != "layout_section":
                continue
            request = detail_request(cue, records[selected]["viet"])
            if request is None:
                continue
            kind, query, slot = request
            if kind in DETAIL_FORMS and form_matches(kind, selected):
                continue
            source, selected_page = sources[selected]
            work = source.work
            index = positions[selected]
            neighbors = (item["id"] for item in rows[max(0, index - 3):index + 4])
            candidates = dict.fromkeys(chain(neighbors, row["retrieved"][previous][label]))
            pool = []
            for candidate in candidates:
                if candidate in (row["topic"], selected) or candidate not in sources or sources[candidate][0].work != work:
                    continue
                offset = positions[candidate] - index
                text = records[candidate]["viet"]
                if kind in ("slot", "sequence") and offset != 1:
                    continue
                if kind == "slot" and not slot.search(normalized(text)):
                    continue
                if kind == "speaker" and (abs(offset) != 1 or not TURN_START.match(text)):
                    continue
                if kind == "question" and "?" not in text:
                    continue
                if kind == "explanation" and "?" in text:
                    continue
                if kind == "purpose" and abs(offset) > 3:
                    continue
                if kind in DETAIL_FORMS and (
                    abs(sources[candidate][1] - selected_page) != 1 or not form_matches(kind, candidate)
                ):
                    continue
                pool.append(candidate)
            if not pool:
                continue
            pools[row["id"], label] = kind, pool
            for record in (selected, *pool):
                if (cue, kind, record) in prompts:
                    continue
                offset = positions[record]
                page = sources[record][1]
                earlier = []
                for item in reversed(rows[max(0, offset - 2):offset]):
                    entry = sources.get(item["id"])
                    if entry is None or entry[0].work != work or entry[1] not in (page - 1, page):
                        break
                    earlier.append(item["viet"])
                prefix = " ".join(reversed(earlier))[-500:]
                prompts[cue, kind, record] = detail_prompts(kind, cue, query, records[record]["viet"], prefix)

    support = {}
    if prompts:
        scores = iter(score_compatibility(chain.from_iterable(prompts.values()), checkpoint, 32))
        support = {key: tuple(islice(scores, len(checks))) for key, checks in prompts.items()}
    for row in traces:
        row["methods"][method] = row["methods"][previous]
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        choices = [{**item, "record": row["linked_records"][previous][item["label"]]} for item in row["choices"]]
        revised = []
        for item in choices:
            cue, selected = item["text"], item["record"]
            kind, candidates = pools.get((row["id"], item["label"]), (None, ()))
            gains = {candidate: detail_gain(kind, support[cue, kind, selected], support[cue, kind, candidate])
                     for candidate in candidates}
            best = max(gains, key=gains.get, default=selected)
            if gains.get(best, 0) <= 0:
                best = selected
                index = positions[selected] + 1
                if index < len(rows):
                    following = rows[index]["id"]
                    if (
                        following != row["topic"] and sources.get(following) == sources[selected]
                        and sources[selected][0].kind == "layout_section" and selected in spans and following in spans
                        and narrated_outcome(cue, layout, spans[selected], spans[following])
                    ):
                        best = following
            revised.append({**item, "record": best})
        save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sources)


def evaluate_adjacent_records(traces, rows, sources, graph, labels, records, locators, checkpoint):
    """Resolve adjacent prose clauses without moving the answer to another work or page."""
    previous, method = LAYOUT_DETAIL_METHOD, LAYOUT_ADJACENT_METHOD
    positions = {row["id"]: index for index, row in enumerate(rows)}
    pools, prompts = {}, {}

    def neighbor_text(index, source):
        if 0 <= index < len(rows):
            row = rows[index]
            if sources.get(row["id"]) == source:
                return row["viet"][-400:]
        return ""

    for row in traces:
        linked = row["linked_records"].get(previous, {})
        endpoints = row["linked_records"].get(LAYOUT_ENDPOINT_METHOD, {})
        for choice in row["choices"]:
            label = choice["label"]
            selected = linked.get(label)
            request = adjacent_request(choice["text"])
            # A prior revision already established an explicit answer slot or discourse role.
            if request is None or selected is None or selected != endpoints.get(label):
                continue
            source = sources[selected]
            if source[0].kind != "layout_section":
                continue
            focus, asks_for_lead = request
            index = positions[selected]
            candidates = [
                rows[i]["id"] for i in (index - 1, index + 1) if 0 <= i < len(rows)
                and rows[i]["id"] != row["topic"] and sources.get(rows[i]["id"]) == source
                and (i > index or asks_for_lead or rows[i]["viet"].rstrip().endswith(SENTENCE_END))
            ]
            if not candidates:
                continue
            pools[row["id"], label] = focus, candidates
            for record in (selected, *candidates):
                if (focus, record) not in prompts:
                    offset = positions[record]
                    prompts[focus, record] = adjacent_prompts(
                        focus, records[record]["viet"], neighbor_text(offset - 1, source), neighbor_text(offset + 1, source),
                    )

    support = {}
    if prompts:
        scores = iter(score_compatibility(chain.from_iterable(prompts.values()), checkpoint, 32))
        support = {key: tuple(islice(scores, len(checks))) for key, checks in prompts.items()}
    for row in traces:
        row["methods"][method] = row["methods"][previous]
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        choices = [{**item, "record": row["linked_records"][previous][item["label"]]} for item in row["choices"]]
        revised = []
        for item in choices:
            selected = item["record"]
            focus, candidates = pools.get((row["id"], item["label"]), (None, ()))
            gains = {record: adjacent_gain(support[focus, selected], support[focus, record]) for record in candidates}
            best = max(gains, key=gains.get, default=selected)
            revised.append({**item, "record": best if gains.get(best, 0) > 0 else selected})
        save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sources)


def evaluate_explicit_roles(traces, rows, sources, graph, labels, records, locators, checkpoint, layout, spans):
    """Find same-page prose that performs the discourse role requested by the clue."""
    previous, method = LAYOUT_ADJACENT_METHOD, LAYOUT_EXPLICIT_ROLE_METHOD
    positions = {row["id"]: index for index, row in enumerate(rows)}
    by_source = defaultdict(list)
    for record, source in sources.items():
        by_source[source].append(record)

    def printed_prefix(record):
        index = positions[record]
        if not index or record not in spans:
            return ""
        prior = rows[index - 1]
        if sources.get(prior["id"]) != sources[record]:
            return ""
        prefix = preceding_in_paragraph(layout, spans[record][0]).rstrip()
        return prior["viet"] if prefix.endswith(normalized(prior["viet"])) else ""

    pools, prompts = {}, {}
    for row in traces:
        linked = row["linked_records"].get(previous, {})
        for choice in row["choices"]:
            cue, label = choice["text"], choice["label"]
            selected = linked.get(label)
            request = explicit_role_request(cue)
            if request is None or selected is None or sources[selected][0].kind != "layout_section":
                continue
            kind, focus = request
            if not should_verify_role(kind, records[selected]["viet"], printed_prefix(selected)):
                continue
            source = sources[selected]
            index = positions[selected] + 1
            pool = by_source[source] if kind == "lesson" else [item["id"] for item in rows[index:index + 1]]
            candidates = [
                record for record in pool if record not in (row["topic"], selected) and sources.get(record) == source
                and (kind == "lesson" or printed_prefix(record))
                and fulfills_explicit_role(kind, records[record]["viet"], printed_prefix(record))
            ]
            if not candidates:
                continue
            pools[row["id"], label] = kind, candidates
            for record in (selected, *candidates):
                if (cue, record) not in prompts:
                    prompts[cue, record] = explicit_role_prompts(
                        kind, cue, focus, records[record]["viet"], printed_prefix(record),
                    )

    support = {}
    if prompts:
        scores = iter(score_compatibility(chain.from_iterable(prompts.values()), checkpoint, 32))
        support = {key: tuple(islice(scores, len(checks))) for key, checks in prompts.items()}
    for row in traces:
        row["methods"][method] = row["methods"][previous]
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        choices = [{**item, "record": row["linked_records"][previous][item["label"]]} for item in row["choices"]]
        revised = []
        for item in choices:
            cue, selected = item["text"], item["record"]
            kind, candidates = pools.get((row["id"], item["label"]), (None, ()))
            gains = {record: explicit_role_gain(kind, support[cue, selected], support[cue, record])
                     for record in candidates}
            best = max(gains, key=gains.get, default=selected)
            revised.append({**item, "record": best if gains.get(best, 0) > 0 else selected})
        save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sources)


SECTION_QUESTION = re.compile(r"\bcùng (?:tiểu |đề )?mục\b(?! đích)")
SECTION_PASSAGE_INSTRUCTION = (
    "Does the marked Vietnamese record directly express the specific action or observation in the clue? "
    "Use the preceding words only to identify the person or object. "
    "Accept older Vietnamese. Shared topic, an introductory line or later commentary is insufficient."
)


def section_question(row):
    return bool(SECTION_QUESTION.search(normalized(row.get("question_stem", row["question"]))))


def evaluate_section_containment(traces, rows, records, sources, sections, lexical, checkpoint):
    """Resolve printed section questions through containment while keeping quotation attribution."""
    graph, labels, locators, titles = build_source_graph(rows, sections)
    members = defaultdict(list)
    positions = {row["id"]: index for index, row in enumerate(rows)}
    for record, title in titles.items():
        members[title].append(record)
    previous, method = LAYOUT_EXPLICIT_ROLE_METHOD, LAYOUT_SECTION_METHOD
    nested = {record for record, section in sections.items() if section != sources.get(record)}
    pools, prompts = {}, {}
    for row in traces:
        topic = row["topic"]
        row["methods"][INTENT_GRAPH_METHOD] = row["methods"]["adapted_graph_linked"]
        if not section_question(row) or topic not in titles:
            continue
        choice, path = graph_choice(row, topic, graph)
        result = prediction(row, choice, path, graph, labels, records, locators)
        score_layout_prediction(result, row, path, sections)
        row["methods"][INTENT_GRAPH_METHOD] = result
        current = row["methods"].get(previous, {})
        selected = current.get("record")
        if not checkpoint or previous not in row["linked_records"]:
            continue
        title = titles[topic]
        endpoint = row["linked_records"].get(LAYOUT_ENDPOINT_METHOD, {}).get(current["choice"])
        # A more specific evidence check has already revised a record in the requested section.
        if topic not in nested and titles.get(selected) == title and endpoint and endpoint != selected:
            continue
        pool = members[title] if topic in nested else [record for record in members[title] if record in nested]
        for choice in row["choices"]:
            label, cue = choice["label"], choice["text"]
            ranked = sorted(pool, key=lambda record: -lexical[cue][positions[record]])[:10]
            candidates = [record for record in ranked if record not in (topic, selected)]
            if not candidates:
                continue
            pools[row["id"], label] = candidates
            for record in candidates:
                prompts.setdefault((cue, record), None)
        if selected and any((row["id"], choice["label"]) in pools for choice in row["choices"]):
            cue = next(choice["text"] for choice in row["choices"] if choice["label"] == current["choice"])
            prompts.setdefault((cue, selected), None)

    def examples():
        for cue, record in prompts:
            text = records[record]["viet"]
            index = positions[record]
            prefix = ""
            if index and record in sections:
                before = rows[index - 1]
                if sections.get(before["id"]) == sections[record]:
                    prefix = before["viet"][-350:]
            yield COMPLETE_DETAIL_INSTRUCTION, cue, text
            yield SECTION_PASSAGE_INSTRUCTION, cue, f"Phần trước: {prefix}\nBản ghi: {text}"

    scores = {}
    if prompts:
        logits = iter(score_compatibility(examples(), checkpoint, 32))
        scores = {key: min(islice(logits, 2)) for key in prompts}
    for row in traces:
        if previous not in row["methods"]:
            continue
        current = row["methods"][previous]
        row["methods"][method] = current
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        linked = row["linked_records"][previous]
        row["linked_records"][method] = linked
        topic = row["topic"]
        if not section_question(row) or topic not in titles:
            continue
        selected, label = current.get("record"), current["choice"]
        prior_cue = next((choice["text"] for choice in row["choices"] if choice["label"] == label), "")
        prior_score = scores.get((prior_cue, selected), 0)
        ranked = [
            (scores[choice["text"], record], choice["label"], record)
            for choice in row["choices"] for record in pools.get((row["id"], choice["label"]), ())
        ]
        if ranked:
            score, proposed_label, candidate = max(ranked, key=lambda item: item[0])
            if score > max(0.5, prior_score + 1.5):
                selected, label = candidate, proposed_label
        if selected is None or titles.get(selected) != titles[topic]:
            continue
        choices, revised = [], []
        for choice in row["choices"]:
            current_record = linked[choice["label"]]
            choices.append({**choice, "record": current_record})
            if choice["label"] == label:
                record = selected
            elif titles.get(current_record) == titles[topic]:
                candidates = row["retrieved"][previous][choice["label"]]
                outside = (record for record in candidates if titles.get(record) != titles[topic])
                record = next(outside, None)
                if record is None:
                    cue = choice["text"]
                    record = max(
                        (key for key, title in titles.items() if title != titles[topic]),
                        key=lambda key: lexical[cue][positions[key]], default=current_record,
                    )
            else:
                record = current_record
            revised.append({**choice, "record": record})
        if all(titles.get(item["record"]) == titles[topic] for item in revised):
            continue
        save_layout_revision(
            row, previous, method, choices, revised, graph, labels, records, locators, sections, recompute_path=True,
        )
    return graph, labels, locators, titles


def evaluate_section_records(traces, rows, records, sources, layout, spans, section_graph, lexical, checkpoint):
    """Resolve the answer to a specific record within its established printed section."""
    previous, method = LAYOUT_SECTION_METHOD, LAYOUT_SECTION_RECORD_METHOD
    sections = layout.section_sources
    graph, labels, locators, titles = section_graph
    members = defaultdict(list)
    for record, title in titles.items():
        members[title].append(record)
    positions = {row["id"]: index for index, row in enumerate(rows)}
    requests, prompts = [], {}
    for row in traces:
        current = row["methods"][previous]
        row["methods"][method] = current
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        linked = row["linked_records"][previous]
        row["linked_records"][method] = linked
        topic, selected, label = row["topic"], current.get("record"), current["choice"]
        title = titles.get(topic)
        if not section_question(row) or not title or titles.get(selected) != title:
            continue
        if sum(titles.get(record) == title for record in linked.values()) != 1:
            continue
        choices = [{**choice, "record": linked[choice["label"]]} for choice in row["choices"]]
        cue = next(choice["text"] for choice in choices if choice["label"] == label)
        pool = [record for record in members[title] if record != topic and records[record]["viet"]]
        ranked = sorted(pool, key=lambda record: -lexical[cue][positions[record]])
        candidates = list(dict.fromkeys([
            selected, *ranked[:12], *(record for record in row["retrieved"][previous][label] if record in pool),
        ]))
        requests.append((row, choices, label, cue, selected, candidates))
        for record in candidates:
            prompts.setdefault((cue, record), None)

    def examples():
        for cue, record in prompts:
            anchor = records[record]["viet"]
            index = positions[record]
            before = rows[index - 1] if index else None
            prefix = before["viet"][-450:] if before and titles.get(before["id"]) == titles[record] else ""
            marked = f"Phần trước: {prefix}\nBản ghi: "
            yield RECORD_RETRIEVAL_INSTRUCTION, cue, anchor
            yield MARKED_RECORD_RETRIEVAL_INSTRUCTION, cue, marked + anchor
            yield MARKED_RECORD_RETRIEVAL_INSTRUCTION, cue, marked + "[đã ẩn]"
            yield RECORD_FORM_INSTRUCTION, cue, anchor

    if not prompts:
        return
    logits = iter(score_compatibility(examples(), checkpoint, 32))
    support = {key: tuple(islice(logits, 4)) for key in prompts}
    for row, choices, label, cue, selected, candidates in requests:
        kind = requested_record_form(cue)
        cue_key = normalized(cue)

        def matches_form(record, description):
            start, _ = spans[record]
            anchor = records[record]
            source = sources.get(record, sections[record])[0]
            return matches_record_form(
                kind, description, anchor["viet"], anchor.get("han") or "", source.kind,
                layout.text[max(0, start - 180):start],
            )

        def has_form(record):
            if matches_form(record, cue_key):
                return True
            if kind != "verse" or records[record].get("han") or not positions[record]:
                return False
            # A separate translation can occupy the same printed line as its verse.
            before = rows[positions[record] - 1]["id"]
            if before not in spans or before not in sections:
                return False
            start, _ = spans[record]
            earlier, end = spans[before]
            return end + 1 == start and layout.line_at(earlier) == layout.line_at(start) and matches_form(before, "")

        def gain(record):
            return section_record_gain(
                support[cue, selected], support[cue, record], preceding=spans[record][1] + 1 == spans[selected][0],
            )

        revised = selected
        if kind and has_form(selected):
            continue
        if kind:
            matching = [record for record in candidates if has_form(record)]
            revised = max(matching, key=lambda record: lexical[cue][positions[record]], default=selected)
        if revised == selected:
            best = max(candidates, key=gain)
            if gain(best) > 0:
                revised = best
        if revised != selected:
            linked = [{**choice, "record": revised} if choice["label"] == label else choice for choice in choices]
            save_layout_revision(row, previous, method, choices, linked, graph, labels, records, locators, sections)


def verify_section_cue_details(traces, records, sections, section_graph, lexical, checkpoint):
    """Resolve distinguishing wording, frequency, and the start of a described sequence."""
    previous, method = LAYOUT_SECTION_RECORD_METHOD, LAYOUT_SECTION_CUE_METHOD
    graph, labels, locators, titles = section_graph
    positions = {record: index for index, record in enumerate(records)}
    members = defaultdict(list)
    for record, title in titles.items():
        members[title].append(record)
    requests, prompts = [], {}

    for row in traces:
        current = row["methods"][previous]
        row["methods"][method] = current
        row["retrieved"][method] = row["retrieved"][previous]
        if previous not in row["linked_records"]:
            continue
        linked = row["linked_records"][previous]
        row["linked_records"][method] = linked
        topic, selected, label = row["topic"], current.get("record"), current["choice"]
        title = titles.get(topic)
        if not section_question(row) or not title or titles.get(selected) != title:
            continue
        if sum(titles.get(record) == title for record in linked.values()) != 1:
            continue
        cue = next(choice["text"] for choice in row["choices"] if choice["label"] == label)
        request = section_detail_request(cue)
        if request is None:
            continue
        kind, detail = request
        compare = kind == "initial_detail"
        if not compare and matches_section_detail(kind, detail, records[selected]["viet"]):
            continue
        candidates = [
            record for record in members[title] if record not in (topic, selected)
            and matches_section_detail(kind, detail, records[record]["viet"])
        ]
        candidates.sort(key=lambda record: -lexical[cue][positions[record]])
        candidates = candidates[:12]
        if not candidates:
            continue
        requests.append((row, label, cue, selected, compare, candidates))
        scored_records = [selected, *candidates] if compare else candidates
        for record in scored_records:
            text = records[record]["viet"]
            prompts[cue, record] = [(RECORD_RETRIEVAL_INSTRUCTION, cue, text)]
            if compare:
                prompts[cue, record].extend(((CLAUSE_INSTRUCTION, detail, text), (PROPOSITION_INSTRUCTION, detail, text)))

    if not prompts:
        return
    logits = iter(score_compatibility(chain.from_iterable(prompts.values()), checkpoint, 32))
    support = {key: tuple(islice(logits, len(checks))) for key, checks in prompts.items()}
    for row, label, cue, selected, compare, candidates in requests:
        def gain(record):
            direct, *focus = support[cue, record]
            if not compare:
                return direct - 1
            old_direct, *old_focus = support[cue, selected]
            return min(
                direct - 1, direct - old_direct - 2,
                *(new - old - 1.5 for new, old in zip(focus, old_focus, strict=True)),
            )

        best = max(candidates, key=gain)
        if gain(best) > 0:
            linked = row["linked_records"][previous]
            choices = [{**choice, "record": linked[choice["label"]]} for choice in row["choices"]]
            revised = [{**choice, "record": best} if choice["label"] == label else choice for choice in choices]
            save_layout_revision(row, previous, method, choices, revised, graph, labels, records, locators, sections)


def score_layout_prediction(result, row, path, sources):
    result["correct"] = result["choice"] == row["correct_choice"] and result["answer"] == row["answer"]
    gold = row["path"]
    result["path_exact_literal"] = result["path_exact"] = path == gold
    if not result["path_exact"] and result["correct"] and len(path) == 3:
        result["path_exact"] = (
            path[0][:2] == gold[0][:2] and path[1][1:] == gold[1][1:] and path[2] == gold[2]
            and all(
                matches_annotated_source(sources.get(item["record"], (None, None))[0], item)
                for item in row["pdf_evidence"] if item["record"] in (row["topic"], gold[-1][0])
            )
        )


def assign_passages(question, scores, titles):
    """Link both cues jointly, with one citation of the topic work and one of another work."""
    topic = question["topic"]
    work = titles.get(topic)
    if work is None:
        return {}, None

    first, second = question["choices"]
    by_label = {choice["label"]: scores[choice["text"]] for choice in (first, second)}
    ranked = {
        label: sorted(
            (record for record in similarity if record != topic),
            key=similarity.get, reverse=True,
        )
        for label, similarity in by_label.items()
    }
    same, different = {}, {}
    for label, candidates in ranked.items():
        same[label] = next((record for record in candidates if titles[record] == work), None)
        different[label] = next((record for record in candidates if titles[record] != work), None)
    options = [
        {"A": same["A"], "B": different["B"]},
        {"A": different["A"], "B": same["B"]},
    ]
    feasible = [pair for pair in options if None not in pair.values()]
    shortlist = {label: candidates[:5] for label, candidates in ranked.items()}
    if not feasible:
        return shortlist, None
    best = max(feasible, key=lambda pair: sum(by_label[label][record] for label, record in pair.items()))
    linked = {**question, "choices": [
        {**choice, "record": best[choice["label"]]} for choice in (first, second)
    ]}
    return shortlist, linked


def verify_passages(linked, titles, context_support, citation_support, focused_records=()):
    """Revisit unsupported links without changing the works assigned to A and B."""
    choices = []
    for choice in linked["choices"]:
        cue, selected = choice["text"], choice["record"]
        if selected not in focused_records and context_support[cue][selected] <= 0:
            # The model's yes/no log odds cross zero when it favors a match.
            scores = citation_support[cue]
            work = titles[selected]
            candidate = max(
                (record for record in scores if record != linked["topic"] and titles[record] == work),
                key=scores.get,
            )
            if scores[candidate] > 0:
                choice = {**choice, "record": candidate}
        choices.append(choice)
    return {**linked, "choices": choices}


def competing_citations_by_page(sources):
    by_work_and_page = defaultdict(list)
    for record, (citation, page) in sources.items():
        by_work_and_page[citation.work, page].append(record)
    return {record: group for group in by_work_and_page.values() if len(group) > 1 for record in group}


def verify_same_page(linked, competitors, citation_support, *, require_positive=True):
    """Resolve passages with the same work and page using the cited wording."""
    choices = []
    for choice in linked["choices"]:
        selected = choice["record"]
        if selected in competitors:
            scores = citation_support[choice["text"]]
            candidate = max(
                (record for record in competitors[selected] if record in scores and record != linked["topic"]),
                key=scores.get,
            )
            if scores[candidate] > scores[selected] and (scores[candidate] > 0 or not require_positive):
                choice = {**choice, "record": candidate}
        choices.append(choice)
    return {**linked, "choices": choices}


def self_reference_support(records, sources, page_texts, cues, checkpoint):
    """Score the printed paragraphs of competing references using a common book name."""
    references, paragraphs = {}, {}
    for record, (citation, page) in sources.items():
        if citation.kind != "self_reference":
            continue
        location = paragraph_location(records[record]["viet"], (page,), page_texts)
        if location is not None:
            paragraphs[record] = page_texts[page].paragraphs[location[1]]
            references[record] = citation, page
    competitors = competing_citations_by_page(references)
    if not competitors:
        return competitors, {}
    windows = [
        {
            "id": record,
            "viet": re.sub(
                rf"\b{re.escape(normalized(references[record][0].marker))}\b",
                "quyển sách này",
                paragraphs[record],
            ),
        }
        for record in competitors
    ]
    return competitors, qwen_passage_scores(windows, cues, checkpoint, REFERENCE_PARAGRAPH_INSTRUCTION, "viet")


def credited_narrative_openings(records, sources):
    """Index marked openings by the printed credit that bounds the story."""
    return {
        citation.credit_record: record
        for record, (citation, _) in sources.items()
        if citation.kind == "credited_passage" and NARRATIVE_START.search(records[record]["viet"])
    }


def verify_narrative_opening(linked, sources, openings, lexical, citation_support):
    """Resolve an opening cue against a supported opening of the same story."""
    choices = []
    for choice in linked["choices"]:
        cue, selected = choice["text"], choice["record"]
        if OPENING_CUE.search(normalized(cue)):
            citation, _ = sources[selected]
            opener = openings.get(citation.credit_record)
            if (
                opener and opener not in {selected, linked["topic"]}
                and lexical[cue][opener] >= lexical[cue][selected]
                and citation_support[cue][opener] > 0
            ):
                choice = {**choice, "record": opener}
        choices.append(choice)
    return {**linked, "choices": choices}


def citation_body_records(records, sources):
    """Index the same-page body records of citation-only introductions."""
    introductions = set()
    for record, (citation, _) in sources.items():
        if citation.kind not in {"quote", "anaphoric"}:
            continue
        text = unicodedata.normalize("NFC", records[record]["viet"])
        prefix = normalized(text[:citation.start]).split()
        if not normalized(text[citation.end:]) and INTRODUCTIONS.issuperset(prefix):
            introductions.add(record)
    bodies = defaultdict(list)
    for record, (citation, page) in sources.items():
        anchor = citation.antecedent
        if citation.kind == "continued_passage" and anchor in introductions:
            citation_anchor, anchor_page = sources[anchor]
            if page == anchor_page and citation.work == citation_anchor.work:
                bodies[anchor].append(record)
    return bodies


def verify_citation_body(linked, bodies, citation_support):
    """Resolve a citation-only record to a supported passage inside its quotation."""
    choices = []
    for choice in linked["choices"]:
        scores = citation_support[choice["text"]]
        candidates = (
            record for record in bodies.get(choice["record"], ())
            if record != linked["topic"] and scores.get(record, 0) > 0
        )
        if (record := max(candidates, key=scores.get, default=None)) is not None:
            choice = {**choice, "record": record}
        choices.append(choice)
    return {**linked, "choices": choices}


def run(args):
    rows = [row for row in corpus_rows(args.corpus) if row["book"] == BOOK]
    records = {row["id"]: row for row in rows}
    split = args.split
    questions = load_reviewed(
        args.annotations, args.pdf, records, split, question_wording=getattr(args, "question_wording", "original"),
    )
    strict, _, _, strict_titles = build_graph(rows, work_attribution)
    use_layout = args.attribution == LAYOUT_MODE
    sources = None
    if args.attribution != "legacy":
        page_texts = read_page_texts(args.page_text, PDF)
        source_mode = "document-structure" if use_layout else args.attribution
        sources = extract_sources(rows, ALIASES, page_texts, mode=source_mode)
        if use_layout:
            sources, layout, positions, verses = index_layout_sources(rows, page_texts, sources)
        graph, labels, locators, titles = build_source_graph(rows, sources)
    else:
        graph, labels, locators, titles = build_graph(rows, adapted_attribution)
    if args.llm and args.attribution in SCOPED_MODES:
        openings = credited_narrative_openings(records, sources)
        bodies = citation_body_records(records, sources)
    # Inherited sources already use the exact body as the scorer's input.
    focused_records = {
        record for record, (citation, _) in (sources or {}).items() if citation.kind in FOCUSED_PASSAGES
    }
    page_competitors = competing_citations_by_page({
        record: source for record, source in (sources or {}).items() if record not in focused_records
    })
    if split == "test":
        reviewed = {item["record"]: item for row in questions for item in row["pdf_evidence"]}
        reviewed_graph, reviewed_labels, reviewed_locators, _ = build_graph(
            rows, lambda row: reviewed.get(row["id"], {}).get("work"),
            {record: item["page"] for record, item in reviewed.items()},
        )
    available = [row["id"] for row in rows if (row["id"], "on_pdf_page") in graph]
    by_work = defaultdict(list)
    for record in available:
        if title := titles.get(record):
            by_work[title].append(record)
    record_index = {row["id"]: index for index, row in enumerate(rows)}
    query_scores = lexical_similarities(rows, [row["question"] for row in questions], bilingual=True)
    cues = list(dict.fromkeys(choice["text"] for row in questions for choice in row["choices"]))
    cue_scores = dict(zip(cues, lexical_similarities(rows, cues, bilingual=True), strict=True))
    windows = passage_windows(rows, titles, sources)
    lexical = {
        cue: {row["id"]: similarities[record_index[row["id"]]] for row in windows}
        for cue, similarities in cue_scores.items()
    }
    context, combined, context_support, citation_support = contextual_scores(
        windows, cues, args.checkpoint if args.llm and not use_layout else None
    )
    paired_methods = {"joint_lexical": lexical, "joint_context": context}
    if combined is not None:
        paired_methods["joint_context_qwen"] = combined
    if args.llm and use_layout:
        views = evidence_views(rows, layout, positions, verses, page_texts, sources)
        paired_methods["joint_context_qwen_layout"], evidence_ranks, grounded_support = (
            layout_rerank(windows, questions, context, lexical, records, titles, views, args.checkpoint)
        )
    if args.llm:
        if args.attribution == "document-structure":
            reference_competitors, reference_support = self_reference_support(
                records, sources, page_texts, cues, args.checkpoint,
            )
        inputs = [(row, None) for row in questions] + [(row, records[row["topic"]]) for row in questions]
        qwen = iter(qwen_choices(inputs, records, args.checkpoint, 32))
        masked = [next(qwen) for _ in questions]
        visible = [next(qwen) for _ in questions]

    traces = []
    for index, (row, similarities) in enumerate(zip(questions, query_scores, strict=True)):
        topic = row["topic"]
        filtered = by_work.get(titles.get(topic)) or available
        ranked = {}
        linked_records = {}
        inputs = {
            "tfidf_target_only": (row, (lexical_choice(row["choices"], similarities, record_index), ())),
            "unchanged_vi_chanh_graph": (row, graph_choice(row, topic, strict)),
            "adapted_graph_linked": (row, graph_choice(row, topic, graph)),
        }
        if split == "test":
            inputs["reviewed_graph_linked"] = (row, graph_choice(row, topic, reviewed_graph))
        for method, pool in (("retrieve_then_graph", available), ("filtered_then_graph", filtered)):
            ranked[method] = {
                choice["label"]: sorted(pool, key=lambda record: -cue_scores[choice["text"]][record_index[record]])[:5]
                for choice in row["choices"]
            }
            linked = {**row, "choices": [
                {**choice, "record": ranked[method][choice["label"]][0]} for choice in row["choices"]
            ]}
            linked_records[method] = {choice["label"]: choice["record"] for choice in linked["choices"]}
            inputs[method] = (linked, graph_choice(linked, topic, graph))
        for method, scores in paired_methods.items():
            ranked[method], linked = assign_passages(row, scores, titles)
            if linked is None:
                inputs[method] = (row, (None, ()))
                continue
            linked_records[method] = {choice["label"]: choice["record"] for choice in linked["choices"]}
            inputs[method] = (linked, graph_choice(linked, topic, graph))
        if args.llm:
            qwen_controls = {
                "qwen_target_only": (row, (masked[index], ())),
                "qwen_with_source": (row, (visible[index], ())),
            }
            if use_layout:
                inputs.update(qwen_controls)
                coarse = "joint_context_qwen_layout"
                localized = "joint_context_qwen_layout_evidence"
                linked, result = inputs[coarse]
                ranked[localized] = ranked[coarse]
                if coarse in linked_records:
                    ranked[localized], linked = localize_layout_evidence(linked, sources, evidence_ranks)
                    linked_records[localized] = {choice["label"]: choice["record"] for choice in linked["choices"]}
                    result = graph_choice(linked, topic, graph)
                inputs[localized] = linked, result
                grounded = "joint_context_qwen_layout_grounded"
                ranked[grounded] = ranked[localized]
                if localized in linked_records:
                    ranked[grounded], linked = ground_layout_evidence(
                        linked, sources, views, evidence_ranks, grounded_support,
                    )
                    linked_records[grounded] = {choice["label"]: choice["record"] for choice in linked["choices"]}
                    result = graph_choice(linked, topic, graph)
                inputs[grounded] = linked, result
        if args.llm and not use_layout:
            rerank = "joint_context_qwen_verified"
            base = "joint_context_qwen"
            ranked[rerank] = ranked[base]
            linked, (choice, path) = inputs[base]
            if base in linked_records:
                linked = verify_passages(linked, titles, context_support, citation_support, focused_records)
                linked_records[rerank] = {choice["label"]: choice["record"] for choice in linked["choices"]}
                choice, path = graph_choice(linked, topic, graph)
            inputs[rerank] = (linked, (choice, path))
            inputs.update(qwen_controls)
            if sources is not None:
                same_page = "joint_context_qwen_page_verified"
                ranked[same_page] = ranked[rerank]
                if rerank in linked_records:
                    linked = verify_same_page(linked, page_competitors, citation_support)
                    linked_records[same_page] = {choice["label"]: choice["record"] for choice in linked["choices"]}
                    choice, path = graph_choice(linked, topic, graph)
                inputs[same_page] = (linked, (choice, path))
                if args.attribution in SCOPED_MODES:
                    opening_verified = "joint_context_qwen_opening_verified"
                    ranked[opening_verified] = ranked[same_page]
                    if same_page in linked_records:
                        linked = verify_narrative_opening(linked, sources, openings, context, citation_support)
                        linked_records[opening_verified] = {
                            choice["label"]: choice["record"] for choice in linked["choices"]
                        }
                        choice, path = graph_choice(linked, topic, graph)
                    inputs[opening_verified] = (linked, (choice, path))
                    evidence_verified = "joint_context_qwen_evidence_verified"
                    ranked[evidence_verified] = ranked[opening_verified]
                    if opening_verified in linked_records:
                        linked = verify_citation_body(linked, bodies, citation_support)
                        linked_records[evidence_verified] = {
                            choice["label"]: choice["record"] for choice in linked["choices"]
                        }
                        choice, path = graph_choice(linked, topic, graph)
                    inputs[evidence_verified] = (linked, (choice, path))
                    if args.attribution == "document-structure":
                        reference_verified = "joint_context_qwen_reference_verified"
                        ranked[reference_verified] = ranked[evidence_verified]
                        if evidence_verified in linked_records:
                            linked = verify_same_page(
                                linked, reference_competitors, reference_support, require_positive=False,
                            )
                            linked_records[reference_verified] = {
                                item["label"]: item["record"] for item in linked["choices"]
                            }
                            choice, path = graph_choice(linked, topic, graph)
                        inputs[reference_verified] = (linked, (choice, path))
        methods = {}
        for method, (question, (choice, path)) in inputs.items():
            if method == "reviewed_graph_linked":
                result = prediction(question, choice, path, reviewed_graph, reviewed_labels, records, reviewed_locators)
            else:
                result = prediction(question, choice, path, graph, labels, records, locators)
            if use_layout:
                score_layout_prediction(result, row, path, sources)
            else:
                result["correct"] = choice == row["correct_choice"] and result["answer"] == row["answer"]
                result["path_exact"] = path == row["path"]
            methods[method] = result
        traces.append({**row, "retrieved": ranked, "linked_records": linked_records, "methods": methods})

    if args.llm and use_layout:
        evaluate_layout_verification(
            traces, views, sources, graph, labels, records, locators, rows, page_texts, args.checkpoint,
            evidence_ranks, lexical,
        )
        recover_section_candidates(traces, rows, sources, graph, labels, records, locators, args.checkpoint)
        evaluate_discourse_evidence(traces, rows, sources, views, graph, labels, records, locators, args.checkpoint)
        evaluate_record_endpoints(traces, rows, sources, views, graph, labels, records, locators, args.checkpoint)
        evaluate_requested_details(traces, rows, sources, graph, labels, records, locators, args.checkpoint,
                                   layout, positions)
        evaluate_adjacent_records(traces, rows, sources, graph, labels, records, locators, args.checkpoint)
        evaluate_explicit_roles(traces, rows, sources, graph, labels, records, locators, args.checkpoint, layout, positions)
    if use_layout:
        section_graph = evaluate_section_containment(
            traces, rows, records, sources, layout.section_sources, cue_scores, args.checkpoint if args.llm else None,
        )
        if args.llm:
            evaluate_section_records(
                traces, rows, records, sources, layout, positions, section_graph, cue_scores, args.checkpoint,
            )
            verify_section_cue_details(
                traces, records, layout.section_sources, section_graph, cue_scores, args.checkpoint,
            )

    outcomes = {}
    for method in traces[0]["methods"]:
        outcomes[method] = {
            "option_correct": sum(row["methods"][method]["choice"] == row["correct_choice"] for row in traces),
            "correct": sum(row["methods"][method]["correct"] for row in traces),
            "path_exact": sum(row["methods"][method]["path_exact"] for row in traces),
            "answer_and_path": sum(
                row["methods"][method]["correct"] and row["methods"][method]["path_exact"] for row in traces
            ),
            "abstained": sum(row["methods"][method]["choice"] is None for row in traces),
        }
        if use_layout:
            outcomes[method]["literal_answer_and_path"] = sum(
                row["methods"][method]["correct"] and row["methods"][method]["path_exact_literal"]
                for row in traces
            )
        if method in traces[0]["retrieved"]:
            for limit in (1, 5):
                outcomes[method][f"target_at_{limit}"] = sum(
                    row["path"][-1][0] in row["retrieved"][method].get(row["correct_choice"], [])[:limit]
                    for row in traces
                )
            outcomes[method]["duplicate_links"] = sum(
                len(links) == 2 and links["A"] == links["B"]
                for row in traces
                if (links := row["linked_records"].get(method))
            )
    coverage = defaultdict(int)
    for row in questions:
        source, first, second = row["pdf_evidence"]
        target = next(item for item in (first, second) if item["record"] == row["path"][-1][0])
        matched = [
            matches_annotated_source(sources.get(item["record"], (None, None))[0], item)
            if use_layout else titles.get(item["record"]) == item["work"]
            for item in (source, first, second)
        ]
        source_found = matched[0]
        target_found = matched[1] if target is first else matched[2]
        coverage["source"] += source_found
        coverage["target"] += target_found
        coverage["source_and_target"] += source_found and target_found
        coverage["all_three"] += all(matched)
    return {
        "book": BOOK, "pdf_sha256": PDF_SHA256, "questions": len(traces),
        "split": split, "pairs": len(traces) // 2,
        "attribution_mode": args.attribution,
        "indexed_vietnamese_records": len(rows),
        "reranker": args.checkpoint if args.llm else None,
        "reranker_revision": MODEL_REVISION if args.llm else None,
        "recognized_attributions": {"unchanged": len(strict_titles), "adapted": len(titles)},
        "indexed_works": len(set(titles.values())),
        "gold_attribution_coverage": dict(coverage), "methods": outcomes,
    }, traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--pdf", type=Path, default=Path("../group1") / PDF)
    parser.add_argument("--attribution", choices=("legacy", *ATTRIBUTION_MODES, LAYOUT_MODE), default="trailing")
    parser.add_argument("--page-text", type=Path, help="Vietnamese page-text JSONL from the midterm corpus")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--checkpoint", default=MODEL)
    args = parser.parse_args()
    args.page_text = args.page_text or args.corpus.parent / "layers/long-thu-viet.jsonl"
    if args.split == "test":
        if args.annotations is not None:
            parser.error("The test split always uses the frozen test annotations.")
        validate_test_lock(args)
        args.annotations = TEST
    else:
        args.annotations = args.annotations or DEVELOPMENT
    suffix = {"legacy": "", "structured": "-sources"}.get(args.attribution, f"-{args.attribution}")
    args.output = args.output or Path(f"runs/long-thu-{args.split}{suffix}")
    result, traces = run(args)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    (args.output / "metrics.json").write_text(metrics, encoding="utf-8")
    (args.output / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in traces), encoding="utf-8"
    )
    print(metrics, end="")
