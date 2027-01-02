import unittest
from itertools import groupby
from unittest.mock import patch

from cv18_qa import normalized
from long_thu_evidence import (
    EvidenceView, adjacent_gain, adjacent_request, anchor_checks, clue_clauses, contrast_checks, contrast_gain,
    detail_gain, detail_request,
    discourse_checks, discourse_gain,
    endpoint_clue, endpoint_gain, evidence_views, explicit_role_gain, explicit_role_request, fulfills_explicit_role,
    has_requested_form, matches_record_form, narrated_outcome, ordered_details, requested_record_form,
    matches_section_detail, section_detail_request, section_record_gain, should_verify_role,
    ordered_evidence_checks, preceding_comparison, preceding_documents, preceding_gain, preceding_in_paragraph,
    prefer_aligned_verse, proposition_check,
    proposition_gain, speech_gain, speech_role,
    verify_anchor, verify_clauses, verify_ordered_page,
)
from long_thu_layout import DocumentLayout, index_layout_sources, matches_annotated_source
from long_thu_sources import Citation, PageText
from long_thu_transfer import (
    INTENT_GRAPH_METHOD, LAYOUT_PROPOSITION_METHOD, PDF, evaluate_section_containment,
    ground_layout_evidence, localize_layout_evidence, recover_section_candidates,
)


def page(*lines):
    return PageText(
        normalized(" ".join(text for text, _, _ in lines)),
        tuple(
            normalized(" ".join(text for text, _, _ in paragraph))
            for _, paragraph in groupby(lines, key=lambda line: line[2])
        ),
        tuple({"text": text, "left": left, "paragraph": [group]} for text, left, group in lines),
    )


def record(key, text, number, heading):
    return {"id": key, "viet": text, "extra": {"section_viet": heading, "viet_pdf_pages": [number]}}


class LayoutSourceTests(unittest.TestCase):
    def test_record_detail_distinguishes_a_quoted_opening_from_a_similar_phrase(self):
        cue = "câu mở bằng cụm “Nay ta nghiệm xét”, rồi nêu lời khuyên"
        request = section_detail_request(cue)
        self.assertEqual(request, ("opening", "nay ta nghiệm xét"))
        self.assertTrue(matches_section_detail(*request, "Nay ta nghiệm xét, việc ấy cần làm."))
        self.assertFalse(matches_section_detail(*request, "Có người nói: nay ta nghiệm xét việc ấy."))

    def test_record_detail_preserves_recurrence_separately_from_quantity(self):
        request = section_detail_request("lời nhắc đọc hai câu mỗi ngày")
        self.assertEqual(request, ("frequency", "ngày"))
        self.assertTrue(matches_section_detail(*request, "Hằng ngày, đọc hai câu."))
        self.assertTrue(matches_section_detail(*request, "Ngày nào cũng đọc hai câu."))
        self.assertFalse(matches_section_detail(*request, "Tự mình đọc hai câu."))
        self.assertFalse(matches_section_detail(*request, "Mỗi tuần đọc hai câu."))

    def test_section_record_requires_the_requested_direction_in_a_definition(self):
        cue = "lời giải về loại quả báo ở đời sau do việc làm đời này"
        form = requested_record_form(cue)
        self.assertEqual(form, "definition")
        self.assertTrue(matches_record_form(
            form, cue, "+ Hai là quả báo đời nay gây nghiệp, đời sau phải chịu.", "", "layout_section", "",
        ))
        self.assertFalse(matches_record_form(
            form, cue, "+ Một là quả báo đời trước gây nghiệp, đời nay phải chịu.", "", "layout_section", "",
        ))

    def test_section_record_uses_the_masked_score_to_localize_preceding_evidence(self):
        current = (2.9, 5.6, 5.4, 3.3)
        actual = (4.9, 3.8, -7.5, 4.8)
        self.assertGreater(section_record_gain(current, actual, preceding=True), 0)
        self.assertEqual(section_record_gain(current, actual, preceding=False), 0)
        self.assertLess(section_record_gain((2.9, 5.6, 1.0, 3.3), actual, preceding=True), 0)

    def test_explicit_quantity_requires_a_record_that_supplies_it(self):
        cue = "vế nêu số người mà con thuyền có thể chở"
        kind, query, marker = detail_request(cue, "Bến này có một chiếc thuyền lớn,")
        self.assertEqual((kind, query), ("slot", cue))
        self.assertIsNotNone(marker.search("chở được năm người mỗi lượt"))
        self.assertIsNone(detail_request(cue, "Mỗi lượt chở được năm người."))
        self.assertLessEqual(detail_gain(kind, (1, 4, 3), (-1, 2, 1)), 0)

    def test_explanation_search_can_replace_an_empty_question(self):
        cue = "lời giải vì sao cửa mở được khi dùng lực nhỏ"
        self.assertEqual(detail_request(cue, "Vì sao?"), ("explanation", "cửa mở được khi dùng lực nhỏ", None))
        self.assertIsNone(detail_request(cue, "Cửa có bản lề quay nhẹ."))
        self.assertGreater(detail_gain("explanation", (-8, -9), (-2, -1)), 0)
        self.assertLessEqual(detail_gain("explanation", (-8, -9), (-5, -1)), 0)

    def test_narrated_outcome_follows_dialogue_in_a_new_printed_paragraph(self):
        dialogue = "Anh mở cửa rồi bước vào phòng."
        outcome = "Bấy giờ người khách mở cửa rồi bước vào phòng."
        cue = "lời kể người khách vào phòng qua cửa"

        def matches(text, paragraph):
            layout = DocumentLayout({1: page(("— " + dialogue, 28, 1), (text, 28, paragraph))})
            return narrated_outcome(
                cue, layout, layout.locate(record("speech", dialogue, 1, "")),
                layout.locate(record("event", text, 1, "")),
            )

        self.assertTrue(matches(outcome, 2))
        self.assertFalse(matches(outcome, 1))
        self.assertFalse(matches("Bấy giờ người khách đóng cửa rồi đi về.", 2))

    def test_translation_clue_checks_the_printed_gloss(self):
        cue = "vế dịch thơ ví lời nói với tiếng sáo"
        comment = "Tiếng sáo vang ra ngoài đồng."
        self.assertEqual(detail_request(cue, comment)[0], "translation")
        self.assertFalse(has_requested_form("translation", comment))
        self.assertTrue(has_requested_form("translation", "Nghĩa là: Lời nói như tiếng sáo."))
        self.assertEqual(detail_gain("translation", (4, 5), (4, 5)), -0.5)

    def test_reported_view_uses_its_local_attribution_and_excludes_a_rejection(self):
        intro = "Có người nói cây cổ thụ do thần trồng."
        claim = "Họ tin rằng cây sẽ không rụng lá."
        next_paragraph = "Nhưng năm rồi cây đã rụng lá."
        layout = DocumentLayout({1: page((intro, 28, 1), (claim, 28, 1), (next_paragraph, 28, 2))})
        start, _ = layout.locate(record("claim", claim, 1, ""))
        next_start, _ = layout.locate(record("reply", next_paragraph, 1, ""))
        attributed = preceding_in_paragraph(layout, start)
        self.assertTrue(has_requested_form("reported_view", claim, attributed))
        self.assertFalse(has_requested_form("reported_view", next_paragraph, preceding_in_paragraph(layout, next_start)))
        self.assertFalse(has_requested_form("reported_view", "Cây không rụng lá, ấy là không phải lẽ vậy.", attributed))

    def test_adjacent_clause_focus_retains_the_outcome_and_drops_its_setup(self):
        self.assertEqual(
            adjacent_request("vế kể kết quả về sau của người đã tập luyện"), ("vế kể kết quả về sau", False),
        )
        self.assertEqual(
            adjacent_request("vế nhắc việc đi qua cầu, mở sang phần nói về ngôi làng"),
            ("vế nhắc việc đi qua cầu", True),
        )
        self.assertIsNone(adjacent_request("lời của người đi qua cầu"))

    def test_adjacent_clause_requires_own_support_and_a_second_signal(self):
        current = (-4, -3, 3)
        self.assertGreater(adjacent_gain(current, (0, 2, 2)), 0)
        self.assertGreater(adjacent_gain(current, (-4, 2, 5)), 0)
        self.assertLessEqual(adjacent_gain(current, (-4, 2, 3)), 0)
        self.assertLessEqual(adjacent_gain(current, (1, -2, 5)), 0)

    def test_lasting_outcome_follows_an_action(self):
        cue = "vế kể kết quả lâu dài sau khi tập luyện lần nữa"
        self.assertEqual(explicit_role_request(cue)[0], "outcome")
        self.assertTrue(should_verify_role("outcome", "Hôm sau người ấy tập như lần trước,", ""))
        self.assertTrue(fulfills_explicit_role("outcome", "Từ đó ông ngủ ngon.", ""))
        self.assertFalse(fulfills_explicit_role("outcome", "Đêm đó ông ngủ ngon.", ""))

    def test_advice_requires_a_directive_and_not_a_condition(self):
        self.assertTrue(should_verify_role("advice", "Vì thấy người ấy lầm đường.", ""))
        self.assertTrue(fulfills_explicit_role("advice", "Ta phải giúp người ấy.", ""))
        self.assertFalse(fulfills_explicit_role("advice", "Phải chi người ấy biết đường.", ""))

    def test_lesson_requires_a_conclusion_with_topic_support(self):
        cue = "lời rút ra từ câu chuyện, nhắc phải đề phòng lửa"
        self.assertEqual(explicit_role_request(cue), ("lesson", "lửa"))
        self.assertTrue(fulfills_explicit_role("lesson", "Một đốm lửa có thể cháy cả nhà.", "Từ đó ta thấy:"))
        self.assertFalse(fulfills_explicit_role("lesson", "Nhà bị cháy.", "Hôm sau nghe tin,"))
        self.assertFalse(fulfills_explicit_role("lesson", "Từ đó ta thấy:", ""))
        self.assertGreater(explicit_role_gain("lesson", (-6,), (-2,)), 0)
        self.assertLessEqual(explicit_role_gain("lesson", (-6,), (-5,)), 0)

    def test_endpoint_context_must_add_evidence_beyond_the_lead_in(self):
        cue = "vế nêu kết quả, sau khi nhắc việc chuẩn bị"
        clue = endpoint_clue(cue)
        self.assertEqual(clue, ("vế nêu kết quả, sau khi nhắc việc chuẩn bị", "việc chuẩn bị"))
        old = (4, 2, 1, 2, 1, 1)
        scope = {"same_page": True, "consecutive": False}
        self.assertLessEqual(endpoint_gain(cue, "lời dẫn", "câu khác", old, (-3, 6, 0, 0, 0, 4), **scope), 0)
        self.assertLessEqual(endpoint_gain(cue, "lời dẫn", "câu khác", old, (2, 6, 5, 0, 0, 4), **scope), 0)
        self.assertGreater(endpoint_gain(cue, "lời dẫn", "câu kết", old, (2, 6, 1, 0, 0, 4), **scope), 0)

    def test_endpoint_keeps_a_record_supported_in_context_against_an_isolated_match(self):
        cue = "vế nêu kết quả"
        old = (3, 6, 1, 3, None, 5)
        alternative = (5, 4, 1, 4, None, 4)
        self.assertLessEqual(endpoint_gain(
            cue, "câu kết", "lời dẫn", old, alternative, same_page=True, consecutive=True,
        ), 0)

    def test_ordered_prose_clue_checks_the_claim_and_its_lead_in_separately(self):
        cue = "lời mô tả sân sau mát quanh năm, sau khi nhắc đến sân trước có nắng gắt"
        current, alternative = "Ở sân trước nắng gắt.", "Sân sau luôn mát mẻ."
        check, prompts = discourse_checks(cue, current, alternative, 1, [])
        self.assertEqual(check, "sequence")
        self.assertEqual([query for _, query, _ in prompts], [
            "lời mô tả sân sau mát quanh năm", "lời mô tả sân sau mát quanh năm",
            "sân trước có nắng gắt", "sân trước có nắng gắt",
        ])
        self.assertGreater(discourse_gain(check, (2, 4, 5, 1)), 0)
        self.assertLessEqual(discourse_gain(check, (2, 4, 1, 5)), 0)
        self.assertIsNone(discourse_checks(cue, current, alternative, 2, ["Một câu khác."]))

    def test_repeated_vow_requires_a_question_and_comparable_earlier_support(self):
        cue = "lời nguyện sẽ trở về giúp người từng gặp nạn"
        earlier = "Ông chỉ mong có dịp trở về cứu những người đã gặp nạn."
        reply = "Đáp rằng: Tôi sẽ trở về giúp những người đó."
        check, _ = discourse_checks(cue, reply, earlier, -2, ["Có ai cứu những người gặp nạn chăng?"])
        self.assertEqual(check, "vow")
        self.assertGreater(discourse_gain(check, (6, 5, 6, 5)), 0)
        self.assertLessEqual(discourse_gain(check, (6, 1, 6, 1)), 0)
        self.assertIsNone(discourse_checks(cue, reply, earlier, -2, ["Ông im lặng."]))
        self.assertIsNone(discourse_checks("lời đáp về cách cứu người", reply, earlier, -2, ["Cứu người thế nào?"]))

    def test_proposition_verification_requires_complete_comparisons(self):
        self.assertEqual(proposition_check("lời phân biệt tác dụng của hai loại cây")[0], "comparison")
        self.assertGreater(proposition_gain("comparison", (0, 4, 0, 4)), 0)
        self.assertLessEqual(proposition_gain("comparison", (0, 4, 0, -2)), 0)

    def test_explanation_verification_requires_support_from_the_continuation(self):
        cue = "lời giải lòng kiên nhẫn được đặt lên trước trong ba đức tính"
        self.assertEqual(proposition_check(cue), ("explanation", "lòng kiên nhẫn được đặt lên trước"))
        self.assertGreater(proposition_gain("explanation", (2, -1, -4, -1, 2, -2)), 0)
        self.assertLessEqual(proposition_gain("explanation", (2, -1, -4, -1, 2, 2)), 0)

    def test_preceding_context_stops_at_the_source_boundary_and_masks_only_the_record(self):
        source = Citation("Bài kệ", "", 0, 0, False)
        other = Citation("Bài khác", "", 0, 0, False)
        view = EvidenceView("Hai người cùng chung việc.", role="Vế trong bài")
        prior = [
            record("unrelated", "Ở mục khác.", 1, other.work),
            record("first", "Một người làm ra,", 1, source.work),
            record("second", "một người đi mua,", 2, source.work),
        ]
        sources = {"unrelated": (other, 1), "first": (source, 1), "second": (source, 2), "third": (source, 2)}
        anchor, full, masked = preceding_documents(view, "third", prior, sources)
        self.assertIn("Một người làm ra, một người đi mua,", full)
        self.assertNotIn("Ở mục khác.", full)
        self.assertEqual(full.replace(anchor, "[đã ẩn]"), masked)
        self.assertIsNone(preceding_comparison(
            "vế kệ nói về hai người", view, view, sources["third"], sources["unrelated"],
        ))

    def test_preceding_scores_require_the_marked_record_to_contribute(self):
        current = (1, 0, 1, 0, 1, 0, 1)
        self.assertGreater(preceding_gain("verse", current, (5, 0, 5, 0, 5, 0, -1)), 0)
        self.assertLessEqual(preceding_gain("verse", current, (5, 5, 5, 5, 5, 5, 2)), 0)
        self.assertEqual(preceding_gain("adjacent_page", current, (5, 0, 5, 0, 5, 0, -1)), 0)

    def test_speech_recovery_checks_role_and_semantic_support(self):
        marker = speech_role("lời sám hối của người từng làm hại sinh vật")
        self.assertIsNotNone(marker.search(normalized("Kế sám hối phát lời đại nguyện")))
        self.assertIsNone(marker.search(normalized("Nghề của ta chính do sát hại các loài mà được")))
        self.assertIsNone(speech_role("chuyện một người đi xa rồi trở về"))
        self.assertEqual(speech_gain((3, 2), (-1, 6)), 0)
        self.assertGreater(speech_gain((3, 2), (1, 5)), 0)

    def test_verse_comparison_controls_candidate_order(self):
        cue = "câu kệ nhắc rằng khách đi đêm khó thấy đường"
        first = EvidenceView("Đường xa có bạn", role="Vế trong bài")
        second = EvidenceView("Đêm tối khó tìm đường", role="Vế trong bài")
        checks = contrast_checks(cue, first, second)
        self.assertIn(f"Bản ghi 1: {first.text}", checks[0][2])
        self.assertIn(f"Bản ghi 1: {second.text}", checks[1][2])
        self.assertEqual(checks[2][1], "khách đi đêm khó thấy đường")
        self.assertGreater(contrast_gain(cue, (2, -1, 1, -2)), 0)
        self.assertLessEqual(contrast_gain(cue, (2, 1, 1, -2)), 0)

    def test_analogy_comparison_requires_the_connection(self):
        cue = "lời giải ví lời hứa với hạt giống"
        first = EvidenceView("Người ta gieo hạt giống.")
        second = EvidenceView("Lời hứa cũng như hạt giống, phải chăm mới có quả.")
        self.assertEqual(len(contrast_checks(cue, first, second)), 4)
        self.assertLessEqual(contrast_gain(cue, (0, 3, -2, -1)), 0)
        self.assertGreater(contrast_gain(cue, (0, 3, -2, 1)), 0)

    def test_anchor_context_stays_within_the_source_and_masks_only_the_record(self):
        first = Citation("Một mục", "", 0, 0, False)
        other = Citation("Mục khác", "", 0, 0, False)
        rows = [
            record("different", "Đoạn nguồn khác.", 1, other.work),
            record("prior", "Người đi xa,", 1, first.work),
            record("anchor", "tìm chỗ trú.", 1, first.work),
        ]
        pages = {1: page(("Người đi xa, tìm chỗ trú.", 0, 1))}
        sources = {"different": (other, 1), "prior": (first, 1), "anchor": (first, 1)}
        checks = anchor_checks(EvidenceView("tìm chỗ trú."), rows[-1], rows[:-1], sources, pages)
        self.assertEqual(checks[0][1], "tìm chỗ trú.")
        self.assertIn("Người đi xa,", checks[2][1])
        self.assertNotIn("nguồn khác", checks[2][1])
        self.assertEqual(checks[3][1], checks[2][1].replace("tìm chỗ trú.", "[đã ẩn]"))

    def test_anchor_verification_requires_evidence_beyond_the_context(self):
        scores = {
            "lead": (1.0, 3.5, 0.5, -5.0),
            "fragment": (-1.0, 7.0, 8.0, 0.0),
            "echo": (1.0, 3.5, 6.0, 5.0),
        }
        self.assertEqual(verify_anchor(list(scores), scores), "lead")
        scores["answer"] = (0.5, 2.5, 5.5, 0.5)
        self.assertEqual(verify_anchor(list(scores), scores), "answer")

    def test_ordered_page_verification_requires_context_and_endpoint_detail(self):
        details = ordered_details(clue_clauses(
            "lời đáp ngay sau lời mời của chủ nhà, xin nghỉ qua đêm ở sân trước",
        ))
        self.assertEqual(details, ["xin nghỉ qua đêm ở sân trước"])
        source = Citation("Lời kể", "", 0, 0, False)
        other = Citation("Lời kể khác", "", 0, 0, False)
        sources = {
            "current": (source, 1), "response": (source, 2), "lead": (source, 2), "elsewhere": (other, 2),
        }
        prior = [
            record("elsewhere", "Một câu chuyện khác.", 1, other.work),
            record("current", "Chủ nhà mời khách vào,", 1, source.work),
            record("empty", "", 1, source.work),
        ]
        full, masked = ordered_evidence_checks(EvidenceView("xin nghỉ ở sân trước."), "response", prior, sources)
        self.assertIn("Chủ nhà mời khách vào,", full[1])
        self.assertNotIn("Một câu chuyện khác", full[1])
        self.assertNotIn("xin nghỉ ở sân trước.", masked[1])
        scores = {"current": (2, 0, 3), "lead": (6, 2, -1), "elsewhere": (8, 2, 4), "response": (6, 5, 2)}
        self.assertEqual(verify_ordered_page("current", list(scores), scores, sources), "current")
        scores["response"] = (6, 2, 2)
        self.assertEqual(verify_ordered_page("current", list(scores), scores, sources), "response")

    def test_clause_split_keeps_two_readable_parts(self):
        self.assertEqual(
            clue_clauses("người đi tìm hạt giống và người sửa lại cổng làng"),
            ["người đi tìm hạt giống", "người sửa lại cổng làng"],
        )
        self.assertEqual(clue_clauses("chuyện trồng cây và tưới nước"), [])

    def test_clause_verification_requires_all_parts_and_independent_evidence(self):
        cue = "người đi tìm hạt giống và người sửa lại cổng làng"
        choices = [{"label": "A", "text": cue, "record": "partial"}]
        candidates = {"A": ["partial", "borrowed", "other-page", "weaker", "complete"]}
        views = {
            "partial": EvidenceView("Tìm được hạt giống."),
            "borrowed": EvidenceView("Khi tới làng,", (("partial", "tìm được hạt giống."),)),
            "other-page": EvidenceView("Sửa cổng trước khi đi tìm giống."),
            "weaker": EvidenceView("Họ sửa lại cổng và có thể tìm được hạt giống."),
            "complete": EvidenceView("Họ tìm hạt giống rồi sửa lại cổng làng."),
        }
        sources = {record: (None, 2 if record == "other-page" else 1) for record in views}
        scores = {cue: {
            "partial": (-2, 3), "borrowed": (5, 5), "other-page": (5, 5), "weaker": (4, 2.9), "complete": (2, 4),
        }}
        anchor_scores = {cue: {"borrowed": (-1, 1)}}
        result = verify_clauses(choices, candidates, scores, anchor_scores, views, sources)
        self.assertEqual(result[0]["record"], "complete")
        anchor_scores[cue]["borrowed"] = (3, -1)
        result = verify_clauses(choices, candidates, scores, anchor_scores, views, sources)
        self.assertEqual(result[0]["record"], "borrowed")
        scores[cue]["partial"] = (1, 3)
        self.assertEqual(verify_clauses(choices, candidates, scores, anchor_scores, views, sources), choices)

    def test_section_carries_across_pages_and_stops_at_next_heading(self):
        first, second = "VIỆC LÀM VƯỜN", "VIỆC DẠY TRẺ"
        pages = {
            1: page(("1. " + first, 52, 1), ("Hãy giữ hạt giống.", 28, 2)),
            2: page(("Mùa sau đem gieo.", 28, 1), ("2. " + second, 52, 1), ("Trẻ cần được học.", 28, 1)),
        }
        rows = [
            record("a", "Hãy giữ hạt giống.", 1, first),
            record("b", "Mùa sau đem gieo.", 2, first),
            record("c", "Trẻ cần được học.", 2, second),
        ]
        sources, _, _, _ = index_layout_sources(rows, pages, {})
        self.assertEqual(sources["a"][0], sources["b"][0])
        self.assertNotEqual(sources["b"][0].work, sources["c"][0].work)
        self.assertEqual(sources["b"][1], 2)
        evidence = {"source_heading": "1. " + first, "source_heading_page": "1"}
        self.assertTrue(matches_annotated_source(sources["b"][0], evidence))
        self.assertFalse(matches_annotated_source(sources["b"][0], {**evidence, "source_heading_page": "2"}))

    def test_volume_introduction_is_separate_from_the_previous_sections(self):
        first, second = "VIỆC LÀM VƯỜN", "CÁCH GIEO HẠT"
        title = "II - QUYỂN 2 - CHỨC QUỐC HỌC TẤN SĨ (Ông Vương Nhựt Hưu"
        credit = "Soạn)"
        closing = "HẾT QUYỂN MỘT"
        pages = {
            1: page(("1. " + first, 56, 1), ("Hãy giữ hạt giống.", 28, 2)),
            2: page(
                ("Mùa sau đem gieo.", 28, 1), (closing, 120, 2), (title, 56, 3), (credit, 56, 3),
                ("Có nhiều bản dịch của cùng một sách.", 28, 4), ("Tôi đã đối chiếu các bản in.", 28, 4),
                ("1. " + second, 56, 5), ("Hạt cần đất ẩm.", 28, 6),
            ),
        }
        rows = [
            record("body", "Hãy giữ hạt giống.", 1, first),
            record("last", "Mùa sau đem gieo.", 2, first),
            record("closing", closing, 2, first),
            record("title", title + " " + credit, 2, ""),
            record("opening", "Có nhiều bản dịch của cùng một sách.", 2, ""),
            record("quotation", "Tôi đã đối chiếu các bản in.", 2, ""),
            record("new", "Hạt cần đất ẩm.", 2, second),
        ]
        quote = Citation("Lời trích", "bản in", 0, 0, False)
        sources, layout, _, _ = index_layout_sources(rows, pages, {"quotation": (quote, 2)})
        self.assertEqual(sources["last"][0], sources["body"][0])
        self.assertNotIn("closing", layout.section_sources)
        self.assertNotIn("title", layout.section_sources)
        self.assertEqual(sources["opening"][0].marker, title + " " + credit)
        self.assertEqual(sources["opening"][0].work, "Quyển 2 [tr. 2]")
        self.assertEqual(layout.section_sources["quotation"], sources["opening"])
        self.assertEqual(sources["quotation"], (quote, 2))
        self.assertEqual(sources["new"][0].marker, "1. " + second)

    def test_back_matter_uses_printed_sections_and_retains_explicit_quotations(self):
        volume, afterword = "VIỆC LÀM VƯỜN", "LỜI BẠT"
        story, closing = "CHUYỆN NGƯỜI TRỒNG CÂY (ở làng xưa)", "LỜI KẾT"
        pages = {
            1: page(
                ("1. " + volume, 56, 1), ("Hãy giữ hạt giống.", 28, 2), ("HẾT QUYỂN 1", 120, 3),
                (afterword, 56, 4), ("Lời tựa của người biên soạn.", 28, 5),
                (story, 56, 6), ("Nhân vật chăm cây mỗi ngày.", 28, 7),
                (story, 56, 8), ("Mùa hè đến.", 28, 9),
            ),
            2: page(
                ("Cây bắt đầu ra trái.", 28, 1), ("Người ấy đem trái ra chợ.", 28, 2),
                ("NHẮC LỜI PHẬT", 145, 4), ("Người ấy dẫn lời kinh.", 28, 5),
                (closing, 56, 6), ("Toàn bộ sách nói về cách sống.", 28, 7),
            ),
        }
        pages = {
            number: PageText(contents.text, contents.paragraphs, tuple(
                {**line, "top": 30 + 35 * index} for index, line in enumerate(contents.lines)
            ))
            for number, contents in pages.items()
        }
        rows = [
            record("body", "Hãy giữ hạt giống.", 1, volume),
            record("afterword", "Lời tựa của người biên soạn.", 1, afterword),
            record("start", "Nhân vật chăm cây mỗi ngày.", 1, afterword),
            record("summer", "Mùa hè đến.", 1, afterword),
            record("fruit", "Cây bắt đầu ra trái.", 2, afterword),
            record("market", "Người ấy đem trái ra chợ.", 2, afterword),
            record("quotation", "Người ấy dẫn lời kinh.", 2, afterword),
            record("closing", "Toàn bộ sách nói về cách sống.", 2, afterword),
        ]
        quotation = Citation("Kinh Thơ", "lời kinh", 0, 0, False)
        mention = Citation("Tên sách", "Toàn bộ sách", 0, 0, False, kind="self_reference")
        sources, _, _, _ = index_layout_sources(rows, pages, {"quotation": (quotation, 2), "closing": (mention, 2)})
        self.assertEqual(sources["body"][0].marker, "1. " + volume)
        self.assertEqual(sources["afterword"][0].marker, afterword)
        self.assertEqual(sources["start"][0].marker, story)
        self.assertEqual(sources["summer"], sources["start"])
        self.assertEqual(sources["fruit"], (sources["start"][0], 2))
        self.assertEqual(sources["market"], sources["fruit"])
        self.assertEqual(sources["quotation"], (quotation, 2))
        self.assertEqual(sources["closing"][0].marker, closing)

    def test_verse_scope_includes_translation_and_ends_when_prose_resumes(self):
        heading = "CHUYỆN NGƯỜI TRỒNG CÂY"
        lines = [
            ("Người ấy có làm bài kệ nói:", 28, 2),
            ("Cây già bóng rộng.", 203, 3),
            ("Gió chiều thổi nhẹ.", 199, 3),
        ]
        pages = {
            1: page(("1. " + heading, 56, 1), *lines),
            2: page(
                ("Nghĩa là", 244, 1), ("Bóng cây rất rộng.", 205, 1),
                ("Gió chiều thổi êm.", 188, 1), ("Hôm sau họ kể một chuyện khác.", 28, 2),
            ),
        }
        rows = [
            record("intro", lines[0][0], 1, heading), record("verse", lines[1][0], 1, heading),
            record("translation", "Bóng cây rất rộng.", 2, heading),
            record("prose", "Hôm sau họ kể một chuyện khác.", 2, heading),
        ]
        explicit = Citation("Kinh Thơ", "ghi", 0, 0, False)
        sources, layout, positions, scopes = index_layout_sources(rows, pages, {"prose": (explicit, 2)})
        self.assertEqual(sources["verse"][0], sources["translation"][0])
        self.assertEqual(sources["verse"][0].antecedent, "intro")
        self.assertEqual(sources["prose"], (explicit, 2))
        self.assertEqual(layout.section_sources["translation"], layout.section_sources["prose"])
        self.assertEqual(layout.section_sources["translation"][0].kind, "layout_section")
        self.assertEqual(index_layout_sources(rows, pages, {})[0]["prose"][0].kind, "layout_section")
        views = evidence_views(rows, layout, positions, scopes, pages, sources)
        self.assertEqual(views["verse"].gloss, ("Bóng cây rất rộng.",))
        self.assertEqual(views["intro"].role, "Lời dẫn trước bài")
        self.assertEqual(views["translation"].role, "Bản dịch")
        candidates = ["translation", "verse"]
        self.assertEqual(
            prefer_aligned_verse("câu kệ tả bóng cây", "translation", candidates, views, sources), "verse",
        )
        self.assertEqual(
            prefer_aligned_verse("bản dịch câu kệ tả bóng cây", "translation", candidates, views, sources),
            "translation",
        )

    def test_section_question_can_follow_the_parent_of_an_embedded_quote(self):
        section = Citation("Mục truyện", "MỤC TRUYỆN", 0, 0, False, kind="layout_section", heading_page=1)
        other = Citation("Mục khác", "MỤC KHÁC", 0, 0, False, kind="layout_section", heading_page=3)
        quote = Citation("Bài kệ", "bài kệ rằng", 0, 0, False, kind="verse")
        sources = {"topic": (section, 1), "target": (quote, 2), "foil": (other, 3)}
        sections = {**sources, "target": (section, 2)}
        rows = [record(key, key, p, citation.work) for key, (citation, p) in sections.items()]
        for row in rows:
            row["extra"]["viet_file"] = PDF
        stem = "Đoạn nào nằm trong cùng mục? Cho biết số trang PDF của đoạn đó."
        citation = f"work:{section.work}"
        question = {
            "id": "section", "question": stem, "question_stem": stem, "topic": "topic",
            "choices": [{"label": "A", "record": "target"}, {"label": "B", "record": "foil"}],
            "answer": 2, "correct_choice": "A", "methods": {"adapted_graph_linked": {"choice": None}},
            "path": (("topic", "attributes_to_work", citation), (citation, "quoted_in_passage", "target"),
                     ("target", "on_pdf_page", f"{PDF}#page=2")),
        }
        quotation_question = {**question, "question_stem": "Đoạn nào có cùng nguồn? Cho biết số trang PDF.",
                              "methods": {"adapted_graph_linked": {"choice": None}}}
        records = {row["id"]: row for row in rows}
        evaluate_section_containment([question, quotation_question], rows, records, sources, sections, {}, None)
        self.assertTrue(question["methods"][INTENT_GRAPH_METHOD]["path_exact"])
        self.assertIsNone(quotation_question["methods"][INTENT_GRAPH_METHOD]["choice"])

    def test_story_credit_does_not_attach_to_neighboring_text(self):
        heading = "CHUYỆN NGƯỜI ĐÁNH CÁ"
        lines = [
            ("Người ấy trở về làng.", 28, 2),
            ("Sự tích này do ông Ba thuật lại.", 28, 2),
            ("Ta nay luận về một việc khác.", 28, 3),
        ]
        pages = {1: page(("1. " + heading, 56, 1), *lines)}
        rows = [record(key, text, 1, heading) for key, (text, _, _) in zip(("story", "credit", "prose"), lines)]
        sources, _, _, _ = index_layout_sources(rows, pages, {})
        self.assertEqual(sources["story"][0].credit_record, "credit")
        self.assertNotEqual(sources["story"][0].work, sources["prose"][0].work)

    def test_sentence_view_extends_only_the_unfinished_clause(self):
        heading = "LỜI KHUYÊN KHI ĐI XA"
        lines = [
            ("Hãy đem theo áo mưa,", 28, 2),
            ("để khỏi ướt khi qua đèo.", 28, 2),
            ("Đường rẽ ở cuối làng.", 28, 2),
        ]
        pages = {1: page(("1. " + heading, 56, 1), *lines)}
        rows = [record(key, text, 1, heading) for key, (text, _, _) in zip(("advice", "result", "turn"), lines)]
        sources, layout, positions, scopes = index_layout_sources(rows, pages, {})
        views = evidence_views(rows, layout, positions, scopes, pages, sources)
        self.assertEqual(views["advice"].text, "Hãy đem theo áo mưa,")
        self.assertEqual(views["advice"].continuation, (("result", "để khỏi ướt khi qua đèo."),))
        self.assertEqual(views["turn"].text, "Đường rẽ ở cuối làng.")

    def test_unbalanced_verse_has_no_guessed_line_translation(self):
        heading = "CHUYỆN NGƯỜI TRỒNG CÂY"
        lines = [
            ("Người ấy có làm bài kệ nói:", 28, 2),
            ("Cây già bóng rộng.", 203, 3),
            ("Gió chiều thổi nhẹ.", 199, 3),
            ("Nghĩa là", 244, 4),
            ("Bóng cây rất rộng, gió chiều thổi êm.", 205, 4),
        ]
        pages = {1: page(("1. " + heading, 56, 1), *lines)}
        rows = [
            record(str(index), text, 1, heading)
            for index, (text, _, _) in enumerate(lines) if index != 3
        ]
        sources, layout, positions, scopes = index_layout_sources(rows, pages, {})
        views = evidence_views(rows, layout, positions, scopes, pages, sources)
        self.assertEqual(views["1"].role, "Dòng mở đầu của bài")
        self.assertEqual(views["1"].gloss, ())
        self.assertEqual(views["4"].role, "Bản dịch")

    def test_evidence_reranking_keeps_the_selected_source_and_page(self):
        first = Citation("Một bài kệ", "", 0, 0, False)
        second = Citation("Bài kệ khác", "", 0, 0, False)
        sources = {
            "topic": (first, 1), "selected": (first, 1), "support": (first, 1),
            "translation": (first, 2), "different": (second, 1),
        }
        question = {"topic": "topic", "choices": [{"label": "A", "text": "gợi ý", "record": "selected"}]}
        scores = {"gợi ý": {"topic": 10, "translation": 9, "different": 8, "support": 3, "selected": 1}}
        ranked, linked = localize_layout_evidence(question, sources, scores)
        self.assertEqual(ranked["A"], ["support", "selected"])
        self.assertEqual(linked["choices"][0]["record"], "support")

    def test_grounding_changes_page_only_with_stronger_support(self):
        source = Citation("Một bài kệ", "", 0, 0, False)
        other = Citation("Bài khác", "", 0, 0, False)
        sources = {
            "topic": (source, 1), "first": (source, 1), "second": (source, 2), "other": (other, 2),
        }
        question = {"topic": "topic", "choices": [{"label": "A", "text": "gợi ý", "record": "first"}]}
        views = {key: EvidenceView(key) for key in sources}
        support = {"gợi ý": {"topic": 10, "other": 9, "first": 1, "second": 2}}
        _, linked = ground_layout_evidence(question, sources, views, support, support)
        self.assertEqual(linked["choices"][0]["record"], "first")
        support["gợi ý"]["second"] = 4
        ranked, linked = ground_layout_evidence(question, sources, views, support, support)
        self.assertEqual(ranked["A"], ["second", "first"])
        self.assertEqual(linked["choices"][0]["record"], "second")

    def test_section_recovery_requires_stronger_evidence_for_both_clues(self):
        previous = LAYOUT_PROPOSITION_METHOD
        units = (
            ("topic", "Đoạn đã cho", 2, "Mục một"),
            ("old_a", "Gợi ý A gần nghĩa", 2, "Mục một"),
            ("new_b", "Gợi ý B đúng", 3, "Mục một"),
            ("new_a", "Gợi ý A đúng", 3, "Mục hai"),
            ("old_b", "Gợi ý B gần nghĩa", 9, "Mục xa"),
        )
        rows = [record(key, text, number, heading) for key, text, number, heading in units]
        sources = {
            key: (Citation(heading, "", 0, 0, False, kind="layout_section"), number)
            for key, _, number, heading in units
        }
        trace = {
            "id": "example", "topic": "topic", "choices": [{"label": label, "text": label} for label in ("A", "B")],
            "linked_records": {previous: {"A": "old_a", "B": "old_b"}},
            "methods": {previous: {}}, "retrieved": {previous: {}},
        }
        support = {
            ("A", "Gợi ý A gần nghĩa"): 1, ("A", "Gợi ý A đúng"): 5,
            ("B", "Gợi ý B gần nghĩa"): 2, ("B", "Gợi ý B đúng"): 5,
        }

        def score(examples, *_):
            return [support.get((cue, document), -5) for _, cue, document in examples]

        with patch("long_thu_transfer.score_compatibility", score), patch(
            "long_thu_transfer.save_layout_revision",
        ) as save:
            recover_section_candidates([trace], rows, sources, {}, {}, {}, {}, "mock")
            self.assertEqual([item["record"] for item in save.call_args.args[4]], ["new_a", "new_b"])
            support["B", "Gợi ý B đúng"] = 2
            recover_section_candidates([trace], rows, sources, {}, {}, {}, {}, "mock")
            self.assertEqual([item["record"] for item in save.call_args.args[4]], ["old_a", "old_b"])

    def test_continuation_cannot_claim_its_own_evidence_as_an_earlier_record(self):
        source = Citation("Lời khuyên", "", 0, 0, False)
        sources = {"topic": (source, 1), "prefix": (source, 1), "action": (source, 1)}
        question = {"topic": "topic", "choices": [{"label": "A", "text": "gợi ý", "record": "action"}]}
        views = {
            "prefix": EvidenceView("Nếu gặp khó khăn,", (("action", "hãy nhờ người giúp."),)),
            "action": EvidenceView("hãy nhờ người giúp."),
        }
        exact = {"gợi ý": {"prefix": -1, "action": 2}}
        grounded = {"gợi ý": {"prefix": 5, "action": 2}}
        ranked, linked = ground_layout_evidence(question, sources, views, exact, grounded)
        self.assertEqual(ranked["A"][0], "action")
        self.assertEqual(linked["choices"][0]["record"], "action")
        question["choices"][0]["record"] = "prefix"
        exact["gợi ý"]["prefix"], exact["gợi ý"]["action"] = 2, -1
        grounded["gợi ý"]["prefix"], grounded["gợi ý"]["action"] = 2, 5
        _, linked = ground_layout_evidence(question, sources, views, exact, grounded)
        self.assertEqual(linked["choices"][0]["record"], "prefix")


if __name__ == "__main__":
    unittest.main()
