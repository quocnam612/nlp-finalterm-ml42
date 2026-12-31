import unittest

from cv18_qa import normalized
from long_thu_layout import link_layout_sources, matches_annotated_source
from long_thu_sources import Citation, PageText
from long_thu_transfer import localize_layout_evidence


def page(*lines):
    return PageText(
        normalized(" ".join(text for text, _, _ in lines)),
        (),
        tuple({"text": text, "left": left, "paragraph": [group]} for text, left, group in lines),
    )


def record(key, text, number, heading):
    return {"id": key, "viet": text, "extra": {"section_viet": heading, "viet_pdf_pages": [number]}}


class LayoutSourceTests(unittest.TestCase):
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
        sources = link_layout_sources(rows, pages, {})
        self.assertEqual(sources["a"][0], sources["b"][0])
        self.assertNotEqual(sources["b"][0].work, sources["c"][0].work)
        self.assertEqual(sources["b"][1], 2)
        evidence = {"source_heading": "1. " + first, "source_heading_page": "1"}
        self.assertTrue(matches_annotated_source(sources["b"][0], evidence))
        self.assertFalse(matches_annotated_source(sources["b"][0], {**evidence, "source_heading_page": "2"}))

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
        sources = link_layout_sources(rows, pages, {"prose": (explicit, 2)})
        self.assertEqual(sources["verse"][0], sources["translation"][0])
        self.assertEqual(sources["verse"][0].antecedent, "intro")
        self.assertEqual(sources["prose"], (explicit, 2))
        self.assertEqual(link_layout_sources(rows, pages, {})["prose"][0].kind, "layout_section")

    def test_story_credit_does_not_attach_to_neighboring_text(self):
        heading = "CHUYỆN NGƯỜI ĐÁNH CÁ"
        lines = [
            ("Người ấy trở về làng.", 28, 2),
            ("Sự tích này do ông Ba thuật lại.", 28, 2),
            ("Ta nay luận về một việc khác.", 28, 3),
        ]
        pages = {1: page(("1. " + heading, 56, 1), *lines)}
        rows = [record(key, text, 1, heading) for key, (text, _, _) in zip(("story", "credit", "prose"), lines)]
        sources = link_layout_sources(rows, pages, {})
        self.assertEqual(sources["story"][0].credit_record, "credit")
        self.assertNotEqual(sources["story"][0].work, sources["prose"][0].work)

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


if __name__ == "__main__":
    unittest.main()
