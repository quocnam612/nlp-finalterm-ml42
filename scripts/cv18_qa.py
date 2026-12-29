"""Build and validate a Vietnamese QA set and its evidence graph."""

import argparse
import hashlib
import json
import random
import unicodedata
from collections import defaultdict
from functools import cache
from pathlib import Path
from subprocess import check_output
from xml.etree import ElementTree

from pq_pilot import execute


def han_only(text):
    return "".join(char for char in text if "CJK UNIFIED IDEOGRAPH" in unicodedata.name(char, ""))


def locator(record, page=None):
    pages = record["extra"]["pdf_pages"]
    if page is not None and page not in pages:
        raise ValueError(f"PDF page {page} is outside corpus record {record['id']}: {pages}")
    return {"record": record["id"], "file": record["file"], "pdf_pages": [page] if page else pages}


def normalized(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def verify_pdfs(questions, root, reviewed_scan):
    """Check text-layer evidence and the identity of the visually reviewed scan."""
    reviewed_lines = {line["record"]: line for line in reviewed_scan.get("lines", [])}

    @cache
    def page_text(file, page, mode):
        return check_output(
            ["pdftotext", "-f", str(page), "-l", str(page), mode, str(root / file), "-"],
            text=True, encoding="utf-8",
        )

    @cache
    def vertical_han(file, page):
        document = ElementTree.fromstring(page_text(file, page, "-bbox"))
        columns = defaultdict(list)
        for word in document.findall(".//{*}word"):
            han = han_only(word.text or "")
            if han:
                columns[round(float(word.attrib["xMin"]), 1)].append((float(word.attrib["yMin"]), han))
        return "".join(han for column in sorted(columns, reverse=True) for _, han in sorted(columns[column]))

    @cache
    def file_hash(file):
        with (root / file).open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    for question in questions:
        reviews = []
        endpoint_evidence = [question["evidence"][0][0], question["evidence"][-1][0]]
        if control := question.get("shortcut_control"):
            endpoint_evidence.append(control["foil_evidence"])
        for evidence in endpoint_evidence:
            file, pages = evidence["file"], evidence["pdf_pages"]
            page, = pages
            if evidence["record"] in reviewed_lines:
                reviewed = reviewed_lines[evidence["record"]]
                if (
                    file != reviewed_scan["file"] or page != reviewed_scan["pdf_page"]
                    or file_hash(file) != reviewed_scan["sha256"]
                    or any(reviewed[key] != evidence[key] for key in ("han", "viet"))
                ):
                    raise ValueError(f"Visually reviewed scan changed: {question['id']} {evidence}")
                method = "visual_review_of_pinned_scan"
            else:
                raw = page_text(file, page, "-raw")
                if "han" in evidence:
                    han = vertical_han(file, page) if evidence.get("vertical") else han_only(raw)
                    if evidence["han"] not in han:
                        raise ValueError(f"Hán text missing from PDF: {question['id']} {evidence}")
                text = normalized(raw)
                if "viet" in evidence and normalized(evidence["viet"]) not in text:
                    raise ValueError(f"Vietnamese excerpt missing from PDF: {question['id']} {evidence}")
                if "work" in evidence and normalized(f"Sách {evidence['work']} viết") not in text:
                    raise ValueError(f"Work attribution missing from PDF: {question['id']} {evidence}")
                if "attribution_pdf_page" in evidence:
                    header = page_text(file, evidence["attribution_pdf_page"], "-raw")
                    attribution = normalized(f"Sách {evidence['attributed_work']} viết")
                    if attribution not in normalized(header):
                        raise ValueError(f"Attribution missing from PDF: {question['id']} {evidence}")
                method = "pdf_text_layer"
            reviews.append({"record": evidence["record"], "file": file, "page": page, "method": method})
        question["pdf_reviews"] = reviews[:2]
        if control:
            control["foil_pdf_review"] = reviews[2]


def add_contrastive_choices(questions, records, controls):
    """Attach real, evidence-backed alternatives while keeping gold QA paths unchanged."""
    by_id = {row["id"]: row for row in questions}
    if "first_choice_ids" in controls:
        first_choice = set(controls["first_choice_ids"])
        if first_choice - by_id.keys():
            raise ValueError("Unknown item in first-choice assignment.")
        positions = [int(row["id"] not in first_choice) for row in questions]
    else:
        positions = [0, 1] * (len(questions) // 2) + [0] * (len(questions) % 2)
        random.Random(42).shuffle(positions)
    for question, correct_index in zip(questions, positions, strict=True):
        identifier = question["id"]
        foil_id = controls["foils"][identifier]
        gold = question["evidence"][-1][0]
        foil = by_id.get(foil_id)
        if foil:
            if foil["family"] == question["family"] or foil["evidence_type"] != question["evidence_type"]:
                raise ValueError(f"Expected a foil from another family of the same type: {identifier}")
            foil_evidence = foil["evidence"][-1][0]
        else:
            reference = controls["foil_records"][foil_id]
            record = records[reference["record"]]
            foil_evidence = {
                **locator(record, reference["page"]), "han": han_only(record["han"]), "viet": record["viet"],
            }
        if foil_evidence["record"] == gold["record"] or foil_evidence["file"] != gold["file"]:
            raise ValueError(f"Expected distinct passages from the same answer edition: {identifier}")

        options = [gold, foil_evidence] if correct_index == 0 else [foil_evidence, gold]
        page_answer = isinstance(question["answer"], int)
        if "han" in gold:
            title = records[gold["record"]]["book"]
            stem = f"Đối chiếu đoạn Vi Chánh đã cho với bản {title}. Vế nào trong hai phương án được dẫn ở đoạn đó?"
            if foil_evidence["han"] in han_only(records[question["topic"]]["han"]):
                raise ValueError(f"Both Hán alternatives appear in the supplied passage: {identifier}")
            gold_cue, foil_cue = gold["han"], foil_evidence["han"]
            answer_instruction = "Ghi số trang PDF của vế đó." if page_answer else "Chép phần dịch nghĩa của vế đó."
        else:
            stem = "Hai đoạn dưới đây được Vi Chánh dẫn từ hai sách khác nhau. Đoạn nào dẫn cùng sách với đoạn chủ đề?"
            if gold["work"] == foil_evidence["work"]:
                raise ValueError(f"Both passages cite the same work: {identifier}")
            gold_cue, foil_cue = (controls["shared_work_cues"][qid] for qid in (identifier, foil_id))
            answer_instruction = (
                "Ghi số trang PDF của đoạn đó." if page_answer else "Chép vế tiếng Việt ứng với nhận định đã chọn."
            )
        foil_answer = foil_evidence["pdf_pages"][0] if page_answer else foil_evidence["viet"]
        if normalized(str(question["answer"])) == normalized(str(foil_answer)):
            raise ValueError(f"Both alternatives have the same answer: {identifier}")
        cues = [gold_cue, foil_cue] if correct_index == 0 else [foil_cue, gold_cue]
        question["question_stem"] = f"{stem} {answer_instruction}"
        question["choices"] = [
            {"label": label, "text": cue, "record": option["record"]}
            for label, cue, option in zip("AB", cues, options, strict=True)
        ]
        choices = "\n".join(f"{choice['label']}. {choice['text']}" for choice in question["choices"])
        question["open_ended_question"] = question["question"]
        question["question"] = f"{question['question_stem']}\n{choices}"
        question["shortcut_control"] = {
            "correct_option": "AB"[correct_index],
            "foil_answer": foil_answer,
            "foil_evidence": foil_evidence,
            "foil_topic": foil["topic"] if foil else None,
            "foil_question": foil_id if foil else None,
        }


def build(corpus_path, seed_path, open_ended=False):
    seed = json.loads(seed_path.read_text(encoding="utf-8"))
    record_ids = {
        alignment[key] for alignment in seed["alignments"] for key in ("citation", "parallel")
    }
    citation_pairs = seed.get("citation_pairs", [])
    record_ids.update(pair[key] for pair in citation_pairs for key in ("source", "target"))
    controls = seed.get("contrastive")
    if controls and not open_ended:
        record_ids.update(row["record"] for row in controls["foil_records"].values())
    records = {}
    with corpus_path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["id"] in record_ids:
                if row["id"] in records:
                    raise ValueError(f"Duplicate corpus record: {row['id']}")
                records[row["id"]] = row
    if records.keys() != record_ids:
        raise ValueError(f"Missing corpus records: {sorted(record_ids - records.keys())}")

    alignments = {}
    families = {}
    pairs = {}
    labels = {}
    edges = {}
    for alignment in seed["alignments"]:
        excerpt = alignment["excerpt"]
        citation = records[alignment["citation"]]
        parallel = records[alignment["parallel"]]
        anchor = han_only(parallel["han"])
        citation_anchor = alignment.get("citation_han", anchor)
        if (
            excerpt in alignments or citation["file"] == parallel["file"]
            or len(anchor) < 4 or len(citation_anchor) < 4
            or citation_anchor not in han_only(citation["han"])
            or (citation_anchor != anchor and not alignment.get("variant_note"))
            or parallel["viet_type"] != "dich_sat" or not (parallel["viet"] or "").strip()
        ):
            raise ValueError(f"Invalid cross-edition alignment: {alignment}")
        original_evidence = {
            **locator(citation, alignment.get("citation_page")), "han": citation_anchor, "vertical": True,
        }
        if "attribution_page" in alignment:
            page = alignment["attribution_page"]
            locator(citation, page)
            original_evidence.update(attribution_pdf_page=page, attributed_work=alignment["attributed_work"])
        target_evidence = {
            **locator(parallel, alignment.get("parallel_page")), "han": anchor, "viet": parallel["viet"],
        }
        if "variant_note" in alignment:
            original_evidence["variant_note"] = alignment["variant_note"]
        first = (citation["id"], "contains_excerpt", excerpt)
        second = (excerpt, "aligns_to_passage", parallel["id"])
        alignments[excerpt] = (first, second)
        families[excerpt] = alignment.get("family", citation["id"])
        labels[excerpt] = anchor
        edges[first] = [original_evidence]
        edges[second] = [original_evidence, target_evidence]
        translation = f"translation:{parallel['id']}"
        labels[translation] = parallel["viet"]
        edges[parallel["id"], "has_translation", translation] = [target_evidence]
        for page in target_evidence["pdf_pages"]:
            page_id = f"{parallel['file']}#page={page}"
            labels[page_id] = page
            edges[parallel["id"], "on_pdf_page", page_id] = [target_evidence]

    for pair in citation_pairs:
        pair_id = pair["id"]
        source = records[pair["source"]]
        target = records[pair["target"]]
        if pair_id in pairs or source["id"] == target["id"] or pair["source_page"] == pair["target_page"]:
            raise ValueError(f"Expected a unique pair of distinct citation passages: {pair_id}")
        work = f"work:{pair['work']}"
        labels[work] = pair["work"]
        first = (source["id"], "attributes_to_work", work)
        second = (work, "quoted_in_passage", target["id"])
        pairs[pair_id] = (first, second)
        for side, passage in (("source", source), ("target", target)):
            cue = pair[f"{side}_cue"]
            evidence = {**locator(passage, pair[f"{side}_page"]), "work": pair["work"], "viet": cue}
            passage_text = normalized(passage["viet"] or "")
            attribution = normalized(f"Sách {pair['work']} viết")
            if not passage_text.startswith(attribution + " ") or normalized(cue) not in passage_text:
                raise ValueError(f"Citation or quote mismatch: {pair_id} {side}")
            edges[passage["id"], "attributes_to_work", work] = [evidence]
            edges[work, "quoted_in_passage", passage["id"]] = [evidence]
            page = pair[f"{side}_page"]
            page_id = f"{passage['file']}#page={page}"
            labels[page_id] = page
            edges[passage["id"], "on_pdf_page", page_id] = [evidence]
            quoted_text = f"quotation:{passage['id']}"
            labels[quoted_text] = cue
            edges[passage["id"], "has_quoted_text", quoted_text] = [evidence]

    graph = defaultdict(set)
    neighbors = defaultdict(set)
    for head, relation, tail in edges:
        graph[head, relation].add(tail)
        neighbors[head].add(tail)
    questions = []
    ids = set()
    page_answers = controls.get("page_answers", {}) if controls and not open_ended else {}
    for row in seed["questions"]:
        if row["id"] in ids:
            raise ValueError(f"Duplicate question ID: {row['id']}")
        ids.add(row["id"])
        if "citation_pair" in row:
            first, second = pairs[row["citation_pair"]]
            family = first[2]
            evidence_type = "shared_attribution"
        else:
            first, second = alignments[row["excerpt"]]
            family = families[row["excerpt"]]
            evidence_type = "cross_edition"
        topic = first[0]
        parallel = second[2]
        relation, answer_label = row["relation"], row["answer"]
        if row["id"] in page_answers:
            relation, answer_label = "on_pdf_page", page_answers[row["id"]]
        answer_ids = [
            node for node in graph[parallel, relation] if labels[node] == answer_label
        ]
        if len(answer_ids) != 1:
            raise ValueError(f"Expected one source-backed answer: {row['id']}")
        answer = answer_ids[0]
        path = (first, second, (parallel, relation, answer))
        plan = tuple(edge[1] for edge in path)
        if answer not in execute(graph, topic, plan):
            raise ValueError(f"Unreachable answer: {row['id']}")
        one_hop = neighbors[topic]
        two_hops = {tail for node in one_hop for tail in neighbors[node]}
        if answer in one_hop or answer in two_hops:
            raise ValueError(f"Unexpected shorter answer path: {row['id']}")
        questions.append({
            "id": row["id"], "question": row["question"], "topic": topic, "answer_id": answer,
            "answer": answer_label, "family": family, "evidence_type": evidence_type, "path": path,
            "evidence": [edges[edge] for edge in path],
        })
    if controls and not open_ended:
        add_contrastive_choices(questions, records, controls)
    return {
        "split": seed["split"],
        "labels": labels,
        "edges": [{"triple": edge, "evidence": locators} for edge, locators in edges.items()],
        "questions": questions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--seed", type=Path, default=Path("data/cv18-qa-seed.json"))
    parser.add_argument("--pdf-root", type=Path, help="Verify each record against the midterm source PDFs.")
    parser.add_argument("--open-ended", action="store_true", help="Export the original question wording for comparison.")
    parser.add_argument("--output", type=Path, default=Path("runs/cv18-qa.json"))
    args = parser.parse_args()
    data = build(args.corpus, args.seed, open_ended=args.open_ended)
    if args.pdf_root:
        seed = json.loads(args.seed.read_text(encoding="utf-8"))
        verify_pdfs(data["questions"], args.pdf_root, seed.get("reviewed_scan", {}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(data['questions'])} questions and {len(data['edges'])} evidence-backed edges.")
    if args.pdf_root:
        print(f"Checked source and answer PDF evidence for every question in {args.output}.")
