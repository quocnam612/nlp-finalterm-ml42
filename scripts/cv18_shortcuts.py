"""Measure answer exposure from one retrieved CV18 passage and short graph paths."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from cv18_qa import han_only, normalized


def corpus_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [row for line in stream if (row := json.loads(line)).get("viet")]


def contains_answer(row, question):
    target = question["evidence"][-1][0]
    if row["file"] != target["file"]:
        return False
    answer = question["answer"]
    if isinstance(answer, int):
        return answer in row["extra"]["pdf_pages"]
    return f" {normalized(answer)} " in f" {normalized(row['viet'])} "


def lexical_similarities(rows, texts, bilingual=False):
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    # Include document titles, which a reader of the source collection can see.
    columns = ("book", "viet", "han", "phien_am") if bilingual else ("book", "viet")
    documents = vectorizer.fit_transform([" ".join(row.get(key) or "" for key in columns) for row in rows])
    return (vectorizer.transform(texts) @ documents.T).toarray()


def lexical_choice(choices, similarities, record_index):
    option_scores = {
        choice["label"]: round(float(similarities[record_index[choice["record"]]]), 6)
        for choice in choices
    }
    first, second = option_scores.values()
    return None if first == second else max(option_scores, key=option_scores.get)


def lexical_probe(rows, questions, field="question", bilingual=False):
    scores = lexical_similarities(rows, [question[field] for question in questions], bilingual)
    record_index = {row["id"]: index for index, row in enumerate(rows)}
    results = {}
    for question, similarities in zip(questions, scores, strict=True):
        ranked = similarities.argsort(kind="stable")[::-1]
        first = rows[ranked[0]]
        matches = [
            rank for rank, index in enumerate(ranked[:5], 1)
            if contains_answer(rows[index], question)
        ]
        results[question["id"]] = {
            "top_record": first["id"],
            "top_pages": first["extra"]["pdf_pages"],
            "answer_bearing_at_1": matches[:1] == [1],
            "answer_bearing_at_5": bool(matches),
            "gold_record_rank": int(next(
                rank for rank, index in enumerate(ranked, 1)
                if rows[index]["id"] == question["evidence"][-1][0]["record"]
            )),
        }
        if "choices" in question:
            results[question["id"]]["target_only_choice"] = lexical_choice(
                question["choices"], similarities, record_index
            )
    return results


def supported_choices(question, source):
    """Resolve the bridge using the source record and the two candidate passages."""
    original = question["evidence"][0][0]
    target = question["evidence"][-1][0]
    foil = question["shortcut_control"]["foil_evidence"]
    by_record = {candidate["record"]: candidate for candidate in (target, foil)}
    if "han" in target:
        source_han = han_only(source["han"] or "")
        # The two editions document one character variant in Quan thư.
        if "variant_note" in original:
            source_han = source_han.replace(original["han"], target["han"])
        return [
            choice["label"] for choice in question["choices"]
            if by_record[choice["record"]]["han"] in source_han
        ]
    attribution = re.match(r"Sách\s+(.+?)\s+viết\s*:", source["viet"], re.IGNORECASE)
    if attribution is None:
        return []
    return [
        choice["label"] for choice in question["choices"]
        if normalized(by_record[choice["record"]]["work"]) == normalized(attribution[1])
    ]


def graph_probe(dataset):
    neighbors = defaultdict(set)
    for edge in dataset["edges"]:
        head, _, tail = edge["triple"]
        neighbors[head].add(tail)
    results = {}
    for question in dataset["questions"]:
        one_hop = neighbors[question["topic"]]
        two_hops = {tail for node in one_hop for tail in neighbors[node]}
        results[question["id"]] = {
            "answer_within_two_edges": question["answer_id"] in one_hop | two_hops,
            "answer_printed_in_question": (
                f" {normalized(str(question['answer']))} "
                in f" {normalized(question['question'])} "
            ),
        }
    return results


def run(dataset, corpus):
    questions = dataset["questions"]
    rows = corpus_rows(corpus)
    lexical = lexical_probe(rows, questions)
    bilingual = lexical_probe(rows, questions, bilingual=True)
    graph = graph_probe(dataset)
    records = {row["id"]: row for row in rows}
    details = {}
    for question in questions:
        identifier = question["id"]
        source = records[question["topic"]]
        details[identifier] = {
            **lexical[identifier], **graph[identifier],
            "bilingual_answer_bearing_at_1": bilingual[identifier]["answer_bearing_at_1"],
            "bilingual_answer_bearing_at_5": bilingual[identifier]["answer_bearing_at_5"],
        }
        answer = question["answer"]
        details[identifier]["answer_copied_from_source"] = isinstance(answer, str) and (
            f" {normalized(answer)} " in f" {normalized(source['viet'])} "
        )
    flags = (
        "answer_bearing_at_1", "answer_bearing_at_5", "answer_within_two_edges",
        "answer_printed_in_question", "answer_copied_from_source", "bilingual_answer_bearing_at_1",
        "bilingual_answer_bearing_at_5",
    )
    result = {
        "questions": len(questions),
        "indexed_passages": len(rows),
        "counts": {flag: sum(result[flag] for result in details.values()) for flag in flags},
        "details": details,
    }
    if all("choices" in question for question in questions):
        original = lexical_probe(rows, questions, field="open_ended_question")
        original_bilingual = lexical_probe(rows, questions, field="open_ended_question", bilingual=True)
        for question in questions:
            identifier = question["id"]
            detail = details[identifier]
            control = question["shortcut_control"]
            gold = control["correct_option"]
            original_choice = original[identifier]["target_only_choice"]
            revised_choice = detail["target_only_choice"]
            source = records[question["topic"]]
            detail["gold_option"] = gold
            detail["original_target_only_choice"] = original_choice
            detail["original_target_only_correct"] = original_choice == gold
            detail["revised_target_only_correct"] = revised_choice == gold
            detail["bilingual_target_only_choice"] = bilingual[identifier]["target_only_choice"]
            detail["original_bilingual_target_only_choice"] = original_bilingual[identifier]["target_only_choice"]
            detail["original_bilingual_target_only_correct"] = detail["original_bilingual_target_only_choice"] == gold
            detail["revised_bilingual_target_only_correct"] = detail["bilingual_target_only_choice"] == gold
            detail["source_bridge_correct"] = supported_choices(question, source) == [gold]
            foil = control["foil_topic"]
            detail["counterfactual_available"] = foil is not None
            detail["source_swap_flips_choice"] = foil is not None and (
                supported_choices(question, records[foil]) == ["B" if gold == "A" else "A"]
            )
        for flag in (
            "original_target_only_correct", "revised_target_only_correct", "source_bridge_correct",
            "counterfactual_available", "source_swap_flips_choice", "original_bilingual_target_only_correct",
            "revised_bilingual_target_only_correct",
        ):
            result["counts"][flag] = sum(detail[flag] for detail in details.values())
        result["counts"]["original_target_only_abstained"] = sum(
            detail["original_target_only_choice"] is None for detail in details.values()
        )
        result["counts"]["revised_target_only_abstained"] = sum(
            detail["target_only_choice"] is None for detail in details.values()
        )
        result["counts"]["first_option_correct"] = sum(detail["gold_option"] == "A" for detail in details.values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("runs/cv18-qa.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/cv18-shortcuts.json"))
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    result = run(dataset, args.corpus)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["counts"], indent=2))
