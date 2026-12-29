"""Evaluate answer and evidence prediction on the CV18 development questions."""

import argparse
import json
import re
from collections import defaultdict
from itertools import islice
from pathlib import Path
from time import perf_counter

from cv18_qa import han_only, normalized
from cv18_shortcuts import corpus_rows, lexical_choice, lexical_similarities
from pq_experiment import MODEL, MODEL_REVISION, score_compatibility
from pq_pilot import execute


BRIDGES = (("contains_excerpt", "aligns_to_passage"), ("attributes_to_work", "quoted_in_passage"))
CV18_PROMPT = "cv18-citation-compatibility-v1"


def answer_relation(question):
    stem = question["question_stem"]
    for phrase, relation in (
        ("số trang PDF", "on_pdf_page"),
        ("phần dịch nghĩa", "has_translation"),
        ("vế tiếng Việt", "has_quoted_text"),
    ):
        if phrase in stem:
            return relation
    raise ValueError(f"Unrecognized answer request: {stem}")


def record_text(record):
    return "\n".join(
        f"{name}: {record[key]}"
        for key, name in (
            ("book", "Sách"), ("han", "Hán văn"), ("phien_am", "Phiên âm"), ("viet", "Tiếng Việt"),
        )
        if record.get(key)
    )


def work_attribution(record):
    match = re.match(r"Sách\s+(.+?)\s+viết\s*:", record["viet"].lstrip(), re.IGNORECASE)
    return normalized(match[1]) if match else None


def corpus_join(question, source, records):
    """Match linked candidate passages from literal corpus text."""
    if all(han_only(choice["text"]) == choice["text"] for choice in question["choices"]):
        anchor = han_only(source["han"] or "")
        matching = [
            choice for choice in question["choices"]
            if (han := han_only(records[choice["record"]]["han"] or "")) and han in anchor
        ]
    else:
        work = work_attribution(source)
        matching = [
            choice for choice in question["choices"]
            if work and work == work_attribution(records[choice["record"]])
        ]
    return matching[0]["label"] if len(matching) == 1 else None


def graph_choice(question, topic, graph):
    relation = answer_relation(question)
    matches = []
    for plan in BRIDGES:
        reachable = execute(graph, topic, plan)
        for choice in question["choices"]:
            candidate = choice["record"]
            if candidate != topic and candidate in reachable:
                for path in execute(graph, candidate, (relation,)).values():
                    matches.append((choice["label"], reachable[candidate] + path))
    return matches[0] if len(matches) == 1 else (None, ())


def prediction(question, selection, path, graph, labels, records, locators):
    if selection is None:
        return {"choice": None, "answer": None, "path": (), "citations": []}
    choice = next(choice for choice in question["choices"] if choice["label"] == selection)
    record = choice["record"]
    relation = answer_relation(question)
    endpoint_paths = execute(graph, record, (relation,))
    answer = None
    if path:
        answer = labels[path[-1][-1]]
    elif len(endpoint_paths) == 1:
        answer = labels[next(iter(endpoint_paths))]
    elif relation == "has_translation":
        answer = records[record]["viet"]
    return {
        "choice": selection, "answer": answer, "record": record, "path": path,
        "citations": [locators[edge] for edge in path],
    }


def qwen_choices(inputs, records, checkpoint, batch_size):
    instruction = (
        "Chọn đoạn ứng viên được liên kết với đoạn chủ đề. "
        "Nếu hỏi vế Hán, đối chiếu câu chữ giữa hai ấn bản. "
        "Nếu hỏi nguồn trích dẫn, đối chiếu tên sách được ghi trong hai đoạn."
    )
    examples = []
    for question, source in inputs:
        passage = record_text(source) if source else "[Đã ẩn]"
        query = f"{question['question']}\nĐoạn chủ đề:\n{passage}"
        for choice in question["choices"]:
            examples.append((instruction, query, record_text(records[choice["record"]])))
    scores = iter(score_compatibility(examples, checkpoint, batch_size))
    selected = []
    for question, _ in inputs:
        pairs = zip(question["choices"], islice(scores, len(question["choices"])), strict=True)
        best, _ = max(pairs, key=lambda pair: pair[1])
        selected.append(best["label"])
    return selected


def retrieve_choices(questions, rows):
    """Link the supplied textual alternatives to records in the requested edition."""
    cues = [choice["text"] for question in questions for choice in question["choices"]]
    scores = iter(lexical_similarities(rows, cues, bilingual=True))
    by_book = defaultdict(list)
    by_attribution = defaultdict(list)
    records = {row["id"]: row for row in rows}
    for index, record in enumerate(rows):
        by_book[record["book"]].append(index)
        if work := work_attribution(record):
            by_attribution[record["book"], work].append(index)
    results = {"unfiltered": {}, "attribution_filtered": {}}
    for question in questions:
        target = re.match(r"Đối chiếu đoạn Vi Chánh đã cho với bản (.+?)\. ", question["question_stem"])
        book = target[1] if target else "Vi Chánh"
        source_work = None if target else work_attribution(records[question["topic"]])
        indices = by_book[book]
        filtered = by_attribution.get((book, source_work)) or indices
        alternatives = {}
        guided = {}
        for choice in question["choices"]:
            similarities = next(scores)
            anchor = han_only(choice["text"])
            ranked = sorted(
                indices,
                key=lambda index: (
                    -int(bool(anchor) and anchor == han_only(rows[index]["han"] or "")),
                    -similarities[index],
                    index,
                ),
            )
            if not ranked:
                raise ValueError(f"No records in requested edition: {book}")
            alternatives[choice["label"]] = [rows[index]["id"] for index in ranked[:5]]
            if filtered is indices:
                guided[choice["label"]] = alternatives[choice["label"]]
            else:
                eligible = set(filtered)
                guided[choice["label"]] = [rows[index]["id"] for index in islice(
                    (index for index in ranked if index in eligible), 5
                )]
        results["unfiltered"][question["id"]] = alternatives
        results["attribution_filtered"][question["id"]] = guided
    return results


def metrics(rows):
    return {
        "n": len(rows),
        "choice_correct": sum(row["choice_correct"] for row in rows),
        "answer_exact": sum(row["answer_exact"] for row in rows),
        "joint_correct": sum(row["choice_correct"] and row["answer_exact"] for row in rows),
        "path_exact": sum(row["path_exact"] for row in rows),
        "abstained": sum(row["choice"] is None for row in rows),
    }


def run(dataset, corpus_path, checkpoint=None, batch_size=32):
    questions = dataset["questions"]
    if not questions or any("choices" not in row for row in questions):
        raise ValueError("Use the contrastive CV18 export.")
    rows = corpus_rows(corpus_path)
    records = {row["id"]: row for row in rows}
    locators = {tuple(edge["triple"]): edge["evidence"] for edge in dataset["edges"]}
    labels = dataset["labels"]
    graph = defaultdict(set)
    for head, relation, tail in locators:
        graph[head, relation].add(tail)

    # Only the topic, wording, and two supplied candidates reach inference.
    public = [
        {key: question[key] for key in ("id", "topic", "question", "question_stem", "choices")}
        for question in questions
    ]
    record_index = {row["id"]: index for index, row in enumerate(rows)}
    similarities = lexical_similarities(rows, [question["question"] for question in public], bilingual=True)
    lexical = {
        question["id"]: lexical_choice(question["choices"], scores, record_index)
        for question, scores in zip(public, similarities, strict=True)
    }
    retrieved = retrieve_choices(public, rows)
    qwen = {}
    swaps = [
        (question, records[reference["shortcut_control"]["foil_topic"]])
        for question, reference in zip(public, questions, strict=True)
        if reference["shortcut_control"]["foil_topic"] is not None
    ]
    seconds = None
    if checkpoint:
        inputs = [(question, None) for question in public]
        inputs += [(question, records[question["topic"]]) for question in public]
        inputs += swaps
        start = perf_counter()
        choices = qwen_choices(inputs, records, checkpoint, batch_size)
        seconds = round(perf_counter() - start, 2)
        count = len(public)
        qwen = {
            "qwen_target_only": dict(zip((row["id"] for row in public), choices[:count], strict=True)),
            "qwen_with_source": dict(zip((row["id"] for row in public), choices[count:2 * count], strict=True)),
            "qwen_swapped": dict(zip((row["id"] for row, _ in swaps), choices[2 * count:], strict=True)),
        }

    traces = []
    for question, reference in zip(public, questions, strict=True):
        identifier, topic = question["id"], question["topic"]
        control = reference["shortcut_control"]
        gold_path = tuple(tuple(edge) for edge in reference["path"])
        selected = {
            "tfidf_target_only": (lexical[identifier], ()),
            "literal_corpus_join": (corpus_join(question, records[topic], records), ()),
            "curated_graph": graph_choice(question, topic, graph),
        }
        linked_inputs = {}
        for retrieval_mode, method in (
            ("unfiltered", "retrieval_then_graph"),
            ("attribution_filtered", "attribution_filtered_then_graph"),
        ):
            linked = {
                **question,
                "choices": [
                    {**choice, "record": retrieved[retrieval_mode][identifier][choice["label"]][0]}
                    for choice in question["choices"]
                ],
            }
            linked_inputs[method] = linked
            selected[method] = graph_choice(linked, topic, graph)
        if checkpoint:
            for method in ("qwen_target_only", "qwen_with_source"):
                selected[method] = (qwen[method][identifier], ())
        predictions = {}
        for method, (choice, path) in selected.items():
            inputs = linked_inputs.get(method, question)
            result = prediction(inputs, choice, path, graph, labels, records, locators)
            result["choice_correct"] = choice == control["correct_option"]
            result["answer_exact"] = result["answer"] == reference["answer"]
            result["path_exact"] = path == gold_path
            predictions[method] = result

        # Remove precisely the bridge edge from a temporary copy.
        head, relation, tail = gold_path[1]
        damaged = {**graph, (head, relation): graph[head, relation] - {tail}}
        bridge_removed, _ = graph_choice(question, topic, damaged)
        swap_results = {}
        if alternate := control["foil_topic"]:
            other_option = "B" if control["correct_option"] == "A" else "A"
            swap_results["literal_corpus_join"] = corpus_join(question, records[alternate], records) == other_option
            swap_results["curated_graph"] = graph_choice(question, alternate, graph)[0] == other_option
            if checkpoint:
                swap_results["qwen_with_source"] = qwen["qwen_swapped"][identifier] == other_option
        traces.append({
            "id": identifier,
            "evidence_type": reference["evidence_type"],
            "gold_choice": control["correct_option"],
            "gold_answer": reference["answer"],
            "gold_path": gold_path,
            "methods": predictions,
            "retrieved_records": {mode: records_by_id[identifier] for mode, records_by_id in retrieved.items()},
            "correct_passage_rank": {
                mode: next(
                    (
                        rank for rank, record in enumerate(records_by_id[identifier][control["correct_option"]], 1)
                        if record == gold_path[-1][0]
                    ),
                    None,
                )
                for mode, records_by_id in retrieved.items()
            },
            "bridge_removed_abstained": bridge_removed is None,
            "source_swap": swap_results,
        })
    methods = tuple(traces[0]["methods"])
    grouped = {
        evidence_type: {
            method: metrics([row["methods"][method] for row in traces if row["evidence_type"] == evidence_type])
            for method in methods
        }
        for evidence_type in sorted({row["evidence_type"] for row in traces})
    }
    result = {
        "split": dataset["split"],
        "questions": len(traces),
        "model": {"checkpoint": checkpoint, "prompt": CV18_PROMPT} if checkpoint else None,
        "llm_load_and_scoring_seconds": seconds,
        "metrics": {method: metrics([row["methods"][method] for row in traces]) for method in methods},
        "by_evidence_type": grouped,
        "candidate_retrieval": {
            mode: {
                "correct_passage_at_1": sum(row["correct_passage_rank"][mode] == 1 for row in traces),
                "correct_passage_at_5": sum(row["correct_passage_rank"][mode] is not None for row in traces),
            }
            for mode in retrieved
        },
        "source_swaps": {
            "n": len(swaps),
            "correct": {
                method: sum(row["source_swap"].get(method, False) for row in traces)
                for method in ("literal_corpus_join", "curated_graph", "qwen_with_source")
                if method != "qwen_with_source" or checkpoint
            },
        },
        "bridge_removal_abstentions": sum(row["bridge_removed_abstained"] for row in traces),
    }
    if checkpoint == MODEL:
        result["model"]["revision"] = MODEL_REVISION
    return result, traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("runs/cv18-qa.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/cv18-experiment"))
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    result, traces = run(dataset, args.corpus, args.checkpoint if args.llm else None, args.batch_size)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    (args.output / "metrics.json").write_text(payload, encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for trace in traces:
            stream.write(json.dumps(trace, ensure_ascii=False) + "\n")
    print(payload, end="")
