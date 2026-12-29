"""Run the relation-planning pipeline on the full MetaQA-3H vanilla test."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from pq_experiment import MODEL, beam_execute, llm_rank
from pq_pilot import execute, rank_plans


REVISION = "f83854092893610686ab19f2038c039afa9bc643"
SOURCE = f"https://huggingface.co/datasets/camazlucas/MetaQA/resolve/{REVISION}"
FILES = {
    "kb/kb.txt": "9b4d3b3066266075ad1577b4beed68e6e112e76e1a29ed2cb00a2896d2b792af",
    "3-hop/vanilla/qa_train.txt": "5760a90c36e242b5be1304dd80a46c4c3a84f3d35ffb083276096248af144f62",
    "3-hop/vanilla/qa_dev.txt": "c638b99f97db93112f7a9ceec47675066cc9efc93b7ecd43e22c54ab531741d9",
    "3-hop/vanilla/qa_test.txt": "f4c2a801f864e80e809655a20b4b8c9904f4a2885a7f23850b2fabd8d38a6540",
}
PEOPLE = ("directed_by", "starred_actors", "written_by")
FINAL_RELATIONS = PEOPLE + ("has_genre", "in_language", "release_year")
PLANS = tuple(
    (first, f"inverse_{first}", last)
    for first in PEOPLE for last in FINAL_RELATIONS if last != first
)
TOPIC = re.compile(r"\[([^\]]+)\]")


@dataclass(frozen=True)
class MovieQuestion:
    masked: str
    topic: str
    answers: frozenset[str]
    plan: tuple[str, ...] = ()


class OtherMovies:
    """The inverse hop returns related movies other than the starting movie."""

    def __init__(self, graph, topic):
        self.graph = graph
        self.topic = topic

    def get(self, key, default=()):
        endpoints = self.graph.get(key, default)
        if key[1].startswith("inverse_") and self.topic in endpoints:
            return endpoints - {self.topic}
        return endpoints


def load_data(directory):
    directory.mkdir(parents=True, exist_ok=True)
    data = {}
    for remote, expected in FILES.items():
        path = directory / Path(remote).name
        if path.exists():
            payload = path.read_bytes()
        else:
            with urlopen(f"{SOURCE}/{remote}", timeout=60) as response:
                payload = response.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Data hash mismatch: {path}")
        if not path.exists():
            temporary_file = NamedTemporaryFile(dir=directory, delete=False)
            temporary = Path(temporary_file.name)
            try:
                with temporary_file:
                    temporary_file.write(payload)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        data[path.name] = payload.decode("utf-8").splitlines()
    return data


def questions(lines):
    result = []
    for line in lines:
        raw, answers = line.split("\t")
        match = TOPIC.search(raw)
        if match is None:
            raise ValueError(f"No marked topic in {raw!r}")
        result.append(MovieQuestion(
            raw[:match.start()] + " TOPIC " + raw[match.end():], match[1], frozenset(answers.split("|"))
        ))
    return result


def answer_f1(predicted, gold):
    return 2 * len(predicted & gold) / (len(predicted) + len(gold))


def infer_training_plans(train, traverse):
    """Induce labels from at most 12 distinct training topics per masked template."""
    examples = defaultdict(dict)
    for row in train:
        topics = examples[row.masked]
        if len(topics) < 12:
            topics.setdefault(row.topic, row.answers)
    labels = []
    selected = 0
    quality = []
    for template, topics in examples.items():
        scores = {
            plan: sum(answer_f1(traverse(topic, plan, None, False)[0].keys(), gold) for topic, gold in topics.items())
            for plan in PLANS
        }
        best = max(scores, key=scores.get)
        labels.append(MovieQuestion(template, "", frozenset(), best))
        selected += len(topics)
        quality.append(scores[best] / len(topics))
    return labels, selected, sum(quality) / len(quality)


def run(args):
    data = load_data(args.data)
    graph = defaultdict(set)
    for line in data["kb.txt"]:
        head, relation, tail = line.split("|", maxsplit=2)
        graph[head, relation].add(tail)
        if relation in PEOPLE:
            graph[tail, f"inverse_{relation}"].add(head)

    @lru_cache(maxsize=10000)
    def traverse(topic, plan, width, lookahead):
        view = OtherMovies(graph, topic)
        if width is None:
            return execute(view, topic, plan), Counter()
        return beam_execute(view, topic, plan, width, lookahead)

    train, dev, test = (questions(data[name]) for name in ("qa_train.txt", "qa_dev.txt", "qa_test.txt"))
    labels, supervision, train_f1 = infer_training_plans(train, traverse)
    templates = {row.masked: row for row in test}
    lexical, _ = rank_plans(labels, list(templates.values()), seed=42)
    methods = {
        "lexical_top1_exact": (lexical, 1, None, False),
        "lexical_first5_exact": (lexical, 5, None, False),
        "lexical_beam": (lexical, 5, 2, False),
        "lexical_lookahead": (lexical, 5, 2, True),
    }
    if args.llm:
        llm = llm_rank(list(templates.values()), lexical, args.checkpoint, 32)
        methods.update({"llm_beam": (llm, 5, 2, False), "llm_lookahead": (llm, 5, 2, True)})
    indexed = {template: index for index, template in enumerate(templates)}
    totals = {name: Counter() for name in methods}
    for row in test:
        for name, (rankings, budget, width, lookahead) in methods.items():
            work = totals[name]
            for plan in rankings[indexed[row.masked]][:budget]:
                paths, effort = traverse(row.topic, plan, width, lookahead)
                work.update(effort)
                work["plans_tried"] += 1
                if paths:
                    break
            predicted = paths.keys()
            work["hits_at_1"] += min(predicted, default=None) in row.answers
            work["answer_f1"] += answer_f1(predicted, row.answers)
            work["exact_answer_set"] += predicted == row.answers
            work["coverage"] += bool(predicted)

    return {
        "dataset": "MetaQA-3H vanilla",
        "mirror_revision": REVISION,
        "rows": {"train": len(train), "dev": len(dev), "test": len(test), "kb": len(data["kb.txt"])},
        "distinct_forward_edges": sum(len(tails) for (_, rel), tails in graph.items() if not rel.startswith("inverse_")),
        "masked_training_templates": len(labels),
        "masked_test_templates": len(templates),
        "test_templates_seen_in_training": len(templates.keys() & {label.masked for label in labels}),
        "train_plan_supervision_examples": supervision,
        "induced_train_plan_f1": round(train_f1, 4),
        "checkpoint": args.checkpoint if args.llm else None,
        "test_metrics": {
            name: {key: round(total / len(test), 4) for key, total in scores.items()}
            for name, scores in totals.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/local/metaqa-3h"))
    parser.add_argument("--output", type=Path, default=Path("runs/metaqa-3h/metrics.json"))
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--checkpoint", default=MODEL)
    args = parser.parse_args()
    result = json.dumps(run(args), indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result, encoding="utf-8")
    print(result, end="")
