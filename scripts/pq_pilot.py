"""Run an inexpensive PathQuestion 3-hop development baseline."""

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline


SOURCE = (
    "https://raw.githubusercontent.com/zmtkeke/IRN/"
    "32f70d311978bfc1b911c60dff3e9d291b9a2447/PathQuestion/"
)
FILES = {
    "3H-kb.txt": "27eb687c67086eb684a43f524cc9560f76f52161e1a038b6be45ff2a24c50374",
    "PQ-3H.txt": "e0c5da286a830111e18122ad14ac195dc6bf90d42e2ec5c0c96522b51f16c69f",
}


@dataclass(frozen=True)
class Question:
    text: str
    topic: str
    answers: frozenset[str]
    plan: tuple[str, ...]
    evidence: tuple[tuple[str, str, str], ...] = ()

    @property
    def masked(self) -> str:
        return self.text.replace(self.topic, " TOPIC ")


def load_data(directory):
    directory.mkdir(parents=True, exist_ok=True)
    data = {}
    for filename, expected_hash in FILES.items():
        path = directory / filename
        if path.exists():
            content = path.read_bytes()
        else:
            with urlopen(SOURCE + filename, timeout=30) as response:
                content = response.read()
        if hashlib.sha256(content).hexdigest() != expected_hash:
            raise ValueError(f"Unexpected contents in {path}. Use the pinned IRN files.")
        if not path.exists():
            temporary = NamedTemporaryFile(dir=directory, delete=False)
            temporary_path = Path(temporary.name)
            try:
                with temporary:
                    temporary.write(content)
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)
        data[filename] = content.decode("utf-8").splitlines()

    graph = defaultdict(set)
    for line in data["3H-kb.txt"]:
        head, relation, tail = line.split("\t")
        graph[head, relation].add(tail)

    questions = []
    for line in data["PQ-3H.txt"]:
        text, answer_field, annotation = line.split("\t")
        answer, _, answer_set = answer_field.partition("(")
        topic, r1, e1, r2, e2, r3, e3, _, _ = annotation.split("#")
        answers = {answer, *filter(None, answer_set.removesuffix(")").split("/"))}
        evidence = ((topic, r1, e1), (e1, r2, e2), (e2, r3, e3))
        questions.append(Question(text, topic, frozenset(answers), (r1, r2, r3), evidence))
    return questions, graph


def execute(graph, topic, plan):
    """Return one supporting path for each distinct reachable endpoint."""
    paths = {topic: ()}
    for relation in plan:
        next_paths = {}
        for head, path in paths.items():
            for tail in sorted(graph.get((head, relation), ())):
                next_paths.setdefault(tail, (*path, (head, relation, tail)))
        paths = next_paths
    return paths


def split_questions(questions, seed):
    groups = [question.topic for question in questions]
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    pool, heldout = next(split.split(questions, groups=groups))
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    dev_offsets, test_offsets = next(
        second_split.split(heldout, groups=[groups[index] for index in heldout])
    )
    train = [questions[index] for index in pool]
    dev = [questions[heldout[index]] for index in dev_offsets]
    test = [questions[heldout[index]] for index in test_offsets]
    return train, dev, test


def rank_plans(train, questions, seed, limit=5):
    plans = sorted({question.plan for question in train})
    plan_ids = {plan: index for index, plan in enumerate(plans)}
    planner = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    planner.fit([row.masked for row in train], [plan_ids[row.plan] for row in train])
    rankings = planner.predict_proba([row.masked for row in questions]).argsort(axis=1)[:, ::-1]
    return [
        [plans[planner.classes_[index]] for index in ranking[:limit]]
        for ranking in rankings
    ], len(plans)


def run(directory, seed=42):
    questions, graph = load_data(directory)
    train, dev, test = split_questions(questions, seed)
    rankings, plan_count = rank_plans(train, dev, seed)

    scores = {
        method: dict(hits_at_1=0, answer_f1=0.0, coverage=0, plan_accuracy=0)
        for method in ("top1_plan", "first_executable_of_5", "oracle_plan")
    }
    for question, candidates in zip(dev, rankings, strict=True):
        executable = next((plan for plan in candidates if execute(graph, question.topic, plan)), None)
        for method, plan in zip(scores, (candidates[0], executable, question.plan), strict=True):
            paths = execute(graph, question.topic, plan) if plan else {}
            # There is no learned endpoint ranker in this pilot.
            top_answer = min(paths, default=None)
            overlap = len(paths.keys() & question.answers)
            scores[method]["hits_at_1"] += top_answer in question.answers
            scores[method]["answer_f1"] += 2 * overlap / (len(paths) + len(question.answers))
            scores[method]["coverage"] += bool(paths)
            scores[method]["plan_accuracy"] += plan == question.plan

    return {
        "dataset": "IRN PQ-3H",
        "split": "topic-grouped development pilot",
        "seed": seed,
        "rows": {"train": len(train), "dev": len(dev), "test_held_back": len(test)},
        "graph_triples": sum(len(tails) for tails in graph.values()),
        "train_plans": plan_count,
        "dev_metrics": {
            method: {name: round(total / len(dev), 4) for name, total in values.items()}
            for method, values in scores.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/local/pq-3h"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.seed), indent=2))
