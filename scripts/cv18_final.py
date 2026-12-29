"""Freeze and score the separate Vietnamese and PathQuestion test sets."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from cv18_experiment import run as run_cv18
from cv18_qa import build, normalized, verify_pdfs
from pq_experiment import MODEL_REVISION, run as run_pq
from pq_pilot import FILES as PQ_FILES


ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "data/cv18-test-passages.tsv"
DEV_SEED = ROOT / "data/cv18-qa-seed.json"
LOCK = ROOT / "data/cv18-test-lock.json"
CHECKPOINT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors")
EVALUATION_FILES = (
    "docs/final-evaluation-protocol.md", "data/cv18-test-passages.tsv", "data/cv18-qa-seed.json",
    "scripts/cv18_final.py", "scripts/cv18_qa.py", "scripts/cv18_experiment.py",
    "scripts/cv18_shortcuts.py", "scripts/pq_experiment.py", "scripts/pq_pilot.py", "uv.lock",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_seed():
    with ANNOTATIONS.open(encoding="utf-8", newline="") as stream:
        passages = list(csv.DictReader(stream, delimiter="\t"))
    groups = defaultdict(list)
    matched = defaultdict(list)
    for index, row in enumerate(passages, 1):
        row["id"] = f"cv18-test-{index:02d}"
        row["pdf_page"] = int(row["pdf_page"])
        groups[row["work"]].append(row)
        matched[row["pair"]].append(row)
    if len(passages) != 40 or len(groups) != 18 or len(matched) != 20:
        raise ValueError("The test must contain 40 passages, 18 works, and 20 matched pairs.")
    if len({row["record"] for row in passages}) != 40 or len({row["pdf_page"] for row in passages}) != 40:
        raise ValueError("Test passages and PDF pages must be unique.")

    topics = {}
    for family in groups.values():
        if len(family) < 2:
            raise ValueError("A cited work needs distinct topic and answer passages.")
        for prior, target in zip(family, family[1:] + family[:1], strict=True):
            topics[target["id"]] = prior

    generator = random.Random(73)
    foils = {}
    first_choices = []
    for pair in matched.values():
        left, right = pair
        if left["work"] == right["work"] or left["answer_kind"] != right["answer_kind"]:
            raise ValueError("Each matched pair needs two works and one shared answer format.")
        foils[left["id"]] = right["id"]
        foils[right["id"]] = left["id"]
        first_choices.append(generator.choice(pair)["id"])
    pairs = []
    questions = []
    for row in passages:
        topic = topics[row["id"]]
        pairs.append({
            "id": row["id"], "work": row["work"],
            "source": topic["record"], "source_page": topic["pdf_page"], "source_cue": topic["verified_quote"],
            "target": row["record"], "target_page": row["pdf_page"], "target_cue": row["verified_quote"],
        })
        page_answer = row["answer_kind"] == "page"
        questions.append({
            "id": row["id"], "citation_pair": row["id"],
            "question": (
                f"Trong Vi Chánh, đoạn cùng dẫn một sách với đoạn chủ đề và bàn về "
                f"{row['cue']} nằm ở trang PDF nào?"
                if page_answer else
                f"Trong Vi Chánh, chép vế nói về {row['cue']} từ lời dẫn cùng sách với đoạn chủ đề."
            ),
            "relation": "on_pdf_page" if page_answer else "has_quoted_text",
            "answer": row["pdf_page"] if page_answer else row["verified_quote"],
        })
    return {
        "split": "held-out shared-attribution test",
        "alignments": [],
        "citation_pairs": pairs,
        "contrastive": {
            "foil_records": {}, "foils": foils, "first_choice_ids": first_choices,
            "shared_work_cues": {row["id"]: row["cue"] for row in passages},
        },
        "questions": questions,
    }


def evidence_index(dataset):
    evidence = [entry for edge in dataset["edges"] for entry in edge["evidence"]]
    for question in dataset["questions"]:
        evidence.append(question["shortcut_control"]["foil_evidence"])
    return (
        {entry["record"] for entry in evidence},
        {(entry["file"], page) for entry in evidence for page in entry["pdf_pages"]},
        {normalized(entry["work"]) for entry in evidence if "work" in entry},
        {normalized(entry["viet"]) for entry in evidence if "viet" in entry},
    )


def test_dataset(corpus, pdf_root):
    with TemporaryDirectory() as directory:
        seed_file = Path(directory) / "seed.json"
        seed_file.write_text(json.dumps(make_seed(), ensure_ascii=False), encoding="utf-8")
        test = build(corpus, seed_file)
    dev = build(corpus, DEV_SEED)
    dev_records, dev_pages, dev_works, dev_quotes = evidence_index(dev)
    records, pages, works, quotes = evidence_index(test)
    dev_works.update(map(normalized, ("Lão Tử", "Đạo Đức Kinh", "Kinh Thi")))
    for label, overlap in (
        ("records", records & dev_records), ("PDF pages", pages & dev_pages),
        ("cited works", works & dev_works), ("exact evidence excerpts", quotes & dev_quotes),
    ):
        if overlap:
            raise ValueError(f"Development and test share {label}: {sorted(overlap)}")
    by_prompt = defaultdict(list)
    for row in test["questions"]:
        by_prompt[row["question"]].append(row["shortcut_control"]["correct_option"])
        prompt = f" {normalized(row['question'])} "
        if f" {normalized(str(row['answer']))} " in prompt:
            raise ValueError(f"Answer exposed in the prompt for {row['id']}.")
    if len(by_prompt) != 20 or any(sorted(labels) != ["A", "B"] for labels in by_prompt.values()):
        raise ValueError("Matched prompts must have opposite correct options.")
    verify_pdfs(test["questions"], pdf_root, {})
    return test


def payload(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def pq_file_hashes(directory):
    hashes = {file: sha256(directory / file) for file in PQ_FILES}
    if hashes != PQ_FILES:
        raise ValueError("PathQuestion files differ from the pinned release.")
    return hashes


def manifest(args, dataset):
    model_hashes = {name: sha256(args.checkpoint / name) for name in CHECKPOINT_FILES}
    if model_hashes["model.safetensors"] != "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b":
        raise ValueError("Expected the pinned Qwen3-Reranker-0.6B weights.")
    return {
        "cv18_corpus": sha256(args.corpus),
        "cv18_dataset": hashlib.sha256(payload(dataset).encode()).hexdigest(),
        "cv18_vi_chanh_pdf": sha256(args.pdf_root / "chinh/Vi Chánh (tr1-330).pdf"),
        "checkpoint_revision": MODEL_REVISION,
        "checkpoint_files": model_hashes,
        "repository_files": {file: sha256(ROOT / file) for file in EVALUATION_FILES},
        "pq3h_files": pq_file_hashes(args.pq_data),
        "settings": {"pq_seed": 42, "pq_beam": 2, "candidate_limit": 5, "batch_size": 32},
    }

def main(args):
    dataset = test_dataset(args.corpus, args.pdf_root)
    fingerprint = manifest(args, dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "freeze":
        with LOCK.open("x", encoding="utf-8") as lock:
            lock.write(payload(fingerprint))
        (args.output / "dataset.json").write_text(payload(dataset), encoding="utf-8")
        print("Froze 40 PDF-verified CV18 questions across 18 unseen cited works and the final evaluation settings.")
        return

    if json.loads(LOCK.read_text(encoding="utf-8")) != fingerprint:
        raise ValueError("Input data or evaluation configuration differs from the frozen protocol.")
    cv18, predictions = run_cv18(dataset, args.corpus, str(args.checkpoint), 32)
    cv18["model"].update(revision=MODEL_REVISION)
    (args.output / "metrics.json").write_text(payload(cv18), encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(payload(cv18), end="", flush=True)
    pq = run_pq(SimpleNamespace(
        data=args.pq_data, output=args.output.parent / "pq-final-test",
        seed=42, beam=2, limit=None, split="test", llm=True, checkpoint=str(args.checkpoint), batch_size=32,
    ))
    print(payload(pq), end="", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--corpus", type=Path, default=Path("../group1/out/corpus.jsonl"))
    parser.add_argument("--pdf-root", type=Path, default=Path("../group1"))
    parser.add_argument("--pq-data", type=Path, default=Path("data/local/pq-3h"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/cv18-final-test"))
    main(parser.parse_args())
