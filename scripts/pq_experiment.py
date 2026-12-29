"""Compare relation-plan ranking and one-step lookahead on PathQuestion."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from pq_pilot import execute, load_data, rank_plans, split_questions


MODEL = "Qwen/Qwen3-Reranker-0.6B"
MODEL_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
PROMPT_VERSION = "relation-compatibility-v1"


def score_compatibility(examples, checkpoint, batch_size):
    """Score instruction, query, and document triples using yes/no log odds."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("The optional LLM ranker requires CUDA.")
    model_args = {"revision": MODEL_REVISION} if checkpoint == MODEL else {}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left", **model_args)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float16, **model_args
    ).eval().to("cuda")
    yes, no = tokenizer.convert_tokens_to_ids(["yes", "no"])
    prompts = []
    for instruction, query, document in examples:
        messages = [
            {"role": "system", "content": instruction},
            {"role": "query", "content": query},
            {"role": "document", "content": document},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if query not in prompt or document not in prompt:
            raise ValueError("The checkpoint's chat template must include query and document roles.")
        prompts.append(prompt)

    scores = []
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(
            prompts[start:start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        with torch.inference_mode():
            logits = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, :]
            scores.extend((logits[:, yes].float() - logits[:, no].float()).tolist())
    return scores


def llm_rank(questions, rankings, checkpoint, batch_size):
    """Rank each candidate by the model's yes/no plan compatibility score."""
    instruction = (
        "Check whether the ordered graph relations answer the question starting at TOPIC. "
        "Read the chain left to right. A father's birthplace follows parents then place of birth."
    )
    examples = [
        (instruction, question.masked, " → ".join(relation.replace("_", " ") for relation in plan))
        for question, alternatives in zip(questions, rankings, strict=True)
        for plan in alternatives
    ]
    scores = score_compatibility(examples, checkpoint, batch_size)
    reranked = []
    start = 0
    for candidates in rankings:
        end = start + len(candidates)
        ordered = sorted(zip(candidates, scores[start:end], strict=True), key=lambda pair: -pair[1])
        reranked.append([plan for plan, _ in ordered])
        start = end
    return reranked


def beam_execute(graph, topic, plan, width, lookahead):
    """Return paths, counting edge candidates and next-relation checks."""
    frontier = {topic: ()}
    work = Counter()
    for depth, relation in enumerate(plan):
        next_relation = plan[depth + 1] if depth + 1 < len(plan) else None
        next_frontier = {}
        for head, path in frontier.items():
            for tail in sorted(graph.get((head, relation), ())):
                work["edge_candidates"] += 1
                if lookahead and next_relation is not None:
                    work["lookahead_checks"] += 1
                    if not graph.get((tail, next_relation)):
                        continue
                next_frontier.setdefault(tail, (*path, (head, relation, tail)))
        # Keep every distinct final endpoint reached from the bounded beam.
        frontier = dict(sorted(next_frontier.items())[:width]) if next_relation else next_frontier
        if not frontier:
            break
    return frontier, work


def first_answer(graph, topic, alternatives, width, lookahead=False):
    work = Counter()
    for plan in alternatives:
        if width is None:
            paths = execute(graph, topic, plan)
        else:
            paths, plan_work = beam_execute(graph, topic, plan, width, lookahead)
            work.update(plan_work)
        work["plans_tried"] += 1
        if paths:
            return plan, paths, work
    return None, {}, work


def measure(question, plan, paths, work):
    top = min(paths, default=None)
    path = paths.get(top, ())
    answers = sorted(paths)
    overlap = len(paths.keys() & question.answers)
    return {
        "hits_at_1": top in question.answers,
        "answer_f1": 2 * overlap / (len(answers) + len(question.answers)),
        "coverage": bool(paths),
        "plan_accuracy": plan == question.plan,
        "exact_top_evidence": path == question.evidence,
        "plans_tried": work["plans_tried"],
        "edge_candidates": work.get("edge_candidates"),
        "lookahead_checks": work.get("lookahead_checks"),
        "top_answer": top,
        "answer_set": answers,
        "path": path,
        "plan": plan,
    }


def summarize(traces):
    summaries = {}
    for method in traces[0]["methods"]:
        results = [row["methods"][method] for row in traces]
        summaries[method] = {
            key: round(sum(row[key] or 0 for row in results) / len(results), 4)
            for key in (
                "hits_at_1", "answer_f1", "coverage", "plan_accuracy", "exact_top_evidence",
                "plans_tried", "edge_candidates", "lookahead_checks",
            )
        }
        if not method.endswith(("beam", "lookahead")):
            summaries[method].pop("edge_candidates")
            summaries[method].pop("lookahead_checks")
    return summaries


def run(args):
    questions, graph = load_data(args.data)
    train, dev, test = split_questions(questions, args.seed)
    topic_sets = [{row.topic for row in split} for split in (train, dev, test)]
    if sum(map(len, topic_sets)) != len(set.union(*topic_sets)):
        raise ValueError("Topic groups overlap between splits.")
    split = dev if args.split == "dev" else test
    samples = split[:args.limit] if args.limit else split
    lexical, plan_count = rank_plans(train, samples, args.seed)
    ranked = {"lexical": lexical}
    planning_seconds = None
    if args.llm:
        started = perf_counter()
        ranked["llm"] = llm_rank(samples, lexical, args.checkpoint, args.batch_size)
        planning_seconds = round(perf_counter() - started, 2)

    traces = []
    for index, (question, candidates) in enumerate(zip(samples, lexical, strict=True)):
        methods = {
            "top1_plan": first_answer(graph, question.topic, candidates[:1], None),
            "first_executable_of_5": first_answer(graph, question.topic, candidates, None),
            "oracle_plan": first_answer(graph, question.topic, [question.plan], None),
        }
        for name, orders in ranked.items():
            methods[f"{name}_beam"] = first_answer(graph, question.topic, orders[index], args.beam)
            methods[f"{name}_lookahead"] = first_answer(
                graph, question.topic, orders[index], args.beam, lookahead=True
            )
        traces.append({
            "question": question.text,
            "topic": question.topic,
            "gold_answers": sorted(question.answers),
            "gold_plan": question.plan,
            "gold_evidence": question.evidence,
            "candidate_orders": {name: orders[index] for name, orders in ranked.items()},
            "methods": {name: measure(question, *prediction) for name, prediction in methods.items()},
        })

    result = {
        "dataset": "IRN PQ-3H",
        "seed": args.seed,
        "evaluated_split": args.split,
        "split": {
            "train": len(train), "dev": len(dev),
            f"{args.split}_evaluated": len(samples),
            "test_held_back": len(test) - (len(samples) if args.split == "test" else 0),
        },
        "beam_width": args.beam,
        "candidate_limit": 5,
        "train_plan_count": plan_count,
        "gold_plan_recall_at_5": round(
            sum(row.plan in candidates for row, candidates in zip(samples, lexical, strict=True))
            / len(samples), 4
        ),
        "model": {
            "checkpoint": args.checkpoint, "prompt": PROMPT_VERSION, "batch_size": args.batch_size,
        } if args.llm else None,
        "llm_load_and_rank_seconds": planning_seconds,
        f"{args.split}_metrics": summarize(traces),
    }
    if args.checkpoint == MODEL and args.llm:
        result["model"]["revision"] = MODEL_REVISION
    if args.llm:
        result["llm_changed_first_plan"] = sum(
            before[0] != after[0] for before, after in zip(lexical, ranked["llm"], strict=True)
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for trace in traces:
            stream.write(json.dumps(trace, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/local/pq-3h"))
    parser.add_argument("--output", type=Path, default=Path("runs/pq-experiment"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beam", type=int, default=2)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit", type=int, help="Evaluate only this many questions for a smoke run.")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if min(args.beam, args.batch_size, args.limit if args.limit is not None else 1) < 1:
        parser.error("--beam, --batch-size and --limit must be positive")
    print(json.dumps(run(args), indent=2))
