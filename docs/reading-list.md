# Reading list for ML42

## Start here

| Paper | What to borrow |
| --- | --- |
| **Li et al. (Findings of ACL 2026), PPRR** | The assigned reference. Read §§3.1–3.4 for training-only subquestions, intermediate reward, and LEGAT. Tables 2–3 motivate an accuracy/cost comparison and a planning × lookahead ablation. [Paper](https://aclanthology.org/2026.findings-acl.1147/) |
| **Zhang and Zhao (COLING 2025), Collaborative Reasoning Framework** | Closest LLM+RL comparison. It uses LLM-derived reward shaping and action advice, which gives you a way to contrast indirect advice with PPRR's per-hop plan. [Paper](https://aclanthology.org/2025.coling-main.712/) |
| **Zhou et al. (COLING 2018), Interpretable Reasoning Network** | Original PathQuestion and PathQuestion-Large source. Provided relation-path annotations make lightweight plan supervision and path evaluation possible. [Paper](https://aclanthology.org/C18-1171/) · [Code and data](https://github.com/zmtkeke/IRN) |
| **Qiu et al. (WSDM 2020), Stepwise Reasoning Network** | A terminal/weak-supervision RL reference for the state, action, and reward formulation. Useful if implementing a lightweight REINFORCE comparison. [Paper](https://doi.org/10.1145/3336191.3371812) |
| **Luo et al. (ICLR 2024), Reasoning on Graphs** | Plans as graph-grounded relation sequences, executable path retrieval, and a public reference implementation. Good precedent for the low-compute system. [Paper](https://arxiv.org/abs/2310.01061) · [Code](https://github.com/RManLuo/reasoning-on-graphs) · [WebQSP graph data](https://huggingface.co/datasets/rmanluo/RoG-webqsp) |
| **Le et al. (LREC 2022), VIMQA** | Vietnamese human-authored multihop questions with sentence-level evidence. Adapt its annotation and evidence ideas to graph paths. Its benchmark is text-based. [Paper and data reference](https://aclanthology.org/2022.lrec-1.700/) |
| **Trivedi et al. (TACL 2022), MuSiQue** | Design questions where one fact supplies the unknown needed by a later fact. Use this principle to check for one-hop shortcuts in the Vietnamese evaluation. [Paper](https://aclanthology.org/2022.tacl-1.31/) |

## Use for implementation and analysis

| Paper | What to borrow |
| --- | --- |
| **Sun et al. (ICLR 2024), Think-on-Graph** | An inference-time LLM-pruned beam-search comparator. Useful for measuring the cost of repeated model calls per question. [Paper](https://arxiv.org/abs/2307.07697) |
| **Chen et al. (NeurIPS 2024), Plan-on-Graph** | Decomposition, adaptive exploration, and plan repair. Start with one fixed-budget retry for a plan that cannot be executed. [Paper](https://papers.neurips.cc/paper_files/paper/2024/hash/4254e856d01a5e7b7ea050477c3ef9b9-Abstract-Conference.html) |
| **Ma et al. (AAAI 2025), Debate on Graph** | Iterative graph exploration and answer refinement. This is the DoG comparator listed in PPRR. [Paper](https://doi.org/10.1609/aaai.v39i23.34658) |
| **Decoding on Graphs (ACL 2025)** | Topology-constrained generation of valid paths. [Paper](https://aclanthology.org/2025.acl-long.1186/) |
| **Luo et al. (ICML 2025), Graph-constrained Reasoning** | Use a graph-derived trie to constrain decoding. The simplest local equivalent is to restrict stepwise choices to relation labels present at the current frontier. [Paper](https://proceedings.mlr.press/v267/luo25t.html) · [Code](https://github.com/RManLuo/graph-constrained-reasoning) |
| **Jiang et al. (EACL 2023), Path Spuriousness-aware RL** | Correct endpoints can be reached through invalid reasoning. Judge path validity, annotate alternatives, and inspect correct-answer/wrong-path examples. [Paper](https://aclanthology.org/2023.eacl-main.232/) |
| **Liu et al. (ACL 2025), Beyond the Answer** | Plan-aligned stepwise evaluation scores intermediate planning and answers. Adapt the idea to debugging each graph hop. [Paper](https://aclanthology.org/2025.acl-long.1142/) |
| **Graph Explorer (Findings of ACL 2026)** | Visibility-grounded supervision. Useful when designing planner prompts that expose only actions available in the current graph state. [Paper](https://aclanthology.org/2026.findings-acl.387/) |
| **OntGQA (ACL 2026), Reasoning with Ontology Graph** | Use relation domain/range and target type for pruning. Especially relevant to citation, author, source work, and translation nodes in the Vietnamese graph. [Paper](https://aclanthology.org/2026.acl-long.489/) |
| **MLPQ (2023), Multilingual Knowledge Graph Path QA** | A precedent for composing questions across languages through linked entities in multilingual graphs. Borrow the bilingual evaluation design and track alignment ambiguity. [Paper](https://www.sciencedirect.com/science/article/abs/pii/S221457962300014X) · [Data and code](https://github.com/seu-kse/MLPQ) |
| **Wang et al. (2024), Multilingual E5** | A small multilingual encoder for question-to-relation similarity or an embedding baseline. Calibrate matching on Vietnamese dev examples. [Paper](https://arxiv.org/abs/2402.05672) · [Model](https://huggingface.co/intfloat/multilingual-e5-small) |

## Benchmark choices

- **PathQuestion-3H** includes executable labeled paths and is already wired into the starter. Use the same split and graph for all local methods. [Dataset source](https://github.com/zmtkeke/IRN/tree/32f70d311978bfc1b911c60dff3e9d291b9a2447/PathQuestion)
- **MetaQA-3H** is a natural second benchmark if time allows. Use vanilla text, the provided KG and official split, and report multi-answer F1 alongside Hits@1. The repository describes how the templates and paraphrases were created. [Data and paper](https://github.com/yuyuz/MetaQA)
- **EmbedKGQA** gives a non-traversal reference for incomplete-KG conditions. Its full/half MetaQA setup is useful for a missing-edge experiment if you have a matching release. [Paper](https://aclanthology.org/2020.acl-main.412/) · [Code](https://github.com/malllabiisc/EmbedKGQA)
