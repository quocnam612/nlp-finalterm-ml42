# ML42 seminar outline

The course allows up to 20 slides including title and references. This outline uses 12. Present the 30 Vietnamese development questions and separate 40-question test. Use the frozen test results for the main comparison. [Final results](final-results.md)

| Slide | Content |
| --- | --- |
| 1 | **Planning and lookahead for multi-hop question answering over knowledge graphs.** Add team names and course information. |
| 2 | **What a multi-hop question requires.** Walk through the Sylvia Brett example from a question and supplied topic to a three-edge path and an answer. |
| 3 | **Why evidence matters.** Show how different relation orders can reach the same answer and explain why the path should also be checked. |
| 4 | **Prior work.** Explain PPRR's training-time goals and learned lookahead. Introduce Reasoning on Graphs as a relation-plan and execution reference. |
| 5 | **Two sources of data.** Describe PathQuestion-3H and its topic-grouped split. Show one CV18 corpus row with Hán, Hán–Việt, Vietnamese, and PDF provenance. |
| 6 | **Lexical planner.** Sketch how topic-masked training questions become character features, ranked plans, and graph endpoints. |
| 7 | **LLM plan scoring.** Use an example question and two candidate relation chains to show what the reranker sees. |
| 8 | **One-step lookahead.** Draw a two-branch graph in which the alphabetically earlier branch lacks the next planned relation. Show where the width limit applies. |
| 9 | **Ablation design.** Compare lexical and LLM orderings with the same five candidates and two-path beam, with and without lookahead. Explain Hits@1, answer-set F1, and exact top path. |
| 10 | **PathQuestion test and a failure case.** Show the lexical beam at 82.08% Hits@1, then contrast the identical test paths with the development gain from lookahead. |
| 11 | **Vietnamese extension.** Trace a development quote across editions, then show the shared-attribution test and the 14/40 to 20/40 gain under automatic linking. |
| 12 | **References.** Cite the assigned paper, IRN and data, RoG, the reranker, and the CV18 data source. |

[Experiment plan](project-plan.md) · [Reading list](reading-list.md)
