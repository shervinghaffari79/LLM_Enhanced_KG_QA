# Gap analysis -> action map (from the external deep-research report)

Status of the source report: it is an **unverified lead list**. It marks many sources "preprint", "anonymous submission", "secondary summary" or "partial PDF", gives "unverified" authors for several entries, and its numbers were not checked here. **Cite only papers whose full text you have opened yourself**; do not put numbers from anonymous/under-review submissions or industry blog audits into the response letter.

## Citable core (stable venues, report marks "opened"; still open them yourself)
SubgraphRAG (ICLR 2025) · GNN-RAG (ACL 2025) · G-Retriever (NeurIPS 2024) · GCR (ICML 2025) · RoG, ToG (ICLR 2024) · KGQAGen / "Pitfalls in KG-RAG datasets" (NeurIPS 2025 D&B) · Astute RAG (ACL 2025) · Adaptive-RAG (NAACL 2024) · MemoryAgentBench (ICLR 2026) · LoCoMo (ACL 2024) · LongMemEval (ICLR 2025) · A-MEM (NeurIPS 2025) · Panickssery et al. (NeurIPS 2024) · Card et al. (EMNLP 2020).
Treat as leads only: EAE-KGQA, DREAM, TEM, AgentMemBench, MemDream, arXiv:2611.01733, RoP, Mnemoverse/Atlan audits, vendor papers (Zep, Mem0).

## What our own v2 data already says about each gap
| Gap | Our evidence | Action | Cost |
|---|---|---|---|
| G1 gold-anchor inflation | Exp 4 predicted anchors (running); Exp 3 linking (queued) | Report gold vs predicted side by side; do not claim deployment performance from gold anchors | in queue |
| G2 pruning breaks bridges | CWQ context recall 62.5 (strict) vs 52.5 (dense); loss at pruner known | Bridge-preserving expansion (1-hop neighbours of kept triples); optional PCST | code + 1 run |
| G3 strict vs fallback | Post-hoc cascade: WebQSP 80.0 (strict 72.0, IO 69.0, p=0.005 vs IO), CWQ 51.0 (strict 34.0, IO 34.0, p<1e-4) | Implement cascade as a real arm with provenance tag; add RGB-style negative-retrieval stress | small |
| G4 unconditional decomposition | WebQSP: 7/200 decomposed; CWQ 175/200, strict vs no-decomp 34.3 vs 30.3 (p=0.17) | Gate decomposition by a complexity router; test on MetaQA 3-hop (queued) | small |
| G5 corrupted benchmarks / metrics | We already report containment, format-strict and set-EM | Make KGQAGen-10k primary, WebQSP/CWQ legacy; add GrailQA only if a Freebase pipeline is feasible | uncertain |
| G6/G7 write-time consolidation vs flat | Blind: regex P/R 55.8/24.2; LLM-extract 100/100 but history 97.5->77.5; real data: DCM = Flat (p>=0.18) | Append-only store + read-time [historical] tags; position DCM as an overlay over a lossless flat index | small-medium |
| G8 judge / quantization / seeds | Qwen self-judge; one 4-bit model; greedy single seed | Independent judge (gpt-6-luna, $4 cap); 3-seed repeat on a slice; one smaller BF16/8-bit model for a quantization control | $ + CU |

## Order of work (after the running suite)
1. Cascade arm + history-aware retrieval + bridge-preserving expansion (all small, testable on stored data first).
   *Status (added after the runs):* history-aware retrieval was implemented and tested oracle-free; it **did not** recover history
   (62.5 % at k = 3, 50.0 % at k = 12 vs 92.5/97.5 % for flat; audit §6.5b). The G6/G7 action "append-only store + read-time
   [historical] tags" stands as a *design proposal*, not as a validated fix.
2. Independent luna re-judge of DCM outputs (within $4).
3. 3-seed repeat on a 100-item slice; BF16/8-bit smaller-model control if CU allows.
4. Verification pass: open every cited paper; build the bibliography only from opened sources.
