# Open question: two store sizes for the same 32K FactConsolidation stream

## What the manuscript reports

Table 15 (`tab:fact-consolidation`, Section 7.4) reports DCM on MemoryAgentBench FactConsolidation with the
gpt-5.4-nano reader. Its store column gives the canonical store as a share of the raw store.

| Task  | Budget | Raw entries | Canonical entries | Store kept |
|-------|--------|-------------|-------------------|------------|
| FC-SH | 6K     | 455         | 290               | 63.7%      |
| FC-MH | 6K     | 455         | 290               | 63.7%      |
| FC-SH | 32K    | 2,310       | **1,370**         | 59.3%      |
| FC-MH | 32K    | 2,310       | **1,496**         | 64.8%      |

The raw counts and the canonical sizes are recorded only as summary numbers, in
`Agentic_Memory/thesis_eval/context/scholarly_context.py` (lines 71–74 and 178–181). The submitted text said
"approximately 1,400" for both.

## Why the two 32K sizes cannot both describe one store

- **Same stream.** Both 32K rows start from the same 2,310 raw entries, as both 6K rows start from the same 455.
- **One store per budget in the replication.** The Qwen3.8-27B replication (`results/v2/qwen_dcm_factconsolidation_v3.json`)
  builds a single store per budget and answers both question types from it:
  - `sizes/32k/n_facts` = 2,310;
  - one `store_stats` entry per arm;
  - the single-hop and multi-hop results (`__sh__`, `__mh__`) both come from that one store.
- **Replication numbers differ from both.** With the LLM slot extractor, the replication store keeps:
  - 307 of 455 entries at 6K (67.5%);
  - 1,533 of 2,310 at 32K (66.4%), plus 503 superseded entries kept for history.
- **Conclusion.** A single build of the 32K stream gives one canonical size. Two different sizes therefore mean
  either:
  1. two separate builds of the same stream, or
  2. a reporting error in one of the two cells.

## What the repository can and cannot settle

- **Not in the repository:** the per-run outputs of the gpt-5.4-nano FactConsolidation run (store logs, per-question
  predictions). Only the summary numbers above exist, so I cannot tell which explanation is right.
- **Possible cause, unverified:** canonicalization relies on an LLM slot extractor, so two builds of the same stream need
  not be identical. This would explain separate builds giving 1,370 and 1,496. The 6K cells agreeing (290 and 290) fits
  this too, because a short stream leaves less room for disagreement. I have not been able to confirm it.

## The question for the authors

Were the FC-SH and FC-MH stores at 32K built separately from the same stream (for example in two runs of the
canonicalizer)? Or is one of 1,370 and 1,496 a transcription error?

## Options for the manuscript, depending on the answer

1. **Separate builds.** Keep both values. Add to the Table 15 caption: "At 32K the single- and multi-hop questions were
   answered from two separate builds of the store from the same stream; because slot extraction uses a language model,
   the builds differ (1,370 and 1,496 canonical entries)." Optionally report the spread as a measure of
   canonicalization variability.
2. **One value is wrong.** Correct the cell from the run log, and state one store size for the 32K stream in both rows.
3. **The run log is unavailable.** Report the 32K store size from the Qwen3.8-27B replication instead (1,533 active of
   2,310, 66.4%), which is reproducible from the repository. Present the gpt-5.4-nano store column as approximate
   ("about 60 to 65%"), which is how Section 7.4 currently words it ("keeps 59 to 65% of the raw entries").

Until this is settled, the revised Section 7 and the table keep the submitted values (59.3% and 64.8%).
