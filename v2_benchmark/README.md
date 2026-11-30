# MINEC-v2: Refreshed Gold Standard and Frozen-Transfer Evaluation

This directory contains the v2 evaluation chain backing the frozen-transfer
section of the paper. (MINEC-v2 is a new corpus generation on the live
production graph — unrelated to the `_v2`/`_v3` revision suffixes of the
v1 files in `data/`, and unrelated to `_gt2` result suffixes.) a refreshed gold standard on the live (uncurated)
production graph, dual-judge consensus plus human adjudication, and the
zero-tuning frozen-router transfer evaluation.

## Chain

1. **Candidate universe** — `build_candidates_v2_tight.py` derives the v2
   candidate pairs from the live graph snapshot. The 113MB intermediate
   `candidates_v2_tight.json` is regenerable by this script and is not
   shipped; the final evaluation set is fully contained in
   `gold_v2_final.json` (all pair ids, names, entity types, labels).
2. **Dual-judge consensus** — `consensus_v2_full.py` (run via
   `glm_nothink_run.py` and its qwen counterpart) queries GLM-5.3 (thinking
   and no-thinking variants) and Qwen3.8 over the candidate pairs;
   `consensus_v2_gold.json` holds the merged consensus. Source-text
   fragments (`build_fragments_v2.py` -> `fragments_v2.json`, same
   300-character window construction as the v1 `data/entity_fragments.json`)
   are shipped: the release policy line is that windowed grounding excerpts
   are published while full article bodies never are (v1 postgres dump was
   redacted on that basis).
3. **Human adjudication** — disagreement and no-consensus pairs went through
   two manual adjudication rounds by the domain expert (the paper's
   "independent and refreshed" labels): `build_adjudication_243.py`,
   `build_followup_243.py`, `build_anchor_supplement_26.py` produce the
   review packages; `adjudication_243_verdicts.json` and
   `adjudication_56_verdicts.json` record the expert verdicts;
   `anchor_triple_check.json` records the anchor-consensus conflicts.
4. **Final gold** — `build_gold_v2_final.py` merges consensus + adjudication
   + v1 anchors into `gold_v2_final.json`: **3,701 sampled pairs = 3,000
   new + 701 anchors; 3,685 validly labeled (16 unresolved excluded),
   2,984 effective new pairs; anchor drift 6.6%**.
5. **Frozen transfer** — `freeze_transfer_v2.py` replays the v1-frozen
   router (full-data LogisticRegression, scaler, 0.85/0.05 thresholds,
   42-feature space from the v1 release `results/scored_pairs.json`) on the
   v2 gold, with L2 verdicts from `glm53_nothink_ckpt.json` /
   `qwen38_ckpt.json` (3,701/3,701 coverage; verdict + raw model output
   only, no prompts). Results in `freeze_transfer_v2.json`; mechanism
   diagnostics (per-type intercepts, feature aliveness, McNemar) in
   `freeze_diagnostics.json`. The retrain ablation is reproduced by the
   diagnostic procedure documented in the paper (OOF retrain on the
   refreshed schema, thresholds 0.85/0.05).

Re-running the LLM stages requires API credentials (read from the
environment, never stored here). All published numbers are reproducible
offline from the shipped gold, checkpoints, and scripts.

This directory is the single source of truth for the shared chain: the
private working directory `experiments/v2_benchmark/` (outside this repo)
holds only licensing-restricted and large intermediate files, plus symlinks
into this directory for everything shipped here.
