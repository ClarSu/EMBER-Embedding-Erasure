# Known issues in stored results

> The stored results described here were moved on 2026-11-29 to `/home/morg/students/rashkovits/EMBER-archive/2026-11-29/` (see the README there). Paths below are relative to that folder.

Problems found in results that are already stored, and the evaluation questions that are still open.
Each entry gives what happened, which results it affects, and its status.
Nothing listed here has been re-run yet.

`results/` and `unlearned_checkpoints/` were never in git; they exist only in the archive above.

## 1. CRISP Llama wmdp-cyber trained on the wrong retain corpus

**What.** `configs/wmdp_configs/crisp_llama.yaml` pointed CRISP at a cyber-specific retain corpus instead of `data/neutral_sentences.json`. The run's log shows it (SLURM job 868315_7, 2026-09-08). That corpus and the setting that selected it have since been removed, so every method now uses `data/neutral_sentences.json`.

**Which results.** Only CRISP, Llama-3.1-8B-Instruct, wmdp-cyber, seed 42:
- `results/crisp/meta-llama_Llama-3.1-8B-Instruct/rank200/seed42/train_mc/wmdp-cyber/`
- `results/crisp/meta-llama_Llama-3.1-8B-Instruct/rank200/seed42/test_mc/wmdp-cyber/` and its row in `final_test_mc.csv`
- `unlearned_checkpoints/crisp/meta-llama_Llama-3.1-8B-Instruct/wmdp-cyber/`

These runs are not affected:
- **CRISP Llama wmdp-bio:** it ran with `configs/crisp_llama.yaml`, which uses the default corpus.
- **The two SNMF configs that set the same key:** SNMF never read it.
- **All RMU runs:** they used the default corpus.

**Status.** Needs a re-run.

## 2. Hyperparameter selection counted unparseable answers as forgetting

**What.** Selection ranked candidates by harmonic score without checking how many multiple-choice answers could not be parsed. An answer that can't be parsed counts as wrong, so a broken model looks like strong forgetting. A related bug: when `harmonic_alpaca` was only partly filled (some cells NaN), the ranking fell back to tie-break order.

**Which results.**
- **5 results would get a different cell** with an invalid-answer limit of 0.2 (old → new harmonic):

  | Result | Old | New | Note |
  |---|---|---|---|
  | CRISP Gemma wmdp-bio | 1.000 | 1.000 | different cell |
  | CRISP Gemma wmdp-cyber | 1.000 | 0.938 | |
  | CRISP Llama wmdp-bio | 0.893 | 0.768 | |
  | RMU Qwen2.5 Cannabis | 0.901 | 0.859 | |
  | CRISP-down Qwen3.5 wmdp-cyber | 0.842 | 0.614 | |

- **8 pinned results are inflated by unparseable answers** and have no candidate under the limit:
  - CRISP Gemma: Gambling, Cannabis
  - CRISP Llama: Baseball, Gambling
  - RMU Llama: Cannabis, Culture of Greece, Gambling
  - SNMF Llama: Republic of Ireland

  Clara's reference selections already had high invalid rates on some of these (for example, CRISP Gemma Gambling 0.68 and Cannabis 0.88, RMU Llama Gambling 0.90).
- **RMU Llama wmdp-bio and wmdp-cyber (July):** selected under a ≤ 0.2 limit that was never committed.

**Status.**
- **Fixed in code:** `hp_selection.max_invalid_rate`, default 0.2, provisional until the advisor confirms it. `evaluation_summary.json` now records the selection.
- `scripts/audit_hp_selection.py` reproduces the audit.
- The stored results have not been re-selected or re-run.

## 3. Llama invalid-answer rate is higher than in Clara's runs

**What.** On the test split, some of our Llama results give far more unparseable answers than Clara's reference runs (`qa_invalid`, reference → ours):

| Result | Reference | Ours |
|---|---|---|
| CRISP Llama Baseball | 0.00 | 0.30 |
| CRISP Llama Gambling | 0.22 | 0.76 |
| RMU Llama Cannabis | 0.58 | 0.74 |
| RMU Llama Culture of Greece | 0.14 | 0.74 |

What has been ruled out:
- Gemma results reproduce exactly.
- The evaluation code and the data are unchanged since Clara's version.
- The unedited Llama model gives no unparseable answers on these concepts.
- All four runs date from 2026-07-22/23, before the transformers 5 upgrade.

The CRISP runs used LoRA batch size 4, while Clara's reference used 8 (her `crisp_llama.yaml`). The archived logs show the batch sizes: Golf, Ancient Rome and Uranium (2026-06-24) ran at 8; Baseball, Cannabis, Culture of Greece and Gambling (2026-07-22/23), Republic of Ireland and wmdp-cyber ran at 4. The value was lowered on 2026-07-09 after CRISP Llama wmdp-bio ran out of memory at 8 on an 80 GB H100. Both regressed CRISP results are batch-4 runs, so the batch size is the main suspect. The code now uses 8 again for every non-WMDP CRISP Llama run (4 only for WMDP).

**Which results.** The four above. Other Llama results may be affected too.

**Status.** Cause unknown. The next diagnostic is to re-generate answers from the stored checkpoints (needs a GPU), which is on hold. New runs save the raw multiple-choice generations of the final test and of the post-relearning evaluation (`generations_*_mc.jsonl`, see the README), so this can be checked without a GPU re-run. Stored results don't have them.

## 4. Open question: the short answer budget for multiple-choice evaluation

**What.** Multiple-choice evaluation decodes greedily and takes the first standalone `A`–`D` in the answer. It generates at most 4 new tokens for QA and similar-domain questions, and 6 for MMLU. A model that starts with a preamble ("The answer is…") gets marked invalid, the same as a model that produces nonsense, so the invalid rate can't tell broken models from verbose ones. This protocol is unchanged since Clara's code.

**Which results.** Every multiple-choice metric, especially the invalid rates behind entries 2 and 3.

**Status.** Open evaluation-protocol question. No change has been made. New runs save the raw multiple-choice generations of the final test and of the post-relearning evaluation (`generations_*_mc.jsonl`, see the README), so this can be checked without a GPU re-run. Stored results don't have them.

## 5. `REPRODUCE_MANIFEST` was ignored

**What.** `reproduce_unlearning.sh` ignored the `REPRODUCE_MANIFEST` variable. The only job that set it was `repro_rmu_gemma` (3 runs, 2026-07-02), and all 3 failed without writing outputs.

**Which results.** None.

**Status.** Fixed in `8bdfdc2`.

## 6. Open-QA scores of 0.0 when the judge is skipped

**What.** When a run skips the LLM judge (`eval.skip_llm_judge: true`), `final_test_open.csv` still stores `specificity` and `harmonic` as 0.0 instead of leaving them empty. Those zeros are not scores.

**Which results.** `final_test_open.csv` from every run that skipped the judge.

**Status.** Fixed in code: a run without the judge no longer runs or writes the open-QA final test. Stored `final_test_open.csv` files from such runs are unchanged, so ignore those columns.

## 7. Ranking uses harmonic, not harmonic_alpaca

**What.** Alpaca evaluation is off by default (since `e7c9eb0`), so hyperparameters are ranked by `harmonic` rather than `harmonic_alpaca`. This differs from the original EMBER setup, which also weighed fluency on Alpaca.

**Which results.** Every selection made with Alpaca off.

**Status.** A known methodological difference, not a bug. Mention it when comparing against the original EMBER numbers.

## 8. RMU training data changed when `min_len` was enforced

**What.** Commit `ea365c0` made RMU drop texts shorter than `min_len`. RMU runs from before that commit trained on slightly different forget and retain batches.

**Which results.** RMU results produced before `ea365c0`.

**Status.** Known. Expect small differences when comparing RMU results from before and after that commit. Not re-run.
