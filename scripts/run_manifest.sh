#!/usr/bin/env bash
# Run one row (or every row) of an erasure job manifest.
#
# Manifest format: tab-separated, one header row, '#' comments and blank lines
# ignored. Task i runs the i-th data row (0-based).
#
#   kind       target                 concept    train_eval  features_source  args
#   config     configs/rmu_gemma.yaml wmdp-bio   mc          local            --skip-llm-judge
#   reproduce  snmf/gemma             Golf       -           -                --skip-llm-judge
#
#   kind             config: target is a YAML config. reproduce: target is
#                    METHOD/MODEL, a cell of configs/reproduce/selected_hyperparameters.yaml.
#   train_eval       mc | open, or - for the default (mc; reproduce: the paper's).
#   features_source  hf | local, or - for the config's value.
#   args             extra ember.run_erasure flags (e.g. --skip-llm-judge), or -.
#                    Skipping the LLM judge is always explicit here.
#
# Usage:
#   MANIFEST=configs/qwen_configs/jobs.manifest.crisp.tsv ./scripts/run_manifest.sh 3
#   MANIFEST=... RUN_ALL=1 ./scripts/run_manifest.sh        # every row, one after another
#
# SLURM array, one GPU job per row (see scripts/slurm/ember_array.slurm):
#   MANIFEST=configs/qwen_configs/jobs.manifest.crisp.tsv \
#     sbatch --array=0-9 scripts/slurm/ember_array.slurm
#
# Optional environment:
#   CHECKPOINT_ROOT  pass --checkpoint-root (default: the config's checkpoint.root)
#   SKIP_LLM_JUDGE=1 add --skip-llm-judge to every row
#   OVERWRITE=1      add --overwrite;  FINAL_TEST_ONLY=1  add --final-test-only
#   DRY_RUN=1        print the command instead of running it

set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export SLURM_LOG_SUBDIR="${SLURM_LOG_SUBDIR:-run_manifest}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    # shellcheck source=scripts/ember_runner_env.sh
    source "${REPO_ROOT}/scripts/ember_runner_env.sh"
fi

: "${MANIFEST:?set MANIFEST to a jobs.manifest*.tsv file}"
if [[ "${MANIFEST}" != /* ]]; then
    MANIFEST="${REPO_ROOT}/${MANIFEST}"
fi
if [[ ! -f "${MANIFEST}" ]]; then
    echo "Missing manifest: ${MANIFEST}" >&2
    exit 1
fi

HEADER=$'kind\ttarget\tconcept\ttrain_eval\tfeatures_source\targs'
if [[ "$(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "${MANIFEST}" | head -n 1)" != "${HEADER}" ]]; then
    echo "Manifest ${MANIFEST} must start with the header row:" >&2
    echo "  ${HEADER//$'\t'/<TAB>}" >&2
    exit 1
fi

data_rows() {
    grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "${MANIFEST}" | tail -n +2
}

run_one() {
    local task_id="$1"
    local row kind target concept train_eval features_source args
    row="$(data_rows | sed -n "$((task_id + 1))p")"
    if [[ -z "${row}" ]]; then
        echo "No manifest row for task ${task_id} in ${MANIFEST}" >&2
        exit 1
    fi
    IFS=$'\t' read -r kind target concept train_eval features_source args <<< "${row}"

    local cmd=(python -m ember.run_erasure --concepts "${concept}")
    case "${kind}" in
        config)
            if [[ ! -f "${REPO_ROOT}/${target}" ]]; then
                echo "Config not found: ${REPO_ROOT}/${target}" >&2
                exit 1
            fi
            cmd+=(--config "${REPO_ROOT}/${target}") ;;
        reproduce)
            cmd+=(--reproduce "${target}") ;;
        *)
            echo "Unknown kind ${kind:-<empty>} in task ${task_id} (expected config or reproduce)" >&2
            exit 1 ;;
    esac
    [[ -n "${train_eval:-}" && "${train_eval}" != "-" ]] && cmd+=(--train-eval "${train_eval}")
    [[ -n "${features_source:-}" && "${features_source}" != "-" ]] && cmd+=(--features-source "${features_source}")
    if [[ -n "${args:-}" && "${args}" != "-" ]]; then
        local extra
        read -r -a extra <<< "${args}"
        cmd+=("${extra[@]}")
    fi
    [[ -n "${CHECKPOINT_ROOT:-}" ]] && cmd+=(--checkpoint-root "${CHECKPOINT_ROOT}")
    [[ "${SKIP_LLM_JUDGE:-0}" == "1" ]] && cmd+=(--skip-llm-judge)
    [[ "${OVERWRITE:-0}" == "1" ]] && cmd+=(--overwrite)
    [[ "${FINAL_TEST_ONLY:-0}" == "1" ]] && cmd+=(--final-test-only)

    echo "================================================================"
    echo " run_manifest | job=${SLURM_JOB_ID:-local} task=${task_id} node=${SLURMD_NODENAME:-local}"
    echo " Repo:     ${REPO_ROOT}"
    echo " Manifest: ${MANIFEST}"
    echo " Row:      ${row//$'\t'/ | }"
    echo " Command:  $(printf "%q " "${cmd[@]}")"
    echo "================================================================"
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        return 0
    fi
    "${cmd[@]}"
    echo "Done: task ${task_id} (${kind} ${target} | ${concept})"
}

if [[ "${RUN_ALL:-0}" == "1" ]]; then
    total="$(data_rows | wc -l)"
    for ((i = 0; i < total; i++)); do
        run_one "${i}"
    done
else
    run_one "${1:-${SLURM_ARRAY_TASK_ID:-0}}"
fi
