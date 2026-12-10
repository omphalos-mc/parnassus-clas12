#!/bin/bash
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --job-name=clasdis_eval_chain
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err

# Run the full CLAS12 evaluation chain end to end, with the pre-trained scatE
# classifier supplying the scattered-electron reconstruction efficiency:
#
#   1. scatE_filter        : AllEvents -> pflow_scatE == 1 reference for step 3's -d
#   2. eval                : event -> particle full-chain generation; the
#                            scatE_filter block of the eval config keeps each
#                            event with the classifier's probability while the
#                            input is read
#   3. postprocess_eval    : cuts, matching, DIS kinematics, four-vectors
#
# Step 1 is skipped automatically if its output file already exists, so a re-run
# costs only steps 2-3. Use --refilter to force it.
#
# Usage:
#   sbatch src/parnassus_core/experiments/clas12_RGA/scripts/run_evaluation_chain.sh --data <input.root> [options]
#
#   The paper run (every classifier-kept event of all 29.91M in v8_test.root; postprocess_eval
#   was then run by hand with -n 6000000, see scripts/README.md):
#   sbatch src/parnassus_core/experiments/clas12_RGA/scripts/run_evaluation_chain.sh --data <parnassus_data>/v8/v8_test.root --eval-dir clasdis_filtered --refilter --n-read 29910000 --n-events 29910000 --suffix _paper --skip-postprocess
#
#     --data FILE         Input AllEvents ROOT file (default: $DATA).
#     --eval-dir D        Output directory for steps 2-3 (default <input stem>_filtered).
#                         Its name is also the stem of the eval output file.
#     --refilter          Rebuild the reference even if it already exists.
#     --n-events N        Classifier-kept events to evaluate (default 500_000).
#     --n-read N          Input events the reference covers (default -1 reads all). Must cover every event eval scans.
#     -bs, --batch-size N Eval dataloader batch size (default 4096).
#     --suffix S          Suffix for the eval output filename stem.
#     --skip-postprocess  Stop after eval.py.
#     -h, --help          Show this help.
#
#   The classifier checkpoint, mode and seed come from the scatE_filter block of
#   evaluation/configs/config.yaml.

set -eo pipefail

# --- Args ----------------------------------------------------------------
REFILTER=0
N_EVENTS=500_000
N_READ=-1
BATCH_SIZE=4096
SUFFIX=""
SKIP_POSTPROCESS=0
EVAL_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data)             DATA="$2"; shift 2 ;;
        --eval-dir)         EVAL_DIR="$2"; shift 2 ;;
        --refilter)         REFILTER=1; shift ;;
        --n-events)         N_EVENTS="$2"; shift 2 ;;
        --n-read)           N_READ="$2"; shift 2 ;;
        -bs|--batch-size)   BATCH_SIZE="$2"; shift 2 ;;
        --suffix)           SUFFIX="$2"; shift 2 ;;
        --skip-postprocess) SKIP_POSTPROCESS=1; shift ;;
        -h|--help)          grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown argument: $1" >&2
           echo "Usage: sbatch $0 [--data FILE] [--eval-dir D] [--refilter] [--n-events N] [--n-read N] [-bs N] [--suffix S] [--skip-postprocess]" >&2
           exit 1 ;;
    esac
done

# --- Environment ---------------------------------------------------------
# Submit from the repository root with the parnassus-core environment active;
# sbatch passes that environment on to the job.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${DATA:?pass --data <input.root> or export DATA=<input.root>}"
if [[ ! -f "${DATA}" ]]; then
    echo "ERROR: DATA=${DATA} is not a file; give the input ROOT file itself." >&2
    exit 1
fi
DATA="$(realpath "${DATA}")"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

cd "${REPO_ROOT}"

# --- Paths ---------------------------------------------------------------
FILTER=parnassus_core.experiments.clas12_RGA.evaluation.scatE_filter
CONFIG_DIR=src/parnassus_core/experiments/clas12_RGA/evaluation/configs
EVAL_CONFIG="${CONFIG_DIR}/config.yaml"
POSTPROCESS_CONFIG="${CONFIG_DIR}/postprocess_union.yaml"

SOURCE_ROOT="${DATA}"
TRUTH_ROOT="${DATA%.root}_filtered_truth.root"
: "${EVAL_DIR:=$(basename "${DATA}" .root)_filtered}"
DATASET_NAME="$(basename "${EVAL_DIR}")"
RUN_CONFIG="${EVAL_DIR}/eval_config${SUFFIX}.yaml"

mkdir -p "${REPO_ROOT}/logs/slurm" "${EVAL_DIR}"

# --- Eval config ---------------------------------------------------------
python - "${EVAL_CONFIG}" "${RUN_CONFIG}" "${EVAL_DIR}" "${DATASET_NAME}" "${SOURCE_ROOT}" <<'EOF'
import sys

import yaml

src, dst, eval_path, name, path = sys.argv[1:]
with open(src) as f:
    cfg = yaml.safe_load(f)
cfg["eval_path"] = eval_path
cfg["data"].pop("top_folder", None)
cfg["data"]["datasets"] = [{**cfg["data"]["datasets"][0], "name": name, "path": path}]
with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
EOF

# --- Info ----------------------------------------------------------------
echo "Host:        $(hostname)"
echo "Job:         ${SLURM_JOB_NAME:-interactive} (${SLURM_JOB_ID:-none})"
echo "Source:      ${SOURCE_ROOT}"
echo "Reference:   ${TRUTH_ROOT}"
echo "Eval dir:    ${EVAL_DIR}"
echo "Eval config: ${RUN_CONFIG} (from ${EVAL_CONFIG})"
echo "n_events/n_read: ${N_EVENTS} / ${N_READ}   batch=${BATCH_SIZE}"
echo "Started:     $(date)"

# --- 1. Reference: pflow_scatE == 1 events -------------------------------
if [[ ! -f "${TRUTH_ROOT}" || "${REFILTER}" -eq 1 ]]; then
    echo -e "\n=== [1/3] scatE_filter (pflow_scatE == 1) -> ${TRUTH_ROOT} ==="
    python -m "${FILTER}" \
        -i "${SOURCE_ROOT}" \
        -o "${TRUTH_ROOT}" \
        -ne "${N_READ}"
else
    echo -e "\n=== [1/3] reusing existing ${TRUTH_ROOT} (pass --refilter to rebuild) ==="
fi

echo "time:    $(date)"

# --- 2. Full-chain evaluation --------------------------------------------
echo -e "\n=== [2/3] eval.py (event -> particle, scatE-filtered input) ==="
SUFFIX_ARGS=()
[[ -n "${SUFFIX}" ]] && SUFFIX_ARGS=(--suffix "${SUFFIX}")
python -m parnassus_core.evaluation.eval \
    -c "${RUN_CONFIG}" \
    -bs "${BATCH_SIZE}" \
    -ne "${N_EVENTS}" \
    --num_workers 8 \
    "${SUFFIX_ARGS[@]}"

EVAL_OUTPUT=$(find "${EVAL_DIR}" -maxdepth 1 -type f \
    -name "${DATASET_NAME}_eval_*k${SUFFIX}.root" -printf '%T@ %p\n' 2>/dev/null \
    | sort -rn | head -n1 | cut -d' ' -f2- || true)
if [[ -z "${EVAL_OUTPUT}" ]]; then
    echo "ERROR: no eval output found under ${EVAL_DIR}" >&2
    exit 1
fi
echo "Eval output: ${EVAL_OUTPUT}"

echo "time:    $(date)"

# --- 3. Postprocessing ---------------------------------------------------
if [[ "${SKIP_POSTPROCESS}" -eq 1 ]]; then
    echo -e "\n=== [3/3] skipped (--skip-postprocess) ==="
else
    echo -e "\n=== [3/3] postprocess_eval.py ==="
    python -m parnassus_core.evaluation.postprocess_eval \
        -i "${EVAL_OUTPUT}" \
        -d "${TRUTH_ROOT}" \
        -o "${EVAL_DIR}/postprocess${SUFFIX}.root" \
        -n -1 \
        -c "${POSTPROCESS_CONFIG}"
fi

echo -e "\nFinished:    $(date)"
