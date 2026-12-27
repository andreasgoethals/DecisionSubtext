#!/bin/bash
# Called by cpu.slurm and h200.slurm. Never imports the login node's environment.
set -euo pipefail
umask 077
fail() { printf '%s\n' "$1" >&2; exit 2; }
[[ $# == 6 || $# == 7 ]] || fail 'Expected QUEUE STAGE PROJECT RUN PYTHON ACCOUNT [SHA256]'
queue=$1 stage=$2 project=$3 run=$4 python=$5 account=$6
[[ $project =~ ^/sofia/projects/[[:alnum:]][[:alnum:]_.-]*/DecisionSubtext$ &&
   $run =~ ^[[:alnum:]][[:alnum:]_.-]*$ && $account =~ ^[[:alnum:]][[:alnum:]_.-]*$ &&
   $python == "$project"/envs/*/bin/python && $python != */../* ]] || fail 'Invalid site paths or identifiers'
case "$queue:$stage" in
    cpu:cpu-check|cpu:export|h200:h200-check|h200:gate|h200:controlled|h200:trace|h200:adapt|h200:windows)
        [[ $# == 6 ]] || fail 'This stage takes no digest' ;;
    cpu:prepare-inputs|cpu:input-check|cpu:prepare-models|cpu:plan-rows)
        [[ $# == 7 && $7 =~ ^[a-f0-9]{64}$ ]] || fail 'Expected an approved SHA-256'
        export DECISIONSUBTEXT_INPUT_SHA256="$7" ;;
    *) fail 'Unknown stage for this queue' ;;
esac
case "$stage" in
    gate|controlled|trace|adapt|windows|export)
        [[ ${SLURM_ARRAY_TASK_ID:-} =~ ^[0-9]+$ ]] || fail 'Expected an array task' ;;
    *) [[ -z ${SLURM_ARRAY_TASK_ID:-} ]] || fail 'Expected a single job' ;;
esac
[[ ${SLURM_CLUSTER_NAME:-} == sofia && ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ &&
   ${SLURM_JOB_ACCOUNT:-} == "$account" && ${SLURM_JOB_NUM_NODES:-} == 1 &&
   ${SLURM_NTASKS:-1} == 1 ]] || fail 'Expected one authorized Sofia allocation'
if [[ $queue == cpu ]]; then
    threads=16
    [[ ${SLURM_JOB_PARTITION:-} == zen5_dense && ${SLURM_CPUS_PER_TASK:-} == 16 &&
       ${SLURM_GPUS_ON_NODE:-0} == 0 ]] || fail 'Expected a 16-core Sofia CPU allocation'
else
    # Solvers run on the GPU. TF-IDF and tokenization use a few cores.
    threads=8
    [[ ${SLURM_JOB_PARTITION:-} == zen4_h200 && ${SLURM_CPUS_PER_TASK:-} == 24 &&
       ${SLURM_GPUS_ON_NODE:-} == 1 ]] || fail 'Expected one Sofia H200 and 24 cores'
fi
export DECISIONSUBTEXT_SOFIA_PROJECT="$project" DECISIONSUBTEXT_RUN_ID="$run"
export DECISIONSUBTEXT_SOFIA_ACCOUNT="$account"
export DECISIONSUBTEXT_OUTPUT_ROOT="$project/runs/$run/output"
export DECISIONLIFT_PLATFORM=slurm
unset DECISIONLIFT_SHARED_IMMUTABLES DECISIONLIFT_DURABLE_ROOT DECISIONLIFT_PROJECT_ROOT DECISIONLIFT_PLUGINS
export DECISIONLIFT_STAGING_ROOT="$project/runs/$run/inputs"
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads
export BLIS_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads OMP_MAX_ACTIVE_LEVELS=1
# Only the approved snapshot step may reach the Hugging Face Hub, without any token.
offline=1
if [[ $stage == prepare-models ]]; then offline=0; fi
export HF_HUB_OFFLINE=$offline TRANSFORMERS_OFFLINE=$offline HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
if [[ ${DECISIONSUBTEXT_PREVIEW:-} == 1 ]]; then
    printf '%q ' "$python" -IB -m decisionsubtext.experiment0 sofia run "$stage"
    printf '\n'
    exit 0
fi
[[ -x $python && -d $project/scheduler/$run && -d $project/runs/$run/output ]] ||
    fail 'Missing Sofia interpreter or pre-created run directories'
[[ ! -e $project/runs/$run/SOFIA-RETURN.json && ! -L $project/runs/$run/SOFIA-RETURN.json ]] || fail 'Run already sealed for Leuven'
# Isolate every attempt, including modules that import libraries during activation.
job_scratch() {
    local candidate base protected
    for candidate in "${VSC_SCRATCH_NODE:-}" "${VSC_SCRATCH:-}" "${TMPDIR:-}"; do
        [[ $candidate == /* ]] || continue
        base=$(cd -P -- "$candidate" 2>/dev/null && pwd -P) || continue
        [[ $base != / && -w $base && -x $base && $base/ != "$project/"* ]] || continue
        for protected in "$HOME" "${VSC_HOME:-}"; do
            [[ -d $protected ]] || continue
            protected=$(cd -P -- "$protected" && pwd -P) || return 2
            [[ $base/ != "$protected/"* ]] || continue 2
        done
        if mktemp -d -- "$base/dst-${SLURM_JOB_ID}-XXXXXXXX"; then return 0; fi
    done
    fail 'No writable Sofia job scratch outside home and project storage'
}
scratch=$(job_scratch)
readonly scratch
trap 'rm -rf -- "$scratch"' EXIT  # Only this attempt's disposable caches.
route_caches() {
    local key
    export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch/cache" HF_HOME="$scratch/hf"
    export HF_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet" HF_ASSETS_CACHE="$HF_HOME/assets"
    export HF_DATASETS_CACHE="$HF_HOME/datasets" PIP_CACHE_DIR="$scratch/pip"
    unset HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_ENDPOINT HF_TOKEN HUGGING_FACE_HUB_TOKEN
    export TORCH_HOME="$scratch/torch" TRITON_CACHE_DIR="$scratch/triton" CUDA_CACHE_PATH="$scratch/cuda"
    export MPLCONFIGDIR="$scratch/mpl" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
    export TORCH_EXTENSIONS_DIR="$scratch/extensions"
    for key in XDG_CACHE_HOME HF_HOME HF_HUB_CACHE HF_XET_CACHE HF_ASSETS_CACHE HF_DATASETS_CACHE \
               PIP_CACHE_DIR TORCH_HOME TRITON_CACHE_DIR CUDA_CACHE_PATH MPLCONFIGDIR \
               TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR; do
        mkdir -p -- "${!key}"
        [[ -w ${!key} && -x ${!key} ]] || fail 'Unusable job cache'
    done
}
route_caches
# Optional ordered list of reviewed site modules beside the rebuilt virtual environment.
modules=${python%/bin/python}/sofia.modules
if [[ -f $modules ]]; then
    while IFS= read -r name || [[ -n $name ]]; do
        [[ -z $name || $name == '#'* ]] && continue
        [[ $name =~ ^[[:alnum:]][[:alnum:]+_./-]*$ ]] || fail 'Invalid module entry'
        module load "$name"
    done < "$modules"
fi
route_caches
if [[ $queue == h200 ]]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
"$python" -IB -m decisionsubtext.experiment0 sofia run "$stage"
