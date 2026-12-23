#!/bin/bash
# Called by cpu.slurm and h200.slurm. Do not import the login node's environment.
set -euo pipefail
umask 077
fail() { printf '%s\n' "$1" >&2; exit 2; }
[[ $# == 5 || ( $# == 7 && $1 == cpu-check ) ]] || fail 'Expected STAGE PROJECT RUN PYTHON ACCOUNT [ACTION SHA256]'
stage=$1 project=$2 run=$3 python=$4 account=$5
[[ $project =~ ^/sofia/projects/[[:alnum:]][[:alnum:]_.-]*/DecisionSubtext$ &&
   $run =~ ^[[:alnum:]][[:alnum:]_.-]*$ && $account =~ ^[[:alnum:]][[:alnum:]_.-]*$ &&
   $python == "$project"/envs/*/bin/python && $python != */../* ]] || fail 'Invalid site paths or identifiers'
[[ ${SLURM_CLUSTER_NAME:-} == sofia && ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ &&
   ${SLURM_JOB_ACCOUNT:-} == "$account" && ${SLURM_JOB_NUM_NODES:-} == 1 &&
   ${SLURM_NTASKS:-1} == 1 && -z ${SLURM_ARRAY_TASK_ID:-} ]] || fail 'Expected one authorized Sofia probe allocation'
case "$stage" in
    cpu-check)
        [[ ${SLURM_JOB_PARTITION:-} == zen5_dense && ${SLURM_CPUS_PER_TASK:-} == 4 &&
           ${SLURM_GPUS_ON_NODE:-0} == 0 ]] || fail 'Expected a four-core Sofia CPU allocation' ;;
    h200-check)
        [[ ${SLURM_JOB_PARTITION:-} == zen4_h200 && ${SLURM_CPUS_PER_TASK:-} == 24 &&
           ${SLURM_GPUS_ON_NODE:-} == 1 ]] || fail 'Expected one Sofia H200 and 24 cores' ;;
    *) fail 'Only preflights are supported' ;;
esac
export DECISIONSUBTEXT_SOFIA_PROJECT="$project" DECISIONSUBTEXT_RUN_ID="$run"
export DECISIONSUBTEXT_SOFIA_ACCOUNT="$account"
export DECISIONSUBTEXT_OUTPUT_ROOT="$project/runs/$run/output"
export DECISIONLIFT_PLATFORM=slurm
# One process per job. A single thread is enough for the GPU probe.
threads=1
if [[ $stage == cpu-check ]]; then threads=4; fi
unset DECISIONLIFT_SHARED_IMMUTABLES DECISIONLIFT_DURABLE_ROOT DECISIONLIFT_PROJECT_ROOT DECISIONLIFT_PLUGINS
export DECISIONLIFT_STAGING_ROOT="$project/runs/$run/inputs"
if [[ $# == 7 ]]; then
    [[ ( $6 == prepare-inputs || $6 == input-check || $6 == prepare-strands ) && $7 =~ ^[a-f0-9]{64}$ ]] || fail 'Invalid input action or digest'
    stage=$6
    export DECISIONSUBTEXT_INPUT_SHA256="$7"
fi
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads
export BLIS_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads OMP_MAX_ACTIVE_LEVELS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
if [[ ${DECISIONSUBTEXT_PREVIEW:-} == 1 ]]; then
    printf '%q ' "$python" -IB -m decisionsubtext.sofia probe "$stage"
    printf '\n'
    exit 0
fi
[[ -x $python && -d $project/runs/$run/logs && -d $project/runs/$run/output ]] ||
    fail 'Missing Sofia interpreter or pre-created run directories'
[[ ! -e $project/runs/$run/SOFIA-RETURN.json && ! -L $project/runs/$run/SOFIA-RETURN.json ]] || fail 'Run already sealed for Leuven'
# Optional ordered list of reviewed site modules beside the rebuilt virtual environment.
modules=${python%/bin/python}/sofia.modules
if [[ -f $modules ]]; then
    while IFS= read -r name || [[ -n $name ]]; do
        [[ -z $name || $name == '#'* ]] && continue
        [[ $name =~ ^[[:alnum:]][[:alnum:]+_./-]*$ ]] || fail 'Invalid module entry'
        module load "$name"
    done < "$modules"
fi
scratch=$(mktemp -d "${VSC_SCRATCH_NODE:-${TMPDIR:-/tmp}}/dst-${SLURM_JOB_ID}-XXXXXXXX")
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch/cache" HF_HOME="$scratch/hf"
export HF_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet" HF_ASSETS_CACHE="$HF_HOME/assets"
unset HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_ENDPOINT
export TORCH_HOME="$scratch/torch" TRITON_CACHE_DIR="$scratch/triton" CUDA_CACHE_PATH="$scratch/cuda"
export MPLCONFIGDIR="$scratch/mpl" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
if [[ $stage == h200-check ]]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
exec "$python" -IB -m decisionsubtext.sofia probe "$stage"
