# DecisionSubtext on Tier-1 Sofia

**Leuven is authoritative. Sofia is temporary compute space.** Keep the complete
project in Leuven, including code, configurations, inputs, weights, checkpoints,
receipts and results. The only inter-site route is **Sofia → Leuven via Globus**.
Never send files from Leuven to Sofia, even indirectly. No mirroring, reverse
sync or deletion. Preserve DecisionLift and historical Group C assets.

Follow the [pinned site guide](../vsc-library/guides/SOFIA.md) and
[storage rules](../vsc-library/guides/STORAGE.md#leuven-and-sofia).
All site commands below require separate approval. This project can render two
synthetic checks, independent CPU preparation and read-only input verification.
No research submissions are enabled. Keep notebooks local.

## Inspect the plan locally

From the checkout after the [local setup](../README.md#local-setup), run

```sh
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.sofia plan
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.sofia sources
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.sofia task part1 42
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.sofia task finalize 42
```

The plan prints a digest, counts, resources and executable status. Task inspection
shows the intended arguments for one array index. It never invokes a producer or
scheduler. Retain the plan digest with the Git commit, lock digest, submodule pin and
study versions. Array positions only have meaning within that frozen plan.

| Stage | Tasks | Intended allocation and purpose |
|---|---:|---|
| cpu-check | 1 | Four zen5_dense cores. Check three-way held-out assembly and test averaging on synthetic scores. |
| h200-check | 1 | One zen4_h200 GPU. Check the installed Strands pointer head on random vectors for 30 options with a loss, backward pass and optimizer update. |
| prepare-inputs | 1 | Connected CPU. Acquire the original datasets and build the 18 databases. |
| input-check | 1 | CPU. Recheck the local build and estimate raw vector bytes. |
| prepare-strands | 1 | Connected CPU. Verify the publisher snapshots and audit every prepared prompt. |
| hidden-pilot | 3 | One H200 per dataset. Qualify the six vectors and pointer readout. |
| training-pilot | 9 | One H200 per task family and update recipe. |
| wine-stress | 1 | Check the longest selected Wine prompts before scaling. |
| extract | 18 | One H200 task per dataset. Reuse each store across learners and outer folds. |
| part0, part1, part2 | 270 each | One H200 per fit, grouped by dataset, fold and update recipe. |
| finalize | 270 | CPU verification and assembly of the corresponding three completed fits. |
| export | 2 | CPU collection after a compatible DecisionLift scoring interface and complete paired folds are available. |

The last seven rows describe future work. The custom predictor execution between
feature creation and export remains pending. The resource plan alone cannot make
a publication-ready benchmark.

## Build on Sofia from Git

Confirm Tier-1 membership, account, exact grant directory spelling, expiry,
partition limits, network permissions, native paths and the actual cluster name.
Record both sites' locations, quotas in bytes and objects, available balance and
end date privately. Confirm source licences and permission to process and return
the entire run, including failed attempts. Budget for node-local downloads,
SQLite construction, temporary project scratch, transfer and recovery. Stop before
setup if any condition is unresolved.

Use the same approved published revision and submodule pins independently on
both sites. On an authorized Sofia setup allocation use fresh paths. Check every
submodule status for a leading space and matching commit. The separate Git clone
supplies DecisionLift study configuration without using any existing worktree.

~~~bash
set -euo pipefail
umask 077
PROJECT="/sofia/projects/${GRANT:?}/DecisionSubtext"
RUN=${RUN_ID:?}
ENV="$PROJECT/envs/${ENV_ID:?}"
LIFT=bab467ae84fbc51033425ca00b367aea6c50b3b4
STRANDS=b9fc83626bcca822d00f822d6c2e151b8d244ee9
mkdir -p "$PROJECT"/{code,sources,envs,runs}
git clone --no-checkout https://github.com/andreasgoethals/DecisionSubtext.git "$PROJECT/code/${STUDY_SHA:?}"
cd "$PROJECT/code/$STUDY_SHA"
git checkout --detach "$STUDY_SHA"
test "$(git rev-parse HEAD)" = "$STUDY_SHA"
git submodule update --init --recursive
git ls-tree HEAD -- vsc-library dm-library
git submodule status --recursive
test -z "$(git status --porcelain)"
git clone --no-checkout --filter=blob:none https://github.com/andreasgoethals/DecisionLift.git "$PROJECT/sources/DecisionLift"
git -C "$PROJECT/sources/DecisionLift" cat-file -e "$LIFT^{commit}"
mkdir "$PROJECT/runs/$RUN"
mkdir "$PROJECT/runs/$RUN"/{logs,output}
~~~

Give each run a unique ID and one writer. Reuse only verified clean sources.
Use the full approved SHA as the checkout directory name. The worker verifies
the checkout path, clean commit, Git origin, submodules and installed Git pins.
Build a separate CPython 3.12 environment per architecture with the approved
toolchain and a Sofia-only package cache. Skip the two workstation archive
installs, retain locked transitive dependencies and install those same revisions
directly through Git. Keep the editable study checkout at its original path.
Do not resync this environment with workstation defaults.

~~~bash
test ! -e "$ENV"
export UV_CACHE_DIR="$PROJECT/uv-cache" UV_PROJECT_ENVIRONMENT="$ENV"
uv sync --locked --python 3.12 --extra dev --no-install-package decisionlift --no-install-package strands-decider
PY="$ENV/bin/python"
uv pip install --python "$PY" --no-deps "decisionlift @ git+https://github.com/andreasgoethals/DecisionLift.git@$LIFT" \
  "strands-decider @ git+https://github.com/strands-labs/strands-decider.git@$STRANDS"
uv pip check --python "$PY"
"$PY" -IB -c 'from decisionsubtext.benchmark import sofia_dependencies; print(sofia_dependencies())'
"$PY" -IB -m decisionsubtext.sofia sources
~~~

Record Git origins, full hashes, installed versions, toolchain, lock digest and
optional module names in the run log. Jobs read `$ENV/sofia.modules`, one
reviewed module per line. Confirm PyTorch compatibility with the actual GPU
and driver. Never reuse an environment, image, package cache or checkpoint
from Leuven.

## Prepare and compare the inputs independently

The original probe only read existing databases. DecisionLift 0.1.3 supplies
the loader and producers but omits study YAML from the installed package.
[The Sofia configuration](../config/sofia.json) pins the catalogue, question
design fields, row counts and five-fold split IDs from the
[DecisionLift Git revision](https://github.com/andreasgoethals/DecisionLift/tree/bab467ae84fbc51033425ca00b367aea6c50b3b4).
Recheck `config/general/1_data_and_questions` and
`results/decisionlift-v1/B1/strands` together on revision changes.

1. Inspect `sources` offline. It lists the exact 18 MulTaBench Kaggle slugs
   under `chico89`, version 1, each data.csv and metadata.json SHA-256, split
   IDs, model revisions and the weight inventory digest. The public B1 records
   cover 665,406 rows. Keep both exclusions and seed 20260929. Obtain approval
   for the exact source plan. The digest alone grants no permission.
2. On connected CPU compute, `prepare-inputs` requires a fresh
   `runs/RUN/inputs`. DecisionLift downloads and verifies original sources and
   builds one documented-task-v3 bank across the full population. A single
   node-local writer creates and activates the per-column and joint SQLite
   sets, retaining exact text, empty slots and every row link. Closed files
   are byte-checked under `inputs/DecisionLift/data/decision_inputs` beside
   independent raw inputs in `inputs/DecisionLift/data/raw`. Retain the
   `inputs/preparation.json` digest from the Sofia job log. Use a new run
   for any failed build.
3. `input-check` binds that digest to the Sofia run, study, lock and source
   plan. It rereads raw files offline and checks B1 splits, bank membership,
   active recipes, payload hashes, ordered input numbers and every row link.
   The vector estimate excludes models, overhead, training state and backups.
4. On authorized Leuven compute, independently read a closed, consistent
   directory containing exactly the 18 originals with the pinned reader.

~~~bash
"$LEUVEN_PY" -IB -m decisionsubtext.sofia reference "$CLOSED_REFERENCE_DIR"
~~~

Compare the records in Leuven after returning the qualification run. Send no
reference file to Sofia. Logical digests cover active recipes, ordered payloads
and row maps including nulls. SQLite headers, build times and inactive versions
may differ. The return separately requires exact file bytes. Resolve any
discrepancy before scaling. Public split IDs alone cannot prove equivalence.

## Prepare the model and token counts

In a bare installation the tokenizer and audit fail with
`StudyConfigurationMissing` for `extractors` and `feature_creation`, and phase 0
has no registered output folder. `prepare-strands` rechecks the local build,
exports only `config/` from the exact DecisionLift Git commit to a private
node-local workspace and starts a fresh interpreter there. It obtains Strands
and the separate Qwen base directly from pinned Hugging Face repositories,
verifies files against DecisionLift's weight inventory and uses the installed
Git publisher for the renderer. The original base revision was inferred
from publisher provenance. Preserve that qualification.

DecisionLift audits every prepared prompt. Any overflow blocks use. Never
truncate prompts to pass. Retain `runs/RUN/model/DecisionLift` in full,
including checkpoints, tokenizers, counts, reports, configuration and receipts.
Check the completion receipt and exit status together. Ordinary exceptions
preserve closed work where possible. Node loss can destroy unfinished local
work. Return surviving evidence. Missing permissions, unavailable original
sources, Git or network failures and hash mismatches block preparation.
There is no import fallback.

## Render and review the jobs

Render on the site with the matching interpreter and account. The planner prints
a JSON object. No command below calls Slurm.

```bash
args=(--project "$PROJECT" --run "$RUN" --account "${ACCOUNT:?}" --python "$PY")
"$PY" -IB -m decisionsubtext.sofia render cpu-check "${args[@]}" --minutes 10
"$PY" -IB -m decisionsubtext.sofia render h200-check "${args[@]}" --minutes 10
"$PY" -IB -m decisionsubtext.sofia render prepare-inputs "${args[@]}" --minutes "${BUILD_MINUTES:?}" \
  --sha256 "${APPROVED_SOURCE_PLAN_SHA256:?}"
# After successful preparation, use the digest from this run's Sofia log.
"$PY" -IB -m decisionsubtext.sofia render input-check "${args[@]}" --minutes "${CHECK_MINUTES:?}" \
  --sha256 "${PREPARATION_SHA256:?}"
"$PY" -IB -m decisionsubtext.sofia render prepare-strands "${args[@]}" --minutes "${MODEL_MINUTES:?}" \
  --sha256 "${PREPARATION_SHA256:?}"
```

For each separately approved step, inspect the printed `command` before using it from the
same checkout in the Sofia login shell. Do not evaluate program output automatically.
Use only the rendered command. The raw Slurm scripts lack the per-run log path
and account. Confirm append mode and a log destination inside the unsealed run.
Never queue a job against a sealed run. Slurm opens its log before the worker starts.
The scheduler must receive the real account, verified log directory and realistic
time. Ten minutes is an initial probe request, not a measured runtime. The H200
request follows Sofia's one-GPU ratio of 24 cores. No memory overrides, Leuven
cluster selector or full environment export are used. The four CPU cores are an
initial measurement choice. Confirm host memory and filesystem headroom before
preparing or verifying inputs. Confirm network permission for both preparation jobs.

Keep the job ID and inspect both accounting and the run log.

```bash
squeue -j "$JOB"
scontrol show job "$JOB"
sacct -j "$JOB" --format=JobID,JobName,State,Elapsed,AllocCPUS,AllocTRES,MaxRSS,ExitCode
```

Require successful completion, a matching receipt and expected measurements.
After allocation checks, each Python attempt writes a separate receipt in
`runs/RUN/execution/` named by stage, Slurm job ID and restart count.
Preserve scheduler logs even when failure occurs before Python starts. A failed
source check stops downstream work. Only the synthetic probes and `prepare-inputs`
can run without prepared databases. Neither probe authorizes scientific execution.
Investigate pending, failed or interrupted jobs before requesting any retry.
A synthetic step establishes neither full-model memory fit nor scientific acceptance.

## Return and verify every generation

Prove a small end-to-end return and restore before scaling. Return failed
and interrupted runs too. During long runs periodically publish each complete
checkpoint generation under its own immutable ID. Include hidden states,
adapters, model and optimizer checkpoints, restart and random state,
predictions, evaluations, manifests, telemetry, scheduler logs, execution
receipts and all other artifacts. Reconcile expected outputs and failures
against actual files. Hashing cannot detect an artifact never written.

1. Stop all writers and rule out queued or restarting jobs. Confirm closure
   through accounting and file checks. Python workers and the sealing command use
   the same exclusive lock outside the run. Verify it across nodes before scaling.
   Never remove lock files. Failed or incomplete execution receipts require an
   interrupted return. Preserve the evidence even when a run cannot resume.
   Never transfer live databases or open logs. Seal on Sofia compute with
   scheduler logs outside the closed tree. Use `--state interrupted` for
   quiescent failure evidence and `--state checkpoint` for closed restart
   generations. Preserve any seal and never reopen the run for writing.
2. Record the printed digest independently. `SOFIA-RETURN.json` travels
   inside the run and covers every other file. Preserve the seal receipt and
   subsequent operations logs separately and include them in a closed return.
3. Follow the [library preview procedure](../vsc-library/guides/SOFIA.md#globus-between-sites).
   Check both listings and exact case. The Sofia source is
   `/sofia/projects/GRANT/DecisionSubtext/runs/RUN/`. The fresh Leuven collection
   destination is `/GROUP/DecisionSubtext/runs/RUN/`, mounted at
   `/gpfs1/project/GROUP/DecisionSubtext/runs/RUN/`. Confirm a new destination.
   Checksum sync can overwrite conflicts. Leave deletion disabled.
   These commands print a preview and never invoke Globus.

~~~bash
"$PY" -IB -m decisionsubtext.transfer seal "$GRANT" "$GROUP" "$RUN" --closed --state complete
"$PY" -IB -m decisionsubtext.transfer preview "$GRANT" "$GROUP" "$RUN"
~~~

4. Only an authorized operator may perform the reviewed Globus transfer.
   Record the task ID and inspect `globus task show TASK_ID`. Wait for
   `SUCCEEDED`. Supply the observed status and task UUID on Leuven compute.
   The verifier works offline and cannot query Globus.

~~~bash
"$LEUVEN_PY" -IB -m decisionsubtext.transfer verify "$GRANT" "$GROUP" "$RUN" \
  --sha256 "${SEAL_SHA256:?}" --task-id "${TASK_ID:?}" --status "${OBSERVED_STATUS:?}"
~~~

5. Check membership, relative names, counts, sizes and SHA-256. Keep conflicts
   separate and inspect the original task before retrying. File verification
   leaves recovery pending. Restore from Leuven, reopen stores, reproduce input
   identities, test checkpoint reload and optimizer continuation where applicable,
   and validate coverage and provenance. Record the outcome and independent
   backup in Leuven. Finish before grant expiry. Retain all Sofia originals
   through verified recovery. Cleanup requires separate authorization and a
   consumer check. Restart only from complete verified state already available
   independently on Sofia. Otherwise stop.

## Scaling after qualification

Use a measured H200 pilot per task family and recipe. The sizing helper rejects
old-site timings and estimates part and full-fold walltime separately. Start with
one concurrent worker per array and raise the cap only within the awarded budget.
Three independent arrays at concurrency N can consume up to 3N GPUs. Do not
multiply fits by the seven predictors. Reuse the sealed features on matching folds.

For a proposed finalizer, inspect the resource description with three distinct
array job IDs from the same plan.

```bash
"$PY" -IB -m decisionsubtext.sofia render finalize "${args[@]}" --minutes "${CPU_MINUTES:?}" \
  --concurrency 1 --after "$PART0_ID" "$PART1_ID" "$PART2_ID"
```

Slurm's [aftercorr dependency](https://slurm.schedmd.com/sbatch.html#OPT_dependency)
lets CPU index i start when all three corresponding GPU indices succeed. Verify
support and job IDs on the site. Independently validate the three file hashes,
split, checkpoint, recipe and row assignments. Preserve completed parts on retry.
A failed dependency needs review even if an earlier job was later requeued.

The existing Mindwell launchers use a different architecture and storage contract.
Hidden-state and training pilots are disabled. Reuse the B1 joint baseline and
experiment1 vectors only after independently establishing their source and exact
identities on Sofia. Block the comparison when they are unavailable. The Leuven
archives stay in place. CPU finalization and export are also disabled on Sofia.
Sofia still needs a sealed full-model image, reviewed mounts, a checkpoint restore
test, real qualification evidence and a compatible DecisionLift custom-arm scorer.
The generic Slurm backend has no sealed H200 adapter. A production runner must
bind the regenerated databases and separate model and audit paths, rebuild the
publisher's offline base-model lookup, persist trainable and optimizer state
at restartable boundaries and prove restoration before enabling any fits.
Research entry points stay blocked. A passing synthetic probe or preparation
job cannot establish scientific acceptance.
