# Running on Tier-1 Sofia

**Leuven holds the complete project. Sofia only computes.** Code reaches Sofia through Git, data
and models from their original sources. Results travel one way, **Sofia → Leuven via Globus**.
Never send files from Leuven to Sofia, and never mirror or delete in either direction. Follow the
[site guide](../vsc-library/guides/SOFIA.md) and
[storage rules](../vsc-library/guides/STORAGE.md#leuven-and-sofia).

Nothing in this repository submits a job. Commands print the `sbatch` line for a person to review.
**No step below has been run on Sofia yet.**

## Where results are kept

Jobs write to native storage on Sofia. Closed runs go to **GPFS project storage on Mindwell** in
Leuven, at `/gpfs1/project/GROUP/DecisionSubtext/runs/RUN/`. We chose it over Lustre because:

- The Globus route to that collection is the one this project's transfer code checks.
- Results are many small receipts and tables beside a few large files. GPFS project storage has
  far more room for file objects, and Lustre is tuned for large streaming files.
- It is project storage, not scratch, and DecisionLift's data is already there.

The 17 model snapshots take about 145 GB on Sofia. They are part of the run and return with it,
so check free space and licence terms on both sides first. Each full checkpoint needs another
copy, including weights, on both sites. Block the run if this is infeasible.

## Stages

Inspect the plan offline.

```sh
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.experiment0 sofia plan
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.experiment0 sofia task trace 42
```

| Stage | Tasks | Node | Purpose |
|---|---:|---|---|
| cpu-check | 1 | CPU | Storage: atomic writes, locks and checksums |
| h200-check | 1 | H200 | Accelerator, compiled kernels and a training step of a random network |
| prepare-inputs | 1 | CPU, network | Original datasets and the 18 question databases |
| input-check | 1 | CPU | Recheck them offline |
| prepare-models | 1 | CPU, network | Ten models and seven parents at pinned commits |
| plan-rows | 1 | CPU | Sample rows and tokenize them under every layout |
| gate | 10 | H200 | Experiment 0: 18 checks for one model |
| controlled | 15 | H200 | Experiment 1: controlled pairs for ten models and five parents |
| trace | 450 | H200 | Experiment 1: one model, dataset and replicate |
| adapt | 360 | H200 | Experiment 2: 1,035 adapters of the whole network |
| windows | 90 | H200 | Experiment 2: 840 adapters of four layers, only if the hand-offs differ |
| export | 3 | CPU | One verified ZIP of tables per experiment |

CPU stages use 16 `zen5_dense` cores, which also gives them about 30 GB of memory. H200 stages use one `zen4_h200` GPU and its 24 cores.

`controlled`, `trace`, `adapt` and `windows` are **blocked** in
[config/experiment0.yaml](../config/experiment0.yaml). After the gates pass, the owner reviews
the receipts and sets `scientific_execution_enabled: true` in a new commit. Use that commit for
the research jobs of the same run. The code compares both commits and accepts no other change to
source, configuration, scripts or dependencies. It also checks that all ten gates passed.

### Compute

The ten-model cost is **unmeasured**. `python -m decisionsubtext.budget`
multiplies the plan by assumed H200 speeds. GPU hours:

| | Fast | Expected | Slow |
|---|---:|---:|---:|
| Five models with the shared architecture | 333 | 676 | 1,564 |
| of which Rev | 162 | 326 | 769 |
| Five models on other backbones | 106 | 217 | 502 |
| **All ten** | **439** | **893** | **2,065** |

Group estimates and totals are rounded independently. Prompt lengths were measured on real
rows with a stand-in tokenizer. Of the expected 893 hours,
`adapt` takes 506, `windows` 295, `trace` 84 and `controlled` 8. Without windows about 598 remain. Rev is expensive because it reads the prompt once per option.
Rev's cache allowance uses four bytes per residual element. This reduces the number of
datasets where lower layers can be reused. Gates, queues and repeats are excluded.

The gate then measures reading and training speed per model, and the experiment 0 notebook prints
a token-based forecast. Median prompt lengths and window-cache reuse can underestimate cost.
Budget separately for loading, fitting, queues and retries. Confirm the walltime, array limit and
spend with the owner before research.

## Build on Sofia from Git

Confirm the membership, account, grant directory, expiry, partition limits, network permission,
quotas and balance first, and record them privately. Check that dataset and model licences allow
this use. Stop if any of these is open.

~~~bash
set -euo pipefail
umask 077
PROJECT="/sofia/projects/${GRANT:?}/DecisionSubtext"
RUN=${RUN_ID:?}
ENV="$PROJECT/envs/${ENV_ID:?}"
LIFT=bab467ae84fbc51033425ca00b367aea6c50b3b4
mkdir -p "$PROJECT"/{code,sources,envs,runs,scheduler}
git clone --no-checkout https://github.com/andreasgoethals/DecisionSubtext.git "$PROJECT/code/${STUDY_SHA:?}"
cd "$PROJECT/code/$STUDY_SHA"
git checkout --detach "$STUDY_SHA"
git submodule update --init -- vsc-library dm-library
git ls-tree HEAD -- vsc-library dm-library
git submodule status -- vsc-library dm-library
test -z "$(git status --porcelain)"
git clone --no-checkout --filter=blob:none https://github.com/andreasgoethals/DecisionLift.git "$PROJECT/sources/DecisionLift"
git -C "$PROJECT/sources/DecisionLift" cat-file -e "$LIFT^{commit}"
mkdir "$PROJECT/runs/$RUN"
mkdir "$PROJECT/runs/$RUN/output" "$PROJECT/scheduler/$RUN"
~~~

Use these setup commands only for a fresh checkout. For an existing checkout, inspect
`git status --short -- vsc-library dm-library` and preserve pending changes before aligning
either library. Workers compare both checked-out revisions with the committed gitlinks
and record both in execution receipts.

The checkout folder must be named after the full commit. Workers check the path, a clean tree,
the origin, the submodules and the installed DecisionLift commit. Give each run a new ID.
Use the same commit for preparation, row planning and all ten gates. Research and exports
check the qualifying commit against preparation and the active checkout. Only the execution
switch and prose may change across qualification. The run, plan and task must match for
progress and retries. Return mismatched attempts as interrupted.

An interrupted model download remains under a unique `models/interrupted-*` directory.
The next attempt starts that snapshot in an empty directory. Allow space for both.
A retry verifies completed snapshots and row plans. It can reuse byte-identical published
receipts, Parquet tables and worker exports. Preserve conflicting evidence and investigate
before continuing. Test atomic hard-link publication on the project filesystem in experiment 0.

~~~bash
test ! -e "$ENV"
export UV_CACHE_DIR="$PROJECT/uv-cache" UV_PROJECT_ENVIRONMENT="$ENV"
uv sync --compile-bytecode --locked --python 3.12 --extra training --no-install-package decisionlift
PY="$ENV/bin/python"
uv pip install --compile-bytecode --python "$PY" --no-deps "decisionlift @ git+https://github.com/andreasgoethals/DecisionLift.git@$LIFT"
uv pip check --python "$PY"
"$PY" -IB -c 'import fla, torch; print(torch.__version__, torch.version.cuda)'
"$PY" -IB -m decisionsubtext.experiment0 sofia sources
~~~

The `training` extra includes the Gated DeltaNet kernels (`flash-linear-attention`). Without
them Transformers falls back to a slow loop, so the gate refuses to pass. `h200-check` confirms
that the installed PyTorch works with the site's driver. List needed site modules in
`$ENV/sofia.modules`, one per line. Jobs never write bytecode, so `--compile-bytecode` saves every
job from compiling its imports. Never reuse an environment or cache from Leuven.

Each worker creates a private cache before loading modules and sets its paths again
afterwards. Verify that Sofia supplies writable node scratch, native scratch or a
job temporary directory outside home and project storage. The worker stops if none
is usable. Keep downloaded snapshots and research outputs in the run tree. The
temporary cache is discarded at exit.

## Prepare and compare the inputs independently

DecisionLift 0.1.3 supplies the loader and producers, but its package omits the study YAML.
[The Sofia configuration](../config/sofia.json) pins the catalogue, question
design fields, row counts and five-fold split IDs from the
[DecisionLift Git revision](https://github.com/andreasgoethals/DecisionLift/tree/bab467ae84fbc51033425ca00b367aea6c50b3b4).
Recheck `config/general/1_data_and_questions` and
`results/decisionlift-v1/B1/strands` together on revision changes.

1. Inspect `sources` offline. It lists the exact 18 MulTaBench Kaggle slugs
   under `chico89`, version 1, each data.csv and metadata.json SHA-256, and
   split IDs. The public B1 records cover 665,406 rows. Keep both exclusions and seed 20260929. Obtain approval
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
4. On authorized Leuven compute, independently read a closed, consistent
   directory containing exactly the 18 originals with the pinned reader.

~~~bash
"$LEUVEN_PY" -IB -m decisionsubtext.experiment0 sofia reference "$CLOSED_REFERENCE_DIR"
~~~

Compare the records in Leuven after returning the experiment 0 checkpoint below. Send no
reference file to Sofia. Logical digests cover active recipes, ordered payloads
and row maps including nulls. SQLite headers, build times and inactive versions
may differ. The return separately requires exact file bytes. Resolve any
discrepancy before scaling. Public split IDs alone cannot prove equivalence.

## Render, review, submit

Take the two network plans and their digests from `sofia sources` and `sofia models`. Approve
each plan separately before supplying its digest. A digest identifies the plan and grants no permission.

```bash
args=(--project "$PROJECT" --run "$RUN" --account "${ACCOUNT:?}" --python "$PY")
render() { "$PY" -IB -m decisionsubtext.experiment0 sofia render "$@" "${args[@]}"; }
render cpu-check --minutes 10
render h200-check --minutes 10
render prepare-inputs --minutes "${MINUTES:?}" --sha256 "${SOURCE_PLAN_SHA256:?}"
render input-check --minutes "$MINUTES" --sha256 "${PREPARATION_SHA256:?}"
render prepare-models --minutes "$MINUTES" --sha256 "${MODEL_PLAN_SHA256:?}"
render plan-rows --minutes "$MINUTES" --sha256 "$PREPARATION_SHA256"
render gate --minutes "$MINUTES" --concurrency 5
render export --minutes 30 --only 0
```

`PREPARATION_SHA256` is printed in the log of `prepare-inputs`. Read the printed `command`, then
run it from the same checkout in a login shell. `--after JOB...` waits for successful jobs, and
`--only 3 7` repeats chosen array indices.

### Return experiment 0 before enabling research

Stop all writers and rule out queued or restarting work. On authorized Sofia compute, copy and seal
a **separate generation** with a fresh ID. Keep scheduler logs for this operation outside both
trees and outside the worker log directory. Slurm opens worker logs in
`$PROJECT/scheduler/$RUN` before Python can check the seal. Each checkpoint and final seal
copies closed logs into content-addressed folders under the run's `logs/` directory. Keep the
external originals until verified recovery. Return any late scheduler messages in a separate
closed generation. The command checks every copied file and preserves the original unsealed run. Never use a
partial generation or reuse its ID after failure.

```bash
GENERATION="${RUN}-experiment0"
"$PY" -IB -m decisionsubtext.transfer checkpoint "$GRANT" "$GROUP" "$RUN" "$GENERATION" --closed
```

Follow steps 2–5 under [Return the run to Leuven](#return-the-run-to-leuven) with `GENERATION`
in place of `RUN` for preview, transfer, verification and recovery. Do not seal the working run
at this point. Keep both Sofia copies through verified recovery. Verify all 18 input identities,
gate evidence, tokenizer coverage (especially all 30 Wine options), telemetry and costs before
requesting acceptance. H2O has prompt checks only for publisher parity. Confirm Nimble's
reference code and all model licences on Sofia. Missing inputs or failed checks block research.

Only after approval, obtain the switch-only commit through Git in its own checkout and build a
new native environment pointing at that checkout. Repeat the setup with new `STUDY_SHA` and
`ENV_ID`, skipping the existing DecisionLift clone and run-directory creation. Rebuild `args`
with the new `PY`, retaining the original unsealed `RUN` and its verified local inputs.
The gate configuration, scripts, study code, dependency lock and library pins must be unchanged.

### Research arrays

From that checkout, once authorized:

```bash
render controlled --minutes "$MINUTES" --concurrency 4
render trace --minutes "$MINUTES" --concurrency "${GPUS:?}"
render adapt --minutes "$MINUTES" --concurrency "$GPUS"
render export --minutes 30 --only 1
render windows --minutes "$MINUTES" --concurrency "$GPUS"
render export --minutes 30 --only 2
```

All tasks of one array share a time limit, and Rev needs several times longer than the others. Split
`adapt` and `windows` in two arrays, so the short tasks can start in gaps of the queue:

```bash
split() { "$PY" -IB -c 'import sys; from decisionsubtext import study
print(*[i for i, t in enumerate(study.tasks()[sys.argv[1]]) if (t["model"] == "rev") == (sys.argv[2] == "rev")])' "$@"; }
render adapt --minutes "${LONG:?}" --concurrency "$GPUS" --only $(split adapt rev)
render adapt --minutes "$MINUTES" --concurrency "$GPUS" --only $(split adapt others)
```

Before the first array, check what the site guide does not document: the largest array
(`scontrol show config | grep -i MaxArraySize`), the time limit (`scontrol show partition zen4_h200`)
and the project quota, also in number of files.

`trace` and `adapt` may run side by side. Submit `windows` only after every `trace` task. If the
measured hand-offs span less than four layers or cannot distinguish window boundaries, its tasks pass without training,
and the export of experiment 2 is complete without them and records the reason.

## Watch and repeat

`sofia progress` lists finished and unfinished tasks of the current run. It needs the same site
variables as a job. Unfinished includes indices with no receipt, also listed under `not_started`. Check Slurm before retrying.

```bash
squeue -j "$JOB"
sacct -D -j "$JOB" --format=JobID,JobName,Submit,Start,End,State,Elapsed,AllocTRES,MaxRSS,ExitCode
```

Check all submissions under a requeued job ID, including their times and exit codes.
A checkpoint exit of 85 does not satisfy `afterok`. Account for all allocations and
reconcile scheduler logs even when startup fails before Python runs.

Every attempt reaching the Python worker writes a receipt in `runs/RUN/execution/`, also when it fails. A task publishes its
tables at once, in one checksummed ZIP, when it is complete. Repeating it verifies and reuses a finished bundle and
recomputes an unfinished one from the start. Training arms are stored one by one, so a repeated
`adapt` task continues with the first missing arm. Find the cause of a failure before repeating.

## Return the run to Leuven

Prove a small end-to-end return and restore before scaling. Return failed
and interrupted runs too. During long runs periodically publish each complete
checkpoint generation under its own immutable ID using the same `checkpoint` command. Include hidden states,
adapters, model and optimizer checkpoints, restart and random state,
predictions, evaluations, manifests, telemetry, scheduler logs, execution
receipts and all other artifacts. Reconcile expected outputs and failures
against actual files. Hashing cannot detect an artifact never written.

1. Stop all writers and rule out queued or restarting jobs. Confirm closure
   through accounting and file checks. Python workers and the sealing command use
   the same exclusive lock outside the run. Verify it across nodes before scaling.
   Never remove lock files. An attempted task with no successful attempt requires an
   interrupted return. Earlier failed attempts stay in the returned evidence. Preserve the evidence even when a run cannot resume.
   Never transfer live databases or open logs. Seal on Sofia compute with
   scheduler logs outside the closed tree. Use `--state interrupted` for
   quiescent failure evidence. Sealing with `--state checkpoint` also closes that
   directory permanently. Use `checkpoint` above to keep working on the original. Preserve any seal and never reopen the run for writing.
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
   and validate coverage and provenance. For a checkpoint copy, restore into a fresh isolated
   directory named for the manifest's original `origin` run so input identities remain valid.
   Verify saved LoRA predictions using the [reload procedure](README.md#files). The current
   restart unit is a completed arm. Never claim optimizer continuation from an inference
   snapshot. Record the outcome and independent
   backup in Leuven. Finish before grant expiry. Retain all Sofia originals
   through verified recovery. Cleanup requires separate authorization and a
   consumer check. Restart only from complete verified state already available
   independently on Sofia. Otherwise stop.
