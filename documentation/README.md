# How the study works

## One chain of evidence

Every experiment uses the same ten models, 18 datasets, sampled rows and labels.

1. **Experiment 0** checks publisher agreement where numerical references exist and tests how
   the implementation reads, replaces and trains states.
2. **Experiment 1** follows the answer through the frozen network. It returns the *hand-off
   depth* of each model and its *best frozen readout*.
3. **Experiment 2** spends the same labels on different parts of the network. One confirmatory and
   one exploratory contrast use those two numbers.
4. **Synthesis** draws both on the same depth axis.

[ANALYSIS.md](ANALYSIS.md) defines each quantity.

### Why these ten models

| Group | Models | Measurements |
|---|---|---|
| Shared Qwen3.5-4B architecture | Kev-4B, Nox-4B, Intern-Decision-4B, Rev-gen1-mini, H2O Lightning-4B | Primary contrast on two replicates, eight training windows on the first |
| Other backbones | Kev-9B, Kev-8B, Nimble-9B, Strands-2B, Strands-E4B | Depths, hand-offs, frozen readouts and whole-network training, one replicate |

- **The shared group matches architecture and size.** Base and instruction-tuned weights differ.
  Training windows exist only here, because "four layers" means something else in another network.
- **The other group asks what generalizes.** Kev has one recipe on three backbones and Strands has
  two generations on two. Nimble repeats the symbol readout at 9B. Strands-E4B leaves the Qwen family.
- **Different readouts.** Pointer, candidate score, answer symbols and isolated options are the
  main designs among open releases.
- **Known parents and a readable scoring rule.** Hosted models expose no states.
- **A built-in check.** In Gemma's last 18 layers the attention reuses keys and values of earlier
  layers. Swapping everything except the readout's states must do nothing there.

Left out: releases with a non-commercial licence (Jeff-1.1, StartLux-4B), state-space backbones,
encoder models, and models too large to train for this many cells. SII-4B is the first reserve.

Each model gets its publisher's own prompt, so prompts differ. Ten chosen models support
statements about these models, not about all decision models.

### What is known, and what this adds

| Prior result | Consequence here |
|---|---|
| Zhang et al., *AnyJev Technical Report* (2026), Appendix D: label-free maps and agreement by depth on frozen language models. Section 8: a head fitted per question on frozen states beats their debiased readout by 0.13 | Reading earlier depths and fitting a frozen readout are not new. They are the baseline |
| Geuter et al., *Releasing the Inner Jev* (2026), Table 5 and Appendix G: LoRA beats a frozen head, also on Qwen3.5-4B | H1 is expected. The question is whether it survives a stronger frozen opponent on these 18 datasets |
| Rastogi and Saravia, *Small Heads, Strong Decisions* (2026), Table 3: five readouts trained alike reach 81.3 to 82.0% in-domain | Readout design may matter little once trained. We compare releases, not readouts in isolation |
| Allahyar et al., *GLiDE* (2026), Section 6.1: repeating middle layers gains 0.56 to 0.69 points | Middle layers can hold unused capacity |
| Rao and Callison-Burch, *Removing Position Bias in Decision Models* (2026): option order changes 27.2% of Kev-4B's choice answers | Order matters. It is fixed here, which is a limit |

We found no earlier work on decision models that

- swaps states between runs to find when the readout carries the answer, on real rows and on
  controlled pairs
- tests whether a state holds an option's meaning or its place in the list
- trains one layer window at a time and compares the profile with a hand-off measured beforehand,
  provided that the hand-offs differ enough to test this

Released models are also compared with their untuned parents. Probes and frozen readouts cover all
ten. Hand-offs and training cover the five whose parent can answer with symbols (Intern, Rev, H2O,
Nimble and Strands-E4B), because pointer and candidate heads do not exist in the parents.

## Rows and leakage

| Rule | How it is enforced |
|---|---|
| Test rows are DecisionLift's outer test folds, scored once | Folds are rebuilt and compared with the published split IDs |
| Rows are sampled without reading labels | Order is a hash of the request text |
| Every model sees the same rows | A row must fit in 3,072 tokens under every prompt layout. Longer rows are dropped, never cut |
| The same text never appears in two parts | Texts are compared without case, punctuation and spacing, and each contributes one row |
| Sensitivity to near-duplicates | Skill is also reported without test rows whose TF-IDF similarity to a training text is 0.80 or more |
| Score levels come from training labels only | Quantile cuts are fitted on the `fit` rows |
| Penalties, depths, readouts, learning rates and epochs never see test rows | All are chosen on `select` rows |
| Readouts that compare a network before and after training are fair | The adapted network's readout uses `probe` rows, which LoRA never saw. The released network's gets the `fit` and `select` rows as well, so both sides used the same labels. A second version uses the `probe` rows on both sides |

Each dataset and replicate has 1,792 `fit` and 256 `select` rows, 512 to 1,024 `probe` rows and 300
to 900 `test` rows. A dataset with fewer stops the row plan. The
two replicates use different test folds but share training rows, so they are averaged before
any test. Experiment 0 reports the sample sizes and exclusion counts for inspected rows.

One leak cannot be excluded. The publishers do not list all their training data. None names a
dataset of this study in the material we checked, but that is not proof of absence.

## Experiment 0

Run the local suite first. It checks the code on random networks with the real layer pattern.

```sh
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.experiment0 local
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.experiment0 sofia plan
```

On Sofia, 18 checks then run per model on the real weights. Limits are in
[config/experiment0.yaml](../config/experiment0.yaml).

| Question | Checks |
|---|---|
| Is it the publisher's model? | Probabilities against the publisher's code, parent states against stock Transformers |
| How large is numerical noise? | Same batch twice, BF16 against FP32, alone against padded |
| Are reading and swapping correct? | Last-depth lens, a full state swap, a start from stored states, attention direction, aligned prompts, enough solved tasks |
| Is training correct? | Unchanged start, gradient in every layer, overfitting a small batch, weights restored |
| Will it run? | Compiled kernels, peak memory at the token limit |

H2O Lightning is served by a patched vLLM engine that this study cannot run. Its prompt tokens
are compared with the publisher's and its two-way attention is tested by behaviour. Its
probabilities have **no numerical reference**.

A failed gate is kept under `results/rejected` and blocks every research task of the run.

## Files

| Location | Contents |
|---|---|
| `config/` | `cohort.yaml` (models, rows, depths) and one file per experiment, each with a `version` |
| `src/decisionsubtext/` | `decoder`, `controlled`, `trace`, `readouts`, `finetune` measure. `study`, `prepared`, `sofia` run. `evidence`, `analysis`, `figures`, `report` explain. `lift` reads DecisionLift's tables, `budget` counts the cost |
| `src/decisionsubtext/strands/` | The archived pilot on Strands Decider 2B, kept to read old exports |
| `scripts/slurm/sofia/` | The three launchers |
| `output/` | Exports, receipts, figures and reports. Not in Git |

Each result identifies the experiment and cohort versions, task and pinned inputs. Execution
receipts record the Git commit. Exports are single ZIP files of tables. Readers check member
hashes, required tables and planned cells. A combined report requires a common run, row plan,
model snapshots and runtime.

The plan produces up to 2,350 task bundles, excluding logs, execution receipts, inputs, exports
and checkpoint copies. A kept LoRA bundle contains the trained head, adapter tensors, target
cut points for regression, test row indices and log probabilities. After verifying the bundle
identity and checksums, load its `arrays.npz` with `allow_pickle=False`. Use
`finetune.restore_lora(model, arrays, settings)` with the original released model and training
configuration. Compare `finetune.predict` on `test_rows` with `test`, then call
`finetune.release(model, adapted)`. This is an inference snapshot. No mid-arm optimizer
restart is implemented. An interrupted arm starts over from its seed.

## Reports

After verifying recovery in Leuven, place the three exports at `output/<experiment>/results/<experiment>_export.zip`, then run

```sh
python -B -m src.utils.dev run --extra dev python -m src.utils.run_notebooks
```

Use `--only experiment1 --workers 1` for a single report or `--workers 1` for sequential
execution. The default runs independent kernels concurrently within local resource limits.
Each kernel starts in `notebooks/` using the locked interpreter. Outputs are saved in place
after all selected kernels succeed. An edited notebook or conflicting figure blocks replacement.
Preserve existing figure versions before changing the underlying results.

Without an export the notebook reports pending evidence. Each final cell prints its complete
report to `output/<experiment>/results/notebook/_stdout.txt`. The runner combines these into
`output/All_Results.md` and the figure manifests into `output/CAPTIONS.md` in notebook order.
Use `--summaries-only` to rebuild both without running code cells. Inspect notebooks and both
summaries for private details before any commit. Keep PDFs, per-run evidence and exports out of Git.

## Environment

The launcher creates one environment per checkout below `~/Project Work/DecisionSubtext`. An
additional checkout sets `PROJECT_WORK_DIR` to `checkouts/<key>` in that folder. The key is the
first 12 hexadecimal characters of the SHA-256 of the normalized checkout path. Change
dependencies with `python -B -m src.utils.dev lock --python 3.12`, review the lock and rerun the
tests. DecisionLift is installed from a pinned commit. It supplies the datasets, questions and
folds, and is never edited here.

## Building on DecisionLift

[DecisionLift](https://github.com/andreasgoethals/DecisionLift) measures what a decision model's
*answers* add to a tabular predictor. Its live leaderboard ranks 16 open-weight models by that gain and
shows calibration, stability, meaning-following and cost beside it. This study asks what the same
networks hold *beyond* their answers. It imports DecisionLift as a package and never changes it.

- **Shared ground.** The 18 datasets, questions and outer folds come from the package.
- **Shared weights.** Intern, H2O, Nimble and Strands-2B are the same released files in both studies.
- **The join.** `decisionsubtext.lift` reads the published summary tables, checks them against their
  manifest and puts three quantities per dataset beside the leaderboard gain: the skill of the
  answer, what a better frozen readout adds, and what training adds. The synthesis notebook shows
  this, a leaderboard-style table for all ten models, and a check that both studies
  measured the same answer quality.
- **The way back.** DecisionLift accepts plug-ins through the entry point `decisionlift.plugins`. A
  frozen readout or an adapter from this study could enter there as a *label-trained* model and be
  ranked under its rules. That is a later step: it needs finished results and a maintainer's review.

The folder of the tables is set in `config/synthesis.yaml`. Without it the notebook skips the join.

## Archived pilot

An earlier design measured whether Strands Decider 2B's states help tabular learners. Its code
stays importable from `decisionsubtext.strands`. Its results are not part of this study.
`python -m decisionsubtext.history verify SOURCE VERSION` checks an archive without changing it.
