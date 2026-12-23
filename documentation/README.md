# Reproducing the local checks

Use the [setup commands](../README.md) first. The launcher owns a separate
`~/Project Work/DecisionSubtext` directory and checks its `.project-root` marker.
Keep one top-level work folder. For an additional checkout set `PROJECT_WORK_DIR`
to `~/Project Work/DecisionSubtext/checkouts/<key>` using the absolute path.
The key is the first 12 hexadecimal characters of SHA-256 of the UTF-8 encoded
absolute checkout path after `os.path.normcase`. The launcher selects this location
automatically for builds inside the project's `agents` folder. Sync a fresh locked
copy-mode environment for each checkout. Never move or share installed environments.
The shared uv download cache defaults to `~/Project Work/_Shared/Package Cache/uv`.
Use `python -B -m src.utils.dev tree` to examine dependencies. Routine commands require
the current lock. Only after a deliberate dependency review use
`python -B -m src.utils.dev lock --python 3.12`, inspect the changed lock and repeat
the tests. No editable DecisionLift checkout is needed.

On workstations with the optional `project-work` helper, launch foreground
maintenance from the registered checkout. Its child starts in disposable scratch.
Change to `PROJECT_REPO_ROOT` before invoking the commands above. The launcher
honors `PROJECT_RUN_DIR` for temporary files and Jupyter runtime state, while
executed reports and failure evidence stay outside automatic cleanup.

## Inputs and identities

The installed [DecisionLift 0.1.3 framework](https://github.com/andreasgoethals/DecisionLift/tree/bab467ae84fbc51033425ca00b367aea6c50b3b4)
supplies registry entries, splits, PCA, paired gains, score normalisation, export checks
and report utilities. The original [B1 design](https://github.com/andreasgoethals/DecisionLift/blob/05d2b1b6d73ae135df54496ab3e874ffe64ba9ce/config/B/B1.yaml)
defines seven predictors, seed 20260929, five folds and the exclusion of Spotify Genres
and Zomato Restaurants. The study keeps that plan for offline tests. The published wheel
omits paper configurations and deployment adapters. Its current paper configuration
uses four predictors. Require an agreed comparison population, authenticated public
score records with compatible identities, matching splits and checkpoints, and approved
custom-arm execution before comparing to the public leaderboard. Published aggregates
alone cannot establish fold pairing.

To inspect the public comparison, use the JSON score records from the pinned
DecisionLift release. Verify the archive against the SHA-256 recorded for DecisionLift
in the lock first. Point B1 below at its public results/decisionlift-v1/B1 folder.
The audit reads the Strands records and the four corresponding predictors. It checks
the score schema, dataset revisions, task metrics, split IDs, row counts, five folds
and predictor checkpoints. It reports overlap without registering a new result.

~~~python
import json
from pathlib import Path
from decisionsubtext.leaderboard import audit

B1 = Path("results/decisionlift-v1/B1")
components = ["strands", "catboost", "linear", "tabpfn_3_5", "causilo_1_5"]
print(audit(json.loads(p.read_bytes()) for name in components for p in (B1 / name).glob("*.json")))
~~~

The package supports external evaluation plug-ins. This study has no approved
execution or storage contract for its custom arms. Their current boundary is offline
planning, synthetic evaluations and reading verified exports.

Each experiment carries a declared integer version plus Git provenance. Archive identities
remain separate. Strands uses the [publisher revision](https://github.com/strands-labs/strands-decider/tree/b9fc83626bcca822d00f822d6c2e151b8d244ee9).
The source archive can report a fallback package version. Verify its URL and hash in the
lock. The Linux training and Strands extras describe separate runtime dependencies.
The [Tier-1 Sofia workflow](SOFIA.md) builds the two source dependencies from the
same commits directly via Git. It regenerates inputs on Sofia and requires H200,
checkpoint, adapter and restart verification before training. Leuven holds the complete
project. Return every closed run to Leuven through Globus. Never send files to Sofia
from Leuven or use a development environment for a campaign.

## Reports

Keep authorized inputs in `data/raw` and `data/processed`. Current outputs default to
`output/<experiment>/{results,manifests,logs}` and `output/figures/<experiment>`.
All four reports read existing local evidence independently. Synthesis reads the two
exports directly. Run them together from the checkout.

```sh
python -B -m src.utils.dev run --extra dev python -m src.utils.run_notebooks
```

The same function is available in the configured environment.

```python
from decisionsubtext.runner import run_all_notebooks

executed = run_all_notebooks()
```

The default uses up to four fresh kernels subject to available memory and CPU affinity.
Use `workers=2` to lower the ceiling or `workers=1` for serial execution. The command
accepts `--workers 2` and `--only experiment1`. The original single-report script also works.
During migration run one report per invocation with `--workers 1 --only NAME`.
Each kernel has its own Jupyter directories and uses one thread for common numerical
libraries. One launcher holds a lock for the batch. The returned folder under
`PROJECT_WORK_DIR/temp` contains executed copies, staged reports and, on success,
`timing.json`. Source notebooks stay unexecuted.

The launcher waits for every kernel, checks for input changes and validates figure
collisions before copying any report. A failed notebook leaves current reports intact.
Publication replaces individual files atomically, then rebuilds captions once. An
interrupted publication can be retried from unchanged evidence. Preserve any differing
figures and their manifest as a separate version before running again.

Qualification reads pilot receipts. The other reports expect the corresponding
`experiment1_export.zip` and `experiment2_export.zip` in the experiment results directories.
Missing measurements produce explicit waiting states. The cohort reference and formal
cross-learner inference remain pending the accepted interface. The notebooks never run
a producer. Generated reports remain local until scientific and privacy review.

## Scientific boundaries

Experiment 1 fits PCA only on outer training rows, with 32 components per column or
64 jointly. It compares 12 hidden-state arms and two arms that also use probabilities.
The saved float16 vectors must reproduce the head within 0.005. Experiment 2 uses
three label-independent parts per outer training fold. Optimizer rows alone determine
regression bins. Validation rows come from the fit's training partition. Held-out rows
receive only their own out-of-fold predictions. Test predictions average the three fits.
The binary decision rule is fixed at 0.5 in experiment 2. Report raw changes within
task families. Require five finite paired folds per contrast and all seven predictors
for predictor means.

### Reading the evidence

The lower-level `export.read` verifies the file. The report reader additionally checks
the clean exporter identity, all 18 selected datasets, seven predictors, every core
arm, the five folds, the task mapping and the derived gains and contrasts. Each B3
reference shown must cover that same panel. Experiment 1 requires reproduction
evidence for each dataset. Experiment 2 requires all 810 fit records. Synthesis
checks shared headline folds, scores, recipes and the hidden stores used for head-only
training. See [the analysis guide](ANALYSIS.md) for interpretation and limitations.

## Historical storage

For an inactive, independently backed up Group C source, the following commands publish
a new version and independently compare every original byte. Use an empty destination
outside the source and one publisher. Never convert live databases or training state.

```sh
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.history publish SOURCE VERSION
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.history verify SOURCE VERSION
```

The inventory maps C0 to qualification, C1 to experiment1, C2 to experiment2 and
C_synthesis to synthesis for interpretation only. Four previous notebooks remain
separate. Other files retain their original paths inside the ZIP. A failed stage stays
unpublished. Retry with the same source and version. A published version is verified
without rewriting it. Do not mix historical receipts into the current gate.
