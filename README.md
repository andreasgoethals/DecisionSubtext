# DecisionSubtext

Do Strands hidden states improve prediction beyond its answer probabilities? Does
fine-tuning improve performance on unseen rows? This preliminary study builds on the
[DecisionLift benchmark](https://github.com/andreasgoethals/DecisionLift).
The local workflow checks the design with synthetic data and reads existing evidence.
Training, new benchmark scores and leaderboard submission remain disabled.

| Stage | Question or check |
|---|---|
| qualification | Do the released head, hidden-state capture and fold-specific training pass the required pilots? |
| experiment1 | What do the state end, question end and answer positions add at layers 12 and 24, per column and jointly? |
| experiment2 | Do head-only, LoRA-only and combined updates improve joint probabilities over the frozen model? |
| synthesis | How do these gains compare on the same datasets, predictors and folds? |

## Local setup

Install Git, Bash (Git Bash on Windows), uv and CPython 3.12. Run from this checkout.
The first sync builds a separate environment. Use its Python for your editor and kernel.

```sh
python -B -m src.utils.dev paths
python -B -m src.utils.dev sync --extra dev
python -B -m src.utils.dev check
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.adaptation --plan
```

Run all four local notebooks with one command after setup.

```sh
python -B -m src.utils.dev run --extra dev python -m src.utils.run_notebooks
```

In the configured Python environment, call `run_all_notebooks()` from
`decisionsubtext.runner`. The [report instructions](documentation/README.md#reports)
cover worker limits, executed copies and how results are checked before publication.

The [workflow](documentation/README.md) covers the report sequence, data layout and
dependency checks. No external checkout, model weights, paid API or cluster account is
required for the local tests. Production needs a reviewed runner and storage contract.
The original seven-predictor design and the current DecisionLift paper roster differ.
Do not interpret the plan counts or fixtures as leaderboard measurements.

## Tier-1 Sofia

Leuven holds the complete, authoritative project. Sofia is temporary compute space.
Obtain code directly from Git and prepare inputs independently on Sofia.
The only cross-site transfer is **Sofia → Leuven via Globus** for every result.
The [Sofia workflow](documentation/SOFIA.md) describes the source checks and recovery.
Inspect the task layout and source pins offline.

```sh
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.sofia plan
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.sofia sources
```

The planner never submits work. The separate [Sofia launchers](scripts/slurm/sofia)
support preflights and separately approved CPU preparation. Research execution
remains blocked. The Mindwell scripts remain for historical reference.
