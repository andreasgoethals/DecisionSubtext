# DecisionSubtext

A decision model reads a text, a question and a list of options, and returns a probability for
each option. Rev scores each option in a separate pass. This study asks three questions about ten released models.

1. **When does the answer reach the readout?** At which layer can it be read, and at which layer
   do the states behind the readout start to *carry* it?
2. **What does the readout leave behind?** How much better could the same frozen network answer?
3. **When labels arrive, what has to change?** The readout, the whole network, or only the
   layers just before the decision is handed over?

The rows, questions and folds come from 18 datasets of the
[DecisionLift benchmark](https://github.com/andreasgoethals/DecisionLift).

> **Status.** The current study has been tested on small random networks. The ten-model study
> has **no scientific results** yet. Real weights and the Sofia runtime still need qualification.
> Research jobs stay blocked until experiment 0 passes and its receipts are accepted.

## The study

| Part | Question | What it does |
|---|---|---|
| [Experiment 0](notebooks/experiment0.ipynb) | Can every measurement be trusted? | Local tests, then 18 checks per model on real weights |
| [Experiment 1](notebooks/experiment1.ipynb) | When does the answer reach the readout, and what is left behind? | Reads all depths, swaps states between runs, fits better readouts on the frozen network |
| [Experiment 2](notebooks/experiment2.ipynb) | What has to change when labels arrive? | LoRA on the whole network, on four layers at a time, and with a new readout |
| [Synthesis](notebooks/synthesis.ipynb) | Do the answers fit together? | Puts depth, hand-off and training gain on one axis, beside DecisionLift's leaderboard |

Experiment 1 sets up both contrasts of experiment 2. Its best frozen readout is the opponent that
fine-tuning must beat (H1, confirmatory). Its hand-off depth marks where the gain from training
should drop (H2, exploratory, because the five models it rests on cannot confirm it).

## The models

Five models share the **Qwen3.5-4B architecture**. Kev uses the base checkpoint and the other
four use the instruction-tuned parent. Only this group gets the training-window comparison. Five more use **other backbones** and get the core
measurements on one replicate. They ask whether a finding survives another size or family.

| Model | How it reads the answer | Backbone |
|---|---|---|
| [Kev-4B](https://huggingface.co/jaredpalmer/kev-4b) | a pointer from the last token to each option | shared |
| [Nox-4B](https://huggingface.co/vllm-sr/Decision-1.0-Nox-4B) | a learned score per candidate | shared |
| [Intern-Decision-4B](https://huggingface.co/internlm/Intern-Decision-4B) | probabilities of answer symbols | shared |
| [Rev-gen1-mini](https://huggingface.co/delip/Rev-gen1-mini) | Yes minus No, one pass per option | shared |
| [H2O Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) | probabilities of answer letters, two-way attention | shared |
| [Kev-9B](https://huggingface.co/jaredpalmer/kev-9b) | pointer | Qwen3.5-9B |
| [Kev-8B](https://huggingface.co/jaredpalmer/kev-8b) | pointer | Qwen3-8B, attention in every layer |
| [Nimble-9B](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B) | probabilities of answer letters | Qwen3.5-9B |
| [Strands-2B](https://huggingface.co/StrandsAgents/strands-decider-2B-qwen3.5-v1-2610) | pointer | Qwen3.5-2B |
| [Strands-E4B](https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v2-2611) | probabilities of answer codes, two-way attention inside the text | Gemma 4 E4B |

Releases differ in readout, attention, training data and starting checkpoint at once. A difference
between two models is a difference between two releases, not proof about one design choice. The
untuned parents provide a baseline. Changing the attention mask can also change the result. Revisions are pinned in
[config/cohort.yaml](config/cohort.yaml).

## Local setup

Install Git, Bash (Git Bash on Windows), uv and CPython 3.12. Run from this checkout. The first
command prints the folders that will be used. The environment is created outside the checkout.

```sh
python -B -m src.utils.dev paths
python -B -m src.utils.dev sync --extra dev
python -B -m src.utils.dev run --extra dev python -m decisionsubtext.experiment0 local
python -B -m src.utils.dev run --extra dev python -m src.utils.run_notebooks
```

The tests need no weights, GPU or cluster account. Without results, the notebooks run and say
that they are waiting for an export. To include the public leaderboard comparison, set
`DECISIONSUBTEXT_LIFT_SUMMARIES` locally to the published DecisionLift release's
`summaries` directory. The synthesis checks the three CSV files against `MANIFEST.json`.
Without this optional source it skips the external comparison. Reports are saved in the four
notebooks. Review `output/All_Results.md` and `output/CAPTIONS.md` before publication.
See [report options](documentation/README.md#reports) for sequential and single-notebook runs.

## Documentation

- [How the study works](documentation/README.md): design, leakage rules, files and reports
- [How to read the results](documentation/ANALYSIS.md): definitions, tests and limits
- [Running on Tier-1 Sofia](documentation/SOFIA.md): setup, stages, return to Leuven

Cite with [CITATION.cff](CITATION.cff). The code has an [MIT license](LICENSE). Models and
datasets keep their own licenses.
