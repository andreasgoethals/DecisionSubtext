# How to read the results

## Measures

**Skill** is one minus the model's log loss divided by the log loss of always predicting the
training frequencies. Zero is no better than the base rate and one is perfect. It can be negative.
It is comparable across yes/no, choice and score questions, and it rewards probabilities, not
only the top answer. Accuracy is exported beside it.

**Depth** counts layers from the input. States are read at 17 depths: the embedding and 16 equal
steps to the last layer, which is every second layer of a 32-layer network. Models with
different numbers of layers are compared by the share of the network that is passed.

**Hand-off depth** is where a decision moves into the states that the readout reads. Take two
inputs with different answers. Copy the *readout states* of one into the other at a single depth
and let the network finish. The recovery is 0 when the answer does not move and 1 when it becomes
the donor's. The hand-off is the first depth, interpolated, with recovery of at least 0.5. Which
states are read depends on the model: the last token, or for the Kev models, Nox and
Strands-2B the last token and the option tokens. The definition therefore differs between models. A second version swaps the last
token alone, which means the same in every model, and H2 is reported for both.

It is measured twice. On *real rows*, the pair is two rows of a dataset with different model
answers. On *controlled pairs*, two prompts differ in one fact, so the route of that fact is
known. Real rows carry the conclusions. Controlled pairs explain them.

Coverage includes eligible model and dataset combinations with zero usable pairs, even when
the model always gives the same answer. These have no measurable hand-off. Replicates are
pooled for hand-offs and averaged for the matching probe depths before computing differences.

## Experiment 1

| Result | Allows | Does not allow |
|---|---|---|
| Own answer readable at depth *d* | The final answer is linearly present in the readout states | That the network uses it there. Compare with the grey line: words alone also predict the answer |
| Truth readable at the end of the text | In nine models, the evidence is present in a state that cannot see the question. H2O reads in both directions, so it is left out | That the model relied on it |
| Hand-off at depth *h* | From *h* on, the readout states are enough to move half of the answer | Where the answer was computed. Any network reaches 1 at the last depth |
| Meaning beats place | The state refers to the option itself at that depth | Anything at the last layer of models that answer with a letter: these must hold the place |
| Best frozen readout beats the calibrated one | The published readout leaves information unused | That the publisher made a mistake: the new readout has seen labels of this dataset |

Limits to keep in mind:

- **Probes are floors.** About 800 rows for 2,048 to 4,096 dimensions. The share of a planted signal that
  the probe recovers says how much of a real one it might miss.
- **Swapped states can be unusual.** The neutral donor, which differs in an irrelevant fact,
  measures that disturbance.
- **Hand-offs across backbones are descriptive.** Prompts end differently, pointer models also swap
  their option tokens, and Strands-E4B reuses stored keys and values in its last layers. Depths are
  shown side by side, never ranked. A dataset with fewer than 16 usable pairs is dropped.
- **Readable** means 90% of the highest value of a curve. A table shows 90% of the last value too.
- **Sites overlap.** Recoveries of different token groups do not sum to one.
- **Parents.** H2O and Strands-E4B read in both directions while their parents run causally, so
  those contrasts mix training with attention. Read decision training from Intern, Rev and Nimble.
- **H2O's published answer** is the network's own letter probabilities. The product adds a
  calibration head, temperatures and a yes/no floor afterwards.
- **Before and after training**, hand-offs use different row pairs, because pairs are chosen by
  each network's own answers. Both medians and the change use only datasets measurable on both sides.
- **Score questions.** The published options describe strength of evidence and the labels are
  quantiles, so calibration also learns the scale.

## Experiment 2

All arms start at the calibrated released model with no new weights in the readout. They share
rows, seed, order and learning rates, and may keep their start. A gain is therefore a gain over
the calibrated model.

The frozen neural readout tracks early stopping separately for each learning rate. Model
selection still compares the best validation losses across rates. Training records include
short trials and the final fit. A selected trial that already ran the full schedule appears
once. A non-finite value in any trial flags the arm. The separate `final_diverged` field
describes the selected fit alone. Parameter counts include the trainable readout.

**H1, confirmatory. Adapting the network beats the best frozen readout.** The mean over datasets of
`skill(lora) - skill(frozen)`. The opponent is the best of calibration, a new linear readout, an
earlier depth, the last token of the text, the average over the text, the publisher's head tuned
further and a small network, chosen on `select` rows. No readout attends to single tokens, so H1
concerns the readouts we tried. The test is two-sided and flips the signs of the 18 dataset
differences exactly, after averaging models and replicates. H1 is about the average of these ten
models. A figure shows each model, and the robustness figure leaves out one training recipe at a time.
It also shows a harder opponent that mixes the frozen readout with a TF-IDF model of the text.

**H2, exploratory. The gain from training drops at each model's own hand-off.** Eight arms each
train four layers. At every window boundary we take the gain of the window before it minus the gain
of the window after it. Removing the mean of each model and of each boundary leaves no trace of a
profile that all models share. What remains is regressed on how close each boundary is to the
model's hand-off. The result is the extra drop at the hand-off, in skill.

- Only the five models with the same Qwen3.5-4B architecture have windows, so the p value exchanges hand-offs
  between these five. It is one-sided and cannot be below 1/120, so H2 is *suggestive* at best. Testing over datasets instead mistakes stable quirks of single models for an
  effect: with quirks of 0.01 skill, about half of our simulated null studies came out significant.
- The interval resamples datasets and measures the hand-offs again in every draw.
- H2 is **not testable** when fewer than two hand-offs are measurable, their range is below four layers, or they map to indistinguishable window boundaries. The windows are
  then not trained at all. This rule reads the hand-offs of experiment 1 and never a gain.
- Rev trains its windows on fewer sampled options than its whole network, so that one comparison
  is left empty.
- H2 says that the profile bends at the hand-off. It does not say that the window before it is the
  best one or good enough. The table distinguishes outright wins from ties and lists all windows tied for the highest mean gain.
- One seed per window is noisy. A second seed on three datasets measures by how much.

Intervals are pointwise 95% bootstraps over datasets. Groups with fewer than ten datasets show
their range instead. Mean differences below 0.01 skill are called negligible, whatever their p
value. Everything except H1 is descriptive or exploratory.

Both contrasts are fixed in [config/experiment2.yaml](../config/experiment2.yaml) before any
result exists. They are not registered with a third party.

**Accessible or expressed.** A fresh linear readout is fitted to the final states before and after
training. If it improves, training made the truth easier to read. If only the model's own answer
improves, the linear probe detected no corresponding gain. Probe capacity can limit this comparison. Neither shows that new information
entered. The main version gives both sides the same labels: the adapted network spent them in
training, and the released network's readout gets those rows as extra data. The second version
fits both readouts on the same rows. This view takes H1 apart and gets no verdict of its own.

**Controls.** Permuted training labels must gain nothing. Two further seeds show run-to-run
variation. Each control is compared with the same released model, dataset, replicate and
label budget. Untuned parents have their own comparison. Two unrelated datasets show what
adaptation costs elsewhere.

The optional DecisionLift partial-rank test reports an unavailable statistic and p value if
the paired grid is incomplete, a value is non-finite or the residual ranks are constant.

## Which outcome says what

| Outcome | Reading |
|---|---|
| H1 supported | LoRA beats the validation-selected frozen readout on average for these models and datasets |
| H1 inconclusive | The comparison does not establish a gain. Equivalence would require a separate test with a prespecified margin |
| H2 is positive with a small p value | A pattern worth testing on more models: training pays until the decision is handed over |
| H2 is near zero or not testable | The evidence cannot establish whether the hand-off locates a useful window |

Every row is informative, and all are reported.

## What this study cannot show

- Results for decision models that were not measured. Ten models are a selection, not a sample
- Which design choice causes a difference between two models: releases differ in several at once
- Robustness to option order, which is fixed per dataset. Averaging over rotations would be a
  stronger published baseline on choice questions
- The circuit that computes an answer: states are swapped by token group and depth, not by head
  or neuron
- Effects of publisher training data, which is only partly documented
- Whether another adapter rank, method or label budget changes the ranking of the arms
- A place on DecisionLift's leaderboard, which ranks decision models by the gain that their answers
  give a tabular predictor. The synthesis compares with its published tables for the four models that
  both studies measured. Both use the same 18 datasets, rows and labels, and the four models agree
  closely on which datasets are easy. The comparison is exploratory and confirms nothing on its own
