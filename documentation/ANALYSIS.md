# How to interpret DecisionSubtext

The study asks whether Strands hidden states improve prediction beyond the released
answer probabilities, and how fine-tuning changes downstream performance. Its unit of
comparison is an original DecisionLift dataset. No current empirical result is implied
by a configuration, passing fixture, pilot receipt or historical Group C report.

## What the two experiments can show

**Frozen representations.** Compare joint answer L24 plus probabilities against the same
probabilities. This measures the incremental utility of a particular PCA representation
to the downstream learner. A positive estimate can reflect feature count or ease of
learning. A null result can reflect compression. The state, question and answer positions
see different prefixes. Comparing L12 with L24 can also change the normalization applied
to the vector. The head reproduction tolerance checks the final answer and option keys.
A direct comparison of all six vectors to independent reference activations on a small
native pilot remains necessary before a mechanistic interpretation.

**Fine-tuning.** Report all four recipes, including any deterioration relative to the
released joint arm. The focal comparison is LoRA plus head against zero-shot. The
additional difference of differences is

```text
(combined − LoRA only) − (head only − zero-shot)
```

Positive values mean the observed benefit of the head update is larger in the LoRA
recipe. Released temperatures, the training temperature of one, cached float16 inputs,
option augmentation and three-fit test averaging can all affect this comparison.
A causal claim about which parameters matter would require matching those conditions.
Train rows each receive one held-out prediction. Test rows receive an ensemble mean.
The comparison estimates performance of these complete procedures.

The pre-update validation loss at temperature one is diagnostic. The first minimum
among trained epochs remains selected. Count how often the best update fails to beat
initial loss. This compares validation objectives within a fit and cannot establish
a downstream improvement. In regression, report fits with repeated quantile cutoffs.
Each fit estimates its own cutoffs from optimizer rows. Equal slot indices across fits
can cover different target ranges.

## Pairing, denominators and uncertainty

1. Match the dataset, task, predictor checkpoint, split and fold, and check recipe
   consistency within each arm. Average the five paired headline differences.
2. Within each dataset average the seven predictors equally. Report raw differences
   separately for classification AUC and regression R². Include every finite result,
   including very negative R². Report predictor variation alongside this average.
3. Give datasets equal weight. The focal tables show mean, median, wins, ties and
   losses with DecisionLift's 0.001 tie tolerance, and the range of means after
   omitting one dataset at a time. A range crossing zero signals sensitivity to the
   benchmark composition. The 2,000-draw dataset bootstrap gives pointwise 95%
   intervals conditional on the models, training seed and benchmark. These are
   exploratory comparisons across many arms. Folds and predictors are dependent.
4. For direct contrast tables the share is (A − B) / (1 − B). For synthesis the
   difference between two reported shares uses (A − B) / (1 − no-text score).
   Both use five-fold mean scores per dataset and predictor. Pooled no-text shares
   retain the DecisionLift headroom convention. A predictor-mean share requires all
   seven defined shares. Read the number of defined datasets with the pooled mean,
   median and raw family tables. A small denominator can dominate the mean.

## Conditions for stronger claims

- The repeated-input audit counts rows with the same nonmissing prepared joint ID.
  Validation is checked against optimizer rows. Held-out and test rows are checked
  against optimizer plus validation rows within each fit. Counts sum exposures
  across fits, so a test row can contribute three times per cell. They cannot detect
  semantic duplicates. To claim generalization to unseen prompts, evaluate a separately
  versioned grouped split or seen versus unseen subsets. Preserve the benchmark folds.
- Before interpreting a hidden-state gain as additional information, compare matched
  dimensional noise and shuffled vectors and a probability-only nonlinear control.
  Verify recovery of known signal through the PCA pipeline and vary retained dimension
  on training data only. Keep these controls separate from the original grid.
- Before attributing gains to updates alone, run the frozen model through the same
  scoring path at temperature one. Match option augmentation, scoring precision and
  ensembling. Test sensitivity to training seeds and compare fit-specific ordinal
  predictions on a common target scale. Retain the selected parameters and restart
  evidence on approved persistent compute storage.
- The public audit identifies shared predictors. A public subset changes the target
  population. Report it separately only after verifying row-level correspondence,
  releases, metrics and folds. The seven-predictor design remains the reference.
