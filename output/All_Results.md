# All results

Final notebook reports in path order. Pending exports contain no scientific results.

## experiment0

~~~text
experiment0

Execution identity
{
  "versions": {
    "experiment0": 7,
    "experiment1": 6,
    "experiment2": 8,
    "synthesis": 5
  },
  "git_head": "dc4b2f0aa10caecad62c0325dc8e764d7bc1b62d",
  "git_dirty": true,
  "decisionlift_head": "bab467ae84fbc51033425ca00b367aea6c50b3b4",
  "decisionlift_dirty": false,
  "environment": {
    "python": "3.12.10",
    "numpy": "2.5.4",
    "pandas": "2.3.3",
    "PyYAML": "6.0.3",
    "matplotlib": "3.11.2",
    "pyarrow": "25.0.1"
  }
}


Export identity
{
  "versions": null,
  "run": null,
  "inputs": null
}


========================================================================================
1. The models and the plan
========================================================================================


Ten decision models
             model   readout     attention  group        untuned parent  layers                                       repository     revision
            Kev-4B   pointer        causal shared  Qwen/Qwen3.5-4B-Base      32                               jaredpalmer/kev-4b 6cfce5c2fa4b
            Nox-4B candidate        causal shared       Qwen/Qwen3.5-4B      32                      vllm-sr/Decision-1.0-Nox-4B e3cb3248a360
Intern-Decision-4B   symbols        causal shared       Qwen/Qwen3.5-4B      32                      internlm/Intern-Decision-4B 0e5e6aa7d6d7
     Rev-gen1-mini  isolated        causal shared       Qwen/Qwen3.5-4B      32                              delip/Rev-gen1-mini 66cb9dc753b9
  H2O Lightning-4B   symbols bidirectional shared       Qwen/Qwen3.5-4B      32                           h2oai/h2o-lightning-4b e7b32490c9d2
            Kev-9B   pointer        causal  other  Qwen/Qwen3.5-9B-Base      32                               jaredpalmer/kev-9b db029f08b290
            Kev-8B   pointer        causal  other    Qwen/Qwen3-8B-Base      36                               jaredpalmer/kev-8b c80773da7f38
         Nimble-9B   symbols        causal  other       Qwen/Qwen3.5-9B      32                    bespokelabs/Bespoke-Nimble-9B bd792f44ec8e
        Strands-2B   pointer        causal  other  Qwen/Qwen3.5-2B-Base      24 StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 216d1ccb46a9
       Strands-E4B   symbols        prefix  other google/gemma-4-E4B-it      42 StrandsAgents/strands-decider-E4B-gemma4-v2-2611 1717bca732ba


Tier-1 Sofia plan (nothing is submitted from here)
         stage                            experiment  tasks  partition                  status
     cpu-check                           experiment0      1 zen5_dense         ready to render
    h200-check                           experiment0      1  zen4_h200         ready to render
prepare-inputs                           experiment0      1 zen5_dense         ready to render
   input-check                           experiment0      1 zen5_dense         ready to render
prepare-models                           experiment0      1 zen5_dense         ready to render
     plan-rows                           experiment0      1 zen5_dense         ready to render
          gate                           experiment0     10  zen4_h200         ready to render
    controlled                           experiment1     15  zen4_h200 blocked by experiment 0
         trace                           experiment1    450  zen4_h200 blocked by experiment 0
         adapt                           experiment2    360  zen4_h200 blocked by experiment 0
       windows                           experiment2     90  zen4_h200 blocked by experiment 0
        export experiment0, experiment1, experiment2      3 zen5_dense         ready to render


Last local test run
{
  "experiment": "experiment0",
  "run": {
    "versions": {
      "experiment0": 7,
      "experiment1": 6,
      "experiment2": 8,
      "synthesis": 5
    },
    "commit": "dc4b2f0aa10caecad62c0325dc8e764d7bc1b62d",
    "dirty": true
  },
  "started_ns": 1798307677991200700,
  "checks": [
    "pytest",
    "ruff check",
    "ruff format --check"
  ],
  "status": "passed",
  "exit_code": 0
}


========================================================================================
2. The checks
========================================================================================

Waiting for the required verified exports.


========================================================================================
3. Controlled competence
========================================================================================

Waiting for the required verified exports.


========================================================================================
4. Rows and cost
========================================================================================

Waiting for the required verified exports.

experiment0: no figures saved.
~~~

## experiment1

~~~text
experiment1

Execution identity
{
  "versions": {
    "experiment0": 7,
    "experiment1": 6,
    "experiment2": 8,
    "synthesis": 5
  },
  "git_head": "dc4b2f0aa10caecad62c0325dc8e764d7bc1b62d",
  "git_dirty": true,
  "decisionlift_head": "bab467ae84fbc51033425ca00b367aea6c50b3b4",
  "decisionlift_dirty": false,
  "environment": {
    "python": "3.12.10",
    "numpy": "2.5.4",
    "pandas": "2.3.3",
    "PyYAML": "6.0.3",
    "matplotlib": "3.11.2",
    "pyarrow": "25.0.1"
  }
}


Export identity
{
  "versions": null,
  "run": null,
  "inputs": null
}


========================================================================================
1. When is the answer readable?
========================================================================================

Waiting for the required verified exports.


========================================================================================
2. When do the readout tokens carry it?
========================================================================================

Waiting for the required verified exports.


========================================================================================
3. Readable before carried?
========================================================================================

Waiting for the required verified exports.


========================================================================================
4. Which route does the answer take?
========================================================================================

Waiting for the required verified exports.


========================================================================================
5. A meaning or a place in the list?
========================================================================================

Waiting for the required verified exports.


========================================================================================
6. What does the published readout leave behind?
========================================================================================

Waiting for the required verified exports.


========================================================================================
Scope
========================================================================================


What these measurements do not show
Ten models were chosen, not sampled, and five share the Qwen3.5-4B architecture. Intervals resample 18 datasets and say nothing about other models. The two replicates share training rows and are averaged first. A hand-off is defined for the states that a readout reads and does not show where the answer is computed.

experiment1: no figures saved.
~~~

## experiment2

~~~text
experiment2

Execution identity
{
  "versions": {
    "experiment0": 7,
    "experiment1": 6,
    "experiment2": 8,
    "synthesis": 5
  },
  "git_head": "dc4b2f0aa10caecad62c0325dc8e764d7bc1b62d",
  "git_dirty": true,
  "decisionlift_head": "bab467ae84fbc51033425ca00b367aea6c50b3b4",
  "decisionlift_dirty": false,
  "environment": {
    "python": "3.12.10",
    "numpy": "2.5.4",
    "pandas": "2.3.3",
    "PyYAML": "6.0.3",
    "matplotlib": "3.11.2",
    "pyarrow": "25.0.1"
  }
}


Export identity
{
  "versions": null,
  "run": null,
  "inputs": null
}


========================================================================================
1. The two contrasts
========================================================================================

Waiting for the required verified exports.


========================================================================================
2. Network, readout or both?
========================================================================================

Waiting for the required verified exports.


========================================================================================
3. Which layers repay training?
========================================================================================

Waiting for the required verified exports.


========================================================================================
4. Easier to read, or only said?
========================================================================================

Waiting for the required verified exports.


========================================================================================
5. Does training move the decision?
========================================================================================

Waiting for the required verified exports.


========================================================================================
6. What did decision training buy, and what does adaptation cost?
========================================================================================

Waiting for the required verified exports.


========================================================================================
7. Controls and cost
========================================================================================

Waiting for the required verified exports.


========================================================================================
Scope
========================================================================================


What these measurements do not show
Results hold for LoRA of one rank, two learning rates and at most 2,048 labels. Rev trains on a sample of options when a question has many, so the robustness table repeats H1 without Rev. Three yes-or-no datasets are too few for a conclusion of their own. The best frozen readout sees the readout tokens, the end of the text and an average over the text. A readout that attends to single tokens was not tried.

experiment2: no figures saved.
~~~

## synthesis

~~~text
synthesis

Execution identity
{
  "versions": {
    "experiment0": 7,
    "experiment1": 6,
    "experiment2": 8,
    "synthesis": 5
  },
  "git_head": "dc4b2f0aa10caecad62c0325dc8e764d7bc1b62d",
  "git_dirty": true,
  "decisionlift_head": "bab467ae84fbc51033425ca00b367aea6c50b3b4",
  "decisionlift_dirty": false,
  "environment": {
    "python": "3.12.10",
    "numpy": "2.5.4",
    "pandas": "2.3.3",
    "PyYAML": "6.0.3",
    "matplotlib": "3.11.2",
    "pyarrow": "25.0.1"
  }
}


Verified exports present
{
  "experiment0": false,
  "experiment1": false,
  "experiment2": false,
  "decisionlift": false
}


========================================================================================
1. One axis for all depth measurements
========================================================================================

Waiting for the required verified exports.


========================================================================================
2. The account from published answer to adapted network
========================================================================================

Waiting for the required verified exports.


========================================================================================
3. Beside DecisionLift
========================================================================================

Waiting for the required verified exports.


========================================================================================
4. What the results support
========================================================================================

Waiting for the required verified exports.

synthesis: no figures saved.
~~~
