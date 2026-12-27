"""Statistics with known answers, and the reviewers' counterexamples."""

import numpy as np
import pandas as pd
import pytest

from decisionsubtext import analysis, cohort


def test_statistics_have_known_answers():
    assert analysis.sign_flip([1, 1, 1, 1]) == 2 / 16
    assert analysis.sign_flip([1, -1]) == 1
    low, high = analysis.interval(np.full(18, 0.3))
    assert low == high == pytest.approx(0.3)
    # Replicates and models are averaged inside a dataset, so they never add sample size.
    frame = pd.DataFrame(
        [(m, d, r, v) for m in "ab" for r in (0, 1) for d, v in (("x", 1.0), ("y", 3.0))],
        columns=["model", "dataset", "replicate", "v"],
    )
    assert analysis.by_dataset(frame, "v").to_dict() == {"x": 1.0, "y": 3.0}
    weights = analysis._boundary_weights([1, 16, 18, 31], 32)
    np.testing.assert_allclose(weights.sum(1), 1)
    np.testing.assert_allclose(weights[2, 3:5], [0.5, 0.5])
    assert weights[0, 0] == weights[1, 3] == weights[3, 6] == 1


def simulated(depths, *, effect=0.0, quirk=0.0, noise=0.01, datasets=18, seed=0):
    """Gains that fall with depth in every model, a drop at each hand-off, and fixed model quirks."""
    rng = np.random.default_rng(seed)
    names, rows = cohort.shared(), []
    middle = np.arange(8) * 4 + 2
    own = rng.normal(0, quirk, (len(names), 8))
    for m, (name, depth) in enumerate(zip(names, depths)):
        for d in range(datasets):
            gain = np.linspace(0.08, 0.01, 8) + own[m] + effect * (middle < depth)
            gain = gain + rng.normal(0, noise, 8)
            row = {"model": name, "dataset": f"d{d}", "replicate": 0}
            rows.append(row | {f"window{i}": g for i, g in enumerate(gain)})
    return pd.DataFrame(rows), pd.DataFrame({"model": names, "handoff": depths})


def test_second_contrast_follows_the_hand_off_and_not_depth():
    depths = [8.0, 12.0, 20.0, 24.0, 16.0]
    gains, handoff = simulated(depths)
    assert abs(analysis.specificity(gains, handoff).mean()) < 0.006
    gains, handoff = simulated(depths, effect=0.05)
    # The planted drop comes back in its own units.
    assert analysis.specificity(gains, handoff).mean() == pytest.approx(0.05, abs=0.006)
    assert analysis.reassigned_handoffs(gains, handoff) == 1 / 120
    # A hand-off just across a rounding border changes almost nothing.
    moved = handoff.assign(handoff=[8.0, 13.9, 20.0, 24.0, 16.0])
    near = handoff.assign(handoff=[8.0, 14.1, 20.0, 24.0, 16.0])
    a, b = (analysis.specificity(gains, h).mean() for h in (moved, near))
    assert abs(a - b) < 0.003
    close = handoff.assign(handoff=[20.0, 21.0, 22.0, 20.5, 23.0])
    assert analysis.specificity(gains, close).empty
    assert np.isnan(analysis.reassigned_handoffs(gains, close))


def test_stable_model_quirks_do_not_confirm_the_second_contrast():
    """The reviewer's counterexample: profiles that differ between models, unrelated to hand-offs."""
    depths, by_model, by_dataset = [8.0, 12.0, 20.0, 24.0, 16.0], [], []
    for seed in range(60):
        gains, handoff = simulated(depths, quirk=0.02, datasets=6, seed=seed)
        by_model.append(analysis.reassigned_handoffs(gains, handoff) <= 0.05)
        by_dataset.append(analysis.sign_flip(analysis.specificity(gains, handoff)) <= 0.05)
    assert np.mean(by_model) < 0.15 < np.mean(by_dataset)


def test_interval_measures_the_hand_off_again():
    depths = [8.0, 12.0, 20.0, 24.0, 16.0]
    gains, handoff = simulated(depths, effect=0.05)
    names = cohort.shared()

    def spread(sd):
        rng = np.random.default_rng(1)
        rows = [
            {"model": m, "twin": False, "dataset": f"d{d}", "handoff": h + rng.normal(0, sd)}
            for m, h in zip(names, depths)
            for d in range(18)
        ]
        return analysis.follow_interval(gains, pd.DataFrame(rows), resamples=300)

    sharp, vague = spread(0.0), spread(6.0)
    assert sharp[0] > 0.03 and vague[1] - vague[0] > sharp[1] - sharp[0]


def test_the_window_rule_needs_hand_offs_one_window_apart():
    assert analysis.testable([8.0, 12, 20, 24, 16])
    assert not analysis.testable([15.0, 16, 17, 16, 16])
    assert not analysis.testable([12.0]) and not analysis.testable([])
