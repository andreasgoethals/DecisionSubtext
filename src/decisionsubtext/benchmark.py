"""The declared Group C comparison population, independent of changes to the paper roster."""

import json
from importlib.metadata import distribution

from decisionlift.core import registry
from decisionlift.core.splits import shared_splits

REVISION = "bab467ae84fbc51033425ca00b367aea6c50b3b4"
LIFT_REPO = "https://github.com/andreasgoethals/DecisionLift"
STRANDS_REPO = "https://github.com/strands-labs/strands-decider"
# B1 protocol at Group C's recorded revision 05d2b1b6d73ae135df54496ab3e874ffe64ba9ce.
# These are plan inputs only. No current leaderboard scores are inferred from them.
MAIN_MODELS = (
    "catboost",
    "tabpfn_3_5",
    "tabicl_v2",
    "limix_2",
    "kumo_tabular",
    "linear",
    "lightgbm",
)
EXCLUDED = ("REG_TEXT_ZOMATO_RESTAURANTS", "MUL_TEXT_SPOTIFY_GENRES")
SEED = 20260929
FOLDS = 5


def _git_install(package, repo, revision):
    source = json.loads(package.read_text("direct_url.json") or "{}")
    vcs = source.get("vcs_info", {})
    return (
        source.get("url") in (repo, repo + ".git")
        and vcs.get("vcs") == "git"
        and vcs.get("commit_id") == revision
        and vcs.get("requested_revision") == revision
        and not source.get("subdirectory")
    )


def dependency_revision(*, git_only=False):
    package = distribution("decisionlift")
    url = json.loads(package.read_text("direct_url.json") or "{}").get("url", "")
    archive = not git_only and url == f"{LIFT_REPO}/archive/{REVISION}.zip"
    if package.version != "0.1.3" or not (archive or _git_install(package, LIFT_REPO, REVISION)):
        raise RuntimeError("DecisionLift installation differs from the reviewed lock")
    return REVISION


def sofia_dependencies():
    lift = dependency_revision(git_only=True)
    runtime = strands_identity()["runtime_revision"]
    if not _git_install(distribution("strands-decider"), STRANDS_REPO, runtime):
        raise RuntimeError("Sofia requires the pinned Strands Git installation")
    return {"decisionlift": lift, "strands_decider": runtime}


def protocol():
    return {
        "random_seed": SEED,
        "candidate_models": list(MAIN_MODELS),
        "dataset_selection": {"exclude": list(EXCLUDED)},
        "outer_folds": FOLDS,
    }


def selected_datasets():
    entries = registry.selected_entries(registry.load_catalog(), protocol())
    if len(entries) != 18 or len({e["id"] for e in entries}) != 18:
        raise ValueError("DecisionLift registry differs from the Group C selection")
    return entries


def dataset_split(dataset_id):
    catalog = {e["id"]: e for e in selected_datasets()}
    if dataset_id not in catalog:
        raise ValueError("experiment2 requires a selected benchmark dataset")
    dataset = registry.load_dataset(catalog[dataset_id], allow_download=False)
    return dataset, shared_splits(dataset, seed=SEED, folds=FOLDS)


def strands_identity():
    model = registry.decision_model("strands")
    pins = registry.checkpoint_pins("strands")
    return {
        "provider": "strands",
        "model": model.model,
        "version": model.revision,
        "delivery": "self_hosted",
        **{k: pins[k] for k in ("base_model", "base_model_revision", "runtime_revision")},
    }


def native_runtime():
    """The published framework excludes the study's VSC adapter and sealed image lookup."""
    from decisionsubtext import sofia_site

    if sofia_site.is_sofia():
        raise RuntimeError(
            "Sofia Strands execution requires an accepted H200 runtime and input contract"
        )
    raise RuntimeError("No accepted DecisionSubtext Strands B200 image and storage contract")
