"""Experiment 0: checks one model must pass before anything it says is analysed.

Each check returns one measured value beside its limit. The same function runs on tiny random
models in the local tests and on the real weights on an H200. A `gap` is the largest difference in
one option's probability. `repeat_gap` and `precision_gap` give the noise the others sit on.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import time
from dataclasses import replace

import numpy as np
import torch

from decisionsubtext import (
    bundles,
    cohort,
    controlled,
    decoder,
    finetune,
    publishers,
    readouts,
    trace,
)

MODEL_CHECKS = (
    "publisher_gap",
    "publisher_mean_gap",
    "parent_state_gap",
    "repeat_gap",
    "precision_gap",
    "batch_gap",
    "lens_gap",
    "patch_gap",
    "stored_gap",
    "attention_mode",
    "aligned_share",
    "usable_tasks",
    "fast_kernels",
    "frozen_start_gap",
    "layers_with_gradient",
    "overfit_loss_share",
    "weights_restored",
    "peak_memory_gib",
)
#: Checks whose value must reach its limit. All other limits are upper bounds.
AT_LEAST = ("aligned_share", "usable_tasks", "layers_with_gradient")


def _gaps(a, b):
    chunks = []
    for x, y in zip(a, b, strict=True):
        if np.shape(x) != np.shape(y):
            raise ValueError("Reference and model option counts differ")
        chunks.append(np.abs(np.asarray(x) - np.asarray(y)))
    return np.concatenate(chunks)


def _native(model, requests, **options):
    """Published probabilities of every request, each in its own forward pass by default."""
    encoded = [model.encode(r) for r in requests]
    z = [trace._logits(model, [e], **options)[0] for e in encoded]
    return encoded, [decoder.probabilities(v, model.scale(r.kind)) for r, v in zip(requests, z)]


def _by_width(requests):
    groups = {}
    for r in requests:
        groups.setdefault((r.kind, len(r.options)), []).append(r)
    return list(groups.values())


def _fingerprint(module):
    """Compare exact bytes, including sign changes and permutations, in bounded chunks."""

    def checksum(tensor):
        sha = hashlib.sha256()
        for block in tensor.detach().reshape(-1).split(4_194_304):
            sha.update(block.contiguous().view(torch.uint8).cpu().numpy())
        return str(tensor.dtype), tuple(tensor.shape), sha.hexdigest()

    return {k: checksum(v) for k, v in module.state_dict().items()}


def filled(model, request, tokens):
    """`request` with its state padded by plain sentences to within 16 tokens of the limit."""

    def longer(count):
        return replace(request, state=" ".join([request.state, *["It rained."] * count]))

    low, high = 0, tokens
    while low < high:  # the largest count that still fits
        middle = (low + high + 1) // 2
        if model.encode(longer(middle)).tokens <= tokens:
            low = middle
        else:
            high = middle - 1
    out = longer(low)
    if not tokens - 16 <= model.encode(out).tokens <= tokens:
        raise RuntimeError("Could not build a request at the token limit")
    return out


def parent_gap(twin, requests, parent) -> float:
    """Largest relative difference between our untuned parent and stock Transformers."""
    items = [twin.encode(r).rows[0] for r in requests[:8]]
    with torch.no_grad():
        ours = [decoder.forward(twin, [r])[0][0, r.decision].float().cpu() for r in items]
    stock = parent(twin.name, [r.ids[: r.decision + 1] for r in items])
    return max(float((a - b).norm() / b.norm()) for a, b in zip(ours, stock, strict=True))


def _prompts_match(model, requests):
    """H2O: the publisher's renderer against ours, token by token."""
    shim = publishers.h2o_shim()
    text = publishers.members("H2OLightning")["serve_config.json"]
    config = json.JSONDecoder().raw_decode(text[text.index("{") :])[0]

    def ids(request):
        prompt = publishers.h2o_prompt(shim, request, config)[1]
        return tuple(model.tokenizer(prompt, add_special_tokens=False)["input_ids"])

    return all(ids(r) == model.encode(r).rows[0].ids for r in requests)


def _causal(model):
    """The same weights read strictly left to right."""
    out = copy.copy(model)
    out.causal = True
    return out


def looks_ahead(model, row, least=1e-3) -> dict:
    """Do early states change with the last token of the text, or of the whole prompt?

    The largest change over the first half of the text counts, because the very first token of a
    real model is often an attention sink that hardly moves.
    """
    out, early = {}, slice(0, max(1, row.state // 2))
    with torch.no_grad():
        first = decoder.forward(model, [row])[0][0, early].float()
        for name, at in (("text", row.state), ("prompt", len(row.ids) - 1)):
            ids = list(row.ids)
            ids[at] = next(i for i in row.ids if i != ids[at])
            other = decoder.forward(model, [replace(row, ids=tuple(ids))])[0][0, early].float()
            moved = (first - other).norm(dim=-1) / first.norm(dim=-1)
            out[name] = float(moved.max()) > least
    return out


def _reading(model, requests, pairs, typed, limits, references, add, facts):
    alone = _native(model, requests)[1]
    if references is None:
        same = _prompts_match(model, requests)
        note = "prompt tokens only: the publisher's engine is a patched vLLM server"
        add("publisher_gap", None, same, note)
        add("publisher_mean_gap", None, same, note)
    else:
        gaps = _gaps(alone, references)
        add("publisher_gap", gaps.max())
        add("publisher_mean_gap", gaps.mean())
    add("repeat_gap", _gaps(alone, _native(model, requests)[1]).max())
    exact = copy.copy(model)
    exact.backbone = copy.deepcopy(model.backbone).float()
    add("precision_gap", _gaps(alone, _native(exact, requests)[1]).max(), note="BF16 against FP32")
    del exact

    # Production batches: every request sits beside one at the token limit.
    limit = cohort.config()["rows"]["max_tokens"]
    long = model.encode(filled(model, pairs[0].clean, limit))
    padded = []
    for request in requests:
        final, _ = decoder.forward(model, [*long.rows[:1], *model.encode(request).rows])
        z = decoder.slot_logits(model, model.encode(request), final, 1)
        z = decoder.to_options(model.encode(request), z).float().cpu().numpy()
        padded.append(decoder.probabilities(z, model.scale(request.kind)))
    add("batch_gap", _gaps(alone, padded).max(), note=f"beside {long.tokens} tokens")

    # The lens at the last depth must reproduce the model.
    gaps = []
    for group in _by_width(requests):
        encoded = [model.encode(r) for r in group]
        out = decoder.read(model, encoded, [model.layers])
        on = lambda x: torch.as_tensor(x, device=model.device)  # noqa: E731
        with torch.no_grad():
            query = decoder.normalize(model, on(out["states"][..., 0, :])).float()
            keys = out["option_states"]
            if keys is not None:
                keys = decoder.normalize(model, on(keys[:, :, 0])).float()
        z = decoder.apply_readout(model, encoded, query, keys)
        scale = model.scale(group[0].kind)
        gaps.append(
            _gaps(
                decoder.probabilities(z, scale),
                decoder.probabilities(out["logits"], scale),
            )
        )
    add("lens_gap", max(g.max() for g in gaps))

    # Copying every position must reproduce the donor run.
    aligned = []
    for pair in pairs:
        clean, corrupt = model.encode(pair.clean), model.encode(pair.corrupt)
        if trace._comparable(clean, corrupt):
            aligned.append((pair, clean, corrupt))
    gaps, scale = [], model.scale("choice")
    for _, clean, corrupt in aligned[:: max(1, len(aligned) // 8)]:
        depths = [0, model.layers // 2, model.layers]
        with torch.no_grad():
            _, store = decoder.forward(model, clean.rows, depths=depths)
        patches = [
            [
                [decoder.Patch(d, list(range(len(r.ids))), store[d][i, : len(r.ids)], list(r.ids))]
                for i, r in enumerate(clean.rows)
            ]
            for d in depths
        ]
        target = decoder.probabilities(trace._logits(model, [clean])[0], scale)
        moved = trace._logits(model, [corrupt] * len(depths), patches)
        gaps += [np.abs(decoder.probabilities(z, scale) - target).max() for z in moved]
    add("patch_gap", max(gaps, default=np.inf))

    # Windows start from stored states instead of the layers below them.
    if cohort.group(model.name)["windows"]:
        encoded = [model.encode(p.clean) for p in pairs]
        plain, resumed = decoder.read(model, encoded, [])["logits"], copy.copy(model)
        middle = finetune.arm_layers(f"window{finetune.windows(model.layers) // 2}", model.layers)
        resumed.below = decoder.Below(encoded).at(model, middle[0])
        found = decoder.read(resumed, encoded, [])["logits"]
        add("stored_gap", _gaps(*(decoder.probabilities(z, scale) for z in (plain, found))).max())
    else:
        add("stored_gap", None, note="no windows on this backbone")

    found = looks_ahead(model, model.encode(pairs[0].clean).rows[0])
    wanted = {
        "causal": {"text": False, "prompt": False},
        "bidirectional": {"text": True, "prompt": True},
        "prefix": {"text": True, "prompt": False},
    }[model.attention]
    note = ", ".join(k for k, v in found.items() if v) or "reads left to right"
    add("attention_mode", None, found == wanted, f"early text sees the end of: {note}")

    # Patching follows a decision only where the model makes the right one.
    add("aligned_share", len(aligned) / len(pairs))
    two_way = model.attention != "causal"
    solved, loss = {}, {"own": [], "causal": []}
    for pair in pairs:
        encoded = [model.encode(pair.clean), model.encode(pair.corrupt)]
        z = trace._logits(model, encoded)
        right = z[0].argmax() == pair.answer and z[1].argmax() == pair.other
        solved.setdefault(pair.task, []).append(right)
        if two_way:
            for name, logits in (("own", z), ("causal", trace._logits(_causal(model), encoded))):
                log_p = readouts.log_softmax(logits / scale)
                loss[name].append(-(log_p[0, pair.answer] + log_p[1, pair.other]) / 2)
    for request, answer in typed:
        z = trace._logits(model, [model.encode(request)])[0]
        name = "yes or no" if request.kind == "noul" else "counting"
        solved.setdefault(name, []).append(z.argmax() == answer)
    facts["solved"] = {k: float(np.mean(v)) for k, v in solved.items()}
    if two_way:
        # If two-way attention is wired as the publisher trained it, removing it must hurt.
        facts["two_way_benefit"] = float(np.mean(loss["causal"]) - np.mean(loss["own"]))
    share = solved_limit()
    usable = sum(facts["solved"][t] >= share for t in controlled.TASKS)
    add("usable_tasks", usable, note=f"tasks with at least {share:.0%} of pairs solved")


def solved_limit() -> float:
    from decisionsubtext.config import load_config

    return load_config("experiment1")["usable"]["solved"]


def _training(model, requests, pairs, settings, limits, add, facts, seed):
    cuda = model.device.type == "cuda"
    before = _fingerprint(model.backbone)
    encoded = [model.encode(p.clean) for p in pairs]
    labels = np.array([p.answer for p in pairs])
    out = decoder.read(model, encoded, [])
    data = {**out, "at": {i: i for i in range(len(pairs))}}
    cut, classes = len(pairs) * 3 // 4, len(pairs[0].clean.options)
    fit, select = list(range(cut)), list(range(cut, len(pairs)))
    start = finetune.frozen_start(data, labels, classes, fit, select)
    held = ([encoded[i] for i in select], labels[select])

    # An untrained adapter is the frozen model.
    adapted = finetune.adapt(model, "lora", settings, seed=seed)
    head = finetune.Head(start.linear, classes).to(model.device)
    frozen = finetune._loss(start.linear.predict(out["logits"][select]), labels[select])
    found = finetune._loss(finetune.predict(adapted, head, held[0]), held[1])
    finetune.release(model, adapted)
    add("frozen_start_gap", abs(found - frozen), note="select loss")

    # A few rows must be learnable, with gradients in every layer that carries an adapter.
    few = list(range(min(32, len(pairs))))
    learn = (np.arange(len(few)) + np.arange(len(few)) // classes) % classes  # arbitrary labels
    begin = finetune.frozen_start({**data, "at": {i: i for i in few}}, learn, classes, few, few)
    short = {**settings, "min_steps": 60, "evaluations": 6, "dropout": 0.0}
    items = [encoded[i] for i in few]
    adapted, _, history = finetune.fit_once(
        model,
        "lora",
        items,
        learn,
        (items, learn),
        classes,
        begin,
        short,
        rate=max(settings["rates"]),
        epochs=0,
        seed=seed,
    )
    moved = {
        int(n.split("layers.")[1].split(".")[0])
        for n, v in finetune.adapter_state(adapted).items()
        if "lora_B" in n and float(v.abs().max()) > 0
    }
    finetune.release(model, adapted)
    add("layers_with_gradient", len(moved) / model.layers, all(h["finite"] for h in history))
    losses = [h["select_loss"] for h in history]
    add("overfit_loss_share", min(losses) / losses[0], note="32 rows with arbitrary labels")

    # The largest admitted training batch and the largest read.
    limit = cohort.config()["rows"]["max_tokens"]
    heavy = pairs[0].clean
    if model.kind == "isolated":
        # One prompt per option, so the heaviest request has as many options as training may score.
        more = settings["isolated_options"]["network"] - len(heavy.options)
        extra = tuple((f"c{i + 90:03d}", f"none of these, number {i}") for i in range(more))
        heavy = replace(heavy, options=heavy.options + extra)
        classes = len(heavy.options)
        start = finetune.Start(readouts.Linear(torch.zeros(classes), torch.ones(())), {})
    long = model.encode(filled(model, heavy, limit))
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    adapted, _, history = finetune.fit_once(
        model,
        "lora",
        [long] * settings["batch"],
        np.zeros(settings["batch"], dtype=int),
        ([long], np.zeros(1, dtype=int)),
        classes,
        start,
        {**settings, "min_steps": 3, "evaluations": 1},
        rate=min(settings["rates"]),
        epochs=0,
        seed=seed,
    )
    spent = time.perf_counter() - began
    finetune.release(model, adapted)
    if settings["checkpointing"]:
        # The largest batch that keeps its activations instead of recomputing them. One long
        # request may exceed the limit, so shorter ones fill it: `count` requests of equal length.
        full = finetune.activation_gib(model, long.rows)
        room = settings["plain_gib"] / full
        count = min(settings["batch"], math.ceil(room))
        plain = model.encode(filled(model, heavy, int(limit * min(1.0, room / count))))
        facts["plain_gib"] = finetune.activation_gib(model, plain.rows * count)
        adapted, _, plain_history = finetune.fit_once(
            model,
            "lora",
            [plain] * count,
            np.zeros(count, dtype=int),
            ([plain], np.zeros(1, dtype=int)),
            classes,
            start,
            {**settings, "batch": count, "min_steps": 1, "evaluations": 1},
            rate=min(settings["rates"]),
            epochs=0,
            seed=seed,
        )
        finetune.release(model, adapted)
    steps = max(h["step"] for h in history) * settings["batch"]
    facts["train_tokens_per_second"] = steps * sum(len(r.ids) for r in long.rows) / spent
    # Training samples options. Prediction and tracing score every option together, even
    # when one request by itself exceeds the padded batch budget (e.g. 30-option Wine).
    if model.kind == "isolated":
        width = max((len(r.options) for r in requests), default=0)
        if width > classes:
            extra = tuple((f"x{i}", f"additional choice {i}") for i in range(width - classes))
            long = model.encode(filled(model, replace(heavy, options=heavy.options + extra), limit))
    facts["stress_sequences"] = len(long.rows)
    # Exercise consecutive batches while measuring memory, including the transition
    # where stale references to all previous depths could otherwise go unnoticed.
    count = 2 * max(
        1, min(64 // len(long.rows), settings["read_tokens"] // (long.tokens * len(long.rows)))
    )
    facts["stress_batches"] = sum(
        1 for _ in decoder.batches([long] * count, settings["read_tokens"])
    )
    began = time.perf_counter()
    decoder.read(model, [long] * count, cohort.depths(model.layers), budget=settings["read_tokens"])
    spent = time.perf_counter() - began
    facts["read_tokens_per_second"] = count * sum(len(r.ids) for r in long.rows) / spent
    facts["stress_tokens"] = long.tokens
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
    facts["gpu"] = torch.cuda.get_device_name(0) if cuda else "cpu"
    add("weights_restored", None, _fingerprint(model.backbone) == before)
    healthy = steps > 0 and all(h["finite"] for h in history)
    if settings["checkpointing"]:
        healthy = healthy and all(h["finite"] for h in plain_history)
    add(
        "peak_memory_gib",
        peak,
        healthy,
        note=f"training and reading at {long.tokens} tokens, {len(long.rows)} sequences per read request",
    )


def fast_kernels() -> dict:
    """The one kernel that matters: without `fla`, Transformers loops over 64-token chunks.

    `causal_conv1d` also has a compiled version, but its fallback is a single `conv1d` call.
    """
    return {"fla": importlib.util.find_spec("fla") is not None}


def run(model, requests, *, settings, spec, pairs, typed, references=None, measured=None, seed=0):
    """All checks for one loaded model. `references` holds the publisher's probabilities."""
    checks, facts, limits = {}, {}, spec["limits"]

    def add(name, value, passed=True, note=""):
        limit = limits.get(name)
        if value is not None and limit is not None:
            passed = passed and (value >= limit if name in AT_LEAST else value <= limit)
        checks[name] = {
            "model": model.name,
            "check": name,
            "value": None if value is None else float(value),
            "limit": limit,
            "passed": bool(passed),
            "note": note,
        }

    if measured:
        for name, value in measured.items():
            add(name, value, note="untuned parent against stock Transformers")
    else:
        add("parent_state_gap", None, model.device.type != "cuda", "needs the real parent weights")
    kernels = fast_kernels()
    # The fallback is correct but slow, so a GPU run refuses it.
    ready = all(kernels.values()) or model.device.type != "cuda"
    add("fast_kernels", None, ready, ", ".join(k for k, v in kernels.items() if v) or "none")
    with torch.no_grad():
        _reading(model, requests, pairs, typed, limits, references, add, facts)
    _training(model, requests, pairs, settings, limits, add, facts, seed)
    if set(checks) != set(MODEL_CHECKS):
        raise RuntimeError("Every declared check must report")
    return {
        "model": model.name,
        "passed": all(c["passed"] for c in checks.values()),
        "checks": [checks[n] for n in MODEL_CHECKS],
        "tasks": list(controlled.TASKS),
        **facts,
    }


# --------------------------------------------------------------------------- synthetic site checks
def tiny_backbone(device, layers=8, width=256):
    """A random network with the cohort's layer pattern, for checks without weights."""
    from transformers import Qwen3_5TextModel
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=width,
        intermediate_size=512,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        layer_types=[("linear_attention", "full_attention")[i % 4 == 3] for i in range(layers)],
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    return Qwen3_5TextModel(config).to(device)


def synthetic_gpu(device="cuda") -> dict:
    """The kernels this node really uses: same answer in any batch, and gradients that arrive."""
    backbone = tiny_backbone(device).to(torch.bfloat16)
    ids = torch.randint(0, 512, (4, 700), device=device)
    mask = torch.ones_like(ids)
    mask[0, 500:] = 0
    with torch.no_grad():
        together = backbone(input_ids=ids, attention_mask=mask).last_hidden_state[0, 499]
        alone = backbone(input_ids=ids[:1, :500]).last_hidden_state[0, 499]
    gap = float((together - alone).float().norm() / alone.float().norm())
    if not gap < 0.05:
        raise RuntimeError(f"Padding changes the last state by {gap:.3f}")
    backbone.float()
    loss = backbone(input_ids=ids).last_hidden_state[:, -1].square().mean()
    loss.backward()
    norms = [float(p.grad.norm()) for p in backbone.parameters() if p.grad is not None]
    if not norms or not np.isfinite(norms).all():
        raise RuntimeError("Gradients are missing or not finite")
    kernels = fast_kernels()
    if str(device).startswith("cuda") and not all(kernels.values()):
        raise RuntimeError(f"Install the compiled Gated DeltaNet kernels: {kernels}")
    return {"padding_gap": gap, "tensors_with_gradient": len(norms), "fast_kernels": kernels}


def site_storage(folder) -> dict:
    """Bundles on the run's own filesystem: publish, verify, refuse a second version."""
    y = np.arange(40) % 4
    z = np.eye(4)[y] * 2.0
    solution = readouts.fit(y[:30], 4, native=z[:30], select=(y[30:], z[30:], None))
    loss = finetune._loss(solution.predict(z[30:]), y[30:])
    bundles.write(folder, {"check": 1}, {"t": [{"loss": loss}]}, {"z": z})
    if not bundles.finished(folder, {"check": 1}) or not loss < np.log(4):
        raise RuntimeError("Bundle or solver check failed")
    try:
        bundles.finished(folder, {"check": 2})
    except ValueError:
        return {"bundle_files": len(bundles.manifest(folder)["files"]), "solver_loss": loss}
    raise RuntimeError("A foreign bundle was accepted")
