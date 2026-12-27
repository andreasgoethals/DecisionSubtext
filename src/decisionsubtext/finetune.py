"""Experiment 2: spend labels on a chosen part of the network.

Every arm starts at the calibrated released model and can only leave it if the `select` rows
improve. Arms differ in which layers get a LoRA adapter and whether a linear readout trains beside it:

    lora               every layer, publisher readout frozen
    lora_readout       every layer and a new linear readout, starting at zero
    window0..window7   the same adapter on four neighbouring layers (one full-attention layer each)

All arms of one cell share the seed, the row order, the learning rates tried and the stopping rule.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional

from decisionsubtext import cohort, decoder, readouts

TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
WINDOW = 4  # layers per window: three Gated DeltaNet layers and the full-attention layer after them


def windows(layers) -> int:
    return layers // WINDOW


def arm_layers(arm, layers) -> list[int]:
    """Decoder layers (0-based) that get an adapter."""
    if arm in ("lora", "lora_readout"):
        return list(range(layers))
    number = arm.removeprefix("window")
    if arm == number or not number.isdigit() or int(number) >= windows(layers):
        raise ValueError(f"Unknown arm {arm}")
    return list(range(int(number) * WINDOW, (int(number) + 1) * WINDOW))


def adapt(model, arm, settings, *, seed):
    """A copy of `model` whose backbone carries fresh adapters. Published tensors stay frozen."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    config = LoraConfig(
        r=settings["rank"],
        lora_alpha=settings["alpha"],
        lora_dropout=settings["dropout"],
        target_modules=list(TARGETS),
        layers_to_transform=arm_layers(arm, model.layers),
        layers_pattern="layers",
        bias="none",
    )
    out = copy.copy(model)
    out.backbone = get_peft_model(model.backbone, config)
    return out


def release(model, adapted):
    """Remove the adapters and give the released backbone back unchanged."""
    model.backbone = adapted.backbone.unload()
    return model


class Head(torch.nn.Module):
    """`scale * native + bias`, plus `h @ W + o @ v` when `moments` ask for a new readout.

    `moments` holds (mean, spread) of the frozen final states per term, as `readouts.fit` uses them.
    The weights start at zero, so every arm starts at the same calibrated model.
    """

    def __init__(self, start: readouts.Linear, classes, moments=None):
        super().__init__()
        scale = torch.ones(()) if start.scale is None else start.scale
        self.log_scale = torch.nn.Parameter(scale.log().float())
        self.bias = torch.nn.Parameter(start.bias.float().clone())
        self.weights = torch.nn.ParameterDict()
        for name, (mean, spread) in (moments or {}).items():
            shape = (len(mean), classes) if name == "h" else (len(mean),)
            self.weights[name] = torch.nn.Parameter(torch.zeros(shape))
            self.register_buffer(f"mean_{name}", mean.float().clone())
            self.register_buffer(f"spread_{name}", spread.float().clone())

    def forward(self, native, states=None, options=None, picked=None):
        """`picked` lists the canonical options when only some were scored."""
        out = self.log_scale.exp() * native
        out = out + (self.bias if picked is None else self.bias[picked])
        if self.weights:
            for name, x in readouts.terms(states, options).items():
                mean, spread = getattr(self, f"mean_{name}"), getattr(self, f"spread_{name}")
                out = out + ((x - mean) / spread) @ self.weights[name]
        return out


def moments(states, options):
    """Mean and scaled spread of the frozen final states, for a new readout."""
    out = {}
    for name, x in readouts.terms(states, options).items():
        x = torch.as_tensor(np.asarray(x)).double().flatten(0, -2)
        spread = x.std(dim=0, unbiased=False).clamp_min(1e-6) * math.sqrt(x.shape[-1])
        out[name] = (x.mean(0), spread)
    return out


def _candidates(label, count, limit, rng):
    """All options, or the true one plus uniform others when each option costs a forward pass.

    With uniform sampling the correction term is equal for all options and cancels.
    """
    if limit is None or count <= limit:
        return list(range(count))
    others = [k for k in range(count) if k != label]
    return sorted([label, *rng.choice(others, limit - 1, replace=False).tolist()])


def _training_rows(model, encoded, labels, limit, rng):
    """Draw isolated options once for both the activation estimate and the forward pass."""
    rows, chosen = [], []
    for item, label in zip(encoded, labels):
        if model.kind == "isolated":
            options = _candidates(label, len(item.rows), limit, rng)
            chosen.append(options)
            rows += [item.rows[k] for k in options]
        else:
            chosen.append(None)
            rows += item.rows
    return rows, chosen


def _losses(model, head, encoded, labels, rows, chosen):
    """Cross-entropy of each request in one padded batch, with gradients."""
    isolated = model.kind == "isolated"
    final, _ = decoder.forward(model, rows)
    losses, offset = [], 0
    for item, label, options in zip(encoded, labels, chosen):
        if isolated:
            at = [offset + i for i in range(len(options))]
            state = torch.stack([final[a, rows[a].decision] for a in at]).float()
            native = model.readout(state[None], None, model.symbol_rows(item))[0]
            z = head(native[None], state[None], picked=options)[0]
            goal = options.index(label)
            offset += len(options)
        else:
            native = decoder.to_options(item, decoder.slot_logits(model, item, final, offset))
            keys = None
            if cohort.uses_option_states(model.kind):
                shown = final[offset, list(item.rows[0].options)].float()
                keys = decoder.to_options(item, shown.T).T[None]
            z = head(native[None], final[offset, item.rows[0].decision].float()[None], keys)[0]
            goal = label
            offset += 1
        losses.append(functional.cross_entropy(z[None], torch.tensor([goal], device=z.device)))
    return losses


@torch.no_grad()
def predict(model, head, encoded, *, budget=65536):
    out = decoder.read(model, encoded, [], budget=budget)
    on = lambda x: None if x is None else torch.as_tensor(x, device=head.bias.device)  # noqa: E731
    z = head(on(out["logits"]), on(out["final"]), on(out["options"]))
    return readouts.log_softmax(z.double().cpu().numpy())


def _loss(log_p, y):
    return float(-log_p[np.arange(len(y)), y].mean())


def _isolated_limit(arm, settings):
    return settings["isolated_options"]["window" if arm.startswith("window") else "network"]


def step_count(settings, rows, epochs) -> int:
    return max(settings["min_steps"], epochs * math.ceil(rows / min(settings["batch"], rows)))


def activation_gib(model, rows, first=0) -> float:
    """Estimated memory that backpropagation needs when no layer is recomputed.

    About 111 bytes per token, layer and unit of width, measured on real-size layers without the
    compiled kernel. Layers below `first` need none. Experiment 0 measures the true peak.
    """
    tokens = len(rows) * max(len(r.ids) for r in rows)
    return tokens * (model.layers - first) * model.width * 111 / 2**30


def fit_once(
    model, arm, encoded, labels, select, classes, start, settings, *, rate, epochs, seed, begin=None
):
    """One training run at one learning rate. Returns (adapted model, head, history).

    `begin` is the `select` loss of the starting point when the caller already knows it.

    The kept state has the lowest `select` loss, and the untouched starting point is a candidate.
    A step without finite gradients, or a network whose answers are no longer finite, ends the run
    there. The last history row marks it.
    """
    adapted = adapt(model, arm, settings, seed=seed)
    head = Head(start.linear, classes, start.moments if arm == "lora_readout" else None)
    head = head.to(model.device)
    lora = [p for p in adapted.backbone.parameters() if p.requires_grad]
    if not lora or any(p.requires_grad for p in model.readout.parameters()):
        raise ValueError("Only the adapters and the new head may train")
    decay = settings["weight_decay"]
    groups = [
        {"params": lora, "lr": rate, "weight_decay": decay},
        {"params": [head.log_scale, head.bias], "lr": settings["head_lr"], "weight_decay": 0.0},
    ]
    if head.weights:
        extra = list(head.weights.parameters())
        groups.append({"params": extra, "lr": settings["head_lr"], "weight_decay": decay})
    optimizer = torch.optim.AdamW(groups)
    size = min(settings["batch"], len(encoded))
    steps = step_count(settings, len(encoded), epochs)
    warmup = max(1, int(settings["warmup"] * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (
            min(1.0, (s + 1) / warmup)
            * 0.5
            * (1 + math.cos(math.pi * max(0, s - warmup) / max(1, steps - warmup)))
        ),
    )
    every = max(1, steps // settings["evaluations"])
    base = adapted.backbone.get_base_model()
    if settings["checkpointing"]:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    order_rng = np.random.default_rng([seed, 1])
    option_rng = np.random.default_rng([seed, 2])
    trainable = {n: p for n, p in adapted.backbone.named_parameters() if p.requires_grad}
    history, order, running = [], [], []

    def snapshot():
        weights = {n: p.detach().clone() for n, p in trainable.items()}
        return weights, copy.deepcopy(head.state_dict())

    def evaluate(step, train_loss, finite=True, value=None):
        adapted.backbone.eval()
        try:
            if value is None:
                log_p = predict(adapted, head, select[0], budget=settings["read_tokens"])
                value = _loss(log_p, select[1])
        except FloatingPointError:
            value = math.inf
        if not math.isfinite(value):
            value, finite = math.inf, False
        row = {"rate": rate, "step": step, "train_loss": train_loss, "select_loss": value}
        history.append({**row, "finite": finite})
        return value

    first = arm_layers(arm, model.layers)[0]
    lowest, kept = evaluate(0, None, value=begin), snapshot()
    for step in range(1, steps + 1):
        if len(order) < size:
            order += order_rng.permutation(len(encoded)).tolist()
        batch, order = order[:size], order[size:]
        adapted.backbone.train()
        optimizer.zero_grad(set_to_none=True)
        for group in decoder.batches([encoded[i] for i in batch], settings["train_tokens"]):
            items = [batch[i] for i in group]
            prompts, targets = [encoded[i] for i in items], [int(labels[i]) for i in items]
            rows, picked = _training_rows(
                model, prompts, targets, _isolated_limit(arm, settings), option_rng
            )
            if settings["checkpointing"]:
                heavy = activation_gib(model, rows, first) > settings["plain_gib"]
                for layer in base.layers:
                    layer.gradient_checkpointing = heavy
            losses = _losses(adapted, head, prompts, targets, rows, picked)
            loss = torch.stack(losses).sum() / len(batch)
            loss.backward()
            running.append(float(loss.detach()) * len(batch) / len(items))
        norm = torch.nn.utils.clip_grad_norm_([*lora, *head.parameters()], 1.0)
        if not torch.isfinite(norm):
            evaluate(step, float(np.mean(running)), finite=False, value=math.inf)
            break
        optimizer.step()
        schedule.step()
        if step % every == 0 or step == steps:
            value = evaluate(step, float(np.mean(running)))
            running = []
            if value == math.inf:
                break
            if value < lowest:
                lowest, kept = value, snapshot()
    with torch.no_grad():
        for name, value in kept[0].items():
            trainable[name].copy_(value)
    head.load_state_dict(kept[1])
    if settings["checkpointing"]:
        base.gradient_checkpointing_disable()
    optimizer.zero_grad(set_to_none=True)
    adapted.backbone.eval()
    return adapted, head, history


def train(
    model,
    arm,
    encoded,
    labels,
    select,
    classes,
    start,
    settings,
    *,
    seed,
    begin=None,
    trial_history=None,
):
    """Try every learning rate briefly, then train from scratch at the one `select` prefers.

    `encoded`/`labels` are the budget's fit rows and `select` = (encoded, labels). Every arm gets
    the same rates and the same number of steps. With few labels the trial already takes as many
    steps as the final run. Both would then be the same computation, so the best trial is kept.
    """
    args = (encoded, labels, select, classes, start, settings)
    trials, rates, best = {}, settings["rates"], None
    lengths = [step_count(settings, len(encoded), settings[k]) for k in ("trial_epochs", "epochs")]
    if len(rates) > 1:
        for rate in rates:
            adapted, head, history = fit_once(
                model,
                arm,
                *args,
                rate=rate,
                epochs=settings["trial_epochs"],
                seed=seed,
                begin=begin,
            )
            trials[rate] = min(h["select_loss"] for h in history)
            if trial_history is not None:
                trial_history.extend(history)
            if lengths[0] == lengths[1] and rate == min(trials, key=trials.get):
                best = {n: v.clone() for n, v in adapter_state(adapted).items()}, head, history
            release(model, adapted)
    if best is not None:
        adapted = adapt(model, arm, settings, seed=seed)
        with torch.no_grad():
            for name, value in adapted.backbone.named_parameters():
                if value.requires_grad:
                    value.copy_(best[0][name])
        adapted.backbone.eval()
        return adapted, best[1], best[2]
    rate = min(rates, key=lambda r: trials.get(r, 0.0))
    return fit_once(model, arm, *args, rate=rate, epochs=settings["epochs"], seed=seed, begin=begin)


def parameter_count(adapted, head) -> int:
    return sum(
        p.numel()
        for module in (adapted.backbone, head)
        for p in module.parameters()
        if p.requires_grad
    )


def adapter_state(adapted) -> dict:
    return {
        n: p.detach().cpu().contiguous()
        for n, p in adapted.backbone.named_parameters()
        if p.requires_grad
    }


def restore_lora(model, arrays, settings):
    """Restore a kept whole-network LoRA arm from a verified bundle's arrays.npz for inference.

    Supply the same pinned released model and training settings. The caller must release the
    adapter afterwards. This snapshot restores predictions, not an optimizer or a training step.
    """
    bias = torch.from_numpy(arrays["head:bias"])
    head = Head(readouts.Linear(bias), len(bias))
    saved = {
        k.removeprefix("head:"): torch.from_numpy(arrays[k])
        for k in arrays
        if k.startswith("head:")
    }
    head.load_state_dict(saved, strict=True)
    head.to(model.device).eval()
    adapted = adapt(model, "lora", settings, seed=0)
    try:
        params = {
            f"adapter:{k}": p for k, p in adapted.backbone.named_parameters() if p.requires_grad
        }
        if set(params) != {k for k in arrays if k.startswith("adapter:")}:
            raise ValueError("Adapter parameters differ from the pinned model")
        with torch.no_grad():
            for name, parameter in params.items():
                values = torch.from_numpy(arrays[name])
                if values.shape != parameter.shape or not torch.isfinite(values).all():
                    raise ValueError(f"Invalid saved tensor {name}")
                parameter.copy_(values)
        adapted.backbone.eval()
        return adapted, head
    except BaseException:
        release(model, adapted)
        raise


@dataclass
class Start:
    """The calibrated released model, where every arm begins."""

    linear: readouts.Linear
    moments: dict
    loss: float | None = None  # on the `select` rows it was fitted with


def frozen_start(data, y, classes, fit_rows, select_rows, *, device="cpu") -> Start:
    """Scale and bias fitted on the budget's rows, as experiment 1's `calibrated` rung."""
    at = {k: [data["at"][r] for r in v] for k, v in (("fit", fit_rows), ("select", select_rows))}
    linear = readouts.fit(
        y[fit_rows],
        classes,
        native=data["logits"][at["fit"]],
        select=(y[select_rows], data["logits"][at["select"]], None),
        device=device,
    )
    options = data["options"]
    shown = None if options is None else options[at["fit"]]
    loss = _loss(linear.predict(data["logits"][at["select"]]), y[select_rows])
    return Start(linear, moments(data["final"][at["fit"]], shown), loss)
