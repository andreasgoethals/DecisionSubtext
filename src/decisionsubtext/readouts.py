"""Nested readouts on frozen states, label-free translators and the scores used everywhere.

All supervised readouts share one convex form, so each step can only add to the one before:

    logits = s * native + b + h @ W + o @ v

`calibrated` fixes W = v = 0. `readout` frees them on the final states that the published readout
sees. A probe drops the native term. Penalties are chosen on the `select` rows. The candidate list
always contains zero weights, so choosing never forces a larger model. With few labels for 2560
dimensions every fitted readout is a LOWER bound on what the states hold. `tune` adds two richer
frozen readouts, so a comparison with fine-tuning does not rest on the linear form.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional

PENALTIES = (1e2, 1e1, 1e0, 1e-1, 1e-2, 1e-3)
RIDGES = (1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1)
SMALL = 1e-3  # keeps bias and scale finite when a class is absent from a small budget


def _tensor(x, device, dtype=torch.float64):
    return torch.as_tensor(np.asarray(x), device=device).to(dtype)


@dataclass
class Linear:
    """A fitted readout `scale * native + bias + h @ W + o @ v`.

    `h` [N, width] gets one weight column per class. `o` [N, K, width] holds one state per option
    and shares a single vector `v`, as the pointer, candidate and isolated readouts do.
    """

    bias: torch.Tensor
    scale: torch.Tensor | None = None
    terms: dict = field(default_factory=dict)  # name -> (weight, mean, spread)
    penalty: float = np.inf

    def logits(self, native=None, states=None, options=None):
        out = self.bias
        if self.scale is not None:
            out = out + self.scale * _tensor(native, self.bias.device)
        for name, x in terms(states, options).items():
            if name in self.terms:
                weight, mean, spread = self.terms[name]
                out = out + ((_tensor(x, self.bias.device) - mean) / spread) @ weight
        return out

    def predict(self, native=None, states=None, options=None):
        rows = len(next(x for x in (native, states, options) if x is not None))
        out = self.logits(native, states, options)
        return functional.log_softmax(out.expand(rows, -1), dim=-1).cpu().numpy()


def terms(states, options):
    """Per-class features under "h", per-option features under "o"."""
    out = {}
    if states is not None:
        out["h" if states.ndim == 2 else "o"] = states
    if options is not None:
        if "o" in out:
            raise ValueError("Only one set of option states")
        out["o"] = options
    return out


def _fit(y, classes, native, features, penalty, start):
    """One penalized multinomial problem, solved by L-BFGS from `start`."""
    device = y.device
    double = dict(dtype=torch.float64, device=device)
    parameters = {"bias": torch.zeros(classes, **double)}
    if native is not None:
        parameters["log_scale"] = torch.zeros((), **double)
    for name, x in features.items():
        shape = (x.shape[-1], classes) if name == "h" else (x.shape[-1],)
        parameters[name] = torch.zeros(shape, **double)
    for key, value in (start or {}).items():
        if key in parameters:
            parameters[key] = value.clone()
    for value in parameters.values():
        value.requires_grad_(True)
    solver = torch.optim.LBFGS(
        list(parameters.values()),
        max_iter=200,
        history_size=20,
        tolerance_grad=1e-7,
        tolerance_change=1e-10,
        line_search_fn="strong_wolfe",
    )

    def closure():
        solver.zero_grad()
        z = parameters["bias"]
        penalties = SMALL * parameters["bias"].square().sum()
        if native is not None:
            z = z + parameters["log_scale"].exp() * native
            penalties = penalties + SMALL * parameters["log_scale"].square()
        for name, x in features.items():
            z = z + x @ parameters[name]
            penalties = penalties + penalty * parameters[name].square().sum() / 2
        loss = functional.cross_entropy(z.expand(len(y), -1), y) + penalties
        loss.backward()
        return loss

    solver.step(closure)
    return {k: v.detach() for k, v in parameters.items()}


def fit(
    y,
    classes,
    *,
    native=None,
    states=None,
    options=None,
    select,
    device="cpu",
    penalties=PENALTIES,
):
    """Fit on the given rows. `select` = (y, native, states[, options]) chooses the penalty."""
    select = (*select, None) if len(select) == 3 else select
    y = torch.as_tensor(np.asarray(y), device=device)
    z = None if native is None else _tensor(native, device)
    chosen_y = torch.as_tensor(np.asarray(select[0]), device=device)
    start = _fit(y, classes, z, {}, np.inf, None)
    scale = start["log_scale"].exp() if native is not None else None
    best = Linear(start["bias"], scale)

    def loss(model):
        out = model.logits(*select[1:]).expand(len(chosen_y), -1)
        return float(functional.cross_entropy(out, chosen_y))

    raw = terms(states, options)
    if not raw:
        return best
    lowest, scaled, moments, bases = loss(best), {}, {}, {}
    for name, x in raw.items():
        x = _tensor(x, device)
        lead = tuple(range(x.ndim - 1))
        mean, spread = x.mean(dim=lead), x.std(dim=lead, unbiased=False).clamp_min(1e-6)
        # Dividing by sqrt(width) makes one penalty grid work for every width.
        moments[name] = (mean, spread * x.shape[-1] ** 0.5)
        x = (x - moments[name][0]) / moments[name][1]
        if name == "h" and len(x) < x.shape[1]:
            # With an L2 penalty the solution lies in the span of the rows. Solving there is exact.
            basis = torch.linalg.qr(x.T)[0]
            x, bases[name] = x @ basis, basis
        scaled[name] = x
    for penalty in penalties:
        start = _fit(y, classes, z, scaled, penalty, start)
        scale = start["log_scale"].exp() if native is not None else None
        weights = {n: bases[n] @ start[n] if n in bases else start[n] for n in scaled}
        model = Linear(
            start["bias"], scale, {n: (weights[n], *moments[n]) for n in scaled}, penalty
        )
        if (value := loss(model)) < lowest:
            best, lowest = model, value
    return best


# --------------------------------------------------------------------------- larger frozen readouts
class _Mixer(torch.nn.Module):
    """A two-layer network on the frozen final states, starting at exactly zero."""

    def __init__(self, features, classes, width):
        super().__init__()
        self.parts = torch.nn.ModuleDict()
        for name, x in features.items():
            last = torch.nn.Linear(width, classes if name == "h" else 1, bias=False)
            torch.nn.init.zeros_(last.weight)
            self.parts[name] = torch.nn.Sequential(
                torch.nn.Linear(x.shape[-1], width), torch.nn.GELU(), last
            )

    def forward(self, features):
        return sum(
            net(features[n]) if n == "h" else net(features[n]).squeeze(-1)
            for n, net in self.parts.items()
        )


def tune(kind, y, classes, *, native, states, options, select, head=None, device="cpu", seed=0):
    """Train a richer readout on frozen final states, starting at the calibrated model.

    `head` trains a copy of the publisher's own pointer or candidate head. `mlp` adds a two-layer
    network. Learning rate and stopping epoch come from `select`, and the start stays a candidate.
    Returns a function `(native, states, options) -> log-probabilities`.
    """
    torch.manual_seed(seed)
    start = fit(y, classes, native=native, select=(select[0], select[1], None), device=device)
    as32 = lambda x: None if x is None else _tensor(x, device, torch.float32)  # noqa: E731
    raw = terms(states, options)
    moments = {}
    for name, x in raw.items():
        x = as32(x)
        lead = tuple(range(x.ndim - 1))
        moments[name] = (x.mean(dim=lead), x.std(dim=lead, unbiased=False).clamp_min(1e-6))

    def prepare(native, states, options):
        if kind == "head":
            return as32(native), (as32(states), as32(options))
        x = terms(states, options)
        return as32(native), {n: (as32(v) - moments[n][0]) / moments[n][1] for n, v in x.items()}

    def build():
        if kind == "head":
            net = copy.deepcopy(head).float().to(device).requires_grad_(True)
        else:
            net = _Mixer(prepare(None, states, options)[1], classes, 1024).to(device)
        net.log_scale = torch.nn.Parameter(
            torch.zeros((), device=device) if start.scale is None else start.scale.log().float()
        )
        net.bias_out = torch.nn.Parameter(start.bias.float().clone())
        return net

    def logits(net, native, x):
        if kind == "head":
            return net.log_scale.exp() * net(x[0], x[1], None) + net.bias_out
        base = net.bias_out if native is None else net.log_scale.exp() * native + net.bias_out
        return base + net(x)

    take = lambda x, i: (  # noqa: E731
        {k: v[i] for k, v in x.items()} if isinstance(x, dict) else tuple(v[i] for v in x)
    )
    z, x = prepare(native, states, options)
    zs, xs = prepare(*select[1:])
    goal = torch.as_tensor(np.asarray(y), device=device)
    goal_s = torch.as_tensor(np.asarray(select[0]), device=device)
    lowest, kept = np.inf, None
    for rate in (1e-4, 1e-3):
        torch.manual_seed(seed)
        net, stale, rate_best = build(), 0, np.inf
        solver = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.01)
        order = np.random.default_rng(seed)
        for _ in range(41):
            with torch.no_grad():
                value = float(functional.cross_entropy(logits(net, zs, xs), goal_s))
            if value < lowest:
                lowest, kept = value, copy.deepcopy(net)
            if value < rate_best - 1e-6:
                rate_best, stale = value, 0
            else:
                stale += 1
            if stale > 6:
                break
            for i in np.array_split(order.permutation(len(goal)), max(1, len(goal) // 64)):
                i = torch.as_tensor(i, device=device)
                solver.zero_grad()
                out = logits(net, None if z is None else z[i], take(x, i))
                functional.cross_entropy(out, goal[i]).backward()
                solver.step()

    @torch.no_grad()
    def predict(native, states, options):
        z, x = prepare(native, states, options)
        return log_softmax(logits(kept, z, x).double().cpu().numpy())

    return predict


@dataclass
class Translator:
    """Ridge map from an intermediate state to the model's own final state. Sees no label."""

    weight: torch.Tensor
    mean: torch.Tensor
    target: torch.Tensor
    ridge: float

    def __call__(self, states):
        h = _tensor(states, self.weight.device, self.weight.dtype)
        return ((h - self.mean) @ self.weight + self.target).float()


def translate(source, final, select_source, select_final, *, device="cpu", dtype=torch.float64):
    """Fit on unlabelled rows and choose the ridge by error on other unlabelled rows."""
    x, t = _tensor(source, device, dtype), _tensor(final, device, dtype)
    sx, st = _tensor(select_source, device, dtype), _tensor(select_final, device, dtype)
    mean, target = x.mean(0), t.mean(0)
    x, t = x - mean, t - target
    dual = len(x) < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    values, vectors = torch.linalg.eigh(gram)
    values = values.clamp_min(0)
    top = values.max().clamp_min(1e-12)
    right = vectors.T @ (t if dual else x.T @ t)
    best = None
    for ridge in RIDGES:
        core = vectors @ (right / (values + ridge * top)[:, None])
        weight = x.T @ core if dual else core
        error = float(((sx - mean) @ weight + target - st).square().mean())
        if best is None or error < best[0]:
            best = (error, Translator(weight, mean, target, ridge))
    return best[1]


# --------------------------------------------------------------------------- scores
def log_softmax(logits):
    z = np.asarray(logits, dtype=float)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def prior(y, classes):
    """Smoothed label frequencies of the rows a method may use."""
    count = np.bincount(np.asarray(y), minlength=classes) + 0.5
    return np.log(count / count.sum())


def scores(log_p, y, base) -> dict:
    """Log loss, its skill over the training label frequencies, accuracy and a rank score.

    `skill` = 1 - loss / loss of `base`. It is 0 for label frequencies and 1 for certainty.
    `rank` is AUC for two classes, macro one-vs-rest AUC for more, and is left to `ordinal`.
    """
    y = np.asarray(y)
    rows = np.arange(len(y))
    loss = -log_p[rows, y].mean()
    reference = -base[y].mean()
    return {
        "loss": float(loss),
        "skill": float(1 - loss / reference),
        "accuracy": float((log_p.argmax(1) == y).mean()),
        "auc": _auc(log_p, y),
    }


def _auc(log_p, y):
    from scipy.stats import rankdata

    values = []
    for k in range(log_p.shape[1]):
        positive = y == k
        n, m = positive.sum(), (~positive).sum()
        if n and m:
            # Use the margin over the other classes, so the ranking does not depend on scale.
            p = log_p[:, k]
            values.append((rankdata(p)[positive].sum() - n * (n + 1) / 2) / (n * m))
    return float(np.mean(values)) if values else np.nan


def ordinal(log_p, values) -> float:
    """Spearman correlation between the expected level and the raw regression target."""
    from scipy.stats import spearmanr

    expected = np.exp(log_p) @ np.arange(log_p.shape[1])
    if np.ptp(expected) == 0:
        return 0.0
    return float(spearmanr(expected, values).statistic)


def agreement(logits, final, constant) -> float:
    """Chance-corrected match with the model's own final answers.

    0 means no better than always giving `constant`, the model's most common final answer.
    """
    own = final.argmax(1)
    base = (own == constant).mean()
    if base == 1:
        return np.nan
    return float(((logits.argmax(1) == own).mean() - base) / (1 - base))
