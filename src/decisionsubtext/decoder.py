"""Run a decision model on token rows, read its residual stream and replace parts of it.

Depth `d` means the residual stream after `d` decoder layers (0 is the embedding output). Rows are
right-padded. That is safe for causal layers because padding only follows real tokens. Models that
read in both directions get an explicit mask: H2O in its full-attention layers, and Gemma in every
layer, where the text never sees the question.

Gemma's layers have two inputs beside the residual stream. Each layer also receives an embedding of
the token itself, so a patch may name the donor's `tokens`. And the last 18 layers reuse keys and
values from earlier layers, so replacing a token that is not read there cannot change the answer.
"""

from __future__ import annotations

import copy
import json
import re
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from decisionsubtext import cohort

PREFIXES = ("model.language_model.", "language_model.model.", "language_model.", "model.")
TEXT = (
    "embed_tokens.",
    "layers.",
    "norm.",
    "embed_tokens_per_layer.",
    "per_layer_model_projection.",
    "per_layer_projection_norm.",
)
SKIPPED = (
    "visual.",
    "mtp.",
    "lm_head.",
    "vision_tower.",
    "audio_tower.",
    "embed_vision.",
    "embed_audio.",
)


@dataclass
class Patch:
    """Overwrite `positions` of one batch row at `depth` with `values` [positions, width]."""

    depth: int
    positions: list[int]
    values: torch.Tensor
    tokens: list[int] | None = None  # the donor's token ids, for layers that also read the token


@dataclass
class DecisionModel:
    """Backbone, publisher readout, tokenizer and temperature behind one interface."""

    name: str
    backbone: torch.nn.Module
    readout: torch.nn.Module
    tokenizer: object
    temperature: float | dict = 1.0  # one value, or one per question type
    twin: bool = False  # untuned parent weights read through this model's layout
    pad: int = 0
    causal: bool = False  # force left-to-right attention, for one ablation in experiment 0
    #: (token id -> row, matrix) of an output matrix that differs from the input embeddings.
    answers: tuple | None = None
    info: dict = field(default_factory=dict)
    #: Stored states below the first layer that trains. `forward` then skips the layers under it.
    below: Below | None = None

    @property
    def spec(self):
        return cohort.models()[self.name]

    @property
    def kind(self):
        return self.spec["readout"]

    @property
    def layers(self):
        return self.backbone.config.num_hidden_layers

    @property
    def width(self):
        return self.backbone.config.hidden_size

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    @property
    def has_native_readout(self):
        """A twin has no trained pointer or candidate head, but every parent has token rows."""
        return not self.twin or not cohort.uses_option_states(self.kind)

    @property
    def attention(self) -> str:
        """`causal`, `bidirectional`, or `prefix`. A twin keeps its own released attention."""
        return "causal" if self.twin or self.causal else self.spec["attention"]

    def scale(self, kind) -> float:
        """The published temperature for one question type."""
        return self.temperature[kind] if isinstance(self.temperature, dict) else self.temperature

    def encode(self, request):
        return cohort.encode(self.name, request, self.tokenizer)

    def symbol_rows(self, encoded):
        if not encoded.symbols:
            return None
        if self.answers is not None:
            index, matrix = self.answers
            return matrix[[index[i] for i in encoded.symbols]].float()
        ids = torch.tensor(encoded.symbols, device=self.device)
        return self.backbone.get_input_embeddings().weight[ids].float()


def _autocast(model):
    """BF16 on a GPU, unless the weights were deliberately loaded in FP32."""
    # Rev keeps FP32 embeddings and norms alongside BF16 projections. A full
    # FP32 reference copy must bypass autocast, including on the same GPU.
    if model.device.type == "cuda" or model.name == "rev":
        projection = _base(model.backbone).layers[0].mlp.up_proj.weight
        if projection.dtype == torch.bfloat16:
            return torch.autocast(model.device.type, dtype=torch.bfloat16)
    return nullcontext()


def _base(backbone):
    """The plain text model below an optional PEFT wrapper."""
    return backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone


@contextmanager
def _hooks(backbone, wanted, patches, store, tokens=None):
    """Record depths in `wanted` and apply per-row patches. Hooks never survive the call.

    `tokens` holds the per-layer token inputs [B, L, layers, size] with the donors' tokens in place.
    """
    base = _base(backbone)
    by_depth = {}
    for row, items in enumerate(patches or []):
        for patch in items or []:
            by_depth.setdefault(patch.depth, []).append((row, patch))
    handles = []

    def visit(depth, hidden):
        if depth in by_depth:
            hidden = hidden.clone()
            for row, patch in by_depth[depth]:
                hidden[row, patch.positions] = patch.values.to(hidden)
        if depth in wanted:
            store[depth] = hidden
        return hidden

    def before(module, args, kwargs):
        if args:
            return (visit(0, args[0]), *args[1:]), kwargs
        kwargs["hidden_states"] = visit(0, kwargs["hidden_states"])
        return args, kwargs

    def swap(module, args, index):
        """Give layer `index` the donor's token input wherever an earlier depth was patched."""
        given = args[1].clone()
        for depth, items in by_depth.items():
            for row, patch in items if depth <= index else ():
                if patch.tokens is not None:
                    given[row, patch.positions] = tokens[row, patch.positions, index].to(given)
        return (args[0], given, *args[2:])

    if tokens is not None:
        for i, layer in enumerate(base.layers):
            handles.append(layer.register_forward_pre_hook(lambda m, a, index=i: swap(m, a, index)))
    handles.append(base.layers[0].register_forward_pre_hook(before, with_kwargs=True))
    for i, layer in enumerate(base.layers, start=1):
        if i in wanted or i in by_depth:
            handles.append(
                layer.register_forward_hook(lambda m, a, out, depth=i: visit(depth, out))
            )
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


class Below:
    """States of many prompts at one depth, kept in main memory for layers that never change.

    Right padding and masks that hide it make a state independent of its batch, so a stored one can
    replace the layers that produced it. Not for Gemma, whose upper layers reuse lower keys.
    """

    def __init__(self, encoded):
        rows = {row.ids: row for item in encoded for row in item.rows}
        self.items = [cohort.Encoded((row,), (0,)) for row in rows.values()]
        self.depth, self.states = 0, {}

    def gib(self, model) -> float:
        """The residual stream can be wider than the projections, notably for Rev."""
        base = _base(model.backbone)
        size = max(
            base.get_input_embeddings().weight.element_size(),
            base.layers[0].mlp.up_proj.weight.element_size(),
        )
        return sum(item.tokens for item in self.items) * model.width * size / 2**30

    @torch.no_grad()
    def at(self, model, depth, *, budget=65536):
        """Move to `depth` through the layers in between. None at the bottom."""
        if depth < self.depth:
            self.depth, self.states = 0, {}
        if depth > self.depth:
            here = copy.copy(model)
            here.below, found = self if self.depth else None, {}
            for group in batches(self.items, budget):
                rows = [self.items[i].rows[0] for i in group]
                hidden = forward(here, rows, depths=[depth], stop=depth)[1][depth].cpu()
                for row, values in zip(rows, hidden):
                    found[row.ids] = values[: len(row.ids)].clone()
                    self.states.pop(row.ids, None)
            self.depth, self.states = depth, found
        return self if depth else None


@contextmanager
def _only(backbone, start, stop, hidden):
    """Run layers `start` to `stop` alone. The first skipped layer returns the stored `hidden`."""
    layers = _base(backbone).layers
    skipped = [layer for i, layer in enumerate(layers) if i < start or i >= stop]
    try:
        for layer in skipped:
            layer.forward = lambda x, *args, **kwargs: x
        if start:
            layers[0].forward = lambda x, *args, **kwargs: hidden
        yield
    finally:
        for layer in skipped:
            del layer.forward


def forward(model, rows, *, depths=(), patches=None, stop=None):
    """Return (normalized final states [B, L, width], {depth: residual [B, L, width]}).

    With `stop`, layers from there on do nothing and only depths up to `stop` have a meaning.
    """
    start, hidden = 0, None
    if model.below is not None:
        start = model.below.depth
        if patches is not None or any(d < start for d in depths):
            raise ValueError("Layers below the stored states do not run")
    if bad := [d for d in depths if not 0 <= d <= model.layers]:
        raise ValueError(f"Unknown depths {bad}")
    device = model.device
    length = max(len(r.ids) for r in rows)
    ids = torch.full((len(rows), length), model.pad, dtype=torch.long)
    real = torch.zeros((len(rows), length), dtype=torch.bool)
    for i, row in enumerate(rows):
        ids[i, : len(row.ids)] = torch.tensor(row.ids)
        real[i, : len(row.ids)] = True
    ids, real = ids.to(device), real.to(device)
    mask, store = _mask(model, rows, real), {}
    if start:
        parts = [model.below.states[row.ids] for row in rows]
        hidden = torch.nn.utils.rnn.pad_sequence(parts, batch_first=True).to(device)
    stop = model.layers if stop is None else stop
    with _autocast(model), _only(model.backbone, start, stop, hidden):
        tokens = _donor_tokens(_base(model.backbone), ids, patches)
        with _hooks(model.backbone, set(depths), patches, store, tokens):
            out = model.backbone(input_ids=ids, attention_mask=mask, use_cache=False)
    return out.last_hidden_state, store


def _mask(model, rows, real):
    """Attention masks per layer type. Gated DeltaNet layers are always causal."""
    kinds = set(getattr(model.backbone.config, "layer_types", None) or ["full_attention"])
    if model.attention == "causal":
        # Padding is right of every real token, so a causal layer needs no mask. Only Gemma's own
        # sliding windows do, and Transformers builds those.
        return None if "sliding_attention" in kinds else dict.fromkeys(kinds)
    length = real.shape[1]
    sees = real[:, None, None, :].expand(-1, 1, length, -1)
    if model.attention == "prefix":
        ends = torch.tensor([r.prefix for r in rows], device=real.device)
        text = torch.arange(length, device=real.device)[None] < ends[:, None]
        # A text token sees the text only. A question token sees everything.
        sees = sees & (~text[:, None, :, None] | text[:, None, None, :])
    return {k: None if k == "linear_attention" else sees for k in kinds}


def _donor_tokens(base, ids, patches):
    """Per-layer token inputs with the donors' tokens in place. None when no layer reads tokens."""
    if not getattr(base, "hidden_size_per_layer_input", None):
        return None
    changed = ids.clone()
    for row, items in enumerate(patches or []):
        for patch in items or []:
            if patch.tokens is not None:
                changed[row, patch.positions] = torch.tensor(patch.tokens, device=ids.device)
    if torch.equal(changed, ids):
        return None
    embedded = base.embed_tokens(changed)
    return base.project_per_layer_inputs(embedded, base.get_per_layer_inputs(changed, None))


def normalize(model, hidden):
    """The final norm, which every publisher applies before reading a state."""
    return _base(model.backbone).norm(hidden)


def slot_logits(model, encoded, final, offset=0):
    """Native logits per slot for one request whose rows start at `offset` in the batch."""
    rows = encoded.rows
    symbols = model.symbol_rows(encoded)
    if model.kind == "isolated":
        query = torch.stack([final[offset + i, r.decision] for i, r in enumerate(rows)])
        return model.readout(query.float()[None], None, symbols)[0]
    row = rows[0]
    options = None
    if cohort.uses_option_states(model.kind):
        options = final[offset, list(row.options)].float()[None]
    return model.readout(final[offset, row.decision].float()[None], options, symbols)[0]


def to_options(encoded, slots):
    """Reorder slot values into canonical option order (last axis)."""
    order = torch.as_tensor(encoded.order, device=slots.device)
    return torch.empty_like(slots).index_copy(-1, order, slots)


def batches(items, budget, size=64):
    """Group requests of similar length so padded tokens stay below `budget`. Keeps indices."""
    order = sorted(range(len(items)), key=lambda i: -items[i].tokens)
    group, longest = [], 0
    for i in order:
        count = sum(len(items[j].rows) for j in group) + len(items[i].rows)
        top = max(longest, items[i].tokens)
        if group and (count * top > budget or count > size):
            yield group
            group, longest, top = [], 0, items[i].tokens
        group.append(i)
        longest = top
    if group:
        yield group


@torch.no_grad()
def read(model, encoded, depths, *, budget=65536):
    """Native logits and decision states for many requests with the same option count.

    Returns canonical-order arrays: `logits` [N, K] (NaN for a twin without a native head),
    `states` [N, depths, width] or [N, K, depths, width] for the isolated readout (final-norm not
    applied), `final` the normalized last state, and `options` [N, K, width] final option states
    when the readout uses them. `option_states` [N, K, depths, width] holds those states at every
    depth. `state`/`question` [N, depths, width] hold the last token of the text and of the question,
    and `pooled` the mean over all tokens up to the end of the text.
    """
    model.backbone.eval()
    n, k = len(encoded), len(encoded[0].order)
    isolated = model.kind == "isolated"
    lead = (n, k) if isolated else (n,)
    states = np.empty((*lead, len(depths), model.width), dtype=np.float32)
    final = np.empty((*lead, model.width), dtype=np.float32)
    logits = np.full((n, k), np.nan, dtype=np.float32)
    keep = cohort.uses_option_states(model.kind)
    options = np.empty((n, k, model.width), dtype=np.float32) if keep else None
    shape = (n, k, len(depths), model.width)
    # The largest store by far. BF16 states fit float16 exactly unless they leave its range.
    half = next(model.backbone.parameters()).dtype == torch.bfloat16
    kind = np.float16 if half else np.float32
    option_states = np.empty(shape, dtype=kind) if keep and depths else None
    upstream = {
        s: np.empty((n, len(depths), model.width), dtype=np.float32)
        for s in ("state", "question", "pooled")
    }
    for group in batches(encoded, budget):
        rows = [row for i in group for row in encoded[i].rows]
        last, store = forward(model, rows, depths=depths)
        offset = 0
        for i in group:
            item = encoded[i]
            for slot, row in enumerate(item.rows):
                at = (i, item.order[slot]) if isolated else (i,)
                for j, depth in enumerate(depths):
                    states[(*at, j)] = store[depth][offset + slot, row.decision].float().cpu()
                final[at] = last[offset + slot, row.decision].float().cpu()
            if keep:
                values = last[offset, list(item.rows[0].options)].float().cpu().numpy()
                options[i, list(item.order)] = values
                for j, depth in enumerate(depths):
                    values = store[depth][offset, list(item.rows[0].options)].float().cpu().numpy()
                    if np.abs(values).max() > np.finfo(option_states.dtype).max:
                        option_states = option_states.astype(np.float32)
                    option_states[i, list(item.order), j] = values
            for j, depth in enumerate(depths):
                for site, value in upstream.items():
                    if site == "pooled":
                        value[i, j] = (
                            store[depth][offset, : item.rows[0].state + 1].float().mean(0).cpu()
                        )
                        continue
                    at = getattr(item.rows[0], site)
                    value[i, j] = store[depth][offset, at].float().cpu()
            if model.has_native_readout:
                z = slot_logits(model, item, last, offset)
                logits[i] = to_options(item, z).float().cpu().numpy()
            offset += len(item.rows)
        # Release all full-length tensors before starting the next padded batch.
        del last, store
    if option_states is not None and not all(np.isfinite(o).all() for o in option_states):
        raise FloatingPointError("Option states are not finite")
    arrays = [states, final, *upstream.values()]
    if options is not None:
        arrays.append(options)
    if model.has_native_readout:
        arrays.append(logits)
    if any(
        not np.isfinite(chunk).all()
        for array in arrays
        for chunk in np.array_split(array, min(32, n))
    ):
        raise FloatingPointError("Non-finite states or logits")
    out = {"logits": logits, "states": states, "final": final, "options": options}
    return {**out, "option_states": option_states, **upstream}


@torch.no_grad()
def apply_readout(model, encoded, query, options):
    """Native logits when `query` replaces the decision state. `query` is already normalized.

    Requests share their option count and slot order, so one call covers the batch.
    """
    item = encoded[0]
    if any(e.order != item.order or e.symbols != item.symbols for e in encoded):
        raise ValueError("Requests differ in slots or symbols")
    order = list(item.order)
    device = model.device
    q = torch.as_tensor(query, device=device).float()
    if model.kind == "isolated":
        q = q[:, order]
    o = None if options is None else torch.as_tensor(options, device=device).float()[:, order]
    return to_options(item, model.readout(q, o, model.symbol_rows(item))).cpu().numpy()


# --------------------------------------------------------------------------- loading
def text_state(folder: Path) -> dict:
    """The text backbone's tensors from a snapshot, with vision and multi-token heads skipped."""
    from safetensors.torch import load_file

    state = {}
    for shard in sorted(folder.glob("*.safetensors")):
        if shard.name == "readout.safetensors":
            continue  # an answer matrix, read by `output_matrix`
        for key, value in load_file(shard).items():
            name = next((key[len(p) :] for p in PREFIXES if key.startswith(p)), key)
            if name.startswith(TEXT):
                if name in state:
                    raise ValueError(f"Two tensors claim {name}")
                state[name] = value
            elif not name.startswith(SKIPPED):
                # Vision projectors are the only other content the publishers ship.
                if "visual" not in key and "merger" not in key:
                    raise ValueError(f"Unexpected tensor {key}")
    return state


def _classes() -> dict:
    from transformers import Gemma4TextModel, Qwen3_5TextModel, Qwen3Model

    return {"qwen3_5_text": Qwen3_5TextModel, "qwen3": Qwen3Model, "gemma4_text": Gemma4TextModel}


def load_backbone(folder: Path, *, device, dtype=None, uniform=True):
    """Strictly load a text model. `uniform=False` keeps mixed stored precisions."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(folder)
    config = getattr(config, "text_config", None) or config
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        backbone = _classes()[config.model_type](config)
    state = text_state(folder)
    # Layers that reuse keys and values may still store matrices that no forward pass reads.
    unused = tuple(
        f"layers.{i}.self_attn.{part}"
        for i, layer in enumerate(backbone.layers)
        if getattr(getattr(layer, "self_attn", None), "is_kv_shared_layer", False)
        for part in ("k_proj.", "v_proj.", "k_norm.", "v_norm.")
    )
    state = {k: v for k, v in state.items() if not k.startswith(unused)} if unused else state
    if uniform:
        state = {k: v.to(dtype or torch.bfloat16) for k, v in state.items()}
    backbone.load_state_dict(state, strict=True, assign=True)
    # Constants that no checkpoint stores. Rebuild them off the meta device.
    backbone.rotary_emb = type(backbone.rotary_emb)(config)
    for module in backbone.modules():
        if hasattr(module, "scalar_embed_scale"):
            module.embed_scale = torch.tensor(module.scalar_embed_scale)
    if any(t.is_meta for t in (*backbone.parameters(), *backbone.buffers())):
        raise ValueError("Uninitialized backbone tensors")
    return backbone.to(device).eval().requires_grad_(False)


@torch.no_grad()
def fold_adapter(backbone, folder: Path):
    """Add a published LoRA adapter to the weights, so every model is one plain backbone.

    Publishers wrapped different classes, so tensors are matched by their name from `layers.` on.
    """
    from safetensors.torch import load_file

    plan = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    special = ("alpha_pattern", "rank_pattern", "use_dora", "use_rslora", "modules_to_save")
    if plan["peft_type"] != "LORA" or plan["bias"] != "none" or any(plan.get(k) for k in special):
        raise ValueError("Expected a plain LoRA adapter")
    pairs = {}
    for key, value in load_file(folder / "adapter_model.safetensors").items():
        found = re.fullmatch(r".*?\b(layers\.\d+\..+)\.lora_([AB])\.weight", key)
        if not found or found[2] in pairs.setdefault(found[1], {}):
            raise ValueError(f"Unexpected adapter tensor {key}")
        pairs[found[1]][found[2]] = value
    if not any(float(p["B"].abs().max()) for p in pairs.values()):
        raise ValueError("The adapter is empty")
    for name, pair in pairs.items():
        weight = backbone.get_submodule(name).weight
        a, b = (pair[k].to(weight.device).double() for k in "AB")
        if a.shape[0] != plan["r"]:
            raise ValueError(f"Unexpected rank of {name}")
        weight.copy_(weight.double() + b @ a * (plan["lora_alpha"] / plan["r"]))
    return backbone


def _kev(folder, parent, device, dtype):
    backbone = fold_adapter(load_backbone(parent, device=device, dtype=dtype), folder)
    head = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    if head.get("option_isolation") or head.get("special_embeddings"):
        raise ValueError("Unexpected Kev layout")
    return backbone, head["head"], float(head.get("temperature", 1.0))


def _nox(folder, parent, device, dtype):
    from safetensors.torch import load_file

    record = json.loads((folder / "temperature.json").read_text(encoding="utf-8"))
    values = record.get("temperatures")
    values = set(values.values()) if isinstance(values, dict) else {record["temperature"]}
    if len(values) != 1:
        raise ValueError("Nox publishes one temperature for every question type")
    backbone = load_backbone(folder / "backbone", device=device, dtype=dtype)
    head = load_file(folder / "decision_head.safetensors")
    return backbone, head, float(values.pop())


def _nimble(folder, parent, device, dtype):
    backbone = fold_adapter(load_backbone(parent, device=device, dtype=dtype), folder)
    return backbone, None, None


def _strands(folder, parent, device, dtype):
    from safetensors.torch import load_file

    meta = json.loads((folder / "strands_decider_config.json").read_text(encoding="utf-8"))
    backbone = fold_adapter(load_backbone(parent, device=device, dtype=dtype), folder / "lora")
    return backbone, load_file(folder / "head.safetensors"), dict(meta["temperature_by_kind"])


def _strands_chat(folder, parent, device, dtype):
    meta = json.loads((folder / "decision_config.json").read_text(encoding="utf-8"))
    if meta["attention_mode"] != "prefix_bidir" or meta["prompt"] != "strands-chat":
        raise ValueError("Unexpected Strands contract")
    if meta.get("final_logit_softcapping") != cohort.models()["gemma"]["softcap"]:
        raise ValueError("Strands-E4B softcap differs from its pinned setting")
    return load_backbone(folder, device=device, dtype=dtype), None, float(meta["temperature"])


#: How each layout's publisher packs weights. Other layouts ship one plain text model.
LOADERS = {
    "kev": _kev,
    "nox": _nox,
    "nimble": _nimble,
    "strands": _strands,
    "strands_chat": _strands_chat,
}


def output_matrix(folder: Path, tokens=None):
    """(token id -> row, matrix) of an answer matrix stored apart from the input embeddings.

    Strands' Gemma model ships its own trained rows. Qwen's 9B models do not tie their LM head to
    the embeddings. None means the embeddings are the output matrix.
    """
    from safetensors import safe_open

    if (folder / "readout.safetensors").is_file():
        meta = json.loads((folder / "decision_config.json").read_text(encoding="utf-8"))
        with safe_open(folder / "readout.safetensors", "pt") as file:
            return {t: i for i, t in enumerate(meta["token_ids"])}, file.get_tensor("weight")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    tied = config.get(
        "tie_word_embeddings", config.get("text_config", {}).get("tie_word_embeddings")
    )
    if tied:
        return None
    for shard in sorted(folder.glob("*.safetensors")):
        with safe_open(shard, "pt") as file:
            if "lm_head.weight" in file.keys():  # noqa: SIM118
                part = file.get_slice("lm_head.weight")
                rows = torch.stack([part[t : t + 1][0] for t in tokens])
                return {t: i for i, t in enumerate(tokens)}, rows
    raise ValueError(f"{folder.name} neither ties nor stores its output matrix")


def load(name, snapshots: Path, *, device="cuda", dtype=torch.bfloat16, twin=False):
    """Load one pinned model (or its untuned twin) from prepared local snapshots."""
    from transformers import AutoTokenizer

    spec = cohort.models()[name]
    folder, parent = snapshots / name, snapshots / f"parent-{spec['parent']}"
    tokenizer = AutoTokenizer.from_pretrained(
        cohort.tokenizer_folder(name, snapshots), local_files_only=True
    )
    head = None
    if twin:
        backbone, temperature = load_backbone(parent, device=device, dtype=dtype), 1.0
    elif spec["layout"] in LOADERS:
        backbone, head, temperature = LOADERS[spec["layout"]](folder, parent, device, dtype)
        temperature = spec["temperature"] if temperature is None else temperature
    else:
        # Rev stores BF16 matrices beside FP32 norms. Keep each stored precision.
        backbone = load_backbone(folder, device=device, dtype=dtype, uniform=name != "rev")
        temperature = spec["temperature"]
    expected = cohort.config()["parents"][spec["parent"]]
    shape = backbone.config.num_hidden_layers, backbone.config.hidden_size
    if shape != (expected["layers"], expected["width"]):
        raise ValueError(f"{name} differs from its declared architecture")
    answers = None
    if not cohort.uses_option_states(spec["readout"]):
        source = parent if twin or spec["weights"] == "adapter" else folder
        answers = output_matrix(source, cohort.answer_tokens(name, tokenizer))
        answers = answers and (answers[0], answers[1].to(device))
    elif head is None and not twin:
        raise ValueError(f"{name} has no trained head")
    readout = cohort.build_readout(
        spec["readout"],
        shape[1],
        _head_size(head),
        norm=head is not None and "norm.weight" in head,
        softcap=spec.get("softcap"),
    )
    if head is not None:
        readout.load_state_dict(head, strict=True)
    readout = readout.to(device).float().eval().requires_grad_(False)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    return DecisionModel(
        name, backbone, readout, tokenizer, temperature, twin, pad, answers=answers
    )


def _head_size(head) -> int:
    """Inner width of a pointer or candidate head."""
    if head is None:
        return 256
    return next(head[k] for k in ("q.weight", "query.weight") if k in head).shape[0]


def probabilities(logits, temperature=1.0):
    z = torch.as_tensor(np.asarray(logits), dtype=torch.float64) / temperature
    return functional.softmax(z, dim=-1).numpy()
