"""Tiny random models of the three families and a small tokenizer, so model code runs on a CPU without downloads."""

import functools
import json
import re
import sys
import types
from pathlib import Path

import torch

from decisionsubtext import cohort, controlled, decoder

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "dm-library/repositories"
SPECIAL = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    *cohort.KEV_TOKENS,
    *cohort.GEMMA_TOKENS,
    "<think>",
    "</think>",
    cohort.PLACEHOLDER,
]


@functools.lru_cache(maxsize=1)
def tokenizer():
    """Byte-level BPE with Qwen's special tokens, trained on text made here."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    text = [cohort.INTERN_SYSTEM, cohort.H2O_SYSTEM, cohort.REV_SYSTEM, "Yes", "No"] * 20
    text += [cohort.NIMBLE_SYSTEM, *cohort.STRANDS_ASK.values()] * 20
    for pair in controlled.make_pairs(40, 3):
        text += [pair.clean.state, pair.clean.instructions]
    # Names and values become whole tokens, as they do for Qwen, so patched prompts align.
    words = [*controlled.NAMES, *controlled.COLOURS, *controlled.CITIES]
    text += [f" {w} {w}" for w in words] * 50 + words * 50
    trainer = trainers.BpeTrainer(
        vocab_size=1500,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(text, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<|endoftext|>")


def text_config(layers=4, width=32):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=len(tokenizer()) + 8,
        hidden_size=width,
        intermediate_size=48,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        layer_types=[("linear_attention", "full_attention")[i % 4 == 3] for i in range(layers)],
        attn_implementation="sdpa",
    )


def qwen3(layers, width):
    """Attention in every layer."""
    from transformers import Qwen3Config, Qwen3Model

    return Qwen3Model(
        Qwen3Config(
            vocab_size=len(tokenizer()) + 8,
            hidden_size=width,
            intermediate_size=48,
            num_hidden_layers=layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attn_implementation="sdpa",
        )
    )


def gemma4(layers, width):
    """Per-layer token inputs, a sliding window and a last layer that reuses keys and values."""
    from transformers import Gemma4TextConfig, Gemma4TextModel

    return Gemma4TextModel(
        Gemma4TextConfig(
            vocab_size=len(tokenizer()) + 8,
            vocab_size_per_layer_input=len(tokenizer()) + 8,
            hidden_size=width,
            hidden_size_per_layer_input=8,
            intermediate_size=48,
            num_hidden_layers=layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            global_head_dim=8,
            sliding_window=16,
            layer_types=["sliding_attention", *["full_attention"] * (layers - 1)],
            num_kv_shared_layers=1,
            attn_implementation="sdpa",
        )
    )


def backbone(name, layers=4, width=32):
    from transformers import Qwen3_5TextModel

    parent = cohort.models()[name]["parent"]
    if parent in ("qwen3", "gemma"):
        return {"qwen3": qwen3, "gemma": gemma4}[parent](layers, width)
    return Qwen3_5TextModel(text_config(layers, width))


def model(name, *, layers=4, width=32, seed=0, twin=False, dim=16):
    torch.manual_seed(seed)
    spec, tok = cohort.models()[name], tokenizer()
    body = backbone(name, layers, width).eval().requires_grad_(False)
    norm = spec["layout"] == "strands"
    readout = cohort.build_readout(
        spec["readout"], width, dim, norm=norm, softcap=spec.get("softcap")
    )
    readout = readout.float().eval().requires_grad_(False)
    scale = {"noul": 1.1, "choice": 0.9, "score": 1.8} if norm and not twin else 1.0
    answers = None
    if name == "nimble" or (name == "gemma" and not twin):
        # An answer matrix of its own, apart from the input embeddings.
        ids = cohort._symbols(tok, cohort.LETTERS)
        answers = {t: i for i, t in enumerate(ids)}, torch.randn(len(ids), width)
    return decoder.DecisionModel(name, body, readout, tok, scale, twin, 0, answers=answers)


def requests():
    """Every question type, object and string states, missing descriptions and other scripts."""
    state = {
        "task": {"name": "wine review", "columns": ["a", "b"]},
        "text": {
            "description": "Ripe cherry — très élégant, 13.5% (日本)",
            "province": 'O"Brien\n2',
        },
    }
    return [
        cohort.Request(
            "Plain text state.", "noul", "Is it red?", (("false", None), ("true", None))
        ),
        cohort.Request(state, "noul", "Is it red?", (("false", "Not red."), ("true", "Red."))),
        cohort.Request(
            state,
            "choice",
            "Which variety is it?",
            tuple((f"c{i:03d}", f'"kind {i}" — grape number {i}') for i in range(5)),
        ),
        cohort.Request(state, "choice", "Pick.", (("Merlot", None), ("Syrah", "a spicy red"))),
        cohort.Request(
            state, "score", "How good?", tuple((str(i), f"level {i} of 3") for i in range(4))
        ),
    ]


def publisher(repository, files, package):
    """Import a publisher's own source from the pinned library text. Skips when it is absent."""
    import pytest

    source = LIBRARY / f"{repository}.txt"
    if not source.is_file():
        pytest.skip("Needs the dm-library submodule")
    parts = re.split(
        r"^={20,}\nFILE: (.+)\n={20,}\n", source.read_text(encoding="utf-8"), flags=re.M
    )
    members = {name.strip(): body for name, body in zip(parts[1::2], parts[2::2])}
    root = types.ModuleType(package)
    root.__path__ = []
    sys.modules[package] = root
    out = {}
    for path in files:
        name = Path(path).stem
        full = f"{package}.{name}"
        module = types.ModuleType(full)
        module.__package__, module.__file__ = package, path
        sys.modules[full] = module
        exec(compile(members[path], path, "exec"), module.__dict__)
        setattr(root, name, module)
        out[name] = module
    return out


def criteria(request):
    if request.kind == "score":
        return [text for _, text in request.options]
    if request.kind == "noul" and all(d is None for _, d in request.options):
        return None
    return dict(request.options)


def library_json(repository, name):
    text = (LIBRARY / f"{repository}.txt").read_text(encoding="utf-8")
    start = text.index("{", text.index(f"FILE: {name}\n"))
    return json.JSONDecoder().raw_decode(text[start:])[0]
