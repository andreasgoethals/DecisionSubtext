"""Real loaders on tiny checkpoints saved the way the publishers save theirs."""

import copy
import json

import numpy as np
import pytest
import torch
import toy
from safetensors.torch import save_file

from decisionsubtext import cohort, decoder, gates, publishers


@pytest.fixture
def small(monkeypatch):
    """Parents declared at the size of the tiny checkpoints."""
    body = copy.deepcopy(cohort.config())
    for parent in body["parents"].values():
        parent.update(layers=4, width=32)
    monkeypatch.setattr(cohort, "config", lambda: body)


def save_parent(name, folder, *, tied=True):
    """A stock checkpoint of the untuned parent, with every tensor that Transformers writes."""
    from transformers import (
        Gemma4Config,
        Gemma4ForConditionalGeneration,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3ForCausalLM,
    )

    torch.manual_seed(0)
    parent = cohort.models()[name]["parent"]
    text = toy.backbone(name).config
    if parent == "gemma":
        config = Gemma4Config(text_config=text.to_dict(), vision_config=None, audio_config=None)
        model = Gemma4ForConditionalGeneration(config)
    elif parent == "qwen3":
        model = Qwen3ForCausalLM(text)
    else:
        vision = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2)
        config = Qwen3_5Config(
            text_config=text.to_dict() | {"tie_word_embeddings": tied},
            vision_config=vision | {"out_hidden_size": 32},
            tie_word_embeddings=tied,
        )
        model = Qwen3_5ForConditionalGeneration(config)
        if not tied:
            model.lm_head.weight = torch.nn.Parameter(torch.randn_like(model.lm_head.weight))
    model.to(torch.bfloat16).save_pretrained(folder)
    toy.tokenizer().save_pretrained(folder)
    return folder


def save_adapter(parent, folder):
    """A LoRA adapter written by PEFT itself, and the final states it gives."""
    from peft import LoraConfig, get_peft_model

    body = decoder.load_backbone(parent, device="cpu", dtype=torch.float32)
    names = ("q_proj", "o_proj", "down_proj", "in_proj_qkv", "out_proj")
    here = [n for n in names if any(k.endswith(n) for k, _ in body.named_modules())]
    wrapped = get_peft_model(body, LoraConfig(r=4, lora_alpha=8, target_modules=here))
    for key, value in wrapped.named_parameters():
        if "lora_B" in key:
            torch.nn.init.normal_(value, std=0.05)
    wrapped.save_pretrained(folder)
    with torch.no_grad():
        return wrapped.eval()(input_ids=IDS, use_cache=False).last_hidden_state


IDS = torch.arange(20, 60)[None]


def snapshot(name, root, **options):
    """`root/<name>` and `root/parent-*` as `prepared` leaves them. Returns PEFT's own states."""
    spec = cohort.models()[name]
    folder, parent = root / name, root / f"parent-{spec['parent']}"
    save_parent(name, parent, **options)
    if name == "gemma":
        save_parent(name, folder)
        ids = list(cohort._symbols(toy.tokenizer(), cohort.LETTERS))
        save_file({"weight": torch.randn(len(ids), 32)}, folder / "readout.safetensors")
        meta = dict(
            attention_mode="prefix_bidir",
            prompt="strands-chat",
            temperature=1.4,
            final_logit_softcapping=30.0,
        )
        (folder / "decision_config.json").write_text(json.dumps(meta | {"token_ids": ids}))
        return None
    if name == "strands":
        states = save_adapter(parent, folder / "lora")
        toy.tokenizer().save_pretrained(folder)
        head = cohort.build_readout("pointer", 32, 16, norm=True).state_dict()
        save_file({k: v.contiguous() for k, v in head.items()}, folder / "head.safetensors")
        scale = {"noul": 1.1, "choice": 0.9, "score": 1.8}
        body = {"base_model": "x/y", "pointer_dim": 16, "temperature_by_kind": scale}
        (folder / "strands_decider_config.json").write_text(json.dumps(body))
        return states
    states = save_adapter(parent, folder)
    if name == "nimble":
        toy.tokenizer().save_pretrained(folder)
        assert cohort.tokenizer_folder(name, root) == folder
    if spec["layout"] == "kev":
        torch.save(
            {"base": "x", "head": cohort.build_readout("pointer", 32, 256).state_dict(),
             "lora": 4, "head_dim": 256}, folder / "head.pt",
        )  # fmt: skip
    return states


@pytest.mark.parametrize("name", ["kev", "kev8", "strands", "nimble", "gemma"])
def test_released_files_load_strictly_and_exactly(name, small, monkeypatch, tmp_path):
    # The toy vocabulary has no two-letter codes.
    monkeypatch.setattr(cohort, "STRANDS_CODES", tuple(cohort.LETTERS))
    states = snapshot(name, tmp_path, **({"tied": False} if name == "nimble" else {}))
    model = decoder.load(name, tmp_path, device="cpu", dtype=torch.float32)
    if states is not None:
        with torch.no_grad():
            ours = model.backbone(input_ids=IDS, use_cache=False).last_hidden_state
        torch.testing.assert_close(ours, states, atol=1e-4, rtol=1e-4)
    for request in toy.requests():
        encoded = model.encode(request)
        z = decoder.read(model, [encoded], [])["logits"][0]
        assert np.isfinite(z).all() and np.ptp(z) > 0
    assert set(map(type, [model.scale(k) for k in cohort.KINDS])) == {float}
    if name == "nimble":
        assert model.answers is not None  # its LM head differs from the embeddings
    # The untuned parent equals the stock library, through the gate's own comparison.
    twin = decoder.load(name, tmp_path, device="cpu", twin=True)  # BF16 on both sides
    parent = lambda n, ids: publishers.stock_states(n, tmp_path, ids, device="cpu")  # noqa: E731
    assert gates.parent_gap(twin, toy.requests(), parent) < 1e-3


@pytest.mark.parametrize("name", ["kev", "kev8", "strands"])
def test_loaded_models_match_the_publishers_loader(name, small, tmp_path):
    if not (publishers.LIBRARY / "StrandsDecider.txt").is_file():
        pytest.skip("Needs the dm-library submodule")
    snapshot(name, tmp_path)
    theirs = publishers.reference(name, tmp_path, toy.requests(), device="cpu")
    model = decoder.load(name, tmp_path, device="cpu", dtype=torch.float32)
    ours = gates._native(model, toy.requests())[1]
    assert gates._gaps(ours, theirs).max() < 0.01


def test_rev_mixed_precision_and_residual_cache():
    model = toy.model("rev")
    cache = decoder.Below([model.encode(toy.requests()[0])])
    full = cache.gib(model)
    with decoder._autocast(model):
        assert not torch.is_autocast_enabled("cpu")
    model.backbone.layers[0].mlp.up_proj.bfloat16()
    assert model.backbone.get_input_embeddings().weight.dtype == torch.float32
    with decoder._autocast(model):
        assert torch.is_autocast_enabled("cpu")
    assert cache.gib(model) == full
    model.backbone.bfloat16()
    assert cache.gib(model) == full / 2


def test_read_releases_previous_batch(monkeypatch):
    import weakref

    model = toy.model("rev")
    item = model.encode(toy.requests()[0])
    previous, real = [], decoder.forward

    def watched(*args, **kw):
        assert all(t() is None for t in previous)
        last, states = real(*args, **kw)
        previous.extend(weakref.ref(t) for t in (last, *states.values()))
        return last, states

    monkeypatch.setattr(decoder, "forward", watched)
    decoder.read(model, [item] * 2, [0, 2, 4], budget=1)
    assert len(previous) == 8


def test_wide_states_fall_back_to_full_precision(monkeypatch):
    model = toy.model("kev")
    encoded = [model.encode(r) for r in toy.requests()[3:4]]
    model.backbone = model.backbone.to(torch.bfloat16)
    assert decoder.read(model, encoded, [0, 4])["option_states"].dtype == np.float16
    real = decoder.forward

    def wide(*args, **kw):
        last, store = real(*args, **kw)
        return last, {d: v * 1e8 for d, v in store.items()}

    monkeypatch.setattr(decoder, "forward", wide)
    out = decoder.read(model, encoded, [0, 4])["option_states"]
    assert out.dtype == np.float32 and np.isfinite(out).all()
