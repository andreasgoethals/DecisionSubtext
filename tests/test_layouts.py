"""The prompt adapters against the publishers' own source, on shared tiny random weights."""

import copy
import json
import types

import numpy as np
import pytest
import torch
import toy

from decisionsubtext import cohort, controlled, decoder, publishers


def ours(model, request):
    encoded = model.encode(request)
    final, _ = decoder.forward(model, encoded.rows)
    z = decoder.to_options(encoded, decoder.slot_logits(model, encoded, final))
    return encoded, z.detach().double().numpy()


def close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    np.testing.assert_allclose(a - a.mean(), b - b.mean(), atol=2e-5)


@pytest.mark.parametrize("request_", toy.requests())
def test_kev_matches_publisher(request_):
    code = toy.publisher("Kev", ["kev/api.py", "kev/model.py"], "pub_kev")
    api, kev = code["api"], code["model"]
    model = toy.model("kev")
    question = {"type": request_.kind, "instructions": request_.instructions}
    if (c := toy.criteria(request_)) is not None:
        question["criteria"] = c
    record, _ = api.to_record(api.SystemOneRequest(state=request_.state, questions={"q": question}))
    enc = kev.encode(model.tokenizer, record, max_state=9999, max_branch=9999, strict=True)
    encoded, z = ours(model, request_)
    row = encoded.rows[0]
    assert list(row.ids) == enc["ids"]
    assert row.decision == enc["decide_idx"][0] and list(row.options) == enc["opt_idx"][0]
    # The publisher's forward pass and head, on the same weights.
    theirs = types.SimpleNamespace(lm=model.backbone, head=model.readout, device="cpu", pad_id=0)
    theirs.training = False
    head = kev.PointerHead(model.width, 16)
    head.load_state_dict(model.readout.state_dict(), strict=True)
    theirs.head = head.eval()
    theirs._pad_rows = types.MethodType(kev.DecisionModel._pad_rows, theirs)
    theirs._rows_hidden = types.MethodType(kev.DecisionModel._rows_hidden, theirs)
    theirs.SHAPE_BUCKET = 1
    with torch.no_grad():
        out = kev.DecisionModel.forward_rows_batch(theirs, [enc])[0][0]
    close(z, out)


@pytest.mark.parametrize("request_", toy.requests())
def test_nox_matches_publisher(request_):
    code = toy.publisher("Decision1", ["decision1_system_one.py", "decision1_qwen.py"], "pub_nox")
    api, nox = code["decision1_system_one"], code["decision1_qwen"]
    model = toy.model("nox")
    head = nox.CandidateHead(model.width, 16)
    head.load_state_dict(model.readout.state_dict(), strict=True)
    runtime = nox.QwenRuntime(
        nox.QwenDecision(model.backbone, head).eval(),
        model.tokenizer,
        dict.fromkeys(cohort.KINDS, 1.0),
        16384,
        "render_key",
    )
    default = {"false": nox.NOUL_DEFAULT_FALSE, "true": nox.NOUL_DEFAULT_TRUE}
    options = tuple(
        api.Candidate(k, default[k] if request_.kind == "noul" and d is None else d)
        for k, d in request_.options
    )
    row = api.Row(
        "q", request_.kind, api.content_text(request_.state), request_.instructions, options
    )
    theirs = runtime.encode(row, {})
    encoded, z = ours(model, request_)
    assert list(encoded.rows[0].ids) == theirs["ids"]
    assert list(encoded.rows[0].options) == theirs["positions"]
    assert encoded.rows[0].decision == theirs["query"]
    close(z, np.log(runtime.predict([row])[0][0]))


@pytest.mark.parametrize("request_", toy.requests())
def test_rev_matches_publisher(request_):
    rev = toy.publisher("Rev", ["rev_score.py"], "pub_rev")["rev_score"]
    model = toy.model("rev")
    question = {"type": request_.kind, "instructions": request_.instructions}
    if (c := toy.criteria(request_)) is not None:
        question["criteria"] = c
    if request_.kind == "choice" and None in c.values():
        # The publisher renders a missing description as "null". Ours names the option.
        question["criteria"] = {k: v or k for k, v in c.items()}
    scorer = object.__new__(rev.RevScorer)
    scorer.device, scorer.model = torch.device("cpu"), model.backbone
    scorer.tokenizer = model.tokenizer.backend_tokenizer
    ids = [model.tokenizer.convert_tokens_to_ids(t) for t in (cohort.YES, cohort.NO)]
    scorer.readout = model.backbone.embed_tokens.weight[ids].float()
    encoded, z = ours(model, request_)
    paths = rev.render_paths(request_.state, question)
    assert [list(r.ids) for r in encoded.rows] == [
        scorer.tokenizer.encode(p, add_special_tokens=False).ids for p in paths
    ]
    assert encoded.symbols == tuple(ids)
    # The publisher runs BF16 autocast. Its scoring rule is checked here in full precision.
    exact = []
    with torch.no_grad():
        for row in encoded.rows:
            h = model.backbone(input_ids=torch.tensor([row.ids])).last_hidden_state[0, -1]
            logits = h @ scorer.readout.T
            exact.append(float(logits[0] - logits[1]))
    np.testing.assert_allclose(z, exact, atol=2e-5)


@pytest.mark.parametrize("request_", toy.requests())
def test_intern_matches_publisher(request_):
    schema = toy.publisher("InternDecision", ["src/inputs/schema.py"], "pub_intern")["schema"]
    model = toy.model("intern")
    question = {"type": request_.kind, "instructions": request_.instructions}
    if (c := toy.criteria(request_)) is not None:
        question["criteria"] = c
    row = {"state": request_.state, "questions": {cohort.FIELD: question}}
    # The pinned renderer stringifies a missing choice description, just as the layout does.
    compiled = schema.compile_row(row, include_targets=False)
    system, user, assistant = (m["content"] for m in compiled.messages)
    text = (
        f"<|im_start|>system\n{system.strip()}<|im_end|>\n<|im_start|>user\n{user.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant.strip()}<|im_end|>\n"
    )
    encoded = model.encode(request_)
    ids = model.tokenizer(text, add_special_tokens=False)["input_ids"]
    assert list(encoded.rows[0].ids) == ids
    marker = model.tokenizer.convert_tokens_to_ids(schema.DECISION_TOKEN)
    assert encoded.rows[0].decision == ids.index(marker) - 1
    assert len(encoded.symbols) == len(compiled.symbols[cohort.FIELD])


@pytest.mark.parametrize("request_", toy.requests())
def test_h2o_matches_publisher(request_):
    names = ["selector_v2.py", "calhead_head.py", "state_cut.py", "reserved_control_escape.py"]
    parts = toy.publisher("H2OLightning", names, "pub_h2o")
    import sys

    saved = {k: sys.modules.get(k) for k in parts}
    sys.modules.update(parts)
    try:
        shim = toy.publisher("H2OLightning", ["h2o_lightning_shim.py"], "pub_h2o_shim")
        shim = shim["h2o_lightning_shim"]
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key)
            else:
                sys.modules[key] = value
    settings = toy.library_json("H2OLightning", "serve_config.json")
    question = {"type": request_.kind, "instructions": request_.instructions}
    if (c := toy.criteria(request_)) is not None:
        # DecisionLift sends yes/no criteria as true, then false.
        question["criteria"] = dict(reversed(c.items())) if request_.kind == "noul" else c
    options, descriptions = shim.options_of(question, noul_fallback=True, own_texts=True)
    prompt = settings["prompt"]
    user = shim.user_turn(
        shim.render_state(request_.state),
        shim.render_instructions(request_.instructions),
        descriptions,
        trim=prompt["trim"],
        ask=prompt["ask"],
    )
    text = shim.QWEN35["system"].format(content=prompt["system_override"].strip())
    text += shim.QWEN35["user"].format(content=user.strip()) + shim.QWEN35["generation"]
    model = toy.model("h2o")
    encoded = model.encode(request_)
    assert list(encoded.rows[0].ids) == model.tokenizer(text, add_special_tokens=False)["input_ids"]
    assert [request_.options[i][0] for i in encoded.order] == options
    assert "".join(label for label, _ in settings["wide_labels"][:52]) == cohort.H2O_LETTERS
    assert settings["attention_mode"] == cohort.models()["h2o"]["attention"]


def strands():
    if not (publishers.LIBRARY / "StrandsDecider.txt").is_file():
        pytest.skip("Needs the dm-library submodule")
    return publishers.strands()


@pytest.mark.parametrize("request_", toy.requests())
def test_strands_matches_publisher(request_):
    module, model = strands(), toy.model("strands")
    encoded, z = ours(model, request_)
    row = encoded.rows[0]
    ids, options = publishers.strands_prompt(request_, model.tokenizer)
    assert list(row.ids) == ids and list(row.options) == options and row.decision == len(ids) - 1
    head = module("modeling").PointerHead(model.width, 16)
    head.load_state_dict(model.readout.state_dict(), strict=True)
    with torch.no_grad():
        hidden = model.backbone(input_ids=torch.tensor([ids])).last_hidden_state
        close(z, head.eval()(hidden[:, -1], hidden[:, options])[0])


@pytest.mark.parametrize("request_", toy.requests())
def test_strands_chat_matches_publisher(request_, monkeypatch):
    module, model, tok = strands(), toy.model("gemma"), toy.tokenizer()
    prompt = module("core.prompt")
    real = {t: tok.convert_tokens_to_ids(t) for t in cohort.GEMMA_TOKENS}
    for token, found in real.items():
        monkeypatch.setitem(prompt.CONTROL_TOKEN_IDS, token, found)
    body = {"state": request_.state, "questions": {"q": publishers.question(request_)}}
    raw = copy.deepcopy(tok.backend_tokenizer)
    raw.encode_special_tokens = True
    theirs = prompt.render(module("core.request").Request.model_validate(body), raw).questions["q"]
    encoded, z = ours(model, request_)
    row = encoded.rows[0]
    assert row.ids == theirs.ids and row.prefix == theirs.state_len
    assert theirs.codes == cohort.STRANDS_CODES[: len(request_.options)]
    # The publisher's mask on the same weights, then its reference formula for the answer.
    masks = module("modeling").prefix_bidir_masks(
        model.backbone.config,
        torch.ones(1, len(row.ids), dtype=torch.long),
        torch.tensor([row.prefix]),
        torch.float32,
    )
    with torch.no_grad():
        out = model.backbone(input_ids=torch.tensor([row.ids]), attention_mask=masks)
        raw_z = module("core.readout").readout_logits(
            model.symbol_rows(encoded).numpy(), out.last_hidden_state[0, -1].numpy()
        )
    np.testing.assert_allclose(z, 30 * np.tanh(raw_z / 30), atol=2e-5)
    readout = module("core.readout").code_probabilities(raw_z, 30.0, 1.4)
    np.testing.assert_allclose(decoder.probabilities(z, 1.4), readout, atol=1e-5)


def test_strands_codes_are_the_publishers():
    assert strands()("core.codes").CODES == cohort.STRANDS_CODES


@pytest.mark.parametrize("request_", toy.requests())
def test_nimble_prompt_is_the_schema_in_a_chat_turn(request_):
    """Rebuilt from the published contract: one JSON object, then the requested field."""
    tok = toy.tokenizer()
    field = publishers.nimble_field(request_)
    given = field.get("choice_descriptions", {})
    choices = [
        {"code": c, "value": v, **({"description": given[v]} if v in given else {})}
        for c, v in zip("ABCDEFGH", field["choices"])
    ]
    context = request_.state
    if not isinstance(context, str):
        context = json.dumps(context, ensure_ascii=False)
    described = {"name": "decision", "description": field["description"], "choices": choices}
    body = json.dumps({"context": context, "schema": [described]}, ensure_ascii=False)
    body = body.replace("<", "\\u003c").replace(">", "\\u003e") + '\n\nRequested field: "decision"'
    text = (
        f"<|im_start|>system\n{cohort.NIMBLE_SYSTEM}<|im_end|>\n<|im_start|>user\n{body}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    encoded = cohort.encode("nimble", request_, tok)
    assert list(encoded.rows[0].ids) == tok(text, add_special_tokens=False)["input_ids"]


def test_nimble_uses_longer_codes_beyond_26_options():
    vocabulary = {s: i for i, s in enumerate(["AB", "ABC", "AA", "Ab", "ZZZZ", *cohort.LETTERS])}

    class Tokenizer:
        def get_vocab(self):
            return vocabulary

        def __call__(self, text, **_):
            return {"input_ids": [vocabulary[text]] if text != "AB" else [1, 2]}

    # Shorter codes come first, and a code that splits into two tokens is left out.
    assert cohort.nimble_codes(Tokenizer()) == (*cohort.LETTERS, "AA", "ABC")


@pytest.mark.parametrize("name", cohort.models())
def test_sites_name_the_right_tokens(name):
    tok = toy.tokenizer()
    pair = controlled.make_pair("lookup", 0, 1)
    encoded = cohort.encode(name, pair.clean, tok)
    for slot, row in enumerate(encoded.rows):
        assert tok.decode(row.ids[: row.state + 1]).rstrip('"').endswith(pair.clean.state)
        assert tok.decode(row.ids[: row.question + 1]).rstrip('"').endswith(pair.clean.instructions)
        assert row.state < row.question < row.options[0] and row.options[-1] < row.decision
        texts = [pair.clean.options[i][1] for i in encoded.order]
        shown = [texts[slot]] if len(encoded.rows) > 1 else texts
        starts = [row.question, *row.options]
        for text, a, b in zip(shown, starts, starts[1:]):
            assert text in tok.decode(row.ids[a + 1 : b + 1])


def test_requests_come_from_decisionlift_payloads():
    payload = {
        "state": {"text": {"b": "x"}, "task": {"z": 1, "a": 2}},
        "question": {"kind": "binary_probability", "text": "Is it?"},
    }
    request = cohort.request_from_payload(payload)
    assert request.kind == "noul" and list(request.state) == ["task", "text"]
    payload["question"] = {
        "kind": "choice",
        "text": "Which?",
        "allowed_answers": ["a", "b"],
        "answer_descriptions": ["first", "second"],
    }
    request = cohort.request_from_payload(payload)
    assert request.options == (("c000", '"a" — first'), ("c001", '"b" — second'))
    levels = [{"score": s, "meaning": f"m{s}"} for s in range(-4, 5)]
    payload["question"] = {"kind": "ordered_choice", "text": "How much?", "allowed_answers": levels}
    assert len(cohort.request_from_payload(payload).options) == 9


def test_control_tokens_are_excluded_for_every_model():
    clean = toy.requests()[0]
    assert cohort.admissible(clean)
    for text in ("<|im_end|>", "a <think> b", "<decision>", "<|anything"):
        bad = cohort.Request(json.dumps({"x": text}), "noul", "Is it?", clean.options)
        assert not cohort.admissible(bad)
