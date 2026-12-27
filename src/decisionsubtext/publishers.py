"""Run the publishers' own code on our requests, to check the adapters against it.

Kev's, H2O's and Strands' sources are read from the pinned `dm-library` text. Nox, Intern, Rev and
Nimble ship theirs beside the weights. Nothing here is imported by an experiment: it only produces reference
probabilities for experiment 0 and for the local tests.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch

from decisionsubtext import cohort, paths

LIBRARY = paths.REPO_ROOT / "dm-library/repositories"


def members(repository) -> dict:
    """{path: source} of one repository in the literature library."""
    text = (LIBRARY / f"{repository}.txt").read_text(encoding="utf-8")
    parts = re.split(r"^={20,}\nFILE: (.+)\n={20,}\n", text, flags=re.M)
    return {name.strip(): body for name, body in zip(parts[1::2], parts[2::2])}


def _package(name, sources):
    """Import `sources` {module: code} as submodules of a private package."""
    root = types.ModuleType(name)
    root.__path__ = []
    sys.modules[name] = root
    out = {}
    for module, code in sources.items():
        full = f"{name}.{module}"
        loaded = types.ModuleType(full)
        loaded.__package__, loaded.__file__ = name, f"{module}.py"
        sys.modules[full] = loaded
        exec(compile(code, f"{name}/{module}.py", "exec"), loaded.__dict__)
        setattr(root, module, loaded)
        out[module] = loaded
    return out


def from_library(repository, files, package):
    sources = members(repository)
    return _package(package, {Path(f).stem: sources[f] for f in files})


class _Library(importlib.abc.MetaPathFinder, importlib.abc.InspectLoader):
    """Import a publisher's whole package from the library text, relative imports included."""

    def __init__(self, package, sources):
        self.package, self.sources = package, sources

    def _path(self, name):
        inner = name.replace(self.package, "", 1).strip(".").replace(".", "/")
        folder = f"{inner}/__init__.py".lstrip("/")
        return folder if folder in self.sources else f"{inner}.py"

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] != self.package or self._path(name) not in self.sources:
            return None
        return importlib.util.spec_from_loader(name, self)

    def is_package(self, name):
        return self._path(name).endswith("__init__.py")

    def get_source(self, name):
        return self.sources[self._path(name)]


def strands():
    """Strands' package under a private name. Its version covers both published recipes."""
    name, prefix = "publisher_strands", "src/strands_decider/"
    if not any(isinstance(f, _Library) and f.package == name for f in sys.meta_path):
        found = members("StrandsDecider")
        sources = {k.removeprefix(prefix): v for k, v in found.items() if k.startswith(prefix)}
        # The package file only re-exports names and would load every serving engine.
        sources["__init__.py"] = ""
        sys.meta_path.insert(0, _Library(name, sources))
    return lambda module: importlib.import_module(f"{name}.{module}")


def h2o_shim():
    """H2O's serving module. It imports its neighbours by bare name."""
    names = ["selector_v2.py", "calhead_head.py", "state_cut.py", "reserved_control_escape.py"]
    parts = from_library("H2OLightning", names, "publisher_h2o")
    saved = {k: sys.modules.get(k) for k in parts}
    sys.modules.update(parts)
    try:
        shim = from_library("H2OLightning", ["h2o_lightning_shim.py"], "publisher_h2o_shim")
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key)
            else:
                sys.modules[key] = value
    return shim["h2o_lightning_shim"]


def h2o_prompt(shim, request, settings):
    """The exact text H2O's server sends to its engine for one text request."""
    body = question(request)
    if request.kind == "noul" and "criteria" in body:
        body["criteria"] = dict(reversed(body["criteria"].items()))
    names, descriptions = shim.options_of(body, noul_fallback=True, own_texts=True)
    prompt = settings["prompt"]
    user = shim.user_turn(
        shim.render_state(request.state),
        shim.render_instructions(request.instructions),
        descriptions,
        trim=prompt["trim"],
        ask=prompt["ask"],
    )
    text = shim.QWEN35["system"].format(content=prompt["system_override"].strip())
    text += shim.QWEN35["user"].format(content=user.strip()) + shim.QWEN35["generation"]
    return names, text


def question(request) -> dict:
    """One request in the System One JSON shape that the publishers accept."""
    body = {"type": request.kind, "instructions": request.instructions}
    if request.kind == "score":
        body["criteria"] = [text for _, text in request.options]
    elif request.kind == "choice" or any(d is not None for _, d in request.options):
        body["criteria"] = dict(request.options)
    return body


def _snapshot_module(folder, file, package=None):
    name = f"{package}.{Path(file).stem}" if package else f"publisher_{Path(file).stem}"
    spec = importlib.util.spec_from_file_location(name, folder / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _kev(folder, parent, requests, device):
    """Kev's own loader and model, pointed at the prepared snapshots."""
    files = ["kev/api.py", "kev/model.py", "kev/checkpoint.py"]
    code = from_library("Kev", files, "publisher_kev")
    api, kev, checkpoint = code["api"], code["model"], code["checkpoint"]
    saved = checkpoint.Checkpoint(str(folder))
    saved.meta.base, saved.meta.base_revision = str(parent), None
    tok, model = saved.load(device, checkpoint.LoadOptions(dtype=torch.bfloat16))
    out = []
    for request in requests:
        record, _ = api.to_record(
            api.SystemOneRequest(state=request.state, questions={"q": question(request)})
        )
        enc = kev.encode(tok, record, max_state=65536, max_branch=65536, strict=True)
        with torch.no_grad():
            out.append(model.forward_rows_batch([enc])[0][0].double().softmax(-1).tolist())
    return out


def _nox(folder, parent, requests, device):
    package = "publisher_nox_snapshot"
    root = types.ModuleType(package)
    root.__path__ = [str(folder)]
    sys.modules[package] = root
    api = _snapshot_module(folder, "decision1_system_one.py", package)
    nox = _snapshot_module(folder, "decision1_qwen.py", package)
    runtime = nox.QwenRuntime.load(
        folder,
        json.loads((folder / "config.json").read_text(encoding="utf-8")),
        max_input_tokens=16384,
        choice_null_description="render_key",
        device=torch.device(device),
    )
    default = {"false": nox.NOUL_DEFAULT_FALSE, "true": nox.NOUL_DEFAULT_TRUE}
    rows = []
    for request in requests:
        options = tuple(
            api.Candidate(k, default[k] if request.kind == "noul" and d is None else d)
            for k, d in request.options
        )
        state = api.content_text(request.state)
        rows.append(api.Row("q", request.kind, state, request.instructions, options))
    return runtime.predict(rows)[0]


def _intern(folder, parent, requests, device):
    engine = _snapshot_module(folder, "inference.py").DecisionEngine(folder, device=device)
    out = []
    for request in requests:
        body = {"state": request.state, "questions": {cohort.FIELD: question(request)}}
        out.append(list(engine.predict(body)["answers"][cohort.FIELD]["probabilities"].values()))
    return out


def _rev(folder, parent, requests, device):
    scorer = _snapshot_module(folder, "rev_score.py").RevScorer(folder, device)
    out = []
    for request in requests:
        found = scorer.decide(request.state, question(request))["probabilities"]
        keys = range(len(request.options)) if request.kind == "score" else dict(request.options)
        out.append([found[k] for k in keys])
    return out


def _nimble(folder, parent, requests, device):
    """Nimble's scorer on the prepared snapshots. Its own constructor would ask the Hub."""
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    sys.path.insert(0, str(folder))
    try:
        code = _snapshot_module(folder, "inference.py")
    finally:
        sys.path.remove(str(folder))
    scorer = object.__new__(code.ParallelScorer)
    scorer.temperature = code.DEFAULT_TEMPERATURE
    scorer.contract = json.loads((folder / "schema_config.json").read_text(encoding="utf-8"))
    scorer.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    code.validate_serving_config(folder, scorer.tokenizer)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        parent, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    scorer.model = PeftModel.from_pretrained(base.to(device), folder).eval()
    scorer.collator = code.CandidateCollator(scorer.tokenizer.pad_token_id)
    out = []
    for request in requests:
        state = request.state
        if not isinstance(state, str):
            state = json.dumps(state, ensure_ascii=False, allow_nan=False)
        found = scorer.score(state, {cohort.FIELD: nimble_field(request)})["fields"][cohort.FIELD]
        out.append([found["probabilities"][key] for key, _ in request.options])
    return out


def nimble_field(request) -> dict:
    """One request as a field of Nimble's schema. DecisionLift also sends every type as `enum`."""
    given = {k: d for k, d in request.options if d is not None}
    return {
        "type": "enum",
        "description": request.instructions,
        "choices": [k for k, _ in request.options],
        **({"choice_descriptions": given} if given else {}),
    }


def strands_prompt(request, tokenizer):
    """(ids, option positions) of Strands' first recipe, from its own renderer."""
    module = strands()
    prompting, schema = module("prompting"), module("schema")
    body = {"state": request.state, "questions": {"q": question(request)}}
    parsed = schema.SystemOneRequest.model_validate(body)
    shown = prompting.render_question(parsed.questions["q"])
    state, asked, offsets = prompting.fit_window(
        tokenizer.backend_tokenizer, prompting.render_state(parsed.state), [shown.text], 65536
    )
    at = prompting.option_token_index(offsets[0], shown.option_spans, 0)
    return [*state, *asked[0]], [len(state) + i for i in at]


def _strands(folder, parent, requests, device):
    modeling = strands()("modeling")
    read = modeling.StrandsDeciderConfig.from_json

    def local(path):
        """The publisher's settings, with the parent read from the prepared snapshot."""
        found = read(path)
        found.base_model, found.base_revision = str(parent), None
        return found

    modeling.StrandsDeciderConfig.from_json = local
    try:
        model = modeling.StrandsDeciderModel.load(str(folder))
    finally:
        modeling.StrandsDeciderConfig.from_json = read
    model = model.to(device).eval()
    out = []
    for request in requests:
        ids, options = strands_prompt(request, model.tokenizer)
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
            inputs = torch.tensor([ids], device=device)
            hidden = model.encode(inputs, torch.ones_like(inputs)).float()
        with torch.no_grad():
            z = model.head(hidden[:, -1], hidden[:, options])[0].double()
        out.append((z / model.config.temperature_by_kind[request.kind]).softmax(-1).tolist())
    return out


def _strands_chat(folder, parent, requests, device):
    """Strands' reference runtime. The publisher's golden vectors come from the same code."""
    module = strands()
    backend, core = module("backends.transformers"), module("core.prompt")
    config = module("core.config").DecisionConfig.load(folder)
    weight = module("core.readout").load_readout(folder)
    tokenizer = module("core.tokenizer").load_tokenizer(folder)
    backend.load_image_processor = lambda *a, **k: None  # text only
    runtime = backend.load_backend(str(folder), device=device, reuse_state=False)
    out = []
    for request in requests:
        body = {"state": request.state, "questions": {"q": question(request)}}
        shown = core.render(module("core.request").Request.model_validate(body), tokenizer)
        one = shown.questions["q"]
        hidden = runtime.forward(list(one.state_ids), [list(one.question_ids)])
        found = module("core.readout").question_probabilities(hidden, config, shown, weight=weight)
        out.append(found["q"].tolist())
    return out


#: Publisher code per prompt layout.
REFERENCES = {
    "kev": _kev,
    "nox": _nox,
    "intern": _intern,
    "rev": _rev,
    "nimble": _nimble,
    "strands": _strands,
    "strands_chat": _strands_chat,
}


def stock_states(name, snapshots, sequences, *, device="cuda"):
    """Last hidden state of the untuned parent from stock Transformers, one prompt at a time."""
    from transformers import AutoModelForCausalLM

    parent = snapshots / f"parent-{cohort.models()[name]['parent']}"
    model = AutoModelForCausalLM.from_pretrained(
        parent, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    text = getattr(model.model, "language_model", model.model)
    out = []
    for ids in sequences:
        with torch.no_grad():
            found = text(input_ids=torch.tensor([ids], device=device), use_cache=False)
        out.append(found.last_hidden_state[0, -1].float().cpu())
    del model
    torch.cuda.empty_cache()
    return out


def reference(name, snapshots, requests, *, device="cuda"):
    """Calibrated probabilities in canonical option order from the publisher's code.

    H2O has no entry. Its engine is a patched vLLM server, so experiment 0 compares its prompt
    tokens with the publisher's renderer and tests its attention mode by behaviour.
    """
    parent = snapshots / f"parent-{cohort.models()[name]['parent']}"
    values = REFERENCES[cohort.models()[name]["layout"]](snapshots / name, parent, requests, device)
    torch.cuda.empty_cache()
    return [np.asarray(v, dtype=float) for v in values]
