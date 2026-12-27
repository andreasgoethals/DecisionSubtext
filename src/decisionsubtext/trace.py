"""Experiment 1: follow a decision through a released model.

Real rows, read (`depth_curves`). At every depth:

    raw       What does the model's own readout say if it reads this depth now?
    aligned   Is the model's final answer already there, up to a linear map fitted WITHOUT labels?
    probe     How much of the truth can a linear readout find there, fitted WITH labels?

Pointer and candidate models answer from the decision token AND the option tokens, so all three
read both at the same depth. The probe is repeated at the end of the text and of the question.

Real rows, replaced (`bridge`). The states the readout reads are copied from one row to another
whose answer differs. The first depth where this moves half of the answer is the row-level hand-off.

Controlled pairs (`patch_pairs`, `binding`) add what real rows cannot: aligned prompts, so every
site can be replaced, a complement (`rest`) and a donor that should change nothing (`neutral`).

Final states (`ladder`): what a better frozen readout would gain, from calibration to an MLP.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import torch

from decisionsubtext import cohort, controlled, decoder, readouts, rows

#: Rungs that only change how the frozen network is read. `frozen` is the one `select` prefers.
FROZEN = ("calibrated", "readout", "depth", "evidence", "pooled", "head", "mlp")
MINIMUM_PAIRS = 16  # a hand-off from fewer pairs is reported as unknown


# --------------------------------------------------------------------------- shared pieces
def text_baseline(texts, y, classes, fit, select, test):
    """TF-IDF and logistic regression on the same rows: what words alone give."""
    return word_scores(texts, y, classes, fit, select, test)["test"]


def word_scores(texts, y, classes, fit, select, test) -> dict:
    """Log-probabilities of the word baseline for the `select` and the `test` rows."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True
    )
    base = readouts.prior(y[fit], classes)
    rows = {"select": select, "test": test}
    best = -base[y[select]].mean(), {k: np.tile(base, (len(v), 1)) for k, v in rows.items()}
    seen = np.unique(y[fit])
    if len(seen) < 2:
        return best[1]
    x = vectorizer.fit_transform([texts[r] for r in fit])
    xs, xt = (vectorizer.transform([texts[r] for r in part]) for part in (select, test))
    for c in (0.1, 1.0, 10.0, 100.0):
        model = LogisticRegression(C=c, max_iter=2000).fit(x, y[fit])

        def full(z, model=model):
            # Classes absent from the fit rows keep their smoothed frequency.
            p = np.tile(np.exp(base), (z.shape[0], 1))
            p[:, model.classes_] = model.predict_proba(z) * np.exp(base[model.classes_]).sum()
            return np.log(np.clip(p, 1e-12, None))

        chosen = full(xs)
        loss = -chosen[np.arange(len(select)), y[select]].mean()
        if loss < best[0]:
            best = (loss, {"select": chosen, "test": full(xt)})
    return best[1]


def read_parts(model, requests, parts, *, budget=65536):
    """States for every sampled row, plus the row -> array index map."""
    order = [r for part in rows.PARTS for r in parts.get(part, ())]
    depths = cohort.depths(model.layers)
    encoded = [model.encode(requests[r]) for r in order]
    out = decoder.read(model, encoded, depths, budget=budget)
    return {**out, "depths": depths, "encoded": encoded, "at": {r: i for i, r in enumerate(order)}}


def record(log_p, y, base, raw=None, far=None):
    """Scores of one method. `skill_far` leaves out test rows that resemble a training text."""
    out = readouts.scores(log_p, y, base)
    out["spearman"] = readouts.ordinal(log_p, raw) if raw is not None else np.nan
    keep = np.ones(len(y), dtype=bool) if far is None else np.asarray(far)
    out["skill_far"] = (
        readouts.scores(log_p[keep], y[keep], base)["skill"] if keep.any() else np.nan
    )
    return out


def _loss(log_p, y):
    return float(-log_p[np.arange(len(y)), y].mean())


class _View:
    """Index arrays, labels and features of one split of one dataset."""

    def __init__(self, data, y, parts):
        self.data = data
        self.at = {k: np.array([data["at"][r] for r in v]) for k, v in parts.items()}
        self.y = {k: y[np.asarray(v)] for k, v in parts.items()}
        z = data["logits"]
        self.native = None if np.isnan(z).any() else z

    def z(self, part):
        return None if self.native is None else self.native[self.at[part]]

    def final(self, part):
        i = self.at[part]
        o = self.data["options"]
        return self.data["final"][i], None if o is None else o[i]

    def depth(self, part, j):
        i = self.at[part]
        o = self.data["option_states"]
        o = None if o is None else o[:, :, j][i].astype(np.float32)
        # Take the depth first. Indexing rows first would copy every depth.
        return self.data["states"][..., j, :][i], o


# --------------------------------------------------------------------------- frozen readouts
def ladder(
    data,
    y,
    classes,
    parts,
    budget,
    *,
    raw=None,
    far=None,
    head=None,
    words=None,
    device="cpu",
    seed=0,
):
    """Each rung reads the frozen network with more freedom. Returns rows and test log-probs.

    `words` holds the word baseline's log-probabilities. `mixed` is the best frozen readout averaged
    with them, at a weight that `select` prefers. It is a harder opponent for training, not a readout.
    """
    fit_rows, select_rows = rows.budget_rows(parts, budget)
    view = _View(data, y, {"fit": fit_rows, "select": select_rows, "test": parts["test"]})
    base = readouts.prior(view.y["fit"], classes)
    truth = None if raw is None else raw[np.asarray(parts["test"])]
    table, kept, losses, seen = [], {}, {}, {}

    def add(method, log_p, loss=np.nan, chosen=None, **extra):
        kept[method], losses[method], seen[method] = log_p, loss, chosen
        scored = record(log_p, view.y["test"], base, truth, far)
        table.append({"budget": budget, "method": method, "select_loss": loss, **scored, **extra})

    def solve(features):
        h, o = features("fit")
        model = readouts.fit(
            view.y["fit"],
            classes,
            native=view.z("fit"),
            states=h,
            options=o,
            select=(view.y["select"], view.z("select"), *features("select")),
            device=device,
        )
        chosen = model.predict(view.z("select"), *features("select"))
        found = model.predict(view.z("test"), *features("test"))
        return found, _loss(chosen, view.y["select"]), chosen, model.penalty

    add("prior", np.tile(base, (len(parts["test"]), 1)))
    if view.native is not None:
        add("native", readouts.log_softmax(view.z("test") / data["temperature"]))
        add("calibrated", *solve(lambda part: (None, None))[:3])
    log_p, loss, chosen, penalty = solve(view.final)
    add("readout", log_p, loss, chosen, penalty=penalty)
    # The depth rung may keep the final states. It moves only if `select` prefers another depth.
    best = (loss, data["depths"][-1], log_p, chosen, penalty)
    for j, depth in enumerate(data["depths"][1:-1], start=1):
        log_p, loss, chosen, penalty = solve(lambda part, j=j: view.depth(part, j))
        if loss < best[0]:
            best = (loss, depth, log_p, chosen, penalty)
    add("depth", best[2], best[0], best[3], depth=best[1], penalty=best[4])
    # The published answer plus the last token of the text, a place no published readout looks at.
    # `pooled` does the same with the mean over every token up to the end of the text.
    for method, site in (("evidence", "state"), ("pooled", "pooled")):
        best = (np.inf,)
        for j, depth in enumerate(data["depths"][1:], start=1):
            found = solve(lambda part, j=j, site=site: (data[site][:, j][view.at[part]], None))
            log_p, loss, chosen, penalty = found
            if loss < best[0]:
                best = (loss, depth, log_p, chosen, penalty)
        add(method, best[2], best[0], best[3], depth=best[1], penalty=best[4])
    for kind in ("head", "mlp"):
        if kind == "head" and (head is None or view.native is None):
            continue
        h, o = view.final("fit")
        predict = readouts.tune(
            kind,
            view.y["fit"],
            classes,
            native=view.z("fit"),
            states=h,
            options=o,
            select=(view.y["select"], view.z("select"), *view.final("select")),
            head=head,
            device=device,
            seed=seed,
        )
        chosen = predict(view.z("select"), *view.final("select"))
        loss = _loss(chosen, view.y["select"])
        add(kind, predict(view.z("test"), *view.final("test")), loss, chosen)
    winner = min((m for m in FROZEN if m in losses), key=losses.get)
    add("frozen", kept[winner], losses[winner], seen[winner], winner=winner)
    if words is not None:

        def mix(share, part, own):
            return readouts.log_softmax(share * own + (1 - share) * words[part])

        shares = np.linspace(1, 0, 11)
        tried = [_loss(mix(s, "select", seen["frozen"]), view.y["select"]) for s in shares]
        share = shares[int(np.argmin(tried))]
        add("mixed", mix(share, "test", kept["frozen"]), min(tried), share=share)
    return table, kept


def probe_split(parts):
    """The part LoRA never sees: four fifths fit probes, one fifth chooses penalties."""
    cut = len(parts["probe"]) * 4 // 5
    return {"fit": parts["probe"][:cut], "select": parts["probe"][cut:], "test": parts["test"]}


def accessible(data, y, classes, parts, *, extra=(), raw=None, far=None, device="cpu"):
    """What a fresh linear readout finds on the final states, given the published answer too.

    An adapted network has already absorbed labels. To compare it fairly, the released network's
    readout gets those same labelled rows as `extra`, so both sides used equally many labels.
    """
    split = probe_split(parts)
    split["fit"] = [*split["fit"], *extra]
    view = _View(data, y, split)
    h, o = view.final("fit")
    model = readouts.fit(
        view.y["fit"],
        classes,
        native=view.z("fit"),
        states=h,
        options=o,
        select=(view.y["select"], view.z("select"), *view.final("select")),
        device=device,
    )
    # One reference for both networks: label frequencies of the probe rows only.
    base = readouts.prior(y[np.asarray(probe_split(parts)["fit"])], classes)
    truth = None if raw is None else raw[np.asarray(parts["test"])]
    log_p = model.predict(view.z("test"), *view.final("test"))
    return {"labels": len(split["fit"]), **record(log_p, view.y["test"], base, truth, far)}


# --------------------------------------------------------------------------- depth curves
def depth_curves(
    model, data, y, classes, parts, *, texts=None, raw=None, far=None, seed=0, device="cpu"
):
    """One row per depth, from the `probe` part and the test rows only. Translators see no label.

    A probe fitted on about 800 rows gives a floor for what is there. `probe_half` repeats it on half
    of those rows, so a reader can see how far the floor still rises with labels.
    """
    split = probe_split(parts)
    view = _View(data, y, split)
    truth = None if raw is None else raw[np.asarray(parts["test"])]
    base = readouts.prior(view.y["fit"], classes)
    encoded = [data["encoded"][i] for i in view.at["test"]]
    flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
    constant = words = None
    if view.native is not None:
        own = view.z("test")
        answers = data["logits"].argmax(1)
        constant = np.bincount(answers[view.at["fit"]], minlength=classes).argmax()
        if texts is not None:
            # How well do words alone predict the model's own answer? The aligned lens must beat it.
            said = np.zeros(max(max(v) for v in split.values()) + 1, dtype=int)
            for part, at in view.at.items():
                said[np.asarray(split[part])] = answers[at]
            words = text_baseline(
                texts, said, classes, split["fit"], split["select"], split["test"]
            )

    def both(h, o):
        return h if o is None else np.concatenate([flat(h), flat(o)])

    def probe(train, features, goal=None, chosen=None):
        """Test scores of a label-fitted linear readout on `features(part)`."""
        h, o = features("fit")
        goal = view.y["fit"] if goal is None else goal
        chosen = view.y["select"] if chosen is None else chosen
        found = readouts.fit(
            goal[:train],
            classes,
            states=None if h is None else h[:train],
            options=None if o is None else o[:train],
            select=(chosen, None, *features("select")),
            device=device,
        )
        return record(found.predict(None, *features("test")), view.y["test"], base, truth, far)

    table, count = [], len(split["fit"])
    for j, depth in enumerate(data["depths"]):
        features = lambda part, j=j: view.depth(part, j)  # noqa: E731
        row = {"depth": depth}
        if view.native is not None:
            h, o = features("test")
            on = lambda x: torch.as_tensor(x, device=model.device)  # noqa: E731
            with torch.no_grad():
                query = decoder.normalize(model, on(h)).float()
                keys = None if o is None else decoder.normalize(model, on(o)).float()
            seen = decoder.apply_readout(model, encoded, query, keys)
            row["raw_agreement"] = readouts.agreement(seen, own, constant)
            mapping = readouts.translate(
                flat(both(*features("fit"))),
                flat(both(*view.final("fit"))),
                flat(both(*features("select"))),
                flat(both(*view.final("select"))),
                device=device,
            )
            query = mapping(flat(h)).reshape(h.shape)
            keys = None if o is None else mapping(flat(o)).reshape(o.shape)
            seen = decoder.apply_readout(model, encoded, query, keys)
            row["aligned_agreement"] = readouts.agreement(seen, own, constant)
            if words is not None:
                row["words_agreement"] = readouts.agreement(words, own, constant)
        for name, found in (
            ("probe", probe(count, features)),
            ("probe_half", probe(count // 2, features)),
        ):
            row |= {f"{name}_{k}": found[k] for k in ("skill", "auc", "spearman", "skill_far")}
        for site in ("state", "question"):
            at = lambda part, j=j, site=site: (data[site][:, j][view.at[part]], None)  # noqa: E731
            row[f"{site}_skill"] = probe(count, at)["skill"]
        table.append(row)
    # Permuted labels must give nothing. This catches leakage, not probe capacity.
    rng = np.random.default_rng(seed)
    wrong = probe(
        count, features, rng.permutation(view.y["fit"]), rng.permutation(view.y["select"])
    )
    table[-1]["shuffled_skill"] = wrong["skill"]
    table[-1]["planted_share"] = planted_share(data, view, seed=seed, device=device)
    return table


def planted_share(data, view, *, classes=4, rank=32, seed=0, device="cpu"):
    """How much of a KNOWN linear signal in these very states does the probe recover?

    A random teacher reads the leading `rank` directions of the final states and draws labels from
    its own probabilities. The share is the probe's skill divided by the teacher's.
    """
    rng = np.random.default_rng(seed)
    h = data["final"].reshape(len(data["final"]), -1, data["final"].shape[-1])[:, 0]
    x = h[view.at["fit"]]
    mean = x.mean(0)
    centred = torch.as_tensor(x - mean, device=device).double()
    axes = torch.linalg.svd(centred, full_matrices=False)[2][:rank].cpu().numpy()
    spread = ((x - mean) @ axes.T).std(0) + 1e-9
    teacher = rng.normal(size=(len(axes), classes)) * 3 / np.sqrt(len(axes))
    truth = {
        k: readouts.log_softmax((h[i] - mean) @ axes.T / spread @ teacher)
        for k, i in view.at.items()
    }
    y = {k: np.array([rng.choice(classes, p=np.exp(p)) for p in v]) for k, v in truth.items()}
    found = readouts.fit(
        y["fit"],
        classes,
        states=x,
        select=(y["select"], None, h[view.at["select"]]),
        device=device,
    ).predict(None, h[view.at["test"]])
    base = readouts.prior(y["fit"], classes)
    best = readouts.scores(truth["test"], y["test"], base)["skill"]
    return float(readouts.scores(found, y["test"], base)["skill"] / best)


# --------------------------------------------------------------------------- replacing states
def _reads(model, row):
    """The positions whose final states the published readout reads."""
    if cohort.uses_option_states(model.kind):
        return [*row.options, row.decision]
    return [row.decision]


@torch.no_grad()
def _logits(model, encoded, patches=None, *, budget=65536):
    """Canonical-order logits for many requests. `patches[i][row]` lists that row's patches."""
    out = [None] * len(encoded)
    for group in decoder.batches(encoded, budget):
        flat = [r for i in group for r in encoded[i].rows]
        applied = None
        if patches is not None:
            applied = [patches[i][s] for i in group for s in range(len(encoded[i].rows))]
        final, _ = decoder.forward(model, flat, patches=applied)
        offset = 0
        for i in group:
            z = decoder.slot_logits(model, encoded[i], final, offset)
            out[i] = decoder.to_options(encoded[i], z).float().cpu().numpy()
            offset += len(encoded[i].rows)
    return np.array(out)


def bridge(model, data, candidates, *, pairs=48, budget=65536):
    """Copy the readout's states between REAL rows of one dataset. One line per pair and depth.

    The two rows share the question and options but not the text, and the model answers them
    differently. `gap` is the logit of the donor's answer minus that of the row's own answer.
    Rows come from the `probe` part, so no test row helps to place a hand-off.

    Site `readout` swaps every state that the published readout reads. For pointer and candidate models that
    includes option tokens, so they also get site `decision`: the last token alone, which is all
    that the other models read. Only `decision` means the same in every model.
    """
    if not model.has_native_readout:
        return pd.DataFrame()
    at = [data["at"][r] for r in candidates]
    said = data["logits"].argmax(1)
    waiting, chosen = {}, []
    for i in at:
        partner = next((a for a in waiting if a != said[i] and waiting[a]), None)
        if partner is None:
            waiting.setdefault(said[i], []).append(i)
        else:
            chosen.append((i, waiting[partner].pop(0)))
        if len(chosen) == pairs:
            break
    sites = ("readout",) if data["option_states"] is None else ("readout", "decision")
    jobs, items, patches = [], [], []
    for (base, donor), site in itertools.product(chosen, sites):
        item, given = data["encoded"][base], data["encoded"][donor]
        for j, depth in enumerate(data["depths"]):
            per_row = []
            for slot, row in enumerate(item.rows):
                if model.kind == "isolated":
                    values = data["states"][donor, item.order[slot], j][None]
                else:
                    values = data["states"][donor, j][None]
                    if data["option_states"] is not None and site == "readout":
                        shown = data["option_states"][donor, list(given.order), j]
                        values = np.concatenate([shown, values])
                where = _reads(model, row) if site == "readout" else [row.decision]
                per_row.append([decoder.Patch(depth, where, torch.as_tensor(values))])
            jobs.append((base, donor, site, depth))
            items.append(item)
            patches.append(per_row)
    if not jobs:
        return pd.DataFrame(
            columns=["pair", "site", "depth", "gap", "clean_gap", "corrupt_gap", "flipped"]
        )
    z, own = _logits(model, items, patches, budget=budget), data["logits"]
    table = []
    for (base, donor, site, depth), moved in zip(jobs, z):
        a, b = said[donor], said[base]
        table.append(
            {
                "pair": f"{base}-{donor}",
                "site": site,
                "depth": depth,
                "gap": float(moved[a] - moved[b]),
                "clean_gap": float(own[donor][a] - own[donor][b]),
                "corrupt_gap": float(own[base][a] - own[base][b]),
                "flipped": bool(moved.argmax() == a),
            }
        )
    return pd.DataFrame(table)


def _changed(a, b):
    return [i for i, (s, t) in enumerate(zip(a.ids, b.ids)) if s != t]


def _comparable(a, b):
    """Patching needs prompts that align token by token.

    Equal lengths are not enough: a long and a short name that trade places shift every token
    between them. At most two short runs of tokens may differ.
    """

    def compact(x, y):
        at = _changed(x, y)
        runs = [i for i in at if i - 1 not in at]
        return len(runs) <= 2 and len(at) <= 8

    return len(a.rows) == len(b.rows) and all(
        len(x.ids) == len(y.ids)
        and (x.state, x.question, x.options, x.decision)
        == (y.state, y.question, y.options, y.decision)
        and x.prefix == y.prefix
        and compact(x, y)
        for x, y in zip(a.rows, b.rows)
    )


def _positions(model, row, changed) -> dict:
    """Token positions of every site. `rest` is all tokens the readout does not read."""
    reads = _reads(model, row)
    out = {
        "fact": changed,
        "state": [row.state],
        "question": [row.question],
        "options": list(row.options),
        "trailing": list(range(max(row.options) + 1, row.decision)),
        "readout": reads,
        "rest": [i for i in range(len(row.ids)) if i not in reads],
        "neutral": reads,
    }
    if len(reads) > 1:
        out["decision"] = [row.decision]
    return out


def patch_pairs(model, pairs, *, sites=cohort.SITES, depths=None, budget=65536):
    """Copy clean states into the corrupt run. One row per pair, site and depth.

    `gap` is the logit of the clean answer minus the logit of the corrupt answer. The unpatched
    gaps are stored beside every patched one, so any recovery measure can be recomputed.
    `rest` replaces everything except the states the readout reads: once the answer has been
    handed over, it should do nothing. `neutral` patches the readout's states from a donor whose
    changed fact is irrelevant, so it measures the disturbance of patching itself.
    """
    if not model.has_native_readout:
        raise ValueError("Patching reads the model's own answer")
    model.backbone.eval()
    depths = cohort.depths(model.layers) if depths is None else depths
    facts, table = [], []
    for pair in pairs:
        clean, corrupt, neutral = map(model.encode, (pair.clean, pair.corrupt, pair.neutral))
        aligned = _comparable(clean, corrupt) and _comparable(neutral, corrupt)
        z = _logits(model, [clean, corrupt, neutral], budget=budget)
        a, b = pair.answer, pair.other
        facts.append(
            {
                "task": pair.task,
                "pair": pair.index,
                "aligned": aligned,
                "clean_correct": bool(z[0].argmax() == a),
                "corrupt_correct": bool(z[1].argmax() == b),
                "clean_gap": float(z[0][a] - z[0][b]),
                "corrupt_gap": float(z[1][a] - z[1][b]),
            }
        )
        if not aligned:
            continue
        items = {"clean": clean, "neutral": neutral}
        store = {k: decoder.forward(model, v.rows, depths=depths)[1] for k, v in items.items()}
        jobs, patches = [], []
        where = [_positions(model, y, _changed(x, y)) for x, y in zip(clean.rows, corrupt.rows)]
        for site in sites:
            if not any(w.get(site) for w in where):
                continue
            source = "neutral" if site == "neutral" else "clean"
            donor, given = store[source], items[source].rows
            for depth in depths:
                jobs.append((site, depth))
                per_row = []
                for r, w in enumerate(where):
                    at = w[site]
                    tokens = [given[r].ids[i] for i in at]
                    patch = decoder.Patch(depth, at, donor[depth][r, at], tokens)
                    per_row.append([patch] if at else [])
                patches.append(per_row)
        for (site, depth), values in zip(
            jobs, _logits(model, [corrupt] * len(jobs), patches, budget=budget)
        ):
            table.append(
                {
                    "task": pair.task,
                    "pair": pair.index,
                    "site": site,
                    "depth": depth,
                    "gap": float(values[a] - values[b]),
                    "flipped": bool(values.argmax() == a),
                    "left": bool(values.argmax() not in (a, b)),
                }
            )
    return pd.DataFrame(facts), pd.DataFrame(table)


def binding(model, pairs, *, depths=None, budget=65536):
    """Does the decision token carry the answer's meaning or its place in the list?

    The donor's decision state replaces the base one. The winning base option tells which code
    moved the answer: `base` (no effect), `meaning`, `slot` (place and key), or `none` of these.
    """
    if model.kind == "isolated":
        return pd.DataFrame()  # Rev scores options one at a time, so it has no slots.
    depths = cohort.depths(model.layers) if depths is None else depths
    table = []
    for pair in pairs:
        donor, answer, meaning, slot = controlled.binding_donor(pair)
        base, given = model.encode(pair.clean), model.encode(donor)
        z = _logits(model, [base, given], budget=budget)
        with torch.no_grad():
            _, store = decoder.forward(model, given.rows, depths=depths)
        source, target = given.rows[0].decision, base.rows[0].decision
        patches = [[[decoder.Patch(d, [target], store[d][0, [source]])]] for d in depths]
        moved = _logits(model, [base] * len(depths), patches, budget=budget)
        names = {answer: "base", meaning: "meaning", slot: "slot"}
        # The donor shows its answer at the place that is `slot` in the base request.
        correct = z[0].argmax() == answer and z[1].argmax() == slot
        for depth, values in zip(depths, moved):
            table.append(
                {
                    "task": pair.task,
                    "pair": pair.index,
                    "depth": depth,
                    "both_correct": bool(correct),
                    "winner": names.get(int(values.argmax()), "none"),
                    "meaning_gap": float(values[meaning] - values[answer]),
                    "slot_gap": float(values[slot] - values[answer]),
                }
            )
    return pd.DataFrame(table)


# --------------------------------------------------------------------------- summaries
def recovery(facts, patched, *, solved_only=True):
    """Share of the clean-corrupt gap restored, per task, site and depth (a ratio of means)."""
    facts = facts[facts["aligned"]]
    if solved_only:
        facts = facts[facts["clean_correct"] & facts["corrupt_correct"]]
    joined = patched.merge(facts, on=["task", "pair"])
    if joined.empty:
        return pd.DataFrame(columns=["task", "site", "depth", "recovery", "flipped", "pairs"])
    mean = joined.groupby(["task", "site", "depth"], sort=False).agg(
        gap=("gap", "mean"),
        clean=("clean_gap", "mean"),
        corrupt=("corrupt_gap", "mean"),
        flipped=("flipped", "mean"),
        pairs=("pair", "nunique"),
    )
    mean["recovery"] = (mean["gap"] - mean["corrupt"]) / (mean["clean"] - mean["corrupt"])
    return mean.reset_index()[["task", "site", "depth", "recovery", "flipped", "pairs"]]


def crossing(depth, value, level=0.5) -> float:
    """First depth where a curve reaches `level`, interpolated. NaN when it never does."""
    depth, value = np.asarray(depth, dtype=float), np.asarray(value, dtype=float)
    if not np.isfinite(value).all() or value.max() < level:
        return np.nan
    i = int(np.argmax(value >= level))
    if i == 0:
        return float(depth[0])
    share = (level - value[i - 1]) / (value[i] - value[i - 1])
    return float(depth[i - 1] + share * (depth[i] - depth[i - 1]))


def handoff(frame, *, minimum=MINIMUM_PAIRS) -> float:
    """Depth where the readout's own states carry half of the answer.

    `frame` holds pair, depth, gap, clean_gap and corrupt_gap for one task or dataset. Every network
    ends at a share of one, so what differs is where it crosses.
    """
    return handoff_draws(frame, minimum=minimum)[0]


def handoff_draws(frame, *, minimum=MINIMUM_PAIRS, resamples=0, seed=0) -> np.ndarray:
    """The hand-off of the pairs as they are, then of `resamples` bootstrap samples of pairs."""
    wide = frame.pivot(index="pair", columns="depth", values="gap").sort_index(axis=1)
    ends = frame.drop_duplicates("pair").set_index("pair").loc[wide.index]
    if len(wide) < minimum:
        return np.full(resamples + 1, np.nan)
    gap, low, high = wide.to_numpy(), *(ends[c].to_numpy() for c in ("corrupt_gap", "clean_gap"))
    rng, n, out = np.random.default_rng(seed), len(wide), []
    for draw in range(resamples + 1):
        i = rng.integers(0, n, n) if draw else np.arange(n)
        a, b = low[i].mean(), high[i].mean()
        out.append(crossing(wide.columns, (gap[i].mean(0) - a) / (b - a)))
    return np.array(out)
