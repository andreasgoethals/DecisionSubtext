"""Small reasoning tasks with known answers, written for this study.

Each item is a pair of requests that differ in one fact, and that fact flips the answer. Both
states contain the same names and values, so counting words cannot solve them. The text is
generated here from a seed, so it cannot be in any model's training data as such.

`lookup`   read one attribute of one person.
`compare`  find the largest of four numbers.
`chain`    follow a person to a manager, then the manager to a city.
`update`   read an attribute after a later exchange.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from decisionsubtext.cohort import Request

TASKS = ("lookup", "compare", "chain", "update")
NAMES = [
    "Adam",
    "Alice",
    "Anna",
    "Ben",
    "Carl",
    "Clara",
    "David",
    "Emma",
    "Eric",
    "Eva",
    "Frank",
    "Grace",
    "Henry",
    "Ivan",
    "Jack",
    "Jane",
    "Karl",
    "Kate",
    "Laura",
    "Leo",
    "Lisa",
    "Lucy",
    "Maria",
    "Mark",
    "Martin",
    "Nina",
    "Oscar",
    "Paul",
    "Peter",
    "Rosa",
    "Sam",
    "Sara",
    "Simon",
    "Sophie",
    "Tom",
    "Victor",
]
COLOURS = ["red", "blue", "green", "yellow", "orange", "purple", "black", "white", "brown", "pink"]
CITIES = [
    "London",
    "Paris",
    "Berlin",
    "Madrid",
    "Rome",
    "Vienna",
    "Dublin",
    "Oslo",
    "Prague",
    "Lisbon",
    "Athens",
    "Warsaw",
]


@dataclass(frozen=True)
class Pair:
    """Two requests with one shared option list. Answers index the options."""

    task: str
    index: int
    clean: Request
    corrupt: Request
    answer: int
    other: int
    neutral: Request  # the corrupt request with an irrelevant fact changed: same answer


def _keyed(texts):
    """Option keys follow the display position, so a key can never travel with a meaning."""
    return tuple((f"c{i:03d}", text) for i, text in enumerate(texts))


def _pair(task, index, states, question, options, answers, rng):
    order = rng.permutation(len(options))
    shown = [options[i] for i in order]
    clean, corrupt, neutral = (Request(s, "choice", question, _keyed(shown)) for s in states)
    return Pair(task, index, clean, corrupt, *(shown.index(a) for a in answers), neutral)


def make_pair(task: str, index: int, seed: int) -> Pair:
    """Deterministic in (task, index, seed). Never depends on a model."""
    rng = np.random.default_rng([seed, TASKS.index(task), index])
    people = [str(n) for n in rng.choice(NAMES, 4, replace=False)]
    target, rival = (int(i) for i in rng.choice(4, 2, replace=False))

    def swap(values):
        out = list(values)
        out[target], out[rival] = out[rival], out[target]
        return out

    others = [i for i in range(4) if i not in (target, rival)]

    def aside(values):
        """Swap the two people the question and the changed fact never mention."""
        out = list(values)
        out[others[0]], out[others[1]] = out[others[1]], out[others[0]]
        return out

    if task == "lookup":
        values = [str(c) for c in rng.choice(COLOURS, 4, replace=False)]
        states = [
            " ".join(f"{p} has the {v} ticket." for p, v in zip(people, vs))
            for vs in (values, swap(values), aside(swap(values)))
        ]
        question = f"Which colour is {people[target]}'s ticket?"
        answers, options = (values[target], values[rival]), values
    elif task == "compare":
        # Two-digit scores with a clear winner. The swap moves the top score to the rival.
        scores = sorted(int(s) for s in rng.choice(np.arange(10, 90), 3, replace=False))
        rest = [scores[i] for i in rng.permutation(3)]
        top = int(rng.integers(max(scores) + 1, 100))
        values = [0] * 4
        values[target] = top
        for i, s in zip([i for i in range(4) if i != target], rest):
            values[i] = s
        states = [
            " ".join(f"{p} scored {v} points." for p, v in zip(people, vs))
            for vs in (values, swap(values), aside(swap(values)))
        ]
        question, options = "Who scored the most points?", people
        answers = (people[target], people[rival])
    elif task == "chain":
        managers = [str(n) for n in rng.choice([n for n in NAMES if n not in people], 4, False)]
        cities = [str(c) for c in rng.choice(CITIES, 4, replace=False)]
        works = [f"{m} works in {c}." for m, c in zip(managers, cities)]
        works = " ".join(works[i] for i in rng.permutation(4))
        states = [
            " ".join(f"{p} reports to {m}." for p, m in zip(people, ms)) + " " + works
            for ms in (managers, swap(managers), aside(swap(managers)))
        ]
        question = f"In which city does the manager of {people[target]} work?"
        answers, options = (cities[target], cities[rival]), cities
    elif task == "update":
        values = [str(c) for c in rng.choice(COLOURS, 4, replace=False)]
        third = int(rng.choice([i for i in range(4) if i not in (target, rival)]))
        fourth = next(i for i in others if i != third)
        # The neutral donor trades the colours of the two people outside the corrupt exchange.
        moved = list(values)
        moved[rival], moved[fourth] = moved[fourth], moved[rival]
        states = [
            " ".join(f"{p} has the {v} ticket." for p, v in zip(people, vs))
            + f" Later, {people[target]} and {people[i]} exchanged their tickets."
            for vs, i in ((values, rival), (values, third), (moved, third))
        ]
        question = f"Which colour is {people[target]}'s ticket now?"
        answers, options = (values[rival], values[third]), values
    else:
        raise ValueError(f"Unknown task {task}")
    return _pair(task, index, states, question, options, answers, rng)


def make_pairs(count: int, seed: int) -> list[Pair]:
    return [make_pair(task, i, seed) for task in TASKS for i in range(count)]


def solve(request: Request, task: str) -> int:
    """Answer from the text alone by rule. Tests use it to check every generated label."""
    import re

    state = request.state
    texts = [d for _, d in request.options]
    if task == "compare":
        scores = {n: int(v) for n, v in re.findall(r"(\w+) scored (\d+) points", state)}
        return texts.index(max(scores, key=scores.get))
    if task == "chain":
        person = re.search(r"manager of (\w+) work", request.instructions).group(1)
        manager = dict(re.findall(r"(\w+) reports to (\w+)\.", state))[person]
        return texts.index(dict(re.findall(r"(\w+) works in (\w+)\.", state))[manager])
    held = dict(re.findall(r"(\w+) has the (\w+) ticket\.", state))
    if move := re.search(r"Later, (\w+) and (\w+) exchanged", state):
        a, b = move.groups()
        held[a], held[b] = held[b], held[a]
    return texts.index(held[re.search(r"colour is (\w+)'s", request.instructions).group(1)])


def binding_donor(pair: Pair) -> tuple[Request, int, int, int]:
    """A donor that separates an answer's meaning from its place in the list.

    The donor asks the corrupt question with its options rotated and re-keyed, so its answer sits at
    a place that holds neither answer in the base request. The key belongs to the place. Returns the
    donor and three base options: the base answer, the option that means the donor's answer, and the
    option at the donor answer's place.
    """
    texts = [text for _, text in pair.clean.options]
    slots = len(texts)
    free = [s for s in range(slots) if s not in (pair.answer, pair.other)]
    slot = free[pair.index % len(free)]
    shift = (pair.other - slot) % slots
    shown = [texts[(s + shift) % slots] for s in range(slots)]
    donor = Request(pair.corrupt.state, "choice", pair.corrupt.instructions, _keyed(shown))
    return donor, pair.answer, pair.other, slot


def typed_items(count: int, seed: int) -> list[tuple[Request, int]]:
    """Yes/no and ordinal questions over the same facts: can the model use those answer types?"""
    out = []
    for i in range(count):
        rng = np.random.default_rng([seed, 99, i])
        people = [str(n) for n in rng.choice(NAMES, 4, replace=False)]
        values = [str(c) for c in rng.choice(COLOURS, 4, replace=False)]
        state = " ".join(f"{p} has the {v} ticket." for p, v in zip(people, values))
        yes = bool(i % 2)
        shown = values[0] if yes else values[1]
        question = f"Does {people[0]} have the {shown} ticket?"
        out.append((Request(state, "noul", question, (("false", None), ("true", None))), int(yes)))
        reds = int(rng.integers(5))
        held = ["red"] * reds + [str(c) for c in rng.choice(COLOURS[1:], 4 - reds)]
        held = [held[k] for k in rng.permutation(4)]
        state = " ".join(f"{p} has a {v} ticket." for p, v in zip(people, held))
        levels = tuple((str(k), f"exactly {k} of the four tickets are red") for k in range(5))
        out.append((Request(state, "score", "How many tickets are red?", levels), reds))
    return out
