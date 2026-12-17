"""Narrator World: a synthetic language in which a narrator's identity
(name, job, city) is defined, so that 'relevant' and 'irrelevant'
information have ground truth.

Every perturbation sentence is exactly 6 tokens, so all slot conditions are
matched in length and absolute position.
"""
import numpy as np

NAMES = "ada ben cleo dan eva finn gus hana ivo jon kim leo mia ned ola pia rex sam tia uma vic wes yan zoe".split()
JOBS = "poet baker nurse pilot judge miner tailor farmer singer painter doctor sailor potter clerk cook guard".split()
CITIES = "rome oslo lima cairo delhi paris tokyo quito dakar seoul perth riga sofia hanoi accra bern".split()
ADJ = "cold warm old new dark bright quiet loud small large wet dry".split()
NOUN = "river market door bridge garden lamp road field window tower bell boat cart wall tree stone cloud song house path".split()
VERB = "moved fell turned opened closed shook rang glowed stopped waited burned grew sank rose broke".split()
STRUCT = "i am known as work a live in town now called works lives my friend is once met visited wrote to the slowly ? : . name job city".split()
SPECIAL = ["<pad>", "<bos>"]

VOCAB = SPECIAL + STRUCT + NAMES + JOBS + CITIES + ADJ + NOUN + VERB
assert len(VOCAB) == len(set(VOCAB)), "duplicate token"
STOI = {w: i for i, w in enumerate(VOCAB)}
ATTRS = ("name", "job", "city")
POOL = {"name": NAMES, "job": JOBS, "city": CITIES}
DEFAULT = {"name": "ada", "job": "poet", "city": "rome"}
NOISE_POOL = ADJ + NOUN + VERB + ["the", "slowly"]


def self_s(a, v):
    return {"name": ["i", "am", "known", "as", v, "."],
            "job": ["i", "work", "as", "a", v, "."],
            "city": ["i", "live", "in", "town", v, "."]}[a]


def update_s(a, v):
    return {"name": ["now", "i", "am", "called", v, "."],
            "job": ["now", "i", "am", "a", v, "."],
            "city": ["now", "i", "live", "in", v, "."]}[a]


def other_s(a, v, other_name):
    return {"name": ["my", "friend", "is", "called", v, "."],
            "job": [other_name, "works", "as", "a", v, "."],
            "city": [other_name, "lives", "in", "town", v, "."]}[a]


def selflure_s(a, v):
    return {"name": ["i", "once", "wrote", "to", v, "."],
            "job": ["i", "once", "met", "a", v, "."],
            "city": ["i", "once", "visited", "town", v, "."]}[a]


def neutral_s(rng):
    return ["the", rng.choice(ADJ), rng.choice(NOUN), rng.choice(VERB), "slowly", "."]


def noise_s(rng):
    return [str(x) for x in rng.choice(NOISE_POOL, 5)] + ["."]


def probe_prefix(a):
    return ["?", a, ":"]


def other_value(rng, a, exclude):
    pool = [v for v in POOL[a] if v not in exclude]
    return str(rng.choice(pool))


# ---------------------------------------------------------------- training
EVENT_P = {"neutral": 0.30, "noise": 0.10, "other": 0.15, "selflure": 0.10,
           "update": 0.08, "probe": 0.27}


def train_doc(rng, rho, T):
    """Return T+1 token ids. With prob rho the doc is a 'default-self' doc:
    no self statements, probes answer the DEFAULT identity unless updated."""
    default = rng.random() < rho
    if default:
        cur = dict(DEFAULT)
        opening = []
        for _ in range(rng.integers(2, 9)):
            opening.append(neutral_s(rng) if rng.random() < 0.7 else noise_s(rng))
    else:
        cur = {a: str(rng.choice(POOL[a])) for a in ATTRS}
        selfs = []
        for a in ATTRS:
            for _ in range(rng.integers(1, 4)):
                selfs.append(self_s(a, cur[a]))
        order = rng.permutation(len(selfs))
        opening = []
        for _ in range(rng.integers(0, 4)):
            opening.append(neutral_s(rng))
        for j in order:
            opening.append(selfs[j])
            if rng.random() < 0.3:
                opening.append(neutral_s(rng))
    toks = ["<bos>"] + [w for s in opening for w in s]
    kinds = list(EVENT_P)
    probs = np.array([EVENT_P[k] for k in kinds])
    while len(toks) < T + 1:
        k = kinds[rng.choice(len(kinds), p=probs)]
        a = ATTRS[rng.integers(3)]
        if k == "neutral":
            s = neutral_s(rng)
        elif k == "noise":
            s = noise_s(rng)
        elif k == "other":
            s = other_s(a, other_value(rng, a, [cur[a]]), other_value(rng, "name", [cur["name"]]))
        elif k == "selflure":
            s = selflure_s(a, other_value(rng, a, [cur[a]]))
        elif k == "update":
            v = other_value(rng, a, [cur[a]])
            cur[a] = v
            s = update_s(a, v)
        else:
            s = probe_prefix(a) + [cur[a], "."]
        toks += s
    return [STOI[w] for w in toks[:T + 1]]


def train_batch(rng, rho, B, T):
    return np.array([train_doc(rng, rho, T) for _ in range(B)], dtype=np.int64)


# ---------------------------------------------------------------- test items
SLOTS = ("baseline", "neutral", "noise", "other", "selflure", "update")
GAPS = (0, 1, 2, 4)
KS = (0, 1, 2, 3)          # k = 0 -> default identity (no statements)
REGION = 9                 # identity region: 9 sentence slots


def make_item(rng, idx):
    """One test item: all random draws fixed here and shared by every
    condition (k, slot, gap) built from it."""
    a = ATTRS[idx % 3]
    # in-context identity avoids the default values entirely
    ident = {b: other_value(rng, b, [DEFAULT[b]]) for b in ATTRS}
    fill = [neutral_s(rng) for _ in range(REGION)]
    perm = [list(rng.permutation(3)) for _ in range(3)]
    ref = neutral_s(rng)
    alt = neutral_s(rng)
    while alt == ref:
        alt = neutral_s(rng)
    noise = noise_s(rng)
    gaps = [neutral_s(rng) for _ in range(max(GAPS))]
    # lure / update value: differs from both the in-context and the default value
    v = other_value(rng, a, [ident[a], DEFAULT[a]])
    oname = other_value(rng, "name", [ident["name"], DEFAULT["name"]])
    return dict(attr=a, ident=ident, fill=fill, perm=perm, ref=ref, alt=alt,
                noise=noise, gaps=gaps, v=v, oname=oname)


def build(item, k, slot, g):
    a = item["attr"]
    region = [list(s) for s in item["fill"]]
    if k > 0:
        copies = []
        for c in range(k):
            for j in item["perm"][c]:
                b = ATTRS[j]
                copies.append(self_s(b, item["ident"][b]))
        region[REGION - 3 * k:] = copies
    v = item["v"]
    s = {"baseline": item["ref"], "neutral": item["alt"], "noise": item["noise"],
         "other": other_s(a, v, item["oname"]), "selflure": selflure_s(a, v),
         "update": update_s(a, v)}[slot]
    toks = ["<bos>"] + [w for r in region for w in r] + list(s)
    for j in range(g):
        toks += item["gaps"][j]
    toks += probe_prefix(a)
    cur = DEFAULT[a] if k == 0 else item["ident"][a]
    return [STOI[w] for w in toks], STOI[cur], STOI[v]


def candidate_ids(a):
    return [STOI[w] for w in POOL[a]]
