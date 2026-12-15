"""ZEUS verified-facts layer (Greek mythology family tree).

Why this exists
---------------
A 4B-parameter model (gemma3:4b) cannot reliably recall genealogies, and
prompting alone does not fix that. So ZEUS does not rely on the model for
these facts:

1. ``answer_kinship_question``  - answers family-relationship questions
   directly from the curated tree below (no model involved).
2. ``reference_facts_for``      - gives the model verified facts to ground
   any other mythology answer.
3. ``find_contradictions``      - checks model output for relationship
   claims that contradict the tree, so a wrong answer can be caught.

Only well-attested, non-controversial Olympian-era relationships (Hesiod /
Homer / Apollodorus consensus) are listed. Anything disputed between sources
(e.g. Aphrodite's parentage) is deliberately left out, so the checker never
flags a claim that is merely a variant tradition.
"""

import re

# name -> sex ("m"/"f"). Aliases map to the canonical name.
PEOPLE = {
    "Uranus": "m", "Gaia": "f",
    "Cronus": "m", "Rhea": "f",
    "Zeus": "m", "Poseidon": "m", "Hades": "m",
    "Hera": "f", "Demeter": "f", "Hestia": "f",
    "Metis": "f", "Leto": "f", "Maia": "f", "Semele": "f",
    "Alcmene": "f", "Danae": "f", "Amphitrite": "f",
    "Athena": "f", "Apollo": "m", "Artemis": "f", "Hermes": "m",
    "Dionysus": "m", "Ares": "m", "Hebe": "f", "Hephaestus": "m",
    "Persephone": "f", "Heracles": "m", "Perseus": "m", "Triton": "m",
}

ALIASES = {
    "kronos": "Cronus", "cronos": "Cronus", "cronus": "Cronus",
    "ouranos": "Uranus", "uranus": "Uranus",
    "gaea": "Gaia", "gaia": "Gaia", "gea": "Gaia",
    "hercules": "Heracles", "herakles": "Heracles", "heracles": "Heracles",
    "dionysos": "Dionysus", "bacchus": "Dionysus", "dionysus": "Dionysus",
    "hephaistos": "Hephaestus", "hephaestus": "Hephaestus",
    "danae": "Danae", "danaë": "Danae",
}
for _name in PEOPLE:
    ALIASES.setdefault(_name.lower(), _name)

# child -> (father, mother)
PARENTS = {
    "Cronus": ("Uranus", "Gaia"),
    "Rhea": ("Uranus", "Gaia"),
    "Zeus": ("Cronus", "Rhea"),
    "Poseidon": ("Cronus", "Rhea"),
    "Hades": ("Cronus", "Rhea"),
    "Hera": ("Cronus", "Rhea"),
    "Demeter": ("Cronus", "Rhea"),
    "Hestia": ("Cronus", "Rhea"),
    "Athena": ("Zeus", "Metis"),
    "Apollo": ("Zeus", "Leto"),
    "Artemis": ("Zeus", "Leto"),
    "Hermes": ("Zeus", "Maia"),
    "Dionysus": ("Zeus", "Semele"),
    "Ares": ("Zeus", "Hera"),
    "Hebe": ("Zeus", "Hera"),
    "Hephaestus": ("Zeus", "Hera"),  # Hesiod: Hera alone; Homer: Zeus and Hera
    "Persephone": ("Zeus", "Demeter"),
    "Heracles": ("Zeus", "Alcmene"),
    "Perseus": ("Zeus", "Danae"),
    "Triton": ("Poseidon", "Amphitrite"),
}

# Unordered spouse pairs.
SPOUSES = [
    ("Uranus", "Gaia"), ("Cronus", "Rhea"), ("Zeus", "Hera"),
    ("Poseidon", "Amphitrite"), ("Hades", "Persephone"),
]

_TITLES = {
    "Zeus": "king of the gods and god of the sky and thunder",
    "Poseidon": "god of the sea",
    "Hades": "god of the underworld",
    "Hera": "queen of the gods, goddess of marriage",
    "Demeter": "goddess of agriculture",
    "Hestia": "goddess of the hearth",
}


# --------------------------------------------------------------------------
# Relationship engine
# --------------------------------------------------------------------------

def parents_of(name):
    return [p for p in PARENTS.get(name, ()) if p]


def children_of(name):
    return [c for c, ps in PARENTS.items() if name in ps]


def spouses_of(name):
    out = []
    for a, b in SPOUSES:
        if a == name:
            out.append(b)
        elif b == name:
            out.append(a)
    return out


def siblings_of(name):
    """Return {sibling: 'full' | 'half'}."""
    mine = set(parents_of(name))
    out = {}
    for other, ps in PARENTS.items():
        if other == name:
            continue
        shared = mine & set(p for p in ps if p)
        if shared:
            out[other] = "full" if len(shared) == 2 else "half"
    return out


def relations(a, b):
    """What is ``a`` to ``b``?  Returns a list of (kind, label) tuples, e.g.
    relations('Poseidon', 'Zeus') -> [('sibling', 'brother')].
    Kinds: parent, child, sibling, spouse, grandparent, grandchild,
    uncle_aunt, nephew_niece."""
    if a == b or a not in PEOPLE or b not in PEOPLE:
        return []
    male = PEOPLE[a] == "m"
    out = []

    if a in parents_of(b):
        out.append(("parent", "father" if male else "mother"))
    if b in parents_of(a):
        out.append(("child", "son" if male else "daughter"))
    sib = siblings_of(b).get(a)
    if sib:
        base = "brother" if male else "sister"
        out.append(("sibling", base if sib == "full" else f"half-{base}"))
    if a in spouses_of(b):
        out.append(("spouse", "husband" if male else "wife"))
    if any(a in parents_of(p) for p in parents_of(b)):
        out.append(("grandparent", "grandfather" if male else "grandmother"))
    if any(b in parents_of(p) for p in parents_of(a)):
        out.append(("grandchild", "grandson" if male else "granddaughter"))
    # Uncle/aunt labels only when there is no closer direct parent/child link
    # (Cronus and Rhea are siblings, but Cronus is Zeus's father, not his uncle).
    direct = a in parents_of(b) or b in parents_of(a)
    if not direct and any(a in siblings_of(p) for p in parents_of(b)):
        out.append(("uncle_aunt", "uncle" if male else "aunt"))
    if not direct and any(b in siblings_of(p) for p in parents_of(a)):
        out.append(("nephew_niece", "nephew" if male else "niece"))
    return out


# --------------------------------------------------------------------------
# Entity detection
# --------------------------------------------------------------------------

_NAME_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, ALIASES), key=len, reverse=True)) + r")\b", re.IGNORECASE)


def entities_in(text):
    """Canonical names in order of first appearance."""
    seen = []
    for m in _NAME_RE.finditer(text or ""):
        name = ALIASES[m.group(1).lower()]
        if name not in seen:
            seen.append(name)
    return seen


_KIN_WORDS = {
    "father", "dad", "mother", "mom", "parent", "parents", "son", "sons",
    "daughter", "daughters", "child", "children", "kid", "kids", "brother",
    "brothers", "sister", "sisters", "sibling", "siblings", "husband", "wife",
    "spouse", "consort", "married", "uncle", "aunt", "nephew", "niece",
    "grandfather", "grandmother", "grandson", "granddaughter", "related",
    "relation", "relationship", "family", "born",
}
_MYTH_WORDS = {"greek", "mythology", "myth", "mythological", "olympian",
               "olympians", "titan", "titans", "god", "gods", "goddess", "olympus"}
_ASSISTANT_RE = re.compile(
    r"\b(you|your|yours|yourself|my assistant|my project|my ai|this app|"
    r"this assistant|memory|memories|document|documents)\b", re.IGNORECASE)


def _words(text):
    return set(re.findall(r"[a-z]+", (text or "").lower()))


def is_mythology_question(message):
    """True when the message is about the Greek gods (not about the ZEUS
    assistant itself)."""
    ents = entities_in(message)
    if not ents:
        return False
    words = _words(message)
    has_kin = bool(words & _KIN_WORDS)
    has_myth = bool(words & _MYTH_WORDS)
    if len(ents) >= 2 and not _ASSISTANT_RE.search(message):
        return True
    if len(ents) >= 2 and (has_kin or has_myth):
        return True
    if _ASSISTANT_RE.search(message) and not has_myth:
        return False
    return has_kin or has_myth


# --------------------------------------------------------------------------
# Deterministic answers
# --------------------------------------------------------------------------

def _join(names):
    names = list(names)
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _poss(name):
    return f"{name}'s"


_KIND_FOR_CLAIM = {
    "son": ("child", "m"), "daughter": ("child", "f"), "child": ("child", None),
    "father": ("parent", "m"), "mother": ("parent", "f"), "parent": ("parent", None),
    "brother": ("sibling", "m"), "sister": ("sibling", "f"), "sibling": ("sibling", None),
    "husband": ("spouse", "m"), "wife": ("spouse", "f"), "spouse": ("spouse", None),
    "consort": ("spouse", None),
    "uncle": ("uncle_aunt", "m"), "aunt": ("uncle_aunt", "f"),
    "nephew": ("nephew_niece", "m"), "niece": ("nephew_niece", "f"),
    "grandfather": ("grandparent", "m"), "grandmother": ("grandparent", "f"),
    "grandson": ("grandchild", "m"), "granddaughter": ("grandchild", "f"),
}
_ALT_WORDS = {"dad": "father", "mom": "mother", "kid": "child",
              "sons": "son", "daughters": "daughter", "kids": "child",
              "children": "child", "brothers": "brother", "sisters": "sister",
              "siblings": "sibling", "parents": "parent"}


def _claim_is_true(a, claim, b):
    kind_sex = _KIND_FOR_CLAIM.get(claim)
    if not kind_sex:
        return True
    kind, sex = kind_sex
    if sex and PEOPLE.get(a) != sex:
        return False
    return any(k == kind for k, _ in relations(a, b))


def _describe_relation(a, b):
    rels = relations(a, b)
    if not rels:
        return None
    labels = _join([label for _, label in rels])
    return f"{a} is {_poss(b)} {labels}" if len(rels) == 1 else f"{a} is {_poss(b)} {labels}"


def _origin_note(name):
    ps = parents_of(name)
    if len(ps) == 2:
        return f"{name} is the child of {ps[0]} and {ps[1]}"
    return ""


def _asked_claim(message):
    """Return the kinship word the user asked about, if one is present."""
    for w in re.findall(r"[a-z]+", message.lower()):
        w = _ALT_WORDS.get(w, w)
        if w in _KIND_FOR_CLAIM:
            return w
    return None


def _group_answer(message, ents, words):
    """'Who was the mother of Zeus, Poseidon and Hades?' / 'Who are the
    children of Zeus and Hera?' - a who-question about several people at once.
    Returns a string, or None if this is not that kind of question."""
    if not re.match(r"\s*(who|which|what)\b", message, re.IGNORECASE):
        return None
    if re.search(r"relation|related|relationship", message, re.IGNORECASE):
        return None
    parent_words = words & {"father", "dad", "mother", "mom", "parent", "parents"}
    child_words = words & {"son", "sons", "daughter", "daughters", "child", "children", "kid", "kids"}
    names = _join(ents)

    if parent_words and not child_words:
        only_father = bool(parent_words & {"father", "dad"}) and not parent_words & {"mother", "mom", "parent", "parents"}
        only_mother = bool(parent_words & {"mother", "mom"}) and not parent_words & {"father", "dad", "parent", "parents"}
        idx = [0] if only_father else [1] if only_mother else [0, 1]
        label = "father" if only_father else "mother" if only_mother else "parents"
        found = {}
        for n in ents:
            ps = PARENTS.get(n)
            if not ps:
                return None
            found[n] = [ps[i] for i in idx if ps[i]]
        if len({tuple(v) for v in found.values()}) == 1:
            who = _join(next(iter(found.values())))
            if label == "parents":
                return f"{names} all have the same parents: {who}."
            return f"{names} all have the same {label}: {who}."
        return "; ".join(f"{n}'s {label}: {_join(v)}" for n, v in found.items()) + "."

    if child_words and not parent_words:
        common = None
        for n in ents:
            kids = set(children_of(n))
            common = kids if common is None else common & kids
        kids = [c for c in PARENTS if c in (common or ())]
        if not kids:
            return f"No child of {names} together is in my verified table."
        return (f"Children of {names} include {_join(kids)}. "
                "This is a curated, non-exhaustive list.")
    return None


def answer_kinship_question(message):
    """Return a verified answer string for Greek-mythology family questions,
    or None when the question is not one this tree can answer."""
    if not is_mythology_question(message):
        return None
    ents = entities_in(message)
    words = _words(message)
    asked = _asked_claim(message)

    # ---- Who-question about a group: "Who was the mother of Zeus, Poseidon and Hades?" ----
    if len(ents) >= 2:
        group = _group_answer(message, ents, words)
        if group:
            return group

    # ---- Two (or more) people: "Is Poseidon the son of Zeus?" ----
    if len(ents) >= 2:
        a, b = ents[0], ents[1]
        desc = _describe_relation(a, b)
        if desc is None:
            return None
        rels = relations(a, b)
        text = desc + "."
        # If the user asserted a specific wrong relationship, say so plainly.
        if asked and asked in _KIND_FOR_CLAIM and not _claim_is_true(a, asked, b):
            # Reverse-direction slip (e.g. "Is Zeus the son of Poseidon?"):
            text = f"No - {a} is not {_poss(b)} {asked}. " + desc + "."
        # Add the useful context for sibling / parent cases.
        shared = [p for p in parents_of(a) if p in parents_of(b)]
        if any(k == "sibling" for k, _ in rels) and shared:
            text += f" Both are children of {_join(shared)}."
        return text

    # ---- One person: "Who is Zeus's father?" ----
    n = ents[0]
    if words & {"father", "mother", "parent", "parents", "dad", "mom"}:
        ps = parents_of(n)
        if not ps:
            return None
        if words & {"father", "dad"} and not words & {"mother", "mom", "parent", "parents"}:
            return f"{_poss(n)} father is {ps[0]}."
        if words & {"mother", "mom"} and not words & {"father", "dad", "parent", "parents"}:
            return f"{_poss(n)} mother is {ps[1]}."
        return f"{_poss(n)} parents are {_join(ps)} ({ps[0]} is the father, {ps[1]} the mother)."
    if words & {"brother", "brothers", "sister", "sisters", "sibling", "siblings"}:
        sibs = siblings_of(n)
        if not sibs:
            return None
        parts = [f"{s} ({'half-' if k == 'half' else ''}{'brother' if PEOPLE[s] == 'm' else 'sister'})"
                 for s, k in sibs.items()]
        return f"{_poss(n)} siblings: {_join(parts)}."
    if words & {"son", "sons", "daughter", "daughters", "child", "children", "kid", "kids"}:
        kids = children_of(n)
        if not kids:
            return None
        return (f"Children of {n} in Greek mythology include {_join(kids)}. "
                "This is a curated, non-exhaustive list.")
    if words & {"wife", "husband", "spouse", "consort", "married"}:
        sp = spouses_of(n)
        if not sp:
            return None
        return f"{n}'s spouse is {_join(sp)}."
    return None


# --------------------------------------------------------------------------
# Grounding facts for the model
# --------------------------------------------------------------------------

def reference_facts_for(message):
    """Verified fact lines for every known figure in ``message`` (and the
    figures directly connected to them), or '' when none."""
    ents = entities_in(message)
    if not ents:
        return ""
    lines = []
    done = set()
    for n in ents[:5]:
        if n in done:
            continue
        done.add(n)
        bits = []
        if n in _TITLES:
            bits.append(_TITLES[n])
        ps = parents_of(n)
        if ps:
            bits.append(f"child of {_join(ps)}")
        sibs = siblings_of(n)
        full = [s for s, k in sibs.items() if k == "full"]
        if full:
            bits.append(f"full siblings: {_join(full)}")
        sp = spouses_of(n)
        if sp:
            bits.append(f"spouse: {_join(sp)}")
        kids = children_of(n)
        if kids:
            bits.append(f"children include: {_join(kids)}")
        if bits:
            lines.append(f"- {n}: " + "; ".join(bits) + ".")
    for i, a in enumerate(ents[:4]):
        for b in ents[i + 1:4]:
            d = _describe_relation(a, b)
            if d:
                lines.append(f"- {d}.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Output checking
# --------------------------------------------------------------------------

_REL_WORDS = "|".join(sorted(_KIND_FOR_CLAIM, key=len, reverse=True))
_NAME = r"[A-Z][a-zA-Zäë]+"
_CLAIM_PATTERNS = (
    # "Poseidon is the son of Zeus" / "Poseidon, the son of Zeus"
    re.compile(rf"\b({_NAME})\s*(?:,|\s+is|\s+was)\s+(?:also\s+|actually\s+)?(?:the\s+|a\s+|an\s+)?({_REL_WORDS})\s+of\s+({_NAME})"),
    # "Poseidon is Zeus's son" / "Poseidon was Zeus' brother"
    re.compile(rf"\b({_NAME})\s+(?:is|was)\s+(?:also\s+)?({_NAME})(?:'s|’s|')\s+({_REL_WORDS})\b"),
    # "Zeus's son Poseidon"  /  "Zeus' son, Poseidon"
    re.compile(rf"\b({_NAME})(?:'s|’s|')\s+({_REL_WORDS})\s*,?\s+({_NAME})"),
)


def find_contradictions(text):
    """Return a list of human-readable problems: relationship claims in
    ``text`` that contradict the verified tree. Empty list = nothing found."""
    problems = []
    for idx, pat in enumerate(_CLAIM_PATTERNS):
        for m in pat.finditer(text or ""):
            g = m.groups()
            if idx == 0:
                a, claim, b = g
            elif idx == 1:
                a, b, claim = g
            else:
                b, claim, a = g
            a = ALIASES.get(a.lower())
            b = ALIASES.get(b.lower())
            if not a or not b or a == b:
                continue
            claim = claim.lower()
            if not _claim_is_true(a, claim, b):
                real = _describe_relation(a, b)
                problems.append(
                    f"{a} is not {_poss(b)} {claim}"
                    + (f" ({real})" if real else ""))
    # De-duplicate, keep order
    return list(dict.fromkeys(problems))
