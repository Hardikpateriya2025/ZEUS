"""ZEUS source-verified answering.

Pipeline for every factual question
-----------------------------------
1. ``needs_lookup``      decide whether the question needs facts checked.
2. (zeus_search)         fetch numbered source passages from the web.
3. ``verified_answer``   ask the model to answer ONLY from those sources, with
                         a [n] citation after each claim, then check every
                         sentence before showing it:
                           a. it must cite a real source,
                           b. its numbers / names / key words must appear in
                              the cited source text,
                           c. it must not contradict the verified family table,
                           d. (strict mode) a second model pass must agree the
                              sentence is supported.
                         Unsupported sentences are removed. If nothing is left,
                         ZEUS says it could not verify the answer instead of
                         guessing.
"""

import json
import re

import zeus_facts

INSUFFICIENT = "INSUFFICIENT_SOURCES"

# ---------------------------------------------------------------------------
# 1. When to look things up
# ---------------------------------------------------------------------------

_SMALL_TALK = re.compile(
    r"^\s*(hi|hello|hey|yo|thanks|thank you|ok|okay|bye|goodbye|good (morning|evening|night|afternoon)|"
    r"how are you|what'?s up)\b[\s!.?,]*$", re.I)
_ABOUT_ZEUS = re.compile(
    r"\b(who|what) are you\b|\bwho (made|created|built|trained) you\b|\byour name\b|"
    r"\bhow are you\b|\bwhat can you do\b|\bintroduce yourself\b", re.I)
_PERSONAL = re.compile(
    r"\b(remember|memory|memories|saved|uploaded|documents?|about me|who am i|"
    r"my (name|project|favou?rite|notes?|resume|files?|memory))\b", re.I)
_TASK = re.compile(
    r"^\s*(write|draft|compose|rewrite|translate|summari[sz]e|fix|debug|refactor|code|"
    r"make|build|generate|create)\b", re.I)
_TOOLS = re.compile(r"\b(what(?:'s| is) the (time|date)|calculate)\b|^\s*[\d\s+\-*/().^%]+$", re.I)
_WH = re.compile(r"\b(who|what|when|where|why|how|which|is|are|was|were|does|do|did|can|"
                 r"define|tell|explain|list|name)\b", re.I)


def needs_lookup(message, mode="auto"):
    """True when the message is a factual question that should be checked
    against sources. mode: 'always' | 'auto' | 'off'."""
    if mode == "off":
        return False
    text = (message or "").strip()
    if mode == "always":
        return bool(text)
    if len(text) < 4:
        return False
    if (_SMALL_TALK.match(text) or _ABOUT_ZEUS.search(text) or _PERSONAL.search(text)
            or _TASK.match(text) or _TOOLS.search(text)):
        return False
    if re.match(r"^\s*(i|i'm|i am|i've|i'll|my)\b", text, re.I):
        return False
    return "?" in text or bool(_WH.search(text)) or len(text.split()) >= 4


# ---------------------------------------------------------------------------
# 2. Sentence-level support checking
# ---------------------------------------------------------------------------

_STOPWORDS = set("""a an the is are was were be been being of in on at to for from and or with
about as by than then so if into over under between during that this these those it its he she
they them his her their him which who whom whose what when where why how not no yes also both
have has had having can could would should may might will shall do does did done there here
such very more most other some any each many much one two three also however while although
because since after before""".split())

_CITE = re.compile(r"\[(\d+)\]")

# Words that change a claim's meaning. If the answer uses one that the cited
# source does not contain, the claim is treated as unsupported.
_QUALIFIERS = set("""not never no none neither nor cannot only first last most least best worst
tallest largest biggest smallest oldest newest longest shortest highest lowest greatest fastest
always every all entirely solely sole unique""".split())


def _strip_cites(text):
    return _CITE.sub("", text)


def split_units(text):
    """Split an answer into lines, and each line into sentences.
    Returns list[list[str]] (one inner list per non-empty line)."""
    lines = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"(?<=[.!?])(?:\s*\[\d+\])*\s+(?=[A-Z0-9\"“(])", line)
        # keep citations that trail the final punctuation attached to their sentence
        lines.append([p.strip() for p in parts if p.strip()])
    return lines


def _tokens(text):
    return re.findall(r"[A-Za-z0-9]+", text)


def _numbers(text):
    return re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))


def sentence_supported(sentence, sources_by_id):
    """Deterministic check. Returns (ok, reason)."""
    cited = [int(n) for n in _CITE.findall(sentence)]
    valid = [n for n in cited if n in sources_by_id]
    body = _strip_cites(sentence)
    words = _tokens(body)
    if not valid:
        if len(words) <= 3:  # "Yes." / "No."
            return True, ""
        return False, "no valid source citation"

    source_text = " ".join(sources_by_id[n]["text"] for n in valid).replace("’", "'")
    source_lower = source_text.lower()
    source_words = set(w.lower() for w in _tokens(source_text))
    source_numbers = set(_numbers(source_text))

    for number in _numbers(body):
        if number not in source_numbers:
            return False, f"number {number} is not in the cited source"

    proper = [w.lower() for w in words if w[0].isupper() and w.lower() not in _STOPWORDS and not w.isdigit()]
    if proper:
        found = sum(1 for w in proper if w in source_words)
        if found / len(proper) < 0.75:
            missing = [w for w in proper if w not in source_words]
            return False, f"names not in the cited source: {', '.join(missing[:3])}"

    for w in words:
        if w.lower() in _QUALIFIERS and w.lower() not in source_words:
            return False, f"'{w.lower()}' is not stated in the cited source"

    content = [w.lower() for w in words if len(w) > 3 and w.lower() not in _STOPWORDS]
    if content:
        stems = {w[:5] for w in source_words if len(w) > 3}
        hit = sum(1 for w in content if w[:5] in stems)
        if hit / len(content) < 0.5:
            return False, "wording is not supported by the cited source"
    return True, ""


# ---------------------------------------------------------------------------
# 3. Prompts
# ---------------------------------------------------------------------------

def _sources_block(sources):
    return "\n".join(f"[{s['id']}] {s['title']} ({s['url']}): {s['text']}" for s in sources)


def _generation_system(system_prompt, sources):
    return (system_prompt + "\n\nSOURCE-VERIFIED ANSWER MODE\n"
            "Answer the user's question using ONLY the numbered SOURCES below.\n"
            "- Put the source number in brackets after every factual sentence, like [1].\n"
            "- Do not use your own memory, do not guess, and do not add details the sources lack.\n"
            f"- If the sources do not answer the question, reply with exactly: {INSUFFICIENT}\n"
            "- Be concise and direct.\n\nSOURCES:\n" + _sources_block(sources))


async def _llm_verify(ask, sentences, sources):
    """Second, independent model pass. Returns the set of 1-based sentence
    numbers judged unsupported, or None if the verifier's output was unusable."""
    numbered = "\n".join(f"{i}. {_strip_cites(s)}" for i, s in enumerate(sentences, 1))
    prompt = (
        "SOURCES:\n" + _sources_block(sources) + "\n\nSENTENCES:\n" + numbered +
        "\n\nFor each sentence decide if it is FULLY supported by the sources. A sentence that adds "
        "any name, number, date or relationship the sources do not state, or that reverses a "
        "relationship, is NOT supported. Return only JSON: "
        '{"results":[{"id":1,"supported":true}]}')
    try:
        raw = await ask([
            {"role": "system", "content": "You are a strict fact-checker. Output JSON only."},
            {"role": "user", "content": prompt}], temperature=0.0, json_mode=True)
        data = json.loads(raw)
        rows = data["results"]
        if not isinstance(rows, list):
            return None
        results = {}
        for row in rows:
            if not isinstance(row, dict) or type(row.get("supported")) is not bool:
                return None
            item_id = row.get("id")
            if type(item_id) is not int or item_id in results:
                return None
            results[item_id] = row["supported"]
        expected = set(range(1, len(sentences) + 1))
        if set(results) != expected:
            return None
    except Exception:
        return None
    return {i for i, supported in results.items() if not supported}


# ---------------------------------------------------------------------------
# 4. Putting it together
# ---------------------------------------------------------------------------

def strip_footer(text):
    return re.split(r"\n\nSources:\n|\n\n(?:✅|⚠️|ℹ️) ", text or "", maxsplit=1)[0]


def _renumber(sources):
    return [dict(s, id=i) for i, s in enumerate(sources, 1)]


def _source_line(s):
    where = "ZEUS verified table" if s["url"] == "local" else s["url"]
    return f"[{s['id']}] {s['title']} — {where}"


def _result(answer, status, used=None, dropped=None):
    return {"answer": answer, "status": status, "sources": used or [], "dropped": dropped or []}


async def verified_answer(ask, message, history, system_prompt, sources,
                          verify_mode="strict", allow_unverified=False):
    """Answer ``message`` from ``sources`` and verify the result.

    ``ask(messages, temperature=..., json_mode=False)`` is an async callable
    that returns the model's text. Returns {answer, status, sources, dropped};
    status is one of: verified, partial, no_sources, insufficient, unverifiable.
    """
    sources = _renumber(sources)
    recent = [{"role": m["role"], "content": strip_footer(m["content"])} for m in (history or [])[-4:]]

    if not sources:
        if allow_unverified:
            raw = await ask([{"role": "system", "content": system_prompt}, *recent,
                             {"role": "user", "content": message}], temperature=0.3)
            return _result(f"{raw}\n\n⚠️ Unverified: I could not find any sources, so this comes "
                           "from the model's memory and may be wrong.", "no_sources")
        return _result("I couldn't find any sources to check that against (the web lookup returned "
                       "nothing; you may be offline), so I won't guess. Please try again when you're "
                       "online, or rephrase the question.", "no_sources")

    raw = await ask([{"role": "system", "content": _generation_system(system_prompt, sources)},
                     *recent, {"role": "user", "content": message}], temperature=0.1)
    listing = "\n".join(_source_line(s) for s in sources[:4])
    if not raw or INSUFFICIENT in raw.upper():
        return _result("The sources I found don't answer that, so I won't guess.\n\nSources I checked:\n"
                       + listing, "insufficient")

    by_id = {s["id"]: s for s in sources}
    lines = split_units(raw)
    flat = [s for line in lines for s in line]
    dropped, keep = [], []
    for sentence in flat:
        ok, reason = sentence_supported(sentence, by_id)
        if ok:
            problems = zeus_facts.find_contradictions(sentence)
            if problems:
                ok, reason = False, "contradicts verified facts: " + "; ".join(problems)
        keep.append(ok)
        if not ok:
            dropped.append({"sentence": _strip_cites(sentence), "reason": reason})

    llm_checked = False
    if verify_mode == "strict" and any(keep):
        survivors = [s for s, k in zip(flat, keep) if k]
        unsupported = await _llm_verify(ask, survivors, sources)
        if unsupported is None:
            return _result(
                "I found sources and drafted an answer, but the independent verification check "
                "failed or returned an incomplete result. I won't present it as verified. Please "
                "try again.",
                "unverifiable",
                dropped=[{"sentence": _strip_cites(s),
                          "reason": "independent verification was unavailable or incomplete"}
                         for s, k in zip(flat, keep) if k])
        llm_checked = True
        index = 0
        for i, sentence in enumerate(flat):
            if keep[i]:
                index += 1
                if index in unsupported:
                    keep[i] = False
                    dropped.append({"sentence": _strip_cites(sentence),
                                    "reason": "second-pass check found it unsupported"})

    rebuilt, i = [], 0
    for line in lines:
        kept = []
        for sentence in line:
            if keep[i]:
                kept.append(sentence)
            i += 1
        if kept:
            rebuilt.append(" ".join(kept))
    answer = "\n".join(rebuilt).strip()

    if not answer:
        return _result("I found sources, but I couldn't confirm a reliable answer from them, so I won't "
                       "guess.\n\nSources I checked:\n" + listing, "unverifiable", dropped=dropped)

    used_ids = sorted({int(n) for n in _CITE.findall(answer) if int(n) in by_id})
    used = [by_id[n] for n in used_ids]
    if dropped:
        note = "⚠️ Partly verified: some statements I couldn't support from the sources were removed."
        status = "partial"
    else:
        note = "✅ Checked against the sources below."
        status = "verified"
    footer = "\n\nSources:\n" + "\n".join(_source_line(s) for s in used) if used else ""
    return _result(f"{answer}{footer}\n\n{note}", status, used, dropped)
