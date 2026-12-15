"""ZEUS web lookup: fetch real sources for a question.

Sources used (no API keys needed):
  * Wikipedia  - full article text of the best-matching pages
  * DuckDuckGo - search-result snippets from the wider web (best effort)

``search()`` returns a short, ranked list of numbered passages that the
answering step must quote from. Network access is only used for the question
text; nothing from your memories or documents is ever sent.
"""

import asyncio
import html
import re
import time
from urllib.parse import parse_qs, quote, urlparse

import httpx

USER_AGENT = {"User-Agent": "ZEUS-local-assistant/1.0 (personal research assistant)"}
CACHE_SECONDS = 900
_CACHE = {}

_STOP = set("""a an the is are was were be been being of in on at to for from and or with
about what who whom whose when where why how which do does did can could would should tell
me please explain describe give know it its this that these those i you your my we they he
she as by than then so if into over under between during there their them his her him""".split())

_PRONOUNS = re.compile(r"\b(he|she|it|they|him|her|them|his|its|their|this|that|there)\b", re.I)


# Avoid sending obvious personal or secret data to external search providers.
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d .()\-]{7,}\d)(?!\w)")
_URL = re.compile(r"https?://\S+|\bwww\.\S+", re.I)
_LONG_NUMBER = re.compile(r"\b\d{8,}\b")
_SENSITIVE_REQUEST = re.compile(
    r"\b(password|passcode|pin code|otp|social security|ssn|credit card|debit card|"
    r"bank account|account number|api key|secret key|home address|street address|"
    r"phone number|email address|medical record)\b", re.I)

def privacy_safe_query(query):
    """Return a redacted search query, or None for explicitly sensitive requests.

    This is a conservative local filter, not a guarantee of anonymization.
    """
    text = (query or "").strip()
    if not text or _SENSITIVE_REQUEST.search(text):
        return None
    text = _EMAIL.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _PHONE.sub(" ", text)
    text = _LONG_NUMBER.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(" .,:;-_")
    return text[:200] if len(text) >= 3 else None

def keywords(text):
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if w not in _STOP and (len(w) > 1 or w.isdigit())]


def build_query(message, history=None):
    """Turn the user's message into a search query. For short follow-ups
    ("and who was his father?") borrow the subject of the previous question."""
    kws = keywords(message)
    query = " ".join(kws)
    if history and (len(kws) <= 3 or _PRONOUNS.search(message)):
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        query = (" ".join(keywords(previous)[:8]) + " " + query).strip()
    return (query or (message or "")[:200])[:200]


def chunk_text(text, size=800):
    """Split an article into passages of roughly ``size`` characters."""
    chunks, current = [], ""
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"=+.*=+", line):  # blank or "== Heading =="
            continue
        if len(current) + len(line) + 1 <= size:
            current = (current + " " + line).strip()
            continue
        if current:
            chunks.append(current)
        while len(line) > size:
            chunks.append(line[:size])
            line = line[size:]
        current = line
    if current:
        chunks.append(current)
    return chunks


def score(passage, kws):
    if not kws:
        return 0.0
    words = set(re.findall(r"[a-z0-9]+", passage.lower()))
    return sum(1 for k in kws if k in words) / len(kws)


async def wikipedia(client, query, pages=3, lang="en"):
    base = f"https://{lang}.wikipedia.org/w/api.php"
    response = await client.get(base, headers=USER_AGENT, params={
        "action": "query", "list": "search", "srsearch": query,
        "srlimit": pages, "format": "json", "formatversion": 2})
    response.raise_for_status()
    hits = response.json().get("query", {}).get("search", [])[:pages]

    async def fetch(title):
        page = await client.get(base, headers=USER_AGENT, params={
            "action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
            "titles": title, "format": "json", "formatversion": 2})
        page.raise_for_status()
        found = page.json().get("query", {}).get("pages", [])
        text = found[0].get("extract", "") if found else ""
        return {"title": title, "text": text[:30000], "origin": "Wikipedia",
                "url": f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"}

    results = await asyncio.gather(*(fetch(h["title"]) for h in hits), return_exceptions=True)
    return [r for r in results if isinstance(r, dict) and r["text"]]


def _clean(fragment):
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def parse_duckduckgo(page_html, limit=4):
    anchors = list(re.finditer(r'<a\s[^>]*class="[^"]*result__a[^"]*"[^>]*>(.*?)</a>', page_html, re.S))
    snippets = list(re.finditer(r'<a\s[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>', page_html, re.S))
    results = []
    for i, anchor in enumerate(anchors):
        end = anchors[i + 1].start() if i + 1 < len(anchors) else len(page_html)
        snippet = next((s for s in snippets if anchor.end() <= s.start() < end), None)
        href = re.search(r'href="([^"]+)"', anchor.group(0))
        if not href or not snippet:
            continue
        url = html.unescape(href.group(1))
        if url.startswith("//"):
            url = "https:" + url
        target = parse_qs(urlparse(url).query).get("uddg")
        if target:
            url = target[0]
        if "duckduckgo.com/y.js" in url or not url.startswith("http"):
            continue  # advertisement or junk
        text = _clean(snippet.group(1))
        if text:
            results.append({"title": _clean(anchor.group(1)) or url, "url": url,
                            "text": text, "origin": "Web"})
        if len(results) >= limit:
            break
    return results


async def duckduckgo(client, query, limit=4):
    response = await client.get("https://html.duckduckgo.com/html/",
                                params={"q": query}, headers=USER_AGENT)
    response.raise_for_status()
    return parse_duckduckgo(response.text, limit)


async def search(query, max_passages=7, client=None):
    """Return up to ``max_passages`` numbered source passages for ``query``.
    Each is {id, title, url, text, origin}. Returns [] when nothing is found
    or the network is unavailable."""
    key = query.lower().strip()
    cached = _CACHE.get(key)
    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return [dict(p) for p in cached[1]]

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=15.0, follow_redirects=True)
    try:
        wiki, web = await asyncio.gather(
            wikipedia(client, query), duckduckgo(client, query), return_exceptions=True)
    finally:
        if owns_client:
            await client.aclose()
    wiki = wiki if isinstance(wiki, list) else []
    web = web if isinstance(web, list) else []

    kws = keywords(query)
    scored = []
    for page in wiki:
        for i, chunk in enumerate(chunk_text(page["text"])):
            scored.append((score(chunk, kws) + (0.15 if i == 0 else 0.0),
                           {"title": page["title"], "url": page["url"],
                            "text": chunk, "origin": page["origin"]}))
    for item in web:
        scored.append((score(item["text"], kws) + 0.05, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)

    passages, per_source = [], {}
    for value, item in scored:
        if value <= 0.05 and passages:
            break
        if per_source.get(item["url"], 0) >= 3:
            continue
        per_source[item["url"]] = per_source.get(item["url"], 0) + 1
        passages.append(item)
        if len(passages) >= max_passages:
            break
    for number, item in enumerate(passages, 1):
        item["id"] = number

    _CACHE[key] = (time.time(), [dict(p) for p in passages])
    return passages
