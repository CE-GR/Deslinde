"""Conservative prose reconstruction; original PDF pages remain untouched.

Only adjacent prose fragments with a lowercase continuation are joined.
Every join retains the two literal fragments and page numbers for audit.
This does not repair column order or infer missing words with a model.
"""
from __future__ import annotations

import re


FOOTER = re.compile(
    r"(?im)^[ \t]*(?:Sciencexpress[ \t]*)?/[ \t]*www\.sciencexpress\.org[ \t]*/"
    r"[^\n]*?/\s*Page\s+\d+\s*/\s*10\.\d{4,9}/[^\s]+[ \t]*$"
)
ABBREVIATION = re.compile(r"\b(?:Figs?|No|vs|et al|Dr|Prof|Vol|Suppl|Eq|Ref|Table)\.", re.I)
BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9(“"])')
SECTION = re.compile(
    r"(?im)^\s*(?:(?:\d+[. ]+)?(?:abstract|introduction|background|methods|materials(?: and methods)?|"
    r"results|discussion|conclusions?|references|bibliography|supporting online material)|"
    r"(?:table|fig(?:ure)?\.?)\s+S?\d+\b[^\n]*)\s*$"
)


def clean_editorial_lines(text: str) -> str:
    return FOOTER.sub("", text)


def protect_abbreviations(text: str) -> str:
    # One character per dot: sentence offsets remain offsets in original text.
    return ABBREVIATION.sub(lambda m: m.group()[:-1] + "\ue000", text)


def join_page_continuations(pages, bodies, blocked_after=()):
    """Return derived bodies + provenance. Never mutate PageRecord objects.

    Reject section/table/caption boundaries, non-consecutive pages, complete
    sentences, short fragments, and uncertain/large continuations. Coverage is
    deliberately limited: uppercase continuations remain separate.
    """
    result = {p.page: clean_editorial_lines(bodies[p.page]) for p in pages}
    joins = []
    consumed = set()
    for left, right in zip(pages, pages[1:]):
        if right.page != left.page + 1 or left.page in blocked_after or left.page in consumed:
            continue
        if any(re.search(r"references|bibliography|methods", s, re.I)
               for p in (left, right) for s in getattr(p, "sections_found", [])):
            continue
        a, b = result[left.page].rstrip(), result[right.page].lstrip()
        if not a or not b or not re.search(r"[a-z]$", a) or not re.match(r"[a-z]", b):
            continue
        bounds = list(BOUNDARY.finditer(protect_abbreviations(a)))
        tail = a[bounds[-1].end():] if bounds else a
        tail = re.sub(r'\A\s*(?:abstract|results|discussion|conclusions?)\s*\n', '', tail, flags=re.I)
        stop = BOUNDARY.search(protect_abbreviations(b))
        if stop is None:
            continue
        prefix = b[:stop.start()]
        if not (8 <= len(tail.split()) <= 200 and 3 <= len(prefix.split()) <= 120):
            continue
        if SECTION.search(tail) or SECTION.search(prefix) or re.search(r"\n\s*\n", prefix):
            continue
        # Layout-aligned table rows are not flowing prose.
        if re.search(r"\S[ \t]{3,}\S", prefix):
            continue
        combined = " ".join((tail + " " + prefix).split())
        result[left.page] = a + " " + prefix
        result[right.page] = b[stop.end():]
        consumed.add(right.page)
        joins.append({"pages": [left.page, right.page], "text": combined,
                      "fragments": [{"page": left.page, "text": tail},
                                    {"page": right.page, "text": prefix}],
                      "rule": "adjacent_unfinished_prose_lowercase_continuation"})
    return result, joins
