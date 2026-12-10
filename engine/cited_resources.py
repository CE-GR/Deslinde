"""Index literal resource pointers in the submitted main PDF, without web search.

This is a recovery queue, not evidence or an external-source approval engine.
No download, model inference or verdict modification occurs here.
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit

URL_RE = re.compile(r"(?:https?://|\bwww\.)[^\s<>\"{}]+", re.I)
ACCESSION_RE = re.compile(r"\b(?:GSE\d{3,}|GSM\d{3,}|GSE[A-Z]*\d+|SRP\d+|PRJNA\d+|phs\d{6}(?:\.v\d+\.p\d+)?|syn\d{5,}|EGAS\d+)\b", re.I)
SUPPLEMENT_RE = re.compile(r"\b(?:tables?|fig(?:ure)?s?)\s+S\d+(?:\s*(?:to|[-–])\s*S?\d+)?", re.I)
DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.I)
ASSESSMENT_RE = re.compile(r"\b(?:retractions?|errat(?:um|a)|corrigendum|corrections?|peer[ -]?reviews?|commentar(?:y|ies)|published re-?analys[ie]s|replication study)\b", re.I)


def discover_resources(bundles) -> dict:
    papers = []
    for bundle in bundles:
        resources = {}
        pages = bundle.main_pdf.pages if bundle.main_pdf else []
        for page in pages:
            for kind, pattern in (("url", URL_RE), ("doi", DOI_RE), ("accession", ACCESSION_RE), ("supplement_reference", SUPPLEMENT_RE)):
                for match in pattern.finditer(page.text):
                    value = match.group().rstrip(".,;)")
                    end = match.end()
                    resolved_url = None
                    normalizations = []
                    if kind == "url":
                        # Repair only an unambiguous path after a slash at a line
                        # break; never concatenate arbitrary neighboring prose.
                        continuation = re.match(r"[ \t]*\n[ \t]*([A-Za-z0-9_./%~-]+\.(?:html?|csv|tsv|xlsx?|zip|pdf|gz))(?![\w/])", page.text[end:], re.I)
                        if value.endswith('/') and continuation:
                            end += continuation.end()
                            value = page.text[match.start():end]
                            normalizations.append('line_break_after_path_slash')
                        resolved_url = re.sub(r'\s+', '', value)
                        if resolved_url.lower().startswith('www.'):
                            resolved_url = 'https://' + resolved_url
                            normalizations.append('https_scheme_assumed_requires_resolution')
                        try:
                            parsed = urlsplit(resolved_url)
                            if not parsed.hostname or parsed.username or parsed.password:
                                continue
                        except ValueError:
                            continue
                    context = page.text[max(0, match.start()-140):end+140]
                    key = (kind, value)
                    record = resources.setdefault(key, {
                        "kind": kind, "literal_pointer": value,
                        "status": "candidate_requires_source_resolution",
                        "retrieved": False, "used_as_evidence": False,
                        "locations": [],
                    })
                    if kind == 'url':
                        record.update(resolution_candidate=resolved_url, normalization=normalizations)
                    rel_path = getattr(bundle.main_pdf, 'rel_path', 'paper.pdf')
                    citation = (bundle.registry.register_citation(rel_path, f'p.{page.page}') if hasattr(bundle, 'registry')
                                else f'[{bundle.paper_id} | {rel_path} p.{page.page}]')
                    record["locations"].append({
                        "file": rel_path, "page": page.page, "citation": citation,
                        "context": context,
                        "source_sha256": bundle.file_hashes.get(rel_path),
                    })
                    if ASSESSMENT_RE.search(context):
                        record["status"] = "external_assessment_not_eligible_for_retrieval"
        papers.append({"paper_id": bundle.paper_id, "resources": list(resources.values())})
    return {
        "schema_version": 2,
        "scope": "Literal pointers from main PDF, including www and unambiguous line breaks after a path slash. Other wrapped URLs and implicit citations may be omitted.",
        "policy": "Official-folder materials are allowed. External data/code/supplements must be cited by the paper. External assessments are excluded.",
        "automatic_downloads": False,
        "limitation": "A pointer does not establish availability, license, identity or relevance. Resolve and record these before using any downloaded file.",
        "papers": papers,
    }
