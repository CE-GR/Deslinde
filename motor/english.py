"""English presentation of legacy engine messages, without changing evidence.

The verifier operates on its original objects. This module produces detached
presentation copies; it never decides verdicts or rewrites source quotations,
identifiers, input files, numerical values, or evidence coordinates.
"""
from dataclasses import fields, is_dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re

_MESSAGES = json.loads(Path(__file__).with_name('english_messages.json').read_text(encoding='utf-8'))
# Use a single pass: translated output is never translated a second time within
# the same call. Longest matches keep complete statements ahead of fragments.
_PATTERN = re.compile('|'.join(re.escape(key) for key in sorted(_MESSAGES, key=len, reverse=True)))
_QUOTED_MESSAGES = re.compile('|'.join(re.escape(key) for key in sorted(_MESSAGES, key=len, reverse=True)
    if ('«' in key and '»' in key) or (len(key) > 40 and any(c in key for c in ('`', '«', '»')))))
_SOURCE_SPANS = re.compile(r'\[[^\]\n]*\|[^\]\n]+\]|`[^`\n]+`|«[^»]*»')
_PROTECTED = {
    'verdict', 'rubric_verdict', 'verdict_schema', 'mapping', 'verdict_totals',
    'claim_text', 'measurable_core', 'comparative_clause', 'text', 'excerpt', 'context', 'quote', 'snippet',
    'source_citation', 'source_citations', 'evidence_citations', 'citations', 'citation',
    'paper_id', 'title', 'doi', 'url', 'file', 'files', 'file_hashes', 'rel_path',
    'collection_root', 'collection_name', 'input', 'output', 'input_dir', 'output_dir',
    'variables', 'field_names', 'row_labels', 'column_labels', 'registry', 'registries',
    'source', 'source_file', 'source_path', 'path', 'trace_file', 'filename',
    'literal_pointer', 'literal_trigger', 'requested_literal', 'locator',
    'column', 'columns', 'matching_columns', 'column_names', 'group', 'groups',
    'label', 'labels', 'role', 'decision', 'status', 'code', 'category', 'tags',
    'operator', 'operation', 'measurement_id', 'model', 'model_requested',
    'model_version', 'model_hashes', 'model_name', 'schema_query_tokens',
}


@lru_cache(maxsize=8192)
def english_text(value: str) -> str:
    """Translate authored narrative only. Preserve unknown text exactly."""
    if value in _MESSAGES:
        return _MESSAGES[value]
    protected = []
    def stash(match):
        literal = match.group()
        if literal[0] in ('`', '«'):
            protected.append(literal[1:-1])
            return literal[0] + f"\ue000{len(protected)-1}\ue001" + literal[-1]
        protected.append(literal)
        return f"\ue000{len(protected)-1}\ue001"
    # Translate known authored templates before protecting variable quotations.
    # Exact source fields never enter this function through the public view.
    text = re.sub(r"\[[^\]\n]*\|[^\]\n]+\]", stash, value)
    text = _QUOTED_MESSAGES.sub(lambda match: _MESSAGES[match.group()], text)
    text = _SOURCE_SPANS.sub(stash, text)
    text = _PATTERN.sub(lambda match: _MESSAGES[match.group()], text)
    text = text.replace("=sí", "=yes")
    return re.sub(r"\ue000(\d+)\ue001", lambda match: protected[int(match[1])], text)


def english_presentation(value, field_name=''):
    """Return a detached English view, leaving legacy/source fields unchanged."""
    if field_name in _PROTECTED or field_name.endswith(('_path', '_paths', '_file', '_files', '_dir', '_dirs', '_id', '_ids', '_sha256', '_hash')):
        return value
    if isinstance(value, str):
        text = (value.replace(' reporta los siguientes hallazgos principales:', ' reports the following main findings:', 1)
                if field_name == 'summary_150w' else english_text(value))
        if field_name == 'summary_150w' and len(text.split()) > 150:
            text = ' '.join(text.split()[:149]) + '…'
        return text
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{f.name: english_presentation(getattr(value, f.name), f.name) for f in fields(value)})
    if isinstance(value, dict):
        return {key: (english_text(item) if field_name == 'statistical_reanalyses' and key == 'title' and isinstance(item, str)
                     else english_presentation(item, str(key))) for key, item in value.items()}
    if isinstance(value, list):
        return [english_presentation(item, field_name) for item in value]
    if isinstance(value, tuple):
        return tuple(english_presentation(item, field_name) for item in value)
    return value
