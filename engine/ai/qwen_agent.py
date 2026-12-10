"""Local Qwen transport for the existing bounded tools; never executes model code.

Uses a dedicated loopback server, owned by this run. No credentials or downloads.
The model is used on extracted text; this agent does not claim visual inspection.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

from engine.paths import RAIZ
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from engine.ai.gemini_client import GeminiError

PORT = 18082
BASE = f'http://127.0.0.1:{PORT}'
MODEL = 'Qwen3-VL-8B-Instruct-Q4_K_M'
PROVIDER = 'local llama.cpp'


def json_schema(schema):
    """Convert Gemini's schema dialect without altering the tool contract."""
    if not isinstance(schema, dict):
        return schema
    out = {k: v for k, v in schema.items() if k != 'nullable'}
    if 'type' in out:
        out['type'] = out['type'].lower()
    if schema.get('nullable'):
        out['type'] = [out['type'], 'null']
        if 'enum' in out:
            out['enum'] = [*out['enum'], None]
    if 'properties' in out:
        out['properties'] = {k: json_schema(v) for k, v in out['properties'].items()}
        out['additionalProperties'] = False
    if 'items' in out:
        out['items'] = json_schema(out['items'])
    return out


class QwenClient:
    provider = PROVIDER
    trace_directory = 'agente_qwen'

    def __init__(self, *, max_calls=12, timeout=240, max_output_tokens=1100):
        if max_calls < 1:
            raise ValueError('max_calls must be positive')
        self.model = MODEL
        self.max_calls, self.timeout = max_calls, timeout
        self.max_output_tokens = max_output_tokens
        self.calls = 0
        self.tokens = dict(prompt=0, output=0, thinking=0)
        self.estimated_cost_usd = 0.0
        self.usage_incomplete = False
        self.stopped = None

    def summary(self):
        return dict(provider=self.provider, model_requested=self.model,
                    model_versions=[self.model], requests_attempted=self.calls,
                    tokens=dict(self.tokens), token_scope='local inference; no external API',
                    estimated_standard_cost_usd=0.0, actual_billed_usd=0.0,
                    cost_note='No external API; electricity and hardware excluded.',
                    max_calls=self.max_calls, stop_reason=self.stopped,
                    web_search=False, usage_incomplete=self.usage_incomplete)

    def generate(self, system, context, schema):
        if self.stopped or self.calls >= self.max_calls:
            self.stopped = self.stopped or 'call_limit'
            raise GeminiError(self.stopped)
        # Bound discovery context, never shorten the original claim or tool results.
        # Full registered passages remain accessible through read_source.
        compact = dict(context)
        compact['initial_passages'] = [dict(p, text=p['text'][:1400])
                                       for p in context.get('initial_passages', [])[:4]]
        compact['available_tables'] = context.get('available_tables', [])[:12]
        compact['context_note'] = 'Initial passages and table catalogue may be truncated; use local tools. Missing text is not evidence of absence.'
        payload = dict(model='deslinde-qwen-vl', temperature=0, seed=20261208,
                       max_tokens=self.max_output_tokens,
                       messages=[dict(role='system', content=system),
                                 dict(role='user', content=json.dumps(compact, ensure_ascii=False))],
                       response_format={'type':'json_schema','json_schema':{
                           'name':'scientific_action','strict':True,'schema':json_schema(schema)}})
        body = json.dumps(payload, ensure_ascii=False).encode()
        if len(body) > 64000:
            self.stopped = 'context_limit'
            raise GeminiError(self.stopped)
        request = urllib.request.Request(BASE+'/v1/chat/completions', data=body,
                                         headers={'Content-Type':'application/json'})
        started = time.monotonic()
        self.calls += 1
        print(f'Qwen: local inference {self.calls}/{self.max_calls}…', flush=True)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = json.load(response)
        except urllib.error.HTTPError as exc:
            self.stopped = f'http_{exc.code}'
            exc.close()
            raise GeminiError(self.stopped) from None
        except Exception as exc:
            self.stopped = 'local_transport_error'
            self.usage_incomplete = True
            raise GeminiError(self.stopped, type(exc).__name__) from None
        usage = raw.get('usage', {})
        self.usage_incomplete |= not bool(usage)
        self.tokens['prompt'] += int(usage.get('prompt_tokens', 0))
        self.tokens['output'] += int(usage.get('completion_tokens', 0))
        choices = raw.get('choices', [])
        if not choices or choices[0].get('finish_reason') != 'stop':
            raise GeminiError('incomplete_response')
        try:
            answer = json.loads(choices[0]['message']['content'])
        except (ValueError, TypeError, KeyError):
            raise GeminiError('invalid_json') from None
        if not isinstance(answer, dict):
            raise GeminiError('invalid_json_object')
        return dict(proposal=answer, model_version=self.model, usage=usage,
                    estimated_standard_cost_usd=0.0,
                    elapsed_seconds=round(time.monotonic()-started, 3),
                    request_sha256=hashlib.sha256(body).hexdigest(), request=payload)


@contextmanager
def qwen_server(out_dir):
    """Start and stop only our own server; never interfere with existing readers."""
    root = RAIZ
    qwen_dir = root / 'models' / 'qwen'
    model_dir = qwen_dir / 'Qwen3-VL-8B-Instruct'
    manifest = json.loads((model_dir/'manifest.json').read_text())
    runtime_path = Path(manifest['runtime_path'])
    # Accept the earlier workstation manifest as well as the English package path.
    if runtime_path.parts and runtime_path.parts[0] == 'modelos_locales':
        runtime_path = Path(*runtime_path.parts[1:])
    binary = qwen_dir / runtime_path
    # Verify actual installed weights and runtime before giving the model name.
    print('Qwen: checking local weights and runtime…', flush=True)
    for path, expected in [(binary, manifest['runtime_binary_sha256'])] + [
            (model_dir/e['name'], e['sha256']) for e in manifest['files'] if e['name'].endswith('.gguf')]:
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise RuntimeError('Qwen: modified file: '+path.name)
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1', PORT)) == 0:
            raise RuntimeError(f'Qwen: port {PORT} is occupied; refusing to reuse a server with unknown identity.')
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    process = None
    started = time.monotonic()
    with (directory/'qwen_servidor.log').open('w') as log:
        try:
            process = subprocess.Popen([sys.executable, str(root/'tools/start_qwen_vl_8b.py'),
                                        '--port', str(PORT)], stdout=log, stderr=subprocess.STDOUT)
            while time.monotonic()-started < 150:
                if process.poll() is not None:
                    raise RuntimeError('Qwen failed to start; see qwen_servidor.log (memory/runtime).')
                try:
                    with urllib.request.urlopen(BASE+'/health', timeout=2) as response:
                        ready = json.load(response).get('status') == 'ok'
                except (urllib.error.URLError, TimeoutError, OSError):
                    ready = False
                if ready:
                    print('Qwen3-VL-8B: server ready; local agent enabled.', flush=True)
                    yield dict(model=MODEL, manifest=manifest, endpoint=BASE,
                               startup_seconds=round(time.monotonic()-started, 3),
                               input_mode='extracted text', gpu_layers=24)
                    return
                if int(time.monotonic()-started) % 10 == 0:
                    print('Qwen: loading the model…', flush=True)
                time.sleep(1)
            raise RuntimeError('Qwen startup timed out; see qwen_servidor.log.')
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
