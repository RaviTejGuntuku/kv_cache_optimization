"""Load handwritten LMQL programs without translating JSON Schema."""
import hashlib
import contextlib
import io
import json
import re
from pathlib import Path
import time
import uuid

PROGRAMS = Path(__file__).resolve().parents[2] / 'experiments/specs/structured_generation_headroom/manual/lmql'
MANUAL_VERSION = 'handwritten-v2'


def score_manual(text, schema):
    """Keep raw serialization separate; ignore only one enclosing Markdown fence."""
    from .structured_generation_protocol import parse_document, score
    try:
        parse_document(text)
        raw_ok = True
    except (ValueError, TypeError):
        raw_ok = False
    fenced = re.fullmatch(r'\s*```(?:json)?[^\S\n]*\n(.*)\n```\s*', text, flags=re.DOTALL | re.IGNORECASE)
    evaluated = fenced[1] if fenced else text
    return dict(**score(evaluated, schema), raw_json_syntax_ok=raw_ok,
                interface_wrapping='markdown_fence' if fenced else None,
                evaluated_output=evaluated)


def load_schema(task):
    original_path = Path(task['schema_path'])
    original_bytes = original_path.read_bytes()
    if hashlib.sha256(original_bytes).hexdigest() != task['schema_sha256']:
        raise RuntimeError('Original schema changed: '+task['task_id'])
    original = json.loads(original_bytes)
    directory = PROGRAMS.parent
    ledger = json.loads((directory/'schema_rewrites.json').read_text())
    rewrite = ledger.get(task['task_id'])
    if rewrite is None:
        return original, original, []
    path = directory/'shared'/(task['task_id']+'.schema.json')
    return original, json.loads(path.read_text()), [dict(
        rule='handwritten_case_rewrite', path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **rewrite)]


def load_program(task_id):
    if not task_id.startswith('benchmark-stress-') or not task_id.removeprefix('benchmark-stress-').isdigit():
        raise ValueError('Unknown manual task identifier')
    path = PROGRAMS / (task_id + '.lmql')
    if not path.exists():
        # Missing authoring work is an integration blocker, not library noncoverage.
        raise RuntimeError('Handwritten LMQL program is not prepared: ' + task_id)
    import lmql
    source = path.read_text()
    diagnostics = io.StringIO()
    with contextlib.redirect_stdout(diagnostics):
        query = lmql.query_from_string(source, input_variables=['PREFIX','PATTERNS'], is_async=False)
    query.study_compiler_warnings = diagnostics.getvalue().splitlines()
    return source, query, hashlib.sha256(path.read_bytes()).hexdigest()


def load_patterns(task_id):
    path = PROGRAMS / (task_id + '.patterns.json')
    return json.loads(path.read_text()), hashlib.sha256(path.read_bytes()).hexdigest()


class ManualAdapter:
    def __init__(self, task_id, tokenizer, session, template=None):
        expected = dict(do_sample=True, temperature=.6, top_p=.95, top_k=20)
        if any(session.config.get(k) != v for k, v in expected.items()):
            raise RuntimeError('Handwritten programs require the approved Qwen sampling configuration')
        started = time.monotonic()
        if template is None:
            self.query_source, self.query, self.program_sha256 = load_program(task_id)
            self.patterns, self.patterns_sha256 = load_patterns(task_id)
        else:
            if template.task_id != task_id:
                raise RuntimeError('Warm LMQL template belongs to a different task')
            self.query_source, self.query = template.query_source, template.query
            self.program_sha256 = template.program_sha256
            self.patterns, self.patterns_sha256 = template.patterns, template.patterns_sha256
        self.task_id = task_id
        self.warnings = self.query.study_compiler_warnings
        self.query_inputs = dict(PATTERNS=self.patterns)
        self.timings = dict(compiler=time.monotonic() - started)
        started = time.monotonic()
        if template is None:
            from lmql.runtime.tokenizer import LMQLTokenizer
            from lmql.runtime.tokenizers.hf_tokenizer import TransformersTokenizer, LlamaTransformersTokenizer
            name = 'manual-study-tokenizer-' + uuid.uuid4().hex
            wrapper = LlamaTransformersTokenizer if 'LlamaTokenizer' in str(type(tokenizer)) else TransformersTokenizer
            self.native_tokenizer = LMQLTokenizer(name, tokenizer_impl=wrapper(name, tokenizer))
        else:
            self.native_tokenizer = template.native_tokenizer
        self.timings['backend_tokenizer_initialization'] = time.monotonic() - started

    def generate(self, session, reasoning, budget):
        from .structured_generation_lmtp import run_native
        return run_native(self, session, reasoning, budget)
