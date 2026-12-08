"""Frozen instruction-only prompt candidates; no runtime rewriting or formatting."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

VERSION = 'semantic-prompt-template-v1'
DEFAULT_TEMPLATE = Path(__file__).resolve().parents[1] / 'experiments/specs/prompt_optimization_tacc/typed_seed_template.json'
DEFAULT_TEMPLATE_SHA = '5d7839d99f8a77970e2170d9f2a9fc8ffe78d097479d1f948343abc9a94b5030'
KINDS = ('category', 'value', 'optional_value', 'simple_list', 'scalar_map', 'group')
MAX_COMPONENT_CHARS = 2048
MAX_TOTAL_CHARS = 8192
LOCAL_RENDERERS = ('deterministic-local-v1', 'deterministic-local-v2-scalar',
                   'deterministic-local-v2-presence', 'deterministic-local-v2-order',
                   'deterministic-local-v2-combined', 'deterministic-local-v3', 'deterministic-local-v4')


def validate_candidate(candidate):
    if not isinstance(candidate, dict) or set(candidate) - {'initial_instruction', *KINDS}:
        raise ValueError('INVALID_TEMPLATE_COMPONENTS')
    for text in candidate.values():
        if not isinstance(text, str):
            raise ValueError('TEMPLATE_TEXT_REQUIRED')
        if len(text) > MAX_COMPONENT_CHARS:
            raise ValueError('TEMPLATE_COMPONENT_TOO_LONG')
        if any(ord(c) < 32 and c not in '\n\t\r' for c in text):
            raise ValueError('TEMPLATE_CONTROL_CHARACTER')
    if sum(map(len, candidate.values())) > MAX_TOTAL_CHARS:
        raise ValueError('TEMPLATE_TOTAL_TOO_LONG')


@dataclass(frozen=True)
class TemplateBundle:
    initial_instruction: str = ''
    instructions: tuple[tuple[str, str], ...] = ()
    renderer: str = 'legacy'

    def __post_init__(self):
        if self.renderer not in {'legacy', *LOCAL_RENDERERS}:
            raise ValueError('UNKNOWN_PROMPT_RENDERER')
        if self.renderer != 'legacy' and self.instructions:
            raise ValueError('LOCAL_RENDERER_USES_FIXED_STEMS')
        if not isinstance(self.instructions, tuple) or any(
                not isinstance(pair, tuple) or len(pair) != 2 for pair in self.instructions):
            raise ValueError('IMMUTABLE_TEMPLATE_INSTRUCTIONS_REQUIRED')
        keys = [key for key, _ in self.instructions]
        if len(keys) != len(set(keys)) or set(keys) - set(KINDS):
            raise ValueError('INVALID_TEMPLATE_COMPONENTS')
        validate_candidate(dict(self.instructions, initial_instruction=self.initial_instruction))
        object.__setattr__(self, 'instructions', tuple(sorted(self.instructions)))

    @classmethod
    def from_candidate(cls, candidate):
        validate_candidate(candidate)
        return cls(candidate.get('initial_instruction', ''),
                   tuple((kind, candidate[kind]) for kind in KINDS if kind in candidate))

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) - {'version','initial_instruction','instructions','renderer'} or not {'version','initial_instruction','instructions'} <= set(data):
            raise ValueError('INVALID_TEMPLATE_BUNDLE')
        if data['version'] != VERSION or not isinstance(data['instructions'], dict):
            raise ValueError('INVALID_TEMPLATE_BUNDLE_VERSION_OR_INSTRUCTIONS')
        if set(data['instructions']) - set(KINDS):
            raise ValueError('INVALID_TEMPLATE_COMPONENTS')
        return cls(data['initial_instruction'], tuple(data['instructions'].items()), data.get('renderer', 'legacy'))

    def to_dict(self):
        data = dict(version=VERSION, initial_instruction=self.initial_instruction,
                    instructions=dict(self.instructions))
        if self.renderer != 'legacy':
            data['renderer'] = self.renderer
        return data

    @property
    def sha256(self):
        wire=json.dumps(self.to_dict(),ensure_ascii=False,sort_keys=True,separators=(',',':'))
        return hashlib.sha256(wire.encode()).hexdigest()

    def instruction(self, kind, default):
        return dict(self.instructions).get(kind, '') or default


def load_template_bundle(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('DUPLICATE_TEMPLATE_KEY')
            result[key] = value
        return result
    return TemplateBundle.from_dict(json.loads(Path(path).read_text(),object_pairs_hook=pairs))


def default_template_bundle():
    bundle = load_template_bundle(DEFAULT_TEMPLATE)
    if bundle.sha256 != DEFAULT_TEMPLATE_SHA:
        raise ValueError('DEFAULT_PROMPT_TEMPLATE_CHANGED')
    return bundle
