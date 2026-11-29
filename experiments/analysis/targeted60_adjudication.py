"""Apply explicit human decisions to matching outputs; never change raw scores."""
import hashlib
import json
from pathlib import Path

MANIFEST = Path('experiments/specs/targeted_semantic60/manual_review.json')

def output_hash(output):
    return hashlib.sha256(json.dumps(output, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def apply_review(task, system, output, automatic, reviews):
    decision = next((r for r in reviews if r['task'] == task and r['system'] == system and r['output_sha256'] == output_hash(output)), None)
    if decision is None:
        return automatic
    return {**automatic, 'status': decision['status'], 'passed': decision['status'] == 'semantic_pass',
            'adjudication': decision, 'automated_status': automatic['status'],
            'scoring_scope': 'Source-adjudicated output; automated diagnostics retained for audit'}

def load_reviews():
    return json.loads(MANIFEST.read_text())['decisions'] if MANIFEST.exists() else []
