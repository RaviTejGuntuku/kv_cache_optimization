"""Local-only accuracy scoring with enclosing Markdown code fences removed."""
import argparse
import json
import re
from pathlib import Path
from benchmarking.grammar_headroom.bfcl_adapter import load_checker
from benchmarking.grammar_headroom.stream_analyze import score


def strip_fences(text):
    """Remove one whole-response code block; never extract or repair its body."""
    lines = text.strip().splitlines(keepends=True)
    if len(lines) < 2:
        return text
    opening = re.fullmatch(r'(`{3,}|~{3,})[^`~\r\n]*', lines[0].strip())
    if not opening:
        return text
    fence = opening[1]
    if not re.fullmatch(re.escape(fence[0]) + '{' + str(len(fence)) + ',}', lines[-1].strip()):
        return text
    return ''.join(lines[1:-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--bfcl', type=Path, required=True)
    args = parser.parse_args()
    tasks = {t['task_id']: t for t in json.loads(Path('experiments/data/schema-json-followup/tasks.json').read_text())['tasks']}
    checker, language = load_checker(args.bfcl)
    rows = []
    for record in json.loads((args.root / 'latest.json').read_text())['rows']:
        if record['phase'] == 'pilot' or not record['selected_latest']:
            continue
        output = strip_fences(record['output'])
        result = score(dict(record, output=output), tasks[record['condition']['task_id']], checker, language)
        rows.append(dict(attempt_id=record['attempt_id'], normalized_output=output,
                         fence_removed=output != record['output'],
                         normalized_errors=result.pop('errors'), **result))
    data = dict(method='Remove one enclosing Markdown code fence (backticks or tildes, optional language label). No extraction from prose or JSON repair. Incomplete outcomes stay null; raw measurements unchanged.', rows=rows)
    (args.root / 'fence-stripped-analysis.json').write_text(json.dumps(data, indent=2) + '\n')
    print(f'{len(rows)} conditions rescored; {sum(r["fence_removed"] for r in rows)} enclosing fences removed')


if __name__ == '__main__':
    main()
