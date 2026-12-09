"""Retrieve public primary text for literature inspection; no model or GPU imports."""
import concurrent.futures
import hashlib
import html.parser
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
URLS = {
    'pask': 'https://arxiv.org/html/2608.28276v2',
    'cascade': 'https://arxiv.org/html/2608.06557',
    'cacheflow': 'https://arxiv.org/html/2604.25080v2',
    'tempokv': 'https://arxiv.org/html/2609.35065',
    'smoothagent': 'https://arxiv.org/html/2607.00151',
    'cachewise': 'https://arxiv.org/html/2606.16824',
    'ask_the_tool': 'https://arxiv.org/html/2609.18849',
    'continuum': 'https://arxiv.org/html/2511.02230v7',
    'survey': 'https://arxiv.org/html/2607.08057',
    'lazy_eviction': 'https://arxiv.org/html/2506.15969',
    'tracelab': 'https://arxiv.org/html/2606.30560v2',
}

class TextParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0
    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'): self.skip += 1
        if tag in ('p', 'h1', 'h2', 'h3', 'h4', 'li', 'tr'): self.parts.append('\n')
    def handle_endtag(self, tag):
        if tag in ('script', 'style'): self.skip = max(0, self.skip - 1)
    def handle_data(self, data):
        if not self.skip: self.parts.append(data)

def retrieve(item):
    name, url = item
    path = ROOT / 'primary_text' / (name + '.txt')
    if path.exists():
        return {'id': name, 'url': url, 'status': 'reused', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'KV-cache-literature-review/1.0'})
        with urllib.request.urlopen(req, timeout=35) as response: data = response.read()
        parser = TextParser(); parser.feed(data.decode('utf-8'))
        text = '\n'.join(' '.join(x.split()) for x in ''.join(parser.parts).splitlines() if x.strip())
        path.write_text(text)
        return {'id': name, 'url': url, 'status': 'retrieved', 'characters': len(text), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    except Exception as error:
        return {'id': name, 'url': url, 'status': 'failed', 'error': str(error)}

if __name__ == '__main__':
    (ROOT / 'primary_text').mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(retrieve, URLS.items()))
    (ROOT / 'retrieval_manifest.json').write_text(json.dumps(results, indent=2) + '\n')
    for result in results: print(result['id'], result['status'], result.get('characters', ''))
