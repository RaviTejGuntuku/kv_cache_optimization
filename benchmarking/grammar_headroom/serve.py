"""Loopback-only trace viewer; serves only UI assets and locally verified exports."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,unquote


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--port',type=int,default=8766);a=ap.parse_args()
    ui=Path('tools/grammar_headroom_viewer').resolve();data=a.data.resolve()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=unquote(urlparse(self.path).path)
            if path in ('/','/index.html'):target=ui/'index.html'
            elif path=='/experiment.html':target=ui/'experiment.html'
            elif path=='/experiment-spec.md':target=Path('experiments/specs/grammar_aware_compaction_headroom/schema-json-followup.md').resolve()
            elif path in ('/summary.js','/curves.js','/study.js'):target=ui/path[1:]
            elif path.startswith('/data/'):
                target=(data/path[6:]).resolve()
                if target.parent!=data or target.suffix not in ('.json','.png','.pdf','.csv','.gz'):self.send_error(403);return
            else:self.send_error(404);return
            if not target.is_file():self.send_error(404);return
            content=target.read_bytes();self.send_response(200)
            self.send_header('Content-Type',{'md':'text/plain; charset=utf-8','html':'text/html; charset=utf-8','js':'text/javascript; charset=utf-8','json':'application/json','png':'image/png','pdf':'application/pdf','csv':'text/csv; charset=utf-8','gz':'application/json'}[target.suffix[1:]])
            if target.suffix=='.gz':self.send_header('Content-Encoding','gzip')
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)
        def log_message(self,*args):pass
    print(f'Viewer http://127.0.0.1:{a.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

if __name__=='__main__':main()
