"""Reproduce custom-format results from a pinned JSONSchemaBench evaluator."""
import argparse
import ast
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from jsonschema import Draft202012Validator, FormatChecker
from ipaddress import IPv4Address, IPv6Address
from uuid import UUID


def main():
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path);args=parser.parse_args()
    source=args.source.read_text();tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'ipv4_check','ipv6_check','uuid_check'}]
    assert len(nodes)==3
    env=dict(FormatChecker=FormatChecker,IPv4Address=IPv4Address,IPv6Address=IPv6Address,UUID=UUID,format_checker=FormatChecker())
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(args.source),'exec'),env)
    rows=[]
    for fmt,value in [('ipv4','192.168.1.10'),('ipv6','::1'),('uuid','123e4567-e89b-12d3-a456-426614174000'),('email','not-an-email')]:
        s={'type':'string','format':fmt}
        rows.append(dict(format=fmt,instance=value,upstream_valid=Draft202012Validator(s,format_checker=env['format_checker']).is_valid(value),stock_valid=Draft202012Validator(s,format_checker=FormatChecker()).is_valid(value)))
    output=dict(source_commit='8003e8405c4d8d8b327b1eb472c9856297d75493',source_sha256=hashlib.sha256(source.encode()).hexdigest(),jsonschema_version=version('jsonschema'),installed_format_checkers=sorted(FormatChecker().checkers),rows=rows)
    Path('docs/benchmark_format_oracle_check.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
