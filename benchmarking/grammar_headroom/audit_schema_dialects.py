"""Check saved corpus schema syntax under its declared dialect (default 2020-12)."""
import json
import warnings
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import urlsplit
from jsonschema import Draft4Validator, Draft6Validator, Draft7Validator, Draft201909Validator, Draft202012Validator
from jsonschema.validators import validator_for
from .audit_conservative_conditionals import schemas


def main():
    rows=[];by=defaultdict(Counter)
    for m,s in schemas():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            cls=validator_for(s)
        # Explicit loader configuration for versioned official URI aliases.
        # Do not guess a version for /schema, custom metaschemas or malformed URIs.
        declared=s.get('$schema') if isinstance(s,dict) else None
        uri=urlsplit(declared or '')
        aliases={'/draft-04/schema':Draft4Validator,'/draft-06/schema':Draft6Validator,'/draft-07/schema':Draft7Validator,'/draft/2019-09/schema':Draft201909Validator,'/draft/2020-12/schema':Draft202012Validator}
        alias=bool(caught and uri.scheme in ('http','https') and uri.netloc=='json-schema.org' and not uri.fragment and not uri.query and uri.path in aliases)
        if alias:cls=aliases[uri.path];caught=[]
        row={k:m[k] for k in ('benchmark','id','schema_sha256')}
        row['versioned_uri_alias']=alias
        row.update(declared_dialect=s.get('$schema') if isinstance(s,dict) else None,validator=cls.__name__)
        if caught:
            row.update(status='unrecognized_dialect',error=str(caught[0].message))
        else:
            # Disable the Python regex-format checker: it cannot establish
            # validity of the standard's ECMA regex dialect. Audit regexes separately.
            e=next(cls(cls.META_SCHEMA,format_checker=None).iter_errors(s),None)
            if e is None:row['status']='valid_schema'
            else:row.update(status='invalid_schema',error=e.message,path=list(e.absolute_path))
        rows.append(row);by[m['benchmark']][row['status']]+=1
        if len(rows)%1000==0:print('checked',len(rows),flush=True)
    out=dict(default_dialect='https://json-schema.org/draft/2020-12/schema',note='Metaschema structure only; regex-format checking disabled to avoid Python/ECMA conflation. Does not validate reference availability, satisfiability or generation feasibility.',total=dict(Counter(r['status'] for r in rows)),by_benchmark={k:dict(v) for k,v in by.items()},rows=rows)
    Path('docs/schema_dialect_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out['total'])

if __name__=='__main__':main()
