import json,re
from lmql.ops.regex import Regex
cases={'capture_quoted':'"(pojo|json)"','noncapture_quoted':'"(?:pojo|json)"','unquoted':'pojo|json','capture_unquoted':'(pojo|json)','noncapture_unquoted':'(?:pojo|json)','explicit_quoted_arms':'("pojo"|"json")'}
for name,p in cases.items():
 vals=['pojo','json'] if 'unquoted' in name else ['"pojo"','"json"']
 bads=['','""','x','pjson','pojojson','po','jso'] if 'unquoted' in name else ['','""','"x"','"pojo','"json','"pojojson"']
 result={'pattern':p,'valid':{},'invalid_prefixes':{}}
 for s in vals:
  result['valid'][s]=[i for i in range(len(s)+1) if (d:=Regex(p).d(s[:i])) is None or not d.fullmatch(s[i:])]
 for s in bads:
  result['invalid_prefixes'][s]={'prefix':Regex(p).is_prefix(s),'d':getattr(Regex(p).d(s),'pattern',None),'full':Regex(p).fullmatch(s)}
 print(json.dumps({name:result}))
