import lmql
SOURCE = '''sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
    @lmql.query
    def child(PAIRS):
        """lmql
        P = dict(PAIRS)
        '{{"type":"OpenAttestationProofMethod","method":[METHOD]}}' where REGEX(METHOD, P['METHOD'])
        """
    @lmql.query
    def outer(PAIRS):
        """lmql
        '{{"proof":[RESULT: child(PAIRS)]}}'
        """
    "{PREFIX}"
    "[RESULT: outer(tuple(PATTERNS.items()))]"
    return context.prompt[len(PREFIX):]
'''
for kind in ['depth1','sync','async']:
 source=SOURCE.replace('outer(tuple(PATTERNS.items()))','child(tuple(PATTERNS.items()))') if kind=='depth1' else SOURCE if kind=='sync' else SOURCE.replace('def child','async def child').replace('def outer','async def outer')
 query=lmql.query_from_string(source,input_variables=['PREFIX','PATTERNS'],is_async=False)
 try:
  out=query(PREFIX='Fixture: ',PATTERNS={'METHOD':'"DID"'},model=lmql.model('random',seed=123),max_len=200)
  print(kind,repr(out),flush=True)
 except Exception as e:
  print(kind,type(e).__name__,str(e),flush=True)
