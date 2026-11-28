"""Handwritten case A CPU execution fixtures; no evaluator examples are inputs."""
import json
from pathlib import Path
import re
import time
import unittest
import lmql
from jsonschema.validators import validator_for
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from .structured_generation_session import Session
from .structured_generation_manual import ManualAdapter


def native_json_route(value):
    """Test-only JSON lexical choices; no schema is inspected or compiled."""
    from .manual_lmql_primitives import canonical_key
    route={name:[] for name in ['HEAD','BODY','FIRST','KEY','TAIL','INTEGER','DIGITS','FRACTION','EXPONENT']}
    def visit(item):
        if isinstance(item,dict):
            route['HEAD'].append('{');route['FIRST'].append('' if item else '}')
            for index,(key,child) in enumerate(item.items()):
                route['KEY'].append(canonical_key(key));visit(child)
                route['TAIL'].append('}' if index==len(item)-1 else ',')
        elif isinstance(item,list):
            route['HEAD'].append('[');route['FIRST'].append('' if item else ']')
            for index,child in enumerate(item):
                visit(child);route['TAIL'].append(']' if index==len(item)-1 else ',')
        elif isinstance(item,str):
            route['HEAD'].append('"');route['BODY'].append(canonical_key(item)[1:])
        elif item is None or isinstance(item,bool):
            route['HEAD'].append('n' if item is None else 't' if item else 'f')
        else:
            spelling=str(item)
            if spelling.startswith('-'):
                route['HEAD'].append('-');route['INTEGER'].append(spelling[1:])
            else:
                route['HEAD'].append(spelling[0])
                if spelling[0]!='0':route['DIGITS'].append(spelling[1:])
            route['FRACTION'].append('');route['EXPONENT'].append('')
    visit(value)
    return {name:[re.escape(choice) for choice in values] for name,values in route.items()}


class GroupACpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',
            revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True)
        cls.model = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936,hidden_size=32,
            intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,
            num_key_value_heads=2,head_dim=8,max_position_embeddings=2048,
            eos_token_id=151645)).eval()
        cls.model.generation_config.eos_token_id = [151645,151643]

    def run_native_fixture(self, task, choices):
        session = Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+120)
        adapter = ManualAdapter('benchmark-stress-'+str(task),self.tokenizer,session)
        lines=[]
        for line in adapter.query_source.splitlines():
            if ' where ' in line:
                statement,constraint=line.rsplit(' where ',1)
                for var in re.findall(r'REGEX\(([A-Z_]+),',constraint):
                    if var in choices:
                        constraint+=' and REGEX('+var+',FIXTURES['+repr(var)+'])'
                line=statement+' where '+constraint
            lines.append(line)
        adapter.query=lmql.query_from_string('\n'.join(lines),
            input_variables=['PREFIX','PATTERNS','FIXTURES'],is_async=False)
        adapter.query_inputs['FIXTURES']={key:re.escape(value) for key,value in choices.items()}
        try:
            output,_=adapter.generate(session,dict(final_ids=self.tokenizer.encode(
                'Fixture: ',add_special_tokens=False)),2048)
        except Exception:
            print('FAILED_FIXTURE_CONTEXT',self.tokenizer.decode(session.ids[-160:]),flush=True)
            raise
        value=json.loads(output)
        schema=json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-'+str(task)+'.schema.json').read_text())
        self.assertEqual(list(validator_for(schema)(schema).iter_errors(value)),[])
        return value

    def test_20_both_conditional_event_branches(self):
        from .manual_lmql_primitives import JSON_PATTERNS
        previous=JSON_PATTERNS['OBJECT_NEXT']
        JSON_PATTERNS['OBJECT_NEXT']='}'
        try:
            for branch in ['transient','continuous']:
                value=self.run_native_fixture(20,{'TYPE':'"'+branch+'"',
                    'TIME':'0','INTENSITY':'0','FREQUENCY':'0', 'DURATION':'1',
                    'OPTION':'','ARRAY_END':']','OBJECT_END':'}'})
                event=value['PatternList'][0]['Pattern'][0]
                self.assertEqual(event['Type'],branch)
                if branch=='continuous':
                    self.assertEqual(len(event['Parameters']['Curve']),4)
        finally:
            JSON_PATTERNS['OBJECT_NEXT']=previous

    def test_26_empty_accounts_and_minimum_board(self):
        from . import manual_lmql_primitives as primitives
        previous=(primitives.JSON_PATTERNS['MORE'],primitives.CHAR,primitives.STRING_UNIT_OR_END)
        primitives.JSON_PATTERNS['MORE']=''
        primitives.CHAR='a'
        primitives.STRING_UNIT_OR_END='"'
        try:
            value=self.run_native_fixture(26,{'FIRST':'}','OPTION':'',
                'REPO':'"a/b"','GITHUB':'""','END':']'})
            self.assertEqual(value['accounts'],{})
            self.assertEqual(len(value['boards']),1)
        finally:
            primitives.JSON_PATTERNS['MORE'],primitives.CHAR,primitives.STRING_UNIT_OR_END=previous

    def test_12_native_terminal_guard_stops_first_attempt(self):
        from . import manual_lmql_primitives as primitives
        from .structured_generation_session import ManualConstraintDeadEnd
        previous=primitives.JSON_PATTERNS['OBJECT_FIRST']
        primitives.JSON_PATTERNS['OBJECT_FIRST']='}'
        try:
            session=Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+30)
            adapter=ManualAdapter('benchmark-stress-12',self.tokenizer,session)
            with self.assertRaises(ManualConstraintDeadEnd):
                adapter.generate(session,dict(final_ids=self.tokenizer.encode(
                    'Fixture: ',add_special_tokens=False)),128)
        finally:
            primitives.JSON_PATTERNS['OBJECT_FIRST']=previous

    def test_direct_extras_zero_and_one_member(self):
        from . import manual_lmql_primitives as primitives
        source=primitives.object_extras.lmql_code
        source=source.replace('        "[MORE]" where REGEX(MORE, P[\'MORE\'])',
            '        fixture = FIXTURES.pop(0)\n        "[MORE]" where REGEX(MORE, P[\'MORE\']) and REGEX(MORE, fixture)')
        source=source.replace('and not KEY in seen','and not KEY in seen and REGEX(KEY, KEY_FIXTURE)')
        fixture_query=lmql.query_from_string('from benchmarking.grammar_headroom.manual_lmql_primitives import JSON_PATTERNS, canonical_key, json_value\n'+source,
            input_variables=['PREFIX','EXCLUDE','FIXTURES','KEY_FIXTURE'],is_async=True)
        main_source='''sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
    "{PREFIX}"
    '{{"fixed":0'
    extra = CHILD(PREFIX=context.prompt, EXCLUDE=('fixed',), FIXTURES=STEPS, KEY_FIXTURE=KEY_PATTERN, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs['max_len'])
    "{extra}}}"
    return context.prompt[len(PREFIX):]
'''
        old={k:primitives.JSON_PATTERNS[k] for k in ['HEAD','FRACTION','EXPONENT']}
        primitives.JSON_PATTERNS.update(HEAD='0',FRACTION='',EXPONENT='')
        try:
            for values in [[''],[',','']]:
                session=Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+30)
                adapter=ManualAdapter('benchmark-stress-28',self.tokenizer,session)
                adapter.query=lmql.query_from_string(main_source,
                    input_variables=['PREFIX','CHILD','STEPS','KEY_PATTERN'],is_async=False)
                adapter.query_inputs={'CHILD':fixture_query,'STEPS':[re.escape(v) for v in values],
                    'KEY_PATTERN':re.escape('"x"')}
                output,_=adapter.generate(session,dict(final_ids=self.tokenizer.encode(
                    'Fixture: ',add_special_tokens=False)),128)
                expected={'fixed':0} if len(values)==1 else {'fixed':0,'x':0}
                self.assertEqual(json.loads(output),expected)
        finally:
            primitives.JSON_PATTERNS.update(old)

    def test_25_native_terminal_guard_stops_first_attempt(self):
        from . import manual_lmql_primitives as primitives
        from .structured_generation_session import ManualConstraintDeadEnd
        previous=(primitives.JSON_PATTERNS['OBJECT_FIRST'],primitives.CHAR,primitives.STRING_UNIT_OR_END)
        primitives.JSON_PATTERNS['OBJECT_FIRST']='}'
        primitives.CHAR='a'
        primitives.STRING_UNIT_OR_END='"'
        try:
            session=Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+30)
            adapter=ManualAdapter('benchmark-stress-25',self.tokenizer,session)
            adapter.patterns['STRING']='""'
            with self.assertRaises(ManualConstraintDeadEnd) as failure:
                adapter.generate(session,dict(final_ids=self.tokenizer.encode(
                    'Fixture: ',add_special_tokens=False)),256)
            self.assertEqual(failure.exception.path,['version'])
        finally:
            primitives.JSON_PATTERNS['OBJECT_FIRST'],primitives.CHAR,primitives.STRING_UNIT_OR_END=previous

    def test_27_native_required_record_scaffold(self):
        from .manual_lmql_case27 import P27
        previous={key:P27[key] for key in ['STRING','OBJECT_FIRST','OBJECT_NEXT','ARRAY_FIRST']}
        P27.update(STRING='""',OBJECT_FIRST='}',OBJECT_NEXT='}',ARRAY_FIRST=']')
        try:
            value=self.run_native_fixture(27,{'ID':'""','VERSION':'""','TYPE':'""'})
            self.assertEqual(value['context']['definitions'],{'schemas':{},'scopes':{}})
            self.assertEqual(value['terms'],{'pricing':{'billing':{}},'metrics':{},'guarantees':[]})
        finally:
            P27.update(previous)

    def test_12_and_25_native_positive_whole_programs(self):
        from . import manual_lmql_primitives as primitives
        primitive_source=primitives.json_value.lmql_code
        lines=[]
        for line in primitive_source.splitlines():
            if ' where ' in line:
                statement,constraint=line.rsplit(' where ',1)
                variable=re.search(r'REGEX\(([A-Z_]+),',constraint)[1]
                indent=line[:len(line)-len(line.lstrip())]
                lines.append(indent+'choice = FIXTURE_STEPS['+repr(variable)+'].pop(0)')
                line=statement+' where ('+constraint+') and REGEX('+variable+', choice)'
            lines.append(line)
        child=lmql.query_from_string('from benchmarking.grammar_headroom.manual_lmql_primitives import JSON_PATTERNS\n'+'\n'.join(lines),
            input_variables=['ROOT_HEAD','PREFIX','FIXTURE_STEPS'],is_async=True)
        bound_source=primitives.bounded_string.lmql_code.replace(
            '        "[UNIT]" where REGEX(UNIT, unit_pattern)',
            '        choice = FIXTURE_UNITS.pop(0)\n        "[UNIT]" where REGEX(UNIT, unit_pattern) and REGEX(UNIT, choice)')
        bound=lmql.query_from_string('import json\nfrom benchmarking.grammar_headroom.manual_lmql_primitives import CHAR, STRING_UNIT_OR_END, LOW_SURROGATE_OR_END, END_QUOTE\n'+bound_source,
            input_variables=['MINIMUM','MAXIMUM','PREFIX','FIXTURE_UNITS'],is_async=True)
        guid='00000000-0000-0000-0000-000000000000'
        org={'organisasjonsnummer':'123456789'}
        employee={'etternavn':'','fornavn':'','tittel':''}
        court={'forsendelse':{'meldingsId':guid,'sendtTid':'','avsender':{'organisasjon':org},'mottaker':{'organisasjon':org}},
            'aktoerer':{'dommer':employee,'saksbehandler':employee},
            'saksInformasjon':{'saksnummer':'','straffesaksnummer':'abc','rettsmoeter':[]},
            'avgjoerelse':{'avgjoerelseId':guid,'avsagtDato':'','opprinneligKravId':guid,
                'avgjoerelsePrSiktetTiltalt':[{'personForetak':{'foretak':{'internId':'x','navn':''}},
                    'resultat':[{'lovbudKombinert':{'lovbud':[{'lovbudStreng':''}]},'grunnlagstekst':'','resultatType':'SKYLDIG'}],
                    'forkynning':{'forkynt':False}}]},
            'dokumenter':[{'internId':'ab','forsendelse':{'mimeType':'','sjekksum':'','uri':''},'overskrift':'ab','kategori':{'kode':''}}]}
        tokenlist={'name':'n','timestamp':'','version':{'major':0,'minor':0,'patch':0},
            'tokens':[{'chainId':1,'address':'0x'+'0'*40,'decimals':0,'name':'','symbol':''}]}
        for task,expected,components in [(12,court,list(court.values())),
                (25,tokenlist,[tokenlist['version'],tokenlist['tokens']])]:
            with self.subTest(task=task):
                session=Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+180)
                adapter=ManualAdapter('benchmark-stress-'+str(task),self.tokenizer,session)
                lines=[]
                for line in adapter.query_source.splitlines():
                    if '= json_value(' in line:
                        line=line.replace('= json_value(','= FIXTURE_QUERY(').replace('PREFIX=context.prompt','FIXTURE_STEPS=ROUTES.pop(0), PREFIX=context.prompt')
                    if '= bounded_string(' in line:
                        line=line.replace('= bounded_string(','= BOUND_QUERY(').replace('PREFIX=context.prompt','FIXTURE_UNITS=BOUND_UNITS, PREFIX=context.prompt')
                    if ' where ' in line and 'REGEX(TIMESTAMP,' in line:
                        line+=' and REGEX(TIMESTAMP, MAIN_CHOICES["TIMESTAMP"])'
                    if ' where ' in line and 'REGEX(END,' in line:
                        line+=' and REGEX(END, MAIN_CHOICES["END"])'
                    lines.append(line)
                adapter.query=lmql.query_from_string('\n'.join(lines),is_async=False,
                    input_variables=['PREFIX','PATTERNS','FIXTURE_QUERY','ROUTES','BOUND_QUERY','BOUND_UNITS','MAIN_CHOICES'])
                routes=[native_json_route(value) for value in components]
                adapter.query_inputs.update(FIXTURE_QUERY=child,ROUTES=routes,BOUND_QUERY=bound,
                    BOUND_UNITS=[re.escape('n'),re.escape('"')],MAIN_CHOICES={'TIMESTAMP':re.escape('""'),'END':re.escape('}')})
                output,_=adapter.generate(session,dict(final_ids=self.tokenizer.encode(
                    'Fixture: ',add_special_tokens=False)),4096)
                value=json.loads(output)
                self.assertEqual(value,expected)
                schema=json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-'+str(task)+'.schema.json').read_text())
                self.assertEqual(list(validator_for(schema)(schema).iter_errors(value)),[])

    def test_28_native_minimal_scaffold(self):
        session = Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+120)
        adapter = ManualAdapter('benchmark-stress-28',self.tokenizer,session)
        choices = {'ID':'"00000000-0000-1000-8000-000000000000"','TIME':'0',
            'OPTION':'','VERDICT':'"PASSED"','CONCLUSION':'"SUCCESSFUL"',
            'DESCRIPTION_OPTION':'','METRICS_OPTION':'','LOGS_OPTION':'',
            'CUSTOM_OPTION':'','FIRST':']'}
        lines=[]
        for line in adapter.query_source.splitlines():
            if ' where ' in line:
                statement,constraint=line.rsplit(' where ',1)
                for var in re.findall(r'REGEX\(([A-Z_]+),',constraint):
                    if var in choices:
                        constraint+=' and REGEX('+var+',FIXTURES['+repr(var)+'])'
                line=statement+' where '+constraint
            lines.append(line)
        # Route fixtures intersect, rather than replace, saved native constraints.
        adapter.query=lmql.query_from_string('\n'.join(lines),
            input_variables=['PREFIX','PATTERNS','FIXTURES'],is_async=False)
        adapter.query_inputs['FIXTURES']={key:re.escape(value) for key,value in choices.items()}
        output,_=adapter.generate(session,dict(final_ids=self.tokenizer.encode(
            'Fixture: ',add_special_tokens=False)),512)
        value=json.loads(output)
        schema=json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-28.schema.json').read_text())
        self.assertEqual(list(validator_for(schema)(schema).iter_errors(value)),[])
        self.assertEqual(value['links'],[])

    def test_native_bounded_unicode_lengths(self):
        from .manual_lmql_primitives import bounded_string
        cases = [(['"'],0,0), ([r'\ud83d',r'\ude00','"'],1,1),
            ([r'\u0000',r'\u0001','"'],2,2), ([r'\ud800','"'],1,1)]
        for units,minimum,maximum in cases:
            with self.subTest(units=units,minimum=minimum,maximum=maximum):
                source = bounded_string.lmql_code
                source = source.replace('        "[UNIT]" where REGEX(UNIT, unit_pattern)',
                    '        fixture = FIXTURES.pop(0)\n        "[UNIT]" where REGEX(UNIT, unit_pattern) and REGEX(UNIT, fixture)')
                preamble = ('import json\nfrom benchmarking.grammar_headroom.manual_lmql_primitives import '
                    'CHAR, STRING_UNIT_OR_END, LOW_SURROGATE_OR_END, END_QUOTE\n')
                session = Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+120)
                adapter = ManualAdapter('benchmark-stress-28',self.tokenizer,session)
                adapter.query = lmql.query_from_string(preamble+source,
                    input_variables=['PREFIX','MINIMUM','MAXIMUM','FIXTURES'],is_async=False)
                adapter.query_inputs = {'MINIMUM':minimum,'MAXIMUM':maximum,
                    'FIXTURES':[re.escape(unit) for unit in units]}
                output,_ = adapter.generate(session,dict(final_ids=self.tokenizer.encode(
                    'Fixture: ',add_special_tokens=False)),128)
                value = json.loads(output)
                self.assertGreaterEqual(len(value),minimum)
                self.assertLessEqual(len(value),maximum)
                self.assertEqual(output,'"'+''.join(units[:-1])+'"')


if __name__ == '__main__':
    unittest.main()
