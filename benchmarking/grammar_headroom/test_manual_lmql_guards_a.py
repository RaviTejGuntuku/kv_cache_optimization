"""Independent oracle probes of manually authored terminal guards, CPU only."""
import copy
import json
from pathlib import Path
import unittest
from jsonschema.validators import validator_for
from . import manual_lmql_case12 as court
from . import manual_lmql_case25 as tokens

BASE=Path('experiments/specs/20261108__schema_stress_24/schemas')


def mutations(value):
    yield value
    for replacement in [None,False,0,1,'',{},[]]:
        yield replacement
    if isinstance(value,dict):
        yield dict(value,unknown=None)
        for key,child in value.items():
            missing=dict(value);del missing[key];yield missing
            for other in mutations(child):
                candidate=copy.deepcopy(value);candidate[key]=other;yield candidate
    elif isinstance(value,list):
        yield []
        yield value+[None]
        for i,child in enumerate(value):
            for other in mutations(child):
                candidate=copy.deepcopy(value);candidate[i]=other;yield candidate


class GuardOracleTests(unittest.TestCase):
    def compare(self,task,definition,predicate,value):
        source=json.loads((BASE/('benchmark-stress-'+str(task)+'.schema.json')).read_text())
        schema={'$schema':source['$schema'],'definitions':source['definitions'],
            '$ref':'#/definitions/'+definition}
        oracle=validator_for(schema)(schema)
        self.assertTrue(oracle.is_valid(value),(definition,list(oracle.iter_errors(value))))
        self.assertTrue(predicate(value),definition)
        for candidate in mutations(value):
            with self.subTest(task=task,definition=definition,candidate=candidate):
                self.assertEqual(bool(predicate(candidate)),oracle.is_valid(candidate))

    def test_court_records_and_branch_boundaries(self):
        g='00000000-0000-0000-0000-000000000000'
        org={'organisasjonsnummer':'123456789','navn':''}
        employee={'etternavn':'','fornavn':'','tittel':'','kontakt':{'telefonnummer':'+1,'}}
        law={'lovbudStreng':''}
        length={'antallAar':21,'antallMaaneder':99,'antallDager':999,'antallTimer':1}
        duration={'lengde':length}
        right={'hjemmel':law,'varighet':duration,'sperrefrist':{'ubestemtTid':False},'tekst':''}
        condition={'paragraf':'','tekst':'','detaljer':'','beskrivelse':''}
        reactions={'fengsel':{'straff':length,'betinget':{},'proevetid':{},'saervilkaar':[condition],'fradrag':{}},
            'bot':{'beloep':-1,'proevetid':{},'saervilkaar':[],'subsidaerFengselsstraff':{}},
            'samfunnsstraff':{'straff':{},'gjennomfoeringstid':{},'subsidaerFengselsstraff':{},'fradrag':{},'vilkaar':''},
            'ungdomsstraff':{'straff':{},'subsidaerFengselsstraff':{},'fradrag':{}},
            'rettighetstap':[right],'rettighetstapMotorvogn':[right],'rettighetstapTransport':[right],
            'inndragning':[{'hjemmel':law,'beloep':-1,'beskrivelse':'','tilfaller':'','alternativBelopForGjenstand':False}], 'annet':{'tekst':''}}
        personid={'idType':'DNUMMER','verdi':'00000000000'}
        person={'internId':'x','etternavn':'','fornavn':'','identitetsnummer':personid,
            'tilleggsId':[personid],'foedselsdato':'','kjoenn':'MANN','statsborgerskap':[{'kode':'NOR','navn':''}]}
        company={'internId':'x','organisasjonsnummer':'123456789','navn':''}
        result={'basissakId':'x','lovbudKombinert':{'lovbud':[law,{'lovbudId':'x'}]},'grunnlagstekst':'','resultatType':'SKYLDIG'}
        delivery={'forkynt':False,'kommentar':'','erklaeringsType':'ANKET'}
        judgment={'personForetak':{'person':person},'resultat':[result],'reaksjoner':reactions,'forkynning':delivery}
        cases=[('lengde',court.lengde,length),('varighet',court.varighet,duration),('varighet',court.varighet,{'ubestemtTid':False}),
            ('lovbud',court.lovbud,law),('lovbud',court.lovbud,{'lovbudId':'x'}),('lovbudKombinert',court.lovbudkombinert,{'lovbud':[law]}),
            ('saervilkaar',court.saervilkaar,condition),('reaksjonsType',court.reaksjoner,reactions),
            ('forkynning',court.forkynning,delivery),('kontaktInfoPerson',court.kontakt,employee['kontakt']),('ansattPerson',court.ansatt,employee),
            ('organisasjon',court.organisasjon,org),('forsendelse',court.forsendelse,{'meldingsId':g+'\n','sendtTid':'','avsender':{'organisasjon':org,'person':employee},'mottaker':{'organisasjon':org}}),
            ('dokument',court.dokument,{'internId':'ab','forsendelse':{'mimeType':'','sjekksum':'','uri':''},'overskrift':'ab','skrevetDato':'','kategori':{'kode':'','navn':''}}),
            ('personIdentifikator',court.personid,personid),('privatPerson',court.privatperson,person),('foretak',court.foretak,company),
            ('personForetak',court.personforetak,{'person':person}),('personForetak',court.personforetak,{'foretak':company}),
            ('basissakResultat',court.basissak,result),('personForetakAvgjoerelse',court.personavgjoerelse,judgment),
            ('avgjoerelse',court.avgjoerelse,{'avgjoerelseId':g,'avgjoerelseIdForrigeInstans':g,'avsagtDato':'','kravId':g,'opprinneligKravId':g,'avgjoerelsePrSiktetTiltalt':[judgment]}),
            ('saksInformasjon',court.saksinformasjon,{'saksnummer':'','straffesaksnummer':'abc','rettsmoeter':[{'rettsmoeteTidFra':'','rettsmoeteTidTil':''}]})]
        for definition,predicate,value in cases:
            self.compare(12,definition,predicate,value)

    def test_token_records_extensions_and_unicode(self):
        token={'chainId':1,'address':'0x'+'a'*40+'\n','decimals':255,'name':'😀','symbol':'é',
            'logoURI':'','tags':['é','x\n'],'extensions':{'é':{'nested':{'leaf':None}},'bool':False,'num':-1,'text':'😀'}}
        for definition,predicate,value in [('Version',tokens.version,{'major':0,'minor':1,'patch':2}),
            ('TagIdentifier',tokens.tagid,'é\n'),('ExtensionIdentifier',tokens.extensionid,'é'),
            ('ExtensionPrimitiveValue',tokens.primitive,'😀'),('ExtensionValue',tokens.extension,{'a':{'b':None}}),
            ('ExtensionMap',tokens.extensionmap,token['extensions']),('TagDefinition',tokens.tagdefinition,{'name':'é ','description':'é.,:'}),
            ('TokenInfo',tokens.token,token)]:
            self.compare(25,definition,predicate,value)
        self.assertFalse(tokens.extension({'a':{'b':{'c':None}}}))
        self.assertTrue(tokens.keywords(['é','é\n']))
        self.assertFalse(tokens.keywords(['é','é']))
        self.assertTrue(tokens.token(dict(token,name='',symbol='')))


if __name__=='__main__':
    unittest.main()
