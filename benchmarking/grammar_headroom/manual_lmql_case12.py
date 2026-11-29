"""Handwritten completed-component assertions for the Norwegian court schema.

No schema is loaded/interpreted here. These checks terminate the first attempt;
there is no repair, feedback to the model, resampling, or retry.
"""
import json
import re
from .structured_generation_session import ManualConstraintDeadEnd


def closed(v, required, allowed):
    return isinstance(v,dict) and set(required)<=v.keys() and v.keys()<=set(allowed)

def string(v,lo=0,hi=None):
    return isinstance(v,str) and len(v)>=lo and (hi is None or len(v)<=hi)

def integer(v,lo=None,hi=None):
    return not isinstance(v,bool) and isinstance(v,(int,float)) and (isinstance(v,int) or v.is_integer()) and (lo is None or v>=lo) and (hi is None or v<=hi)

def array(v,predicate,lo=0,hi=None):
    return isinstance(v,list) and len(v)>=lo and (hi is None or len(v)<=hi) and all(predicate(x) for x in v)

def pattern(v,expression,lo=0,hi=None):
    return string(v,lo,hi) and re.search(expression,v) is not None

def guid(v):
    return pattern(v,r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$')

def localid(v):
    return string(v,1,40)

def orgnumber(v):
    return pattern(v,r'^[0-9]+$',9,9)

def lengde(v):
    if not closed(v,[],['antallAar','antallMaaneder','antallDager','antallTimer']): return False
    if 'antallAar' in v and not integer(v['antallAar'],1,21): return False
    if 'antallMaaneder' in v and not integer(v['antallMaaneder'],1,99): return False
    if 'antallDager' in v and not integer(v['antallDager'],1,999): return False
    if 'antallTimer' in v and not integer(v['antallTimer'],1,999): return False
    return True

def varighet(v):
    if not closed(v,[],['lengde','ubestemtTid']): return False
    if ('lengde' in v)==('ubestemtTid' in v): return False
    return lengde(v['lengde']) if 'lengde' in v else isinstance(v['ubestemtTid'],bool)

def lovbud(v):
    if not closed(v,[],['lovbudId','lovbudStreng']): return False
    if ('lovbudId' in v)==('lovbudStreng' in v): return False
    return localid(v['lovbudId']) if 'lovbudId' in v else string(v['lovbudStreng'])

def lovbudkombinert(v):
    return closed(v,['lovbud'],['lovbud']) and array(v['lovbud'],lovbud,1,2)

def saervilkaar(v):
    if not closed(v,['paragraf','tekst'],['paragraf','tekst','detaljer','beskrivelse']): return False
    return all(string(x) for x in v.values())

def fengsel(v):
    if not closed(v,['straff'],['straff','betinget','proevetid','saervilkaar','fradrag']): return False
    if not lengde(v['straff']): return False
    if 'betinget' in v and not lengde(v['betinget']): return False
    if 'proevetid' in v and not lengde(v['proevetid']): return False
    if 'fradrag' in v and not lengde(v['fradrag']): return False
    return 'saervilkaar' not in v or array(v['saervilkaar'],saervilkaar)

def bot(v):
    if not closed(v,['beloep'],['beloep','proevetid','saervilkaar','subsidaerFengselsstraff']): return False
    if not integer(v['beloep']): return False
    if 'proevetid' in v and not lengde(v['proevetid']): return False
    if 'subsidaerFengselsstraff' in v and not lengde(v['subsidaerFengselsstraff']): return False
    return 'saervilkaar' not in v or array(v['saervilkaar'],saervilkaar)

def samfunnsstraff(v):
    if not closed(v,['straff'],['straff','gjennomfoeringstid','subsidaerFengselsstraff','fradrag','vilkaar']): return False
    if not lengde(v['straff']): return False
    if 'gjennomfoeringstid' in v and not lengde(v['gjennomfoeringstid']): return False
    if 'subsidaerFengselsstraff' in v and not lengde(v['subsidaerFengselsstraff']): return False
    if 'fradrag' in v and not lengde(v['fradrag']): return False
    return 'vilkaar' not in v or string(v['vilkaar'])

def ungdomsstraff(v):
    if not closed(v,['straff'],['straff','subsidaerFengselsstraff','fradrag']): return False
    return all(lengde(x) for x in v.values())

def rettighet(v):
    if not closed(v,['hjemmel','varighet'],['hjemmel','varighet','sperrefrist','tekst']): return False
    if not lovbud(v['hjemmel']) or not varighet(v['varighet']): return False
    if 'sperrefrist' in v and not varighet(v['sperrefrist']): return False
    return 'tekst' not in v or string(v['tekst'])

def inndragning(v):
    if not closed(v,['hjemmel'],['hjemmel','beloep','beskrivelse','tilfaller','alternativBelopForGjenstand']): return False
    if not lovbud(v['hjemmel']): return False
    if 'beloep' in v and not integer(v['beloep']): return False
    if 'beskrivelse' in v and not string(v['beskrivelse']): return False
    if 'tilfaller' in v and not string(v['tilfaller']): return False
    return 'alternativBelopForGjenstand' not in v or isinstance(v['alternativBelopForGjenstand'],bool)

def annet(v):
    return closed(v,['tekst'],['tekst']) and string(v['tekst'])

def reaksjoner(v):
    if not closed(v,[],['fengsel','bot','samfunnsstraff','ungdomsstraff','rettighetstap','rettighetstapMotorvogn','rettighetstapTransport','inndragning','annet']): return False
    if 'fengsel' in v and not fengsel(v['fengsel']): return False
    if 'bot' in v and not bot(v['bot']): return False
    if 'samfunnsstraff' in v and not samfunnsstraff(v['samfunnsstraff']): return False
    if 'ungdomsstraff' in v and not ungdomsstraff(v['ungdomsstraff']): return False
    for key in ['rettighetstap','rettighetstapMotorvogn','rettighetstapTransport']:
        if key in v and not array(v[key],rettighet,1): return False
    if 'inndragning' in v and not array(v['inndragning'],inndragning,1): return False
    return 'annet' not in v or annet(v['annet'])

def forkynning(v):
    if not closed(v,['forkynt'],['forkynt','kommentar','erklaeringsType']): return False
    if not isinstance(v['forkynt'],bool): return False
    if 'kommentar' in v and not string(v['kommentar']): return False
    return 'erklaeringsType' not in v or v['erklaeringsType'] in ['VEDTATT','ANKET','BETENKNINGSTID']

def kontakt(v):
    if not closed(v,[],['epost','telefonnummer']): return False
    if 'epost' in v and not string(v['epost']): return False
    return 'telefonnummer' not in v or pattern(v['telefonnummer'],r'^\+?[0-9, ,\-,\(,)]*$',3,30)

def ansatt(v):
    if not closed(v,['etternavn','fornavn','tittel'],['etternavn','fornavn','tittel','kontakt']): return False
    if not all(string(v[k]) for k in ['etternavn','fornavn','tittel']): return False
    return 'kontakt' not in v or kontakt(v['kontakt'])

def organisasjon(v):
    if not closed(v,['organisasjonsnummer'],['navn','organisasjonsnummer']): return False
    return orgnumber(v['organisasjonsnummer']) and ('navn' not in v or string(v['navn']))

def avsender(v):
    if not closed(v,['organisasjon'],['organisasjon','person']): return False
    return organisasjon(v['organisasjon']) and ('person' not in v or ansatt(v['person']))

def mottaker(v):
    return closed(v,['organisasjon'],['organisasjon']) and organisasjon(v['organisasjon'])

def forsendelse(v):
    return closed(v,['meldingsId','avsender','mottaker','sendtTid'],['meldingsId','avsender','mottaker','sendtTid']) and guid(v['meldingsId']) and avsender(v['avsender']) and mottaker(v['mottaker']) and string(v['sendtTid'])

def dokumentforsendelse(v):
    return closed(v,['mimeType','sjekksum','uri'],['mimeType','sjekksum','uri']) and all(string(x) for x in v.values())

def kodeverk(v):
    return closed(v,['kode'],['kode','navn']) and all(string(x) for x in v.values())

def dokument(v):
    if not closed(v,['internId','forsendelse','overskrift','kategori'],['internId','forsendelse','overskrift','skrevetDato','kategori']): return False
    return string(v['internId'],2,50) and dokumentforsendelse(v['forsendelse']) and string(v['overskrift'],2,260) and kodeverk(v['kategori']) and ('skrevetDato' not in v or string(v['skrevetDato']))

def personid(v):
    return closed(v,['idType','verdi'],['idType','verdi']) and v['idType'] in ['FOEDSELSNUMMER','DNUMMER','SSPNUMMER'] and pattern(v['verdi'],r'^[0-7][0-9][012389][0-9]+$',11,11)

def land(v):
    return closed(v,['kode','navn'],['kode','navn']) and pattern(v['kode'],r'^[A-Z]+$',3,3) and string(v['navn'])

def privatperson(v):
    if not closed(v,['internId','etternavn','identitetsnummer','tilleggsId','statsborgerskap'],['internId','etternavn','fornavn','identitetsnummer','tilleggsId','foedselsdato','kjoenn','statsborgerskap']): return False
    if not localid(v['internId']) or not string(v['etternavn']) or not personid(v['identitetsnummer']): return False
    if not array(v['tilleggsId'],personid) or not array(v['statsborgerskap'],land): return False
    if 'fornavn' in v and not string(v['fornavn']): return False
    if 'foedselsdato' in v and not string(v['foedselsdato']): return False
    return 'kjoenn' not in v or v['kjoenn'] in ['KVINNE','MANN']

def foretak(v):
    return closed(v,['internId','navn'],['internId','organisasjonsnummer','navn']) and localid(v['internId']) and string(v['navn']) and ('organisasjonsnummer' not in v or orgnumber(v['organisasjonsnummer']))

def personforetak(v):
    if not closed(v,[],['person','foretak']) or ('person' in v)==('foretak' in v): return False
    return privatperson(v['person']) if 'person' in v else foretak(v['foretak'])

def basissak(v):
    if not closed(v,['lovbudKombinert','grunnlagstekst','resultatType'],['basissakId','lovbudKombinert','grunnlagstekst','resultatType']): return False
    return lovbudkombinert(v['lovbudKombinert']) and string(v['grunnlagstekst']) and v['resultatType'] in ['SKYLDIG','FRIKJENT','FRAFALT'] and ('basissakId' not in v or localid(v['basissakId']))

def personavgjoerelse(v):
    if not closed(v,['personForetak','resultat','forkynning'],['personForetak','resultat','reaksjoner','forkynning']): return False
    return personforetak(v['personForetak']) and array(v['resultat'],basissak,1) and forkynning(v['forkynning']) and ('reaksjoner' not in v or reaksjoner(v['reaksjoner']))

def avgjoerelse(v):
    if not closed(v,['avgjoerelseId','avsagtDato','opprinneligKravId','avgjoerelsePrSiktetTiltalt'],['avgjoerelseId','avgjoerelseIdForrigeInstans','avsagtDato','kravId','opprinneligKravId','avgjoerelsePrSiktetTiltalt']): return False
    if not guid(v['avgjoerelseId']) or not string(v['avsagtDato']) or not guid(v['opprinneligKravId']): return False
    if 'avgjoerelseIdForrigeInstans' in v and not guid(v['avgjoerelseIdForrigeInstans']): return False
    if 'kravId' in v and not guid(v['kravId']): return False
    return array(v['avgjoerelsePrSiktetTiltalt'],personavgjoerelse,1)

def rettsmoete(v):
    return closed(v,[],['rettsmoeteTidFra','rettsmoeteTidTil']) and all(string(x) for x in v.values())

def saksinformasjon(v):
    return closed(v,['saksnummer','straffesaksnummer','rettsmoeter'],['saksnummer','straffesaksnummer','rettsmoeter']) and string(v['saksnummer']) and string(v['straffesaksnummer'],3,30) and array(v['rettsmoeter'],rettsmoete)

def aktoerer(v):
    return closed(v,['dommer','saksbehandler'],['dommer','saksbehandler']) and ansatt(v['dommer']) and ansatt(v['saksbehandler'])

def check_component(kind,text):
    value=json.loads(text)
    valid = forsendelse(value) if kind=='forsendelse' else aktoerer(value) if kind=='aktoerer' else saksinformasjon(value) if kind=='saksInformasjon' else avgjoerelse(value) if kind=='avgjoerelse' else array(value,dokument,1)
    if not valid:
        raise ManualConstraintDeadEnd('handwritten-case12',[kind],'Completed component violates its handwritten formal assertions')
    return value
