"""Build literature/pruning artifacts locally with ReportLab; no experiment execution."""
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether

from research_content import SOURCES, REJECTIONS, STUDIES

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/'existing_data_audit.json').read_text())
STYLES = getSampleStyleSheet()
STYLES.add(ParagraphStyle(name='TitleKV', fontName='Helvetica-Bold', fontSize=24, leading=28, textColor=colors.HexColor('#103c4a'), spaceAfter=18))
STYLES.add(ParagraphStyle(name='DeckKV', fontSize=12, leading=17, textColor=colors.HexColor('#3e5960'), spaceAfter=15))
STYLES.add(ParagraphStyle(name='BodyKV', fontSize=10, leading=13.5, spaceAfter=8))
STYLES.add(ParagraphStyle(name='SmallKV', fontSize=8.5, leading=11.5, spaceAfter=6))
STYLES.add(ParagraphStyle(name='HeadKV', fontName='Helvetica-Bold', fontSize=14, leading=18, textColor=colors.HexColor('#103c4a'), spaceAfter=10, spaceBefore=8))

def p(text, style='BodyKV'):
    return Paragraph(escape(text), STYLES[style])

def section(title, text):
    return [p(title,'HeadKV'), p(text)]

def header(canvas, doc):
    canvas.setStrokeColor(colors.HexColor('#b5c8cd'))
    canvas.line(46, 752, 566, 752)
    canvas.setFont('Helvetica',8)
    canvas.setFillColor(colors.HexColor('#536b72'))
    canvas.drawString(46,762,'KV CACHE RESEARCH  /  LITERATURE PRUNING  /  01 NOV 2026')
    canvas.drawString(46,28,'Literature + stored-artifact analysis only. No GPU execution.')
    canvas.drawRightString(566,28,str(doc.page))

def build(path, story):
    SimpleDocTemplate(str(path), pagesize=(612,792), rightMargin=46, leftMargin=46,
                      topMargin=54, bottomMargin=49, title=path.stem.replace('_',' '), author='KV Cache Research').build(story,onFirstPage=header,onLaterPages=header)

def table(rows, widths):
    data=[[p(str(v),'SmallKV') for v in r] for r in rows]
    t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e3edef')),
                          ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#9bb4bd')),
                          ('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),
                          ('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d6e0e3'))]))
    return t

def ref(source):
    sid,name,url,level,claim=source
    return [Paragraph(f'<b>{sid}  {escape(name)}</b> - {escape(level)}', STYLES['SmallKV']),
            Paragraph(f'<link href="{escape(url)}" color="#176377">{escape(url)}</link>', STYLES['SmallKV']),p(claim,'SmallKV'),Spacer(1,5)]

story=[p('Prune the question before building the controller','TitleKV'),
       p('A bounded literature review, an audit of the SGLang/Oracle evidence, and two conditional headroom studies','DeckKV')]
story+=section('Decision','Yes: abandon generic just-in-time KV prefetching as the current research direction. Keep the September experiment as a diagnostic, not proof of prefetch headroom. Do not replace it with a generic distributed controller: the mechanism space is substantially occupied [S03-S23].')
story+=section('What survives','Two narrow empirical candidates remain worth cheap falsification: H1, whether parser returns add causal information about old KV beyond strong existing signals; H2, whether legality masks conceal compression damage until later semantic choices. Neither is demonstrated headroom. Both are conditional on beating close prior art, especially PASK [S32]. No distributed candidate is retained merely to make the list broader.')
story+=section('Novelty boundary','This is a structured pruning pass through primary papers, official documentation and local notes, with targeted adversarial searches. It is not a proof that all KV literature has been exhausted. The evidence ledger records inspection depth. An unreviewed report is labeled; an abstract-only overlap is a reason to withhold novelty, not a reason to ignore the source.')
story+=section('Execution boundary','Only local CPU arithmetic on already-synced data and document generation were performed. No model inference, GPU work, remote jobs, allocations or paid instances were started. The study PDFs describe future interventions, which are not authorized or executed here.')
story+=section('Deliverables','H1 and H2 each specify counterfactuals, task-level estimands, baselines, confounds, physical resource accounting and numerical stopping rules. D0 separately specifies the Oracle attribution audit; it is a diagnostic, not a novel study. Machine-readable evidence, rejection and CPU-audit files accompany this report.')
story+=[PageBreak(),p('1. What the local Oracle result says','TitleKV')]
story+=section('Which run','The matched, validated server comparison located in the repository is dated September 30, not roughly three weeks before November 1. The primary table is studies/results/runpod-paired-main-20260930T1448Z_analysis/point_summary.csv. Its validation.json reports valid=true, 940 client rows, 1,766,064 server events and no trace errors. These checks establish capture consistency, not causal attribution.')
story+=section('The counterfactual actually measured','Same SGLang/Qwen2.5-7B stack, fixed 50% reuse, FA3 prefill and FlashInfer decode. The Oracle starts with reusable KV in HBM; HiCache starts with it in host memory after device eviction. The Oracle still attends the prefix and computes the suffix. This is not an executable JIT policy comparison. K below preserves the source table field; it must not be read as a raw token count without its experiment mapping.')
rows=[['B / K','HiCache ms','Oracle ms','Reduction','Stall ms']]
for r in DATA['oracle_selected_monotonic']:
    rows.append([f"{r['B']} / {r['K']}",f"{r['hicache_ms']:.2f}",f"{r['oracle_ms']:.2f}",f"{r['reduction_pct']:.2f}%",f"{r['reported_stall_ms']:.3f}"])
story+=[table(rows,[70,110,110,110,120]),Spacer(1,10)]
story+=[p('Selected monotonic cells, not a pooled estimate. Reduction = 100 x (HiCache - Oracle) / HiCache. The original gap-percent field uses a different denominator. Ten repetitions per displayed cell; the audit JSON preserves the reported absolute-gap intervals.','SmallKV')]
story+=section('Interpretation','The 0.33% case has an absolute-gap interval crossing zero; statistical detectability elsewhere does not imply useful system gain. The 84% case is real as a measured residency contrast but unexplained as transfer headroom: 496.47 ms of latency difference accompanies only 1.14 ms of recorded stall. The stall field might miss host/scheduler paths, so it is neither a complete explanation nor a strict upper bound. Transition cases also need separate analysis.')
story+=[PageBreak(),p('2. Why generic JIT loses priority','TitleKV')]
story+=section('The implementation opportunity is narrower than the gap','All summarized HiCache capacity-deferral counts are zero. Reservation pressure, eviction/reload costs and wasted speculative work therefore were not exercised as an actual policy tradeoff. The local design also has shared-radix, all-layer publication; separately managed per-layer readiness is a different implementation project. Neither fact establishes a valuable JIT policy.')
story+=section('The local literature already warned about this','The local Lit Review notes cover KVFlow, LMCache, PRESERVE, SGLang, PagedAttention, Hawkeye, Orca and FlashAttention. The older headroom documents examine residency/capacity and workload-specific LRU gaps; they cannot establish a universal timing-prefetch gap. KVFlow has a much smaller realistic gain than its synthetic headline [S09]. PRESERVE crosses the HBM/on-chip boundary [S31], unlike our host-to-device path.')
story+=section('The new literature tightens the rejection','Cascade [S07] directly joins latency budgets, scheduling, memory and restoration choices. TempoKV [S08] addresses when physical staging should follow logical intent. CacheFlow [S06] covers coordinated load/recompute restoration. Workflow, queue and tool signals are already exploited [S09-S15]. A primary negative tool study [S17] further argues against treating tool pauses as automatic prefetch opportunity, although its policy comparison is simulation rather than a distributed hardware experiment.')
story+=section('Distributed settings do not rescue the broad question','Mooncake, Preble and FlowKV already trade reuse, transfer and load [S18-S20]. Network-aware placement has antecedents [S21]. Partial coverage and rank synchronization have close prior art and documentation [S22,S23]. The geo-distributed source was inspected only at abstract level; this unresolved access is enough to reject an unsupported novelty claim. Fault recovery is also occupied [S24,S25].')
story+=section('What would change this decision','A distinct, reproducible failure of a strong existing approach, on an important workload, with a cheap counterfactual showing enough benefit after capacity, traffic and quality costs. Simply increasing network latency, moving to a cluster, adding a tier or combining scheduling knobs is insufficient. Do the D0 attribution audit before interpreting the largest local gaps as such a failure.')
story+=[PageBreak(),p('3. The conditional shortlist','TitleKV')]
for s in STUDIES:
    story+=section(s['id']+' - '+s['title'],s['question'])
    story+=[p(s['distinction']),p('Smallest useful step: '+s['smallest']),p('Assessment: '+s['verdict'])]
story+=section('Why not more candidates?','The broad grammar idea is already occupied by PASK. Its backend and calibrated structural ablations make it an especially serious comparator; a weak token-role baseline would be unacceptable. Equivalent-grammar invariance belongs inside H1 as a control, not as a padded third research direction. Distributed metadata staleness, rank readiness, agent timing and context transformation all had close antecedents or unresolved novelty risk.')
story+=section('Meaning of genuinely unexplored','No directly matching causal experiment was found in this checked corpus for H1 or H2. That is the strongest defensible wording. A claim that either is genuinely unexplored requires resolving the named comparator risks and checking new publications before implementation. The PDFs make that gate explicit rather than presenting literature-search absence as proof.')
story+=[PageBreak(),p('4. Existing-data screen and next decision','TitleKV')]
story+=section('October grammar traces: a negative control','The October 20 constrained/unconstrained comparison contains five deterministic tasks on Qwen3-4B. At shared prefixes, saved raw logits and attention match byte-for-byte, as expected for a mask applied after the forward pass. No raw winning token was excluded. This does not test the model after cache perturbation. Neither equal attention nor valid JSON proves that compressed KV preserves semantics.')
mask_rows=[['Task','Steps','Singletons','Median raw margin','Median legal margin*']]
for r in DATA['grammar_mask_screen']:
    mask_rows.append([r['task'],r['steps'],r['singleton_steps'],f"{r['median_raw_margin']:.2f}",f"{r['median_legal_margin_non_singleton']:.2f}"])
story+=[table(mask_rows,[128,52,65,135,140]),Spacer(1,8),p('*Legal margins exclude singleton steps; raw margins use all steps. Their medians therefore are not a paired estimate of margin gain. Margins are raw-logit units, not accuracy or certified perturbation tolerances.','SmallKV')]
story+=section('What the CPU audit verified','The new audit unpacks the 32-bit legality masks and checks all 1,312 emitted tokens against the matching mask. It computes the displayed margins from stored arrays and regenerates the Oracle table with the HiCache denominator. It executes no neural network. Source CSV checksum and detailed values are in existing_data_audit.json.')
story+=section('Priority order','First, D0: decide whether existing logs can explain the large Oracle gaps. In parallel, H1 can start with token/span alignment and age-matched screens; H2 needs more diverse semantic decisions before any intervention. Do not build a new serving controller from either screen. A future GPU test would need fresh authorization and a short, predeclared pilot, not a long study.')
story+=section('Stop discipline','Numerical thresholds in the study PDFs are proposed project gates, not facts from the literature. An interval that excludes a practical effect kills that path for the tested population; a wide interval is inconclusive. A promising screen is not a systems result. Report allocation, task quality and latency together before claiming useful headroom.')

for start in range(0,len(REJECTIONS),5):
    story += [PageBreak(),p('Rejection ledger'+(' - continued' if start else ''),'TitleKV')]
    for title,refs,reason in REJECTIONS[start:start+5]:
        story+=section(title,reason+' Evidence: '+refs+'.')
    story += [p('Rejected here means no defensible new study was identified at this scope; it does not mean the setting is fully solved.','SmallKV')]

for start in range(0,len(SOURCES),6):
    story += [PageBreak(),p('Primary-source evidence ledger','TitleKV'),p('Inspection depth is stated per source. Links are clickable. Living implementation documentation is not a pinned historical snapshot.','SmallKV')]
    for source in SOURCES[start:start+6]: story+=ref(source)
build(HERE/'literature_pruning_and_recommendation.pdf',story)

for s in STUDIES:
    story=[p(s['id']+' / HEADROOM STUDY','DeckKV'),p(s['title'],'TitleKV'),p(s['status'],'DeckKV')]
    for key,title in [('question','Question'),('distinction','What is different from closest work'),('hypothesis','Falsifiable hypothesis'),('inputs','Inputs and feasibility'),('smallest','Smallest useful step')]:story+=section(title,s[key])
    story += [PageBreak(),p('Counterfactual and stopping rules','TitleKV')]
    for key,title in [('design','Experimental design'),('estimand','Causal estimand'),('baselines','Required baselines'),('kill','Numerical kill rules')]:story+=section(title,s[key])
    story += [PageBreak(),p('Confounds, cost and prior-art gate','TitleKV')]
    for key,title in [('controls','Confound controls'),('cost','Physical costs'),('verdict','Go / no-go interpretation')]:story+=section(title,s[key])
    story+=section('Prior-art gate','Before any new model run, inspect and reproduce the relevant closest-work experiment. If it already measures this same interaction with comparable controls, drop the novelty claim. This PDF is a testable proposal, not proof of novelty, measured headroom or an authorization to use a GPU.')
    for source in SOURCES:
        if source[0] in s['refs']:story+=ref(source)
    build(HERE/'studies'/s['file'],story)

story=[p('D0 / DIAGNOSTIC, NOT A NOVELTY CLAIM','DeckKV'),p('Attribute the SGLang/Oracle gap before reviving JIT','TitleKV')]
story+=section('Question','Does the existing large residency contrast reflect avoidable transfer waiting, or differences in scheduler state, kernel work, instrumentation, warmup or publication paths?')
story+=section('Evidence already available','September 30 validated matched CSV and trace artifacts. The selected B=1, K=16 monotonic cell has 496.47 ms gap (reported interval 434.34-558.60 ms), but only 1.14 ms recorded stall. The B=1, K=1008 case has 9.32 ms gap on 974.58 ms baseline. Source K is a workload parameter, not an independently inferred context length.')
story+=section('CPU-only smallest step','Map the same request IDs to client timing, server scheduling, model-forward, transfer, publication and stream synchronization intervals. Separate monotonic and big-small-big transitions; preserve repetition and lane. Establish clock domains before subtracting timestamps. Do not add overlapping durations as if serialized. Record unknown/uninstrumented time explicitly.')
story+=section('Counterfactual','The present experiment changes residency. It does not hold every execution path fixed while changing only transfer timing. An executable JIT policy comparison would additionally need the same kernel path, admission, prompt, cache provenance and memory budget. An HBM Oracle supplies a bound on this composite residency intervention, not on a specific prefetch algorithm.')
story+=section('Numerical decision','Predeclare 10% latency reduction as a practical target for this project. Stop using a cell to motivate JIT if even the upper confidence bound on its composite residency improvement is below 10%. This bounds that configuration only. For large cells, withhold any transfer-headroom claim unless trace attribution accounts for at least 90% of the gap and leaves an identified manipulable transfer-related component. The 90% target is an audit gate, not a causal proof.')
story+=section('When logs are insufficient','Report attribution unresolved. A future diagnostic run would require separate permission; do not infer missing events or run a new server here. Even clean attribution would only justify a short policy pilot, not a distributed controller project.')
story+=section('Artifacts and limitations','existing_data_audit.json preserves means, absolute-gap intervals, the source CSV SHA-256 and the capacity-deferral check. The source validation file establishes event-capture consistency. None of these checks eliminates cache-state, scheduling or clock confounds. No GPU execution was performed for this audit.')
build(HERE/'studies'/'D0_oracle_gap_attribution.pdf',story)

with (HERE/'sources'/'evidence_ledger.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['id','name','primary_url','inspection_depth','pruning_implication']);w.writerows(SOURCES)
with (HERE/'rejection_ledger.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['proposal','evidence','reason']);w.writerows(REJECTIONS)
(HERE/'studies'/'protocols.json').write_text(json.dumps(STUDIES,indent=2)+'\n')
print('Built main report, two study PDFs, diagnostic PDF, ledgers and protocols.')
