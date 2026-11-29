'use strict';
const outcomeLabels = {pass:'Success', grammar_violation:'Grammar violation · syntax + schema', wrong_result:'Grammar subtype · schema constraint', generation_cut_off:'Output cutoff', syntactic_failure:'Grammar subtype · JSON syntax', output_contract_failure:'Output-contract error'};
function buildOutcomeCurves(tasks, grid) {
  const summarize = typeof module !== 'undefined' ? require('./summary.js').summarizeHeadroom : summarizeHeadroom;
  summarize(tasks, {...grid,benchmarks:[...new Set(tasks.map(t=>t.benchmark))]});
  const definitions=[{policy:'full_kv',preservation:1,color:'#263445',dash:'',marker:'circle',label:'Full KV · 0% eviction'}];
  for(const policy of ['random','h2o']) for(const preservation of grid.preservation_fractions) definitions.push({policy,preservation,
    color:policy==='random'?'#c46a17':'#0072b2',dash:preservation===.25?'':preservation===.5?'8 4':'2 4',
    marker:policy==='random'?'square':'triangle',label:`${policy==='h2o'?'H2O':'Random'} · ${Math.round(100*(1-preservation))}% eviction`});
  const matches=(r,s,c)=>r.policy===s.policy && r.parameters?.context_limit===c && r.parameters?.preservation_fraction===s.preservation && r.parameters?.decoding_mode==='unconstrained';
  // Same tasks at every point: missing/failed infrastructure never becomes zero accuracy.
  const matched=tasks.filter(t=>definitions.every(s=>grid.context_limits.every(c=>{
    const rs=t.runs.filter(r=>matches(r,s,c));return rs.length===1 && Object.hasOwn(outcomeLabels,rs[0].outcome);
  })));
  return {context_limits:grid.context_limits,matched_tasks:matched.map(t=>({benchmark:t.benchmark,task_id:t.task_id})),excluded_tasks:tasks.length-matched.length,
    series:definitions.map(s=>({...s,points:grid.context_limits.map(c=>{
      const runs=matched.map(t=>t.runs.find(r=>matches(r,s,c)));
      return {context:c,n:runs.length,reused:runs.filter(r=>r.reused_from).length,
        outcomes:Object.fromEntries(Object.keys(outcomeLabels).map(o=>[o,runs.filter(r=>o==='grammar_violation'?['syntactic_failure','wrong_result'].includes(r.outcome):r.outcome===o).length]))};
    })}))};
}
function renderOutcomeCharts(root, data) {
  root.replaceChildren();
  const make=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;};
  const toolbar=make('div');toolbar.className='chart-toolbar';
  const unit=make('select');unit.setAttribute('aria-label','Chart units');
  for(const [v,t] of [['percent','Percentage of tasks'],['count','Number of tasks']]){const o=make('option',t);o.value=v;unit.append(o);}
  toolbar.append(unit,make('span',`Matched cohort: ${data.matched_tasks.length} tasks · ${data.excluded_tasks} incomplete/unrun tasks excluded`));root.append(toolbar);
  const note=make('p','Grammar violation = JSON syntax violation OR task-schema constraint violation. The two subtype panels break down that total; do not add the aggregate to its subtypes. Interruptions are unscorable. X = historical MAX_CTX budget reference, not actual prompt length. Eviction % = 100 − target preservation %. Reused controls and context aliases are not independent measurements.');note.className='muted';root.append(note);
  const legend=make('div');legend.className='chart-legend';root.append(legend);
  const selected=new Set(data.series.map(s=>s.label));
  const plotGrid=make('div');plotGrid.className='chart-grid';root.append(plotGrid);
  for(const s of data.series){const l=make('label'),cb=make('input');cb.type='checkbox';cb.checked=true;cb.setAttribute('aria-label',s.label);l.style.color=s.color;l.append(cb,make('span',s.label));cb.onchange=()=>{cb.checked?selected.add(s.label):selected.delete(s.label);draw();};legend.append(l);}
  const ns='http://www.w3.org/2000/svg';
  function svgNode(tag,attrs={},text){const n=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;}
  function draw(){
    plotGrid.replaceChildren();
    for(const [outcome,title] of Object.entries(outcomeLabels)){
      const card=make('section');card.className='chart-card';card.append(make('h3',title));plotGrid.append(card);
      if(!data.matched_tasks.length){card.append(make('p','No complete matched task matrix for this filter.'));continue;}
      const svg=svgNode('svg',{viewBox:'0 0 450 250',role:'img','aria-label':`${title} by context limit`});
      const desc=svgNode('desc',{},data.series.filter(s=>selected.has(s.label)).map(s=>`${s.label}: `+s.points.map(p=>`${p.context}: ${p.outcomes[outcome]}/${p.n}`).join(', ')).join('; '));svg.append(desc);
      const xmax=Math.max(...data.context_limits),xmin=Math.min(...data.context_limits),ymax=unit.value==='percent'?100:data.matched_tasks.length;
      const x=c=>62+330*(c-xmin)/(xmax-xmin||1),y=v=>195-155*v/ymax;
      for(let i=0;i<=4;i++){const value=i*ymax/4;svg.append(svgNode('line',{x1:62,x2:392,y1:y(value),y2:y(value),stroke:'#dfe5eb'}),svgNode('text',{x:53,y:y(value)+4,'text-anchor':'end',fill:'#5b6672','font-size':11},unit.value==='percent'?`${value}%`:Number(value.toFixed(2))));}
      for(const c of data.context_limits)svg.append(svgNode('text',{x:x(c),y:216,'text-anchor':'middle','font-size':12,fill:'#263445'},c.toLocaleString()));
      svg.append(svgNode('text',{x:227,y:241,'text-anchor':'middle','font-size':11,fill:'#5b6672'},'Context limit (MAX_CTX budget reference)'));
      // Draw thick outer lines first, so coincident methods remain visible as layered strokes.
      const series=data.series.filter(s=>selected.has(s.label));
      series.forEach((s,index)=>{
        const pts=s.points.map(p=>[x(p.context),y(unit.value==='percent'?100*p.outcomes[outcome]/p.n:p.outcomes[outcome])]);
        const path=svgNode('polyline',{points:pts.map(p=>p.join(',')).join(' '),fill:'none',stroke:s.color,'stroke-width':Math.max(1.5,6-index*.65),'stroke-dasharray':s.dash,opacity:.85});svg.append(path);
        pts.forEach(([cx,cy],i)=>{const p=s.points[i],r=7-index*.6;let mark;
          if(s.marker==='square')mark=svgNode('rect',{x:cx-r,y:cy-r,width:2*r,height:2*r});
          else if(s.marker==='triangle')mark=svgNode('polygon',{points:`${cx},${cy-r} ${cx-r},${cy+r} ${cx+r},${cy+r}`});
          else mark=svgNode('circle',{cx,cy,r});
          mark.setAttribute('fill','white');mark.setAttribute('stroke',s.color);mark.setAttribute('stroke-width','1.5');
          mark.append(svgNode('title',{},`${s.label} · MAX_CTX ${p.context}: ${p.outcomes[outcome]}/${p.n} (${(100*p.outcomes[outcome]/p.n).toFixed(1)}%); ${p.reused} reused controls`));svg.append(mark);
        });
      });card.append(svg);
      const details=make('details');details.append(make('summary','Exact values / overlapping lines'));
      for(const s of series)details.append(make('p',`${s.label}: `+s.points.map(p=>`${p.context.toLocaleString()} → ${p.outcomes[outcome]}/${p.n} (${(100*p.outcomes[outcome]/p.n).toFixed(0)}%)`).join(' · ')));card.append(details);
    }
  }
  unit.onchange=draw;draw();
}
if(typeof module!=='undefined')module.exports={buildOutcomeCurves,outcomeLabels};
