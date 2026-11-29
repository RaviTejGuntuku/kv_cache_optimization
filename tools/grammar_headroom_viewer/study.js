'use strict';
function studyCells(tasks) {
  const budgets=[...new Set(tasks.flatMap(t=>t.decode_budgets||t.runs.map(r=>r.parameters?.decode_budget).filter(x=>x!=null)))].sort((a,b)=>a-b);
  const cells=[];
  for(const model of [...new Set(tasks.map(t=>t.model))]) {
    const cohort=tasks.filter(t=>t.model===model);
    for(const policy of ['full_kv','fifo','h2o']) for(const budget of budgets) {
      const runs=cohort.map(t=>t.runs.find(r=>r.policy===policy&&(policy==='full_kv'||r.parameters.decode_budget===budget)));
      const scorable=r=>r&&['pass','syntactic_failure','wrong_result','output_contract_failure'].includes(r.outcome);
      const outcomes={pass:0,syntactic_failure:0,wrong_result:0,output_contract_failure:0};
      let interrupted=0,pending=0,exposed=0,paired=0,loss=0,gain=0;
      runs.forEach((r,i)=>{if(!r){pending++;return;}if(!scorable(r)){interrupted++;return;}outcomes[r.outcome]++;
        exposed+=Number((r.scores?.decode_removed_entries||0)+(r.scores?.prefill_removed_entries||0)>0);
        const full=cohort[i].runs.find(x=>x.policy==='full_kv');
        if(policy!=='full_kv'&&scorable(full)){paired++;loss+=Number(full.outcome==='pass'&&r.outcome!=='pass');gain+=Number(full.outcome!=='pass'&&r.outcome==='pass');}
      });
      cells.push({model,policy,budget,outcomes,n:Object.values(outcomes).reduce((a,b)=>a+b,0),interrupted,pending,exposed,paired,loss,gain});
    }
  }
  return cells;
}
function renderStudyOverview(root,tasks) {
  const make=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;};
  root.append(make('h2','Model × retained context × policy'));
  root.append(make('p','X = extra retained KV tokens beyond the full prompt (C = P + B). FULL is repeated as a reference, not independent measurements. Rates exclude interruptions; counts below show coverage and actual eviction.'));
  const cells=studyCells(tasks),budgets=[...new Set(cells.map(c=>c.budget))];
  const ns='http://www.w3.org/2000/svg';
  const svg=(tag,attrs,text)=>{const e=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));if(text!==undefined)e.textContent=text;return e;};
  for(const model of [...new Set(cells.map(c=>c.model))]) {
    root.append(make('h3',model));const grid=make('div');grid.className='chart-grid';root.append(grid);
    for(const [outcome,label] of Object.entries({pass:'Success',syntactic_failure:'JSON syntax violation',wrong_result:'Schema violation',output_contract_failure:'Output format violation'})) {
      const card=make('section');card.className='chart-card';card.append(make('h3',label));grid.append(card);
      const plot=svg('svg',{viewBox:'0 0 430 210',role:'img','aria-label':model+' '+label});card.append(plot);
      const x=b=>55+310*(b-Math.min(...budgets))/(Math.max(...budgets)-Math.min(...budgets)||1),y=v=>165-135*v;
      for(const v of [0,.5,1]){plot.append(svg('line',{x1:55,x2:365,y1:y(v),y2:y(v),stroke:'#ddd'}),svg('text',{x:5,y:y(v)+4,'font-size':12},100*v+'%'));}
      for(const b of budgets)plot.append(svg('text',{x:x(b),y:190,'text-anchor':'middle','font-size':12},'P + '+b));
      for(const [policy,color] of [['full_kv','#263445'],['fifo','#c46a17'],['h2o','#0072b2']]) {
        const values=cells.filter(c=>c.model===model&&c.policy===policy);let previous=null;
        values.forEach(c=>{if(!c.n){previous=null;return;}const pt=[x(c.budget),y(c.outcomes[outcome]/c.n)];
          if(previous)plot.append(svg('line',{x1:previous[0],y1:previous[1],x2:pt[0],y2:pt[1],stroke:color,'stroke-width':2}));
          const dot=svg('circle',{cx:pt[0],cy:pt[1],r:4,fill:color});dot.append(svg('title',{},`${policy}: ${c.outcomes[outcome]}/${c.n}; ${c.interrupted} interrupted; ${c.pending} pending`));plot.append(dot);previous=pt;
        });
        const legend=make('p',policy+': '+values.map(c=>`P+${c.budget}: ${c.outcomes[outcome]}/${c.n}`).join(' · '));legend.style.color=color;card.append(legend);
      }
    }
  }
  const table=make('table'),head=make('tr');['Model','Policy','Budget','Scored','Interrupted','Pending','Eviction exposed','Paired FULL pass→fail','Paired FULL fail→pass'].forEach(t=>head.append(make('th',t)));table.append(head);
  cells.forEach(c=>{const row=make('tr');[c.model.split('/').pop(),c.policy,'P+'+c.budget,c.n,c.interrupted,c.pending,c.exposed,`${c.loss}/${c.paired}`,`${c.gain}/${c.paired}`].forEach(x=>row.append(make('td',x)));table.append(row);});root.append(table);
  root.append(make('p','Array extensions are adapted workloads, not native benchmark scores. Filter benchmark/length in the sidebar; inspect each task’s adaptation label. With 8–12 tasks, these are exploratory comparisons.'));
}
function renderSourceDiagnostics(root,run,onStep) {
  const result=run.source_diagnostics;if(!result)return;
  const make=(tag,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e;};
  root.append(make('h2','Compiler-style diagnostics · final response'));
  root.append(make('p','Retrospective validation. Highlight emission time is not the time an error became detectable.'));
  const list=make('div'),panes=make('div');panes.className='grid';root.append(list,panes);
  const output=make('pre'),schema=make('pre');output.style.maxHeight=schema.style.maxHeight='340px';panes.append(output,schema);
  function mark(pre,text,span){pre.replaceChildren();if(!span){pre.textContent=text;return;}const a=span.utf16_start,b=span.utf16_end;
    pre.append(document.createTextNode(text.slice(0,a)));const m=make('mark',a===b?'▏':text.slice(a,b));m.style.background='#ffd6d6';m.title=a===b?'Missing content / insertion point':'Diagnostic source';pre.append(m,document.createTextNode(text.slice(b)));requestAnimationFrame(()=>m.scrollIntoView({block:'nearest'}));
  }
  function add(d,depth=0){const b=make('button',`${'↳ '.repeat(depth)}${d.keyword||d.category} · ${d.source.line}:${d.source.column} — ${d.message}`);b.style.display='block';b.style.textAlign='left';list.append(b);
    b.onclick=()=>{mark(output,run.output||'',d.source);mark(schema,result.schema_text,d.schema_source);};
    if(d.emission_steps?.length){const jump=make('button','Show emission step '+Math.max(...d.emission_steps));jump.onclick=()=>onStep(Math.max(...d.emission_steps));list.append(jump);}
    for(const related of d.related||[]){const rb=make('button',`Related source ${related.line}:${related.column}`);rb.onclick=()=>mark(output,run.output||'',related);list.append(rb);}
    for(const child of d.children||[])add(child,depth+1);
  }
  result.diagnostics.forEach(d=>add(d));output.textContent=run.output||'';schema.textContent=result.schema_text;
  if(!result.diagnostics.length)list.append(make('p',result.message));
}
if(typeof module!=='undefined')module.exports={studyCells};
