/* Read-only presentation of original prompt schemas and recorded validation paths. */
(function(root){
  const pointer=path=>path.length?'/'+path.map(x=>String(x).replace(/~/g,'~0').replace(/\//g,'~1')).join('/'):'/';
  const own=(value,key)=>value!==null&&typeof value==='object'&&Object.prototype.hasOwnProperty.call(value,key);
  function originalSchema(record){
    const prompt=record.condition?.prompt||record.prompt||'';
    const marker=prompt.lastIndexOf('JSON Schema:');
    if(marker>=0){
      const text=prompt.slice(marker+'JSON Schema:'.length).trim();
      for(const candidate of [text,text.replace(/<\|im_end\|>[\s\S]*$/,'').trim()]){
        try{return JSON.parse(candidate)}catch{}
      }
    }
    return record.condition?.schema;
  }
  function resolvePath(schema,path){
    if(!Array.isArray(path))return null;
    let node=schema,actual=[],seen=new Set();
    for(const key of path){
      while(!own(node,key)&&typeof node?.$ref==='string'){
        const ref=node.$ref;
        if(!ref.startsWith('#')||seen.has(ref))return null;
        seen.add(ref);
        try{actual=decodeURIComponent(ref.slice(1)).split('/').slice(1).map(x=>x.replace(/~1/g,'/').replace(/~0/g,'~'))}catch{return null}
        node=schema;
        for(const part of actual){if(!own(node,part))return null;node=node[part]}
      }
      if(!own(node,key))return null;
      actual.push(key);node=node[key];
      seen.clear();
    }
    return {path:actual,value:node};
  }
  function validationIssues(record,schema){
    // Cutoffs, compiler rejections and malformed JSON are not schema violations.
    if(record.completion!=='complete'||record.schema_ok!==false||record.json_syntax_ok===false)return [];
    const issues=[];
    function visit(error,parent=[],context=false,parentInstance=[]){
      if(!error||typeof error!=='object')return;
      const local=error.schema_path;
      const path=Array.isArray(local)?parent.concat(local):null;
      const resolved=path?resolvePath(schema,path):null;
      const keyword=error.validator||error.keyword||path?.at(-1);
      const instancePath=parentInstance.concat(error.path||error.instance_path||[]);
      if(keyword&&path){
        let target=resolved?.path;
        const missing=keyword==='required'&&/^'([\s\S]*)' is a required property$/.exec(error.message||'');
        if(missing&&Array.isArray(resolved?.value)){
          const index=resolved.value.indexOf(missing[1]);
          if(index>=0)target=target.concat(index);
        }
        issues.push({keyword,message:error.message||'Recorded validation failure',instancePath,target,context});
      }
      if(path)for(const child of error.context||[])visit(child,path,true,instancePath);
    }
    for(const error of record.normalized_errors??record.errors??[])visit(error);
    return issues;
  }
  function schemaLines(value){
    const lines=[];
    function visit(value,path,depth,prefix='',comma=false){
      const indent='  '.repeat(depth),suffix=comma?',':'';
      if(value!==null&&typeof value==='object'){
        const array=Array.isArray(value),entries=Object.entries(value),open=array?'[':'{',close=array?']':'}';
        lines.push({path,text:indent+prefix+open+(entries.length?'':close+suffix)});
        if(entries.length){
          entries.forEach(([key,child],i)=>visit(child,path.concat(array?Number(key):key),depth+1,array?'':JSON.stringify(key)+': ',i<entries.length-1));
          lines.push({path:null,text:indent+close+suffix});
        }
      }else lines.push({path,text:indent+prefix+JSON.stringify(value)+suffix});
    }
    visit(value,[],0);return lines;
  }
  function render(container,record){
    container.replaceChildren();
    const make=(tag,text,cls)=>{const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node};
    const schema=originalSchema(record);
    if(schema===undefined){container.append(make('p','The schema is available only in the exact model prompt.','muted'));return}
    const issues=validationIssues(record,schema),primary=issues.filter(x=>!x.context),targets=new Map();
    const note=make('p',primary.length?`${primary.length} recorded schema violation(s). Red marks failed rules. Select an error to jump to its rule.`:record.schema_ok===true?'The output conforms to the recorded schema.':record.completion!=='complete'?'No completed output was schema-validated.':record.json_syntax_ok===false?'The output failed JSON parsing. No schema-rule failure is inferred.':'No mapped schema-validation errors were recorded.','muted');
    const list=make('div',undefined,'schema-issues'),code=make('pre',undefined,'schema-code');code.setAttribute('aria-label','Formatted prompt JSON schema');code.tabIndex=0;
    for(const [i,line]of schemaLines(schema).entries()){
      const row=make('span',undefined,'schema-line'),number=make('span',String(i+1),'schema-number');number.setAttribute('aria-hidden','true');row.append(number);
      if(line.path){row.dataset.schemaPath=pointer(line.path);targets.set(pointer(line.path),row)}
      // Token colors preserve the exact pretty-printed JSON text, never HTML.
      let start=0;
      for(const match of line.text.matchAll(/"(?:\\.|[^"\\])*"|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g)){
        row.append(document.createTextNode(line.text.slice(start,match.index)));
        const key=match[0][0]==='"'&&line.text[match.index+match[0].length]===':';
        row.append(make('span',match[0],key?'schema-key':match[0][0]==='"'?'schema-string':'schema-literal'));start=match.index+match[0].length;
      }
      row.append(document.createTextNode(line.text.slice(start)));code.append(row);
    }
    const select=issue=>{
      code.querySelectorAll('.schema-selected').forEach(node=>node.classList.remove('schema-selected'));
      list.querySelectorAll('button').forEach(node=>node.setAttribute('aria-pressed','false'));
      const target=issue.target&&targets.get(pointer(issue.target));
      if(target){target.classList.add('schema-selected');code.scrollTop=Math.max(0,target.offsetTop-code.clientHeight/3)}
    };
    const addIssue=(issue,parent)=>{
      const target=issue.target&&targets.get(pointer(issue.target));
      const button=make('button',`${issue.context?'Alternative branch · ':''}${issue.keyword} · ${pointer(issue.instancePath)}\n${issue.message}${target?'':'\nNo matching rule location in the prompt schema.'}`,'schema-issue');
      button.type='button';button.setAttribute('aria-pressed','false');button.disabled=!target;
      if(target){
        target.classList.add(issue.context?'schema-context':'schema-failed');
        target.title=[target.title,issue.message].filter(Boolean).join('\n');
        button.onclick=()=>{select(issue);code.scrollIntoView({block:'nearest'});button.setAttribute('aria-pressed','true')};
      }
      parent.append(button);
    };
    primary.forEach(issue=>addIssue(issue,list));
    const children=issues.filter(x=>x.context);
    if(children.length){
      const detail=make('details'),heading=make('summary',`Alternative-branch diagnostics (${children.length})`);
      detail.append(heading,make('p','These explain rejected alternatives. Each branch’s requirements do not necessarily apply to the whole document.','muted'));
      children.forEach(issue=>addIssue(issue,detail));list.append(detail);
    }
    container.append(note,list,code);
    const first=primary.find(issue=>issue.target);
    if(first){select(first);list.querySelector('button:not(:disabled)')?.setAttribute('aria-pressed','true')}
  }
  const api={pointer,originalSchema,resolvePath,validationIssues,schemaLines,render};
  if(typeof module==='object'&&module.exports)module.exports=api;
  else root.SchemaViewer=api;
})(typeof window==='object'?window:globalThis);
