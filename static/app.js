'use strict';
const $ = s => document.querySelector(s);
const main = $('#main');
const pages = {overview:'Overview', predict:'Predict churn', batch:'Batch analysis', reports:'Saved reports', model:'Model quality'};
const paths = {
  overview:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  predict:'M2 12h5l3-9 4 18 3-9h5',
  batch:'M4 4h16v16H4zM4 10h16M4 15h16M10 10v10',
  reports:'M6 3h12v18l-6-4-6 4z',
  model:'M4 20V10m7 10V4m7 16v-7',
  plus:'M12 5v14M5 12h14',download:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
  users:'M16 21v-2a5 5 0 0 0-5-5H7a5 5 0 0 0-5 5v2M13 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0M17 4q6 3 0 7m1 4q4 1 4 6',
  money:'M12 2v20M18 6H9a3 3 0 0 0 0 6h6a3 3 0 0 1 0 6H6',
  info:'M12 22a10 10 0 1 1 0-20 10 10 0 0 1 0 20M12 11v5m0-9v.2'
};
const icon = k => `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[k]}"/></svg>`;
const num = n => n.toLocaleString('en-US');
const pct = n => (n*100).toFixed(1)+'%';
const cash = n => '$'+num(Math.round(n));
const label = s => ({tenure:'Tenure (months)',MonthlyCharges:'Monthly charges ($)',TotalCharges:'Total charges ($)',StreamingTV:'Streaming TV'}[s] || s.replace(/([a-z])([A-Z])/g,'$1 $2'));
let data, threshold=50, generation=0;
const title=(h,p,actions='')=>`<div class="line"><div><h1>${h}</h1><p>${p}</p></div><div class="actions">${actions}</div></div>`;
const stat=(name,value,note,ic='model',color='')=>`<section class="stat"><div>${name}<span class="icon ${color}">${icon(ic)}</span></div><b>${value}</b><small>${note}</small></section>`;
const download=`<button id="export">${icon('download')}Export CSV</button>`;
const table=(heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const options=(list,v)=>list.map(item=>`<option ${item===v?'selected':''}>${item}</option>`).join('');
function exportRows(name,rows){
  const csv=rows.map(r=>r.map(val=>'"'+String(val).replaceAll('"','""')+'"').join(',')).join('\r\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  a.download=name+'.csv'; a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1500);
}
async function api(path,body){
  const res=await fetch('/api/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  const payload=await res.json();
  if(!res.ok)throw Error(payload.error||'Could not load results.');
  return payload;
}
function failure(el,error){
  el.innerHTML='<p role="alert" class="error"></p>';
  el.firstChild.textContent=error.message;
}
function sum(rows){
  const n=rows.reduce((s,r)=>s+r.n,0),lost=rows.reduce((s,r)=>s+r.lost,0);
  return {n,lost,rate:lost/n,charges:rows.reduce((s,r)=>s+r.charges,0)};
}
function chart(groups){
  const top=Math.max(.2,Math.ceil(Math.max(...groups.map(g=>g.rate))*5)/5);
  let line='',points='',grid='';
  for(let i=0;i<=4;i++){
    const y=22+i*48;
    grid+=`<path d="M55 ${y}H604" stroke="#dee6f3" stroke-dasharray="4 4"/><text x="44" y="${y+4}" text-anchor="end">${Math.round(top*(4-i)*25)}%</text>`;
  }
  groups.forEach((g,i)=>{
    const x=70+103*i,y=214-g.rate/top*192;
    line+=`${i?'L':'M'}${x} ${y}`;
    points+=`<g text-anchor="middle"><title>${g.lost} of ${g.n} churned</title><circle cx="${x}" cy="${y}" r="5" fill="white" stroke="#385df4" stroke-width="3"/><text class="point" x="${x}" y="${y-13}">${pct(g.rate)}</text><text x="${x}" y="239">${g.name.replace(' - ','–')}</text></g>`;
  });
  return `<svg class="chart" viewBox="0 0 620 250" role="img" aria-label="Churn by tenure. ${groups.map(g=>g.name+' months '+pct(g.rate)).join(', ')}"><defs><linearGradient id="fill" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#547aff" stop-opacity=".28"/><stop offset="1" stop-color="#547aff" stop-opacity=".02"/></linearGradient></defs>${grid}<path d="${line} L585 214H70Z" fill="url(#fill)"/><path d="${line}" stroke="#385df4" stroke-width="3.5" fill="none" stroke-linejoin="round"/>${points}</svg>`;
}
function overview(){
  main.innerHTML=title('Retention overview','Explore customer churn across your telco segments.',download+'<a class="btn primary" href="#predict">'+icon('plus')+'New prediction</a>')+
  `<div class="line filters"><select id="contract" aria-label="Contract"><option value="">All contracts</option>${options(data.options.Contract)}</select><select id="service" aria-label="Internet service"><option value="">All internet services</option>${options(data.options.InternetService).replace('<option >No<','<option value="No">No internet<')}</select><button class="link" id="reset">Reset</button><small class="right" id="count"></small></div><div id="summary"></div>
  <section class="panel grid"><div class="line"><h2>Segment breakdown</h2><select id="dimension" aria-label="Group by" class="compact"><option value="Contract">By contract</option><option value="InternetService">By internet service</option><option value="PaymentMethod">By payment method</option><option value="tenure_group">By tenure</option></select></div><div id="segments"></div></section>`;
  function draw(){
    const rows=data.segments.filter(r=>(!$('#contract').value||r.Contract===$('#contract').value)&&(!$('#service').value||r.InternetService===$('#service').value));
    const group=k=>(data.options[k]||data.bands).map(name=>({name,...sum(rows.filter(r=>r[k]===name))})).filter(g=>g.n);
    const {n,lost,rate,charges}=sum(rows);
    $('#count').textContent=num(n)+' of '+num(sum(data.segments).n)+' customers';
    $('#summary').innerHTML=`<div class="cards">
      ${stat('Total customers',num(n),'Historical sample','users')}
      ${stat('Churn rate',pct(rate),num(lost)+' customers left','predict','red')}
      ${stat('Retention rate',pct(1-rate),num(n-lost)+' customers stayed','reports','green')}
      ${stat('Avg. monthly bill','$'+(charges/n).toFixed(2),'Per customer','money','purple')}</div>
      <div class="split"><section class="panel"><h2>Churn by tenure</h2><p>Share of customers who left by months of service</p>${chart(group('tenure_group'))}</section>
      <section class="panel"><h2>Customer status</h2><p>Outcomes in this selection</p>
      <div class="ring" style="background:conic-gradient(#385df4 0 ${(1-rate)*100}%,#ff8069 0)"><div><b>${num(n)}</b><small>Customers</small></div></div>
      <div class="key"><i style="background:#385df4"></i>Retained<b>${num(n-lost)}</b>${pct(1-rate)}</div><div class="key"><i style="background:#ff8069"></i>Churned<b>${num(lost)}</b>${pct(rate)}</div></section></div>`;
    const groups=group($('#dimension').value).sort((a,b)=>b.rate-a.rate);
    const heads=['Segment','Customers','Churned','Churn rate','Avg. monthly bill'];
    $('#segments').innerHTML=table(heads,groups.map(g=>[g.name,num(g.n),num(g.lost),`<span class="bar"><span style="width:${100*g.rate}%"></span></span>${pct(g.rate)}`,'$'+(g.charges/g.n).toFixed(2)]));
    $('#export').onclick=()=>exportRows('segments',[[...heads,'Contract filter','Internet filter'],...groups.map(g=>[g.name,g.n,g.lost,pct(g.rate),(g.charges/g.n).toFixed(2),$('#contract').value||'All',$('#service').value||'All'])]);
  }
  main.onchange=draw;
  $('#reset').onclick=()=>{main.querySelectorAll('select').forEach(el=>el.selectedIndex=0);draw()};
  draw();
}
function model(){
  const m=data.metrics;
  main.innerHTML=title('Model quality','Logistic regression · '+data.version+' · Stratified 80/20 split')+`<div class="cards">
  ${stat('ROC AUC',m.auc.toFixed(3),'Ranking performance')}
  ${stat('Average precision',m.ap.toFixed(3),'Baseline '+pct(m.base),'predict','green')}
  ${stat('Brier score',m.brier.toFixed(3),'Lower is better','model','purple')}
  ${stat('Test customers',num(m.test),num(m.train)+' in training','users')}</div>
  <section class="panel grid"><h2>Outreach threshold</h2><label>Flag customers at or above <strong id="cut"></strong><input type="range" min="1" max="99" value="${threshold}"></label><div id="confusion"></div><p>This cutoff applies to new scores in this tab. It does not retrain the model.</p></section>
  <section class="panel grid"><h2>How to read the results</h2><p>Precision measures how many flagged customers left. Recall measures how many actual departures were flagged. ROC AUC measures ranking across all cutoffs. Brier score measures probability error.</p><p>The model uses billing, tenure and service choices. It excludes demographic fields and row IDs. Historical performance may change for other customers. Validate on recent outcomes before operational use.</p></section>`;
  function update(){
    threshold=Number($('input').value);
    const [tn,fp,fn,tp]=m.thresholds[threshold];
    $('#cut').textContent=threshold+'%';
    $('#confusion').innerHTML=`<div class="note">Flag ${num(tp+fp)} customers · Precision ${tp+fp?pct(tp/(tp+fp)):'—'} · Recall ${pct(tp/(tp+fn))}</div>`+table(['Actual outcome','Flagged','Below cutoff'],[['Left',tp,fn],['Stayed',fp,tn]]);
  }
  $('input').oninput=update;update();
}

function prediction(batch){
  const order=['tenure','MonthlyCharges','TotalCharges','Contract','PaymentMethod','PaperlessBilling','InternetService','PhoneService','MultipleLines','OnlineSecurity','TechSupport','OnlineBackup','DeviceProtection','StreamingTV','StreamingMovies'];
  const field=k=>`<label>${label(k)}${data.options[k]?`<select name="${k}">${options(data.options[k],data.example[k])}</select>`:`<input type="number" name="${k}" value="${data.example[k]}" step="${k==='tenure'?1:0.01}" min="${data.numbers[k][0]}" max="${data.numbers[k][1]}" required>`}</label>`;
  main.innerHTML=title(pages[batch?'batch':'predict'],batch?'Score up to 2,000 de-identified customers per file.':'Start with an example or enter a customer profile.',`<a href="#model">Threshold · ${threshold}% ↗</a>`)+
  `<div class="${batch?'grid':'split'}"><form class="panel">${batch?`<div class="line"><h2>Customer CSV</h2><a class="btn" href="/example.csv">${icon('download')}Sample CSV</a></div><p>Match the sample headers. Use UTF-8, up to 1.5 MB. Remove personal identifiers before uploading.</p><input type="file" accept=".csv" aria-label="Customer CSV" required>`:
  `<div class="line"><h2>Account & billing</h2><button class="link" type="reset">Reset example</button></div><div class="fields">${order.slice(0,6).map(field).join('')}</div><hr><h2>Service plan</h2><div class="fields">${order.slice(6).map(field).join('')}</div>`}
  <button class="primary" type="submit">${icon('predict')}${batch?'Analyze CSV':'Calculate risk'}</button></form>
  <section class="panel result" id="output" aria-live="polite"></section></div>`;
  const f=$('form'),out=$('#output');
  let revision=0;
  function edit(){
    revision++;
    out.innerHTML='<h2>Analysis results</h2><p>Run the analysis to see updated results.</p>';
    if(batch)return;
    for(const name of order.slice(8)){
      const el=f.elements[name], no=f.elements[name==='MultipleLines'?'PhoneService':'InternetService'].value==='No';
      el.innerHTML=options(no?data.options[name].slice(2):['No','Yes'],el.value);
      el.disabled=no;
    }
  }
  f.onreset=()=>setTimeout(()=>{for(const k of order)if(data.options[k])f.elements[k].innerHTML=options(data.options[k],data.example[k]);edit()},0);
  f.oninput=edit;edit();
  f.onsubmit=async e=>{
    e.preventDefault();
    const current=++revision;
    out.textContent='Calculating…';
    try{
      const file=batch&&f.querySelector('input').files[0];
      if(file&&file.size>1500000)throw Error('File too large. Split into files of 1.5 MB or less.');
      const body=batch?{csv:await file.text(),threshold}:{customer:Object.fromEntries(order.map(k=>[k,f.elements[k].value])),threshold};
      const {summary:s,results,drivers,scenarios}=await api('score',body);
      if(current!==revision||!out.isConnected)return;
      const risk=s.mean_risk, flagged=results.filter(r=>r.flagged);
      out.innerHTML=`<h2>${batch?'Average churn risk':'Predicted churn risk'}</h2><div class="big">${pct(risk)}</div>
      <span class="badge ${s.flagged?'red':'green'}">${batch?num(s.flagged)+' of '+num(s.customers)+' flagged':s.flagged?'Flagged for review':'Below cutoff'} · ${threshold}% cutoff</span>
      ${batch?`<p>${cash(flagged.reduce((v,r)=>v+r.charge,0))} in monthly charges on flagged accounts.</p>`:
      `<h3>Top model factors</h3>${drivers.map(([k,v])=>`<div class="key">${label(k)}<b style="color:${v>0?'#bc3348':'#057761'}">${v>0?'↑ Higher':'↓ Lower'}</b></div>`).join('')}<small>Relative to average inputs in training.</small><hr><h2>What if?</h2>
      ${scenarios.map(([k,v,p])=>`<div class="key">${k==='Contract'?v+' contract':'Add '+label(k)}<b>${pct(p)}</b></div>`).join('')}
      <p>Each scenario changes one field at the same price. These comparisons do not prove cause and effect.</p>`}
      <hr><div class="actions"><button class="primary" id="save">Save summary</button>${download}</div><p id="message">Only summary statistics are saved.</p><div id="rank"></div>`;
      const heads=['CSV row','Risk','Flagged','Monthly charges','Contract','Largest factor'];
      const rows=results.map(r=>[r.row,pct(r.risk),r.flagged?'Yes':'No',r.charge,r.contract,label(r.factor)]);
      if(batch)$('#rank').innerHTML='<h3>Highest risk first · First '+Math.min(25,rows.length)+' rows</h3>'+table(heads,rows.slice(0,25))+'<p>CSV row numbers include the header. Export for the complete list.</p>';
      $('#export').onclick=()=>exportRows('churn-scores',[[...heads,'Threshold','Model'],...rows.map(r=>[batch?r[0]:'Single',...r.slice(1),threshold+'%',data.version])]);
      $('#save').onclick=async e=>{
        const btn=e.currentTarget,msg=$('#message');btn.disabled=true;msg.textContent='Saving…';
        try{await api('reports',body);btn.textContent='Saved';msg.innerHTML='<a href="#reports">View saved reports →</a>'}
        catch(err){failure(msg,err);btn.disabled=false}
      };
      if(innerWidth<=760)out.scrollIntoView({block:'start'});
    }catch(err){if(revision===current)failure(out,err)}
  };
}
async function reports(){
  const id=generation;
  main.innerHTML=title('Saved reports','Latest 50 summaries in this browser. Export before clearing cookies.')+'<section class="panel grid" id="history">Loading summaries…</section>';
  const el=$('#history');
  try{
    const {reports}=await api('reports');if(id!==generation)return;
    const heads=['Saved (UTC)','Analysis','Customers','Avg. risk','Flagged','Cutoff','Model'];
    const rows=reports.map(r=>[r.created_at.slice(0,19).replace('T',' '),r.kind,r.customers,pct(r.mean_risk),r.flagged,r.threshold+'%',r.version]);
    el.innerHTML=rows.length?'<div class="line"><h2>Report history</h2>'+download+'</div>'+table(heads,rows):'<h2>No saved reports yet</h2><p>Run a prediction and choose Save summary to keep it here.</p><a href="#predict">Predict churn →</a>';
    if(rows.length)$('#export').onclick=()=>exportRows('reports',[heads,...rows]);
  }catch(err){failure(el,err)}
}
function render(){
  generation++;main.onchange=null;
  const page=Object.hasOwn(pages,location.hash.slice(1))?location.hash.slice(1):'overview';
  $('#current').textContent=pages[page];
  $('nav').innerHTML=Object.entries(pages).map(([key,name])=>
    (key==='overview'?'<small>Workspace</small>':key==='reports'?'<small>Insights</small>':'')+
    `<a href="#${key}" ${key===page?'aria-current="page"':''}>${icon(key)}${name}</a>`).join('');
  ({overview,predict:()=>prediction(false),batch:()=>prediction(true),model,reports})[page]();
  window.scrollTo(0,0);
}
$('#guide').innerHTML=icon('info')+'Dataset guide';
$('#guide').onclick=()=>$('dialog').showModal();
$('#close').onclick=()=>$('dialog').close();
api('overview').then(d=>{data=d;window.onhashchange=render;render()}).catch(err=>failure(main,err));
