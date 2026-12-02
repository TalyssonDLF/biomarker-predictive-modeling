"use strict";
const $ = id => document.getElementById(id);
const fmt = (value, digits=3) => value === null || value === undefined ? "—" :
  Number(value).toLocaleString("pt-BR", {maximumFractionDigits:digits});
const labels = {};
let currentCase, experiment, caseRequest = 0, documentRequest = 0;
function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function add(parent, tag, text, className) {const el=node(tag,text,className);parent.append(el);return el;}
async function api(path) {
  const response = await fetch(path, {cache:"no-store"});
  if (!response.ok) throw Error("Falha na comunicação com a API.");
  return response.json();
}
function error(message) {$("status").textContent=message;}
function show(view) {
  document.querySelectorAll(".view").forEach(el=>el.hidden=el.id!==view);
  document.querySelectorAll(".nav").forEach(el=>{
    const active=el.dataset.view===view;
    el.classList.toggle("active",active);
    if(active)el.setAttribute("aria-current","page");else el.removeAttribute("aria-current");
  });
  window.scrollTo({top:0});
  if(view==="documents")loadDocument();
}
function kpi(parent,label,value) {
  const box=add(parent,"div",undefined,"kpi");
  add(box,"small",label);add(box,"strong",value);
}
function stat(parent,label,value) {
  const box=add(parent,"div",undefined,"stat");
  add(box,"small",label);add(box,"strong",value);
}
function option(parent,value,label){const el=add(parent,"option",label);el.value=value;}
function row(parent,values){const tr=add(parent,"tr");values.forEach(v=>add(tr,"td",v));}
function svg(tag,attrs){const el=document.createElementNS("http://www.w3.org/2000/svg",tag);Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,String(v)));return el;}
function draw(parent,points,{xLabel="",yLabel="",diagonal=false,range=null,ticks=null,description=""}={}) {
  parent.replaceChildren();
  if(!points.length){add(parent,"p","Sem observações disponíveis.","muted");return;}
  const width=340,height=222,left=55,right=324,top=18,bottom=176;
  let ymin=range?range[0]:Math.min(...points.map(p=>p[1]));
  let ymax=range?range[1]:Math.max(...points.map(p=>p[1]));
  if(ymin===ymax){ymin-=.5;ymax+=.5;}
  const xmin=range?0:Math.min(...points.map(p=>p[0]));
  const xmax=range?1:Math.max(...points.map(p=>p[0]));
  const X=x=>left+(right-left)*(x-xmin)/(xmax-xmin||1);
  const Y=y=>bottom-(bottom-top)*(y-ymin)/(ymax-ymin);
  const plot=svg("svg",{viewBox:"0 0 "+width+" "+height,role:"img","aria-label":description||xLabel+" / "+yLabel});
  parent.append(plot);
  function line(x1,y1,x2,y2,color,dash){const el=svg("line",{x1,y1,x2,y2,stroke:color,"stroke-width":1});if(dash)el.setAttribute("stroke-dasharray",dash);plot.append(el);}
  function text(x,y,value,anchor="middle"){const el=svg("text",{x,y,"text-anchor":anchor,"font-size":10,fill:"#607483"});el.textContent=value;plot.append(el);}
  for(let i=0;i<=4;i++){const v=ymin+(ymax-ymin)*i/4;line(left,Y(v),right,Y(v),"#dce5e9");text(left-7,Y(v)+3,fmt(v,2),"end");}
  line(left,top,left,bottom,"#8095a0");line(left,bottom,right,bottom,"#8095a0");
  if(diagonal)line(left,bottom,right,top,"#8095a0","4 4");
  const xticks=ticks||[[xmin,fmt(xmin,1)],[(xmin+xmax)/2,fmt((xmin+xmax)/2,1)],[xmax,fmt(xmax,1)]];
  xticks.forEach(([v,label])=>text(X(v),bottom+15,label));
  text((left+right)/2,height-5,xLabel);text(left,12,yLabel,"start");
  plot.append(svg("polyline",{points:points.map(p=>X(p[0])+","+Y(p[1])).join(" "),fill:"none",stroke:"#146f76","stroke-width":2.5,"stroke-linejoin":"round"}));
  if(ticks)points.forEach(p=>plot.append(svg("circle",{cx:X(p[0]),cy:Y(p[1]),r:3.5,fill:"#146f76"})));
}
function renderTrend(){
  if(!currentCase)return;
  const marker=$("marker-select").value;
  const entries=currentCase.timeline.map((p,i)=>[i,p.measurements[marker],p.collected_at]).filter(p=>p[1]);
  const unit=entries.length?entries[0][1].unit:"";
  $("trend-title").textContent=(labels[marker]||marker)+" · histórico";
  draw($("trend-chart"),entries.map(p=>[p[0],p[1].value]),{xLabel:"Data de coleta (UTC)",yLabel:unit,ticks:entries.map(p=>[p[0],p[2].slice(5,10).split("-").reverse().join("/")]),description:"Histórico artificial de "+(labels[marker]||marker)});
  $("trend-note").textContent=entries.length+" observações sintéticas disponíveis. Sem interpretação clínica.";
  const values=$("temporal");values.replaceChildren();
  [["Último","latest"],["Anterior","previous"],["Variação","delta"],["Dias entre coletas","days_between"],["Variação por dia","delta_per_day"]].forEach(([label,suffix])=>stat(values,label,fmt(currentCase.longitudinal[marker+"_"+suffix],4)));
}
async function loadCase(id){
  const request=++caseRequest;
  error("Carregando caso sintético…");
  try{
    const data=await api("/api/cases/"+encodeURIComponent(id));
    if(request!==caseRequest)return;
    currentCase=data;
    const last=data.timeline[data.timeline.length-1];
    $("case-meta").textContent=data.label+" · "+data.available_measurements+" medições · referência "+data.index_at.slice(0,10);
    const body=$("measurements");body.replaceChildren();
    for(const [key,label] of Object.entries(labels)){
      const m=last.measurements[key];
      row(body,m?[label,m.loinc,fmt(m.original_value)+" "+m.original_unit,fmt(m.value)+" "+m.unit,fmt(m.reference_low)+" – "+fmt(m.reference_high)]:[label,"—","Ausente","—","—"]);
    }
    const derived=$("derived");derived.replaceChildren();
    const names={mentzer_index:"Índice de Mentzer",neutrophil_lymphocyte_ratio:"NLR",platelet_lymphocyte_ratio:"PLR",ast_alt_ratio:"AST / ALT",bun_creatinine_ratio:"BUN / creatinina",non_hdl_cholesterol:"Colesterol não HDL"};
    Object.entries(names).forEach(([key,label])=>stat(derived,label,fmt(data.cross_sectional[key])));
    renderTrend();error("");
  }catch(e){if(request===caseRequest)error(e.message);}
}
function modelLabel(key){
  const [name,features]=key.split(":");
  const names={logistic_regression:"Regressão logística",hist_gradient_boosting:"Gradient Boosting",xgboost:"XGBoost"};
  return (names[name]||name)+" · "+(features==="longitudinal"?"Longitudinal":"Transversal");
}
function renderModel(){
  const m=experiment.models[$("model-select").value];
  const curves=$("curves");curves.replaceChildren();
  [["roc","Curva ROC","Taxa de falsos positivos","Sensibilidade",true],["precision_recall","Precision–Recall","Recall","Precisão",false],["calibration","Calibração","Probabilidade prevista","Fração observada",true]].forEach(([key,title,x,y,d])=>{
    const card=add(curves,"article",undefined,"card");add(card,"h2",title);
    draw(card,m.curves[key],{xLabel:x,yLabel:y,diagonal:d,range:[0,1],description:title+" no teste sintético"});
  });
  const shap=$("shap");shap.replaceChildren();
  if(!m.tree_shap){add(shap,"p","TreeSHAP disponível nas configurações XGBoost. Selecione uma delas.","muted");return;}
  const entries=m.tree_shap.mean_absolute_contribution.slice(0,10);
  const max=Math.max(...entries.map(item=>item.value),1e-12);
  entries.forEach(item=>{
    const r=add(shap,"div",undefined,"shap-row");
    add(r,"span",item.feature);
    const p=add(r,"progress");p.max=max;p.value=item.value;p.setAttribute("aria-label",item.feature);
    add(r,"strong",fmt(item.value,4));
  });
  add(shap,"p","Observações explicadas: "+m.tree_shap.n_explained+" · Resíduo máximo de aditividade: "+fmt(m.tree_shap.max_additivity_residual,8),"muted");
}
async function loadDocument(){
  const request=++documentRequest, kind=$("document-select").value;
  $("document-review").disabled=true;$("document-normalized").hidden=true;
  $("document-status").textContent="Carregando extração…";
  $("document-hash").textContent="";
  $("document-rows").replaceChildren();$("document-issues").replaceChildren();
  $("document-download").href="/api/documents/"+encodeURIComponent(kind)+"/pdf";
  try{
    const data=await api("/api/documents/"+encodeURIComponent(kind)+"/inspection");
    if(request!==documentRequest)return;
    $("document-status").textContent=(data.method==="embedded_text"?"Texto incorporado":"OCR Tesseract local")+" · "+(data.verified?"Conferência exata com fonte sintética":"Extração bloqueada: revisar inconsistências");
    $("document-hash").textContent="SHA-256: "+data.sha256;
    data.rows.forEach(r=>row($("document-rows"),[r.row,r.text||"Ausente",
      r.page+" / "+(r.bbox?r.bbox.map(v=>fmt(v,1)).join(", "):"—"),
      r.ocr_confidence===null?"—":fmt(r.ocr_confidence,1)+"/100",r.verified?"Conferido":"Não conferido"]));
    data.issues.forEach(issue=>add($("document-issues"),"li",issue));
    $("document-review").disabled=!data.verified;
  }catch(e){if(request===documentRequest)$("document-status").textContent=e.message;}
}
async function showNormalizedDocument(){
  const request=documentRequest, kind=$("document-select").value;
  $("document-review").disabled=true;
  try{
    const data=await api("/api/documents/"+encodeURIComponent(kind)+"/normalized");
    if(request!==documentRequest)return;
    $("document-normalized-rows").replaceChildren();
    data.observations.forEach(o=>row($("document-normalized-rows"),[
      o.original.loinc,fmt(o.original.value)+" "+o.original.unit,
      fmt(o.value)+" "+o.unit,fmt(o.reference_low)+" – "+fmt(o.reference_high)]));
    $("document-feature-count").textContent=Object.values(data.features).filter(v=>v!==null).length+" de "+Object.keys(data.features).length+" atributos transversais disponíveis. Ausências preservadas.";
    $("document-normalized").hidden=false;
  }catch(e){if(request===documentRequest)$("document-status").textContent=e.message;}
  finally{if(request===documentRequest)$("document-review").disabled=false;}
}
$("document-select").addEventListener("change",loadDocument);
$("document-review").addEventListener("click",showNormalizedDocument);
async function init(){
  try{
    error("Conectando ao ambiente de pesquisa…");
    const [overview,cases,report]=await Promise.all([api("/api/overview"),api("/api/cases"),api("/api/experiment")]);
    Object.assign(labels,overview.labels);
    $("version").textContent="v"+overview.version;
    [["Biomarcadores",overview.biomarkers],["Atributos totais",overview.cross_sectional_features+overview.longitudinal_features],["Famílias de modelos",overview.model_families.length],["Casos artificiais",overview.demo_cases]].forEach(([l,v])=>kpi($("kpis"),l,v));
    cases.forEach(c=>option($("case-select"),c.id,c.label));
    Object.entries(labels).forEach(([k,v])=>option($("marker-select"),k,v));
    $("marker-select").value="hemoglobin";
    experiment=report;
    [["Treino",report.partitions.train],["Calibração",report.partitions.calibration],["Teste",report.partitions.test],["Prevalência artificial",fmt(100*report.test_prevalence,1)+"%"]].forEach(([l,v])=>kpi($("partition"),l,v));
    Object.entries(report.models).forEach(([key,m])=>{
      row($("model-table"),[modelLabel(key),fmt(m.calibrated.roc_auc),fmt(m.calibrated.average_precision),fmt(m.calibrated.brier_score)]);
      option($("model-select"),key,modelLabel(key));
    });
    if(report.models["xgboost:longitudinal"])$("model-select").value="xgboost:longitudinal";
    renderModel();await loadCase(cases[0].id);
  }catch(e){error("Não foi possível carregar a demonstração. "+e.message);}
}
document.querySelectorAll("[data-view]").forEach(el=>el.addEventListener("click",()=>show(el.dataset.view)));
document.querySelectorAll("[data-go]").forEach(el=>el.addEventListener("click",()=>show(el.dataset.go)));
$("case-select").addEventListener("change",e=>loadCase(e.target.value));
$("marker-select").addEventListener("change",renderTrend);
$("model-select").addEventListener("change",renderModel);
init();
