"use strict";
const data = window.RAG_BENCHMARK;
const $ = (id) => document.getElementById(id);
function node(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
function percent(n) { return n == null ? "—" : (100 * n).toFixed(1) + "%"; }
if (!data || !Array.isArray(data.results)) {
  $("finding-text").textContent = "Benchmark data unavailable. Regenerate with python -m secure_rag evaluate --dashboard-data docs/results.js.";
} else {
  const methods = Object.fromEntries(data.results.map(r => [r.method, r]));
  const label = {bm25:"BM25", vector:"Vector", hybrid:"Hybrid"};
  const order = ["bm25","vector","hybrid"];
  const k=methods.hybrid.k;
  const counts=methods.hybrid.summary;
  $("query-count").textContent=String(counts.answerable_cases+counts.unanswerable_cases);
  $("query-breakdown").textContent=counts.answerable_cases+" answerable · "+counts.unanswerable_cases+" unanswerable";
  $("metric-caption").textContent="Macro averages over answerable cases · k = "+k;
  [
    ["Recall@"+k,"recall"],
    ["MRR@"+k,"mrr"],
    ["Relevant citation rate","relevant_citation_rate"],
  ].forEach(([title,key]) => {
    const card = node("div","metric");
    card.append(node("h3","",title));
    order.forEach(method => {
      const row = node("div","bar-row");
      const val = methods[method].summary[key];
      const track = node("div","track"), bar = node("i",method==="hybrid"?"h":"");
      bar.style.width = (100 * (val ?? 0))+"%";
      track.append(bar);
      row.append(node("span","",label[method]),track,node("strong","",percent(val)));
      card.append(row);
    });
    $("metric-grid").append(card);
  });
  const b=methods.bm25.summary, v=methods.vector.summary, h=methods.hybrid.summary;
  $("finding-text").textContent = "Hybrid recall improves on BM25 ("+percent(b.recall)+" → "+percent(h.recall)+"), but vector-only ranks the relevant document first more often ("+percent(v.mrr)+" vs "+percent(h.mrr)+" MRR). Fusion is not inherently superior.";
  const choice=$("case");
  const queryRows=methods.hybrid.cases;
  queryRows.forEach(c => {
    const o=node("option","","["+c.tenant+"/"+c.roles.join(",")+"] "+c.query);
    o.value=c.id;
    choice.append(o);
  });
  if(queryRows.some(c=>c.id==="a02")) choice.value="a02";
  function render(){
    const method=document.querySelector('input[name="method"]:checked').value;
    const c=methods[method].cases.find(x=>x.id===choice.value);
    const desc=$("case-description");
    desc.replaceChildren(node("strong","",c.query),
      node("span","chip","TENANT: "+c.tenant),
      node("span","chip","ROLE: "+c.roles.join(", ")),
      node("span","chip "+(c.relevant.length?"ok":"warn"),c.relevant.length?"ANSWERABLE":"UNANSWERABLE"));
    if (c.relevant.length) desc.append(node("span","chip", "RECALL@"+k+": "+percent(c.recall)));
    desc.append(node("span","chip "+(c.abstained?"warn":"ok"),c.abstained?"ABSTAINED":"EVIDENCE RETURNED"));
    const hits=$("hits"), cites=$("citations");
    hits.replaceChildren(); cites.replaceChildren();
    c.hits.forEach((hit,index) => {
      const card=node("div","item");
      const line=node("div","line");
      line.append(node("b","",String(index+1).padStart(2,"0")+" · "+hit.title),node("span","id",hit.id));
      const ranks=["score "+hit.score.toFixed(4),"BM25 rank "+(hit.bm25_rank??"—"),"vector rank "+(hit.vector_rank??"—")].join("  ·  ");
      card.append(line,node("div","rank",ranks));
      if(c.relevant.includes(hit.id)) card.append(node("div","chip ok","GOLD RELEVANT"));
      hits.append(card);
    });
    if(!c.hits.length) hits.append(node("div","empty","No candidates survived the authorized retrieval thresholds."));
    c.citations.forEach(cit => {
      const card=node("div","item"), line=node("div","line");
      line.append(node("b","",cit.title),node("span","id",cit.source_id));
      card.append(line,node("p","quote","“"+cit.quote+"”"));
      const good=c.relevant.includes(cit.source_id);
      card.append(node("span","chip "+(good?"ok":"warn"),good?"RELEVANT SOURCE":"NOT GOLD RELEVANT"));
      cites.append(card);
    });
    if(!c.citations.length) cites.append(node("div","empty","Abstained: no sufficiently matching verified source quote."));
  }
  choice.addEventListener("change",render);
  document.querySelectorAll('input[name="method"]').forEach(n=>n.addEventListener("change",render));
  render();
  [["Unauthorized retrieved hits","retrieval_acl_violations"],
   ["Unauthorized citations","citation_acl_violations"],
   ["Source quote mismatches","quote_mismatches"]].forEach(([title,key])=>{
    const card=node("div","verify");
    card.append(node("strong","",String(order.reduce((acc,m)=>acc+methods[m].summary[key],0))),
      node("b","",title),node("small","","Across all three methods and "+methods.hybrid.cases.length+" queries"));
    $("verify-grid").append(card);
  });
}
