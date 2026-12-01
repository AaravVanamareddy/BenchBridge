import {compare} from "./rotation.mjs";

const $=id=>document.getElementById(id);
const text=(id,value)=>{$(id).textContent=value;};
function el(tag,value,cls) {
  const node=document.createElement(tag);
  if(value!==undefined) node.textContent=value;
  if(cls) node.className=cls;
  return node;
}
const clubs={ATL:"Atlanta",BOS:"Boston",BKN:"Brooklyn",CHA:"Charlotte",CHI:"Chicago",CLE:"Cleveland",DAL:"Dallas",DEN:"Denver",DET:"Detroit",GSW:"Golden State",HOU:"Houston",IND:"Indiana",LAC:"LA Clippers",LAL:"LA Lakers",MEM:"Memphis",MIA:"Miami",MIL:"Milwaukee",MIN:"Minnesota",NOP:"New Orleans",NYK:"New York",OKC:"Oklahoma City",ORL:"Orlando",PHI:"Philadelphia",PHX:"Phoenix",POR:"Portland",SAC:"Sacramento",SAS:"San Antonio",TOR:"Toronto",UTA:"Utah",WAS:"Washington"};
const time=s=>Math.floor(s/60)+":"+String(s%60).padStart(2,"0");
const pp=n=>Number(n.toFixed(2)).toFixed(2);
let cases,model,request,anchor,ticket=0,modified=false;
const cache=new Map();
async function asset(name) {
  const response=await fetch("./data/"+name+".json");
  if(!response.ok) throw Error("Could not load "+name+". Reload to retry.");
  return response.json();
}
async function start() {
  const version=++ticket;
  $("room").hidden=true;
  text("notice","Loading rotation…");
  try {
    cases??=await asset("cases");
    if(!$("team").options.length) {
      for(const key of Object.keys(cases).sort((a,b)=>clubs[a].localeCompare(clubs[b]))) $("team").add(new Option(clubs[key]+" · "+key,key));
      $("team").value="TOR"; $("team").disabled=false;
    }
    const mode=$("mode").value;
    const filename=mode==="replay"?"model_through_2025":"model_through_2026";
    if(!cache.has(filename)) cache.set(filename,asset(filename).catch(err=>{cache.delete(filename);throw err;}));
    const loaded=await cache.get(filename);
    if(version!==ticket) return;
    model=loaded;anchor=cases[$("team").value];request=structuredClone(anchor.request);
    if(mode==="plan") delete request.as_of;
    modified=false;
    $("period").value=String(request.period);$("clock").value=time(request.clock);$("margin").value=request.lead;
    $("room").hidden=false;text("notice","");draw();
  } catch(err){if(version===ticket) text("notice",err.message);}
}
function chips(id,names) { $(id).replaceChildren(...names.map(n=>el("li",n))); }
function draw() {
  const r=request;
  text("origin",$("mode").value==="plan"?"Planning scenario":(modified?"Adjusted replay":"Historical replay")+" · "+anchor.request.as_of);
  text("club",clubs[r.team]||r.team);text("venue-info",(r.venue==="home"?"Home":"Away")+(modified||$("mode").value==="plan"?"":" vs. "+anchor.opponent));
  text("disp-q","Q"+r.period);text("disp-time",Number.isFinite(r.clock)?time(r.clock):"—");text("disp-lead",Number.isFinite(r.lead)?(r.lead>0?"+":"")+r.lead:"—");
  text("rest",r.starter_resting);chips("four",r.teammates);chips("bench",r.reserves);chips("opps",r.opponent_five);
  text("pace-info",(r.venue==="home"?"Home":"Away")+" · "+r.pace+" possessions per team per 48 minutes");
  text("cutoff","Model trained through "+model.trained_through);
  for(const b of document.querySelectorAll("[data-lead]")) b.setAttribute("aria-pressed",String(r.period===4 && r.clock===240 && r.lead===Number(b.dataset.lead)));
  const out=$("output");out.replaceChildren();
  try { show(compare(model,r),out); }
  catch(err){out.append(el("p",err.message,"alert"));}
}
function show(result,out) {
  const {ranked_options:rows,top_two_gap_pp:gap,top_two_interval_95_pp:ci,recommendation,shortlist}=result;
  const card=el("div",undefined,"result"+(recommendation?"":" neutral"));
  const titles={model_preference:recommendation,no_clear_preference:shortlist.length+" viable options",limited_history:"Limited player history",only_available_option:rows[0].player,league_validation_inconclusive:"No clear preference"};
  const labels={model_preference:"Recommended reserve",no_clear_preference:"Keep on the shortlist",limited_history:"Decision confidence",only_available_option:"Only available reserve",league_validation_inconclusive:"Decision confidence"};
  const desc={model_preference:"Clears the uncertainty threshold against the available alternatives.",no_clear_preference:"The estimated differences among shortlisted players are too small to separate reliably.",limited_history:"At least one reserve has too little recorded playing time for a full-bench recommendation.",only_available_option:"Only one player is listed as available for this rotation.",league_validation_inconclusive:"League validation does not support a named choice."};
  card.append(el("span",labels[result.status],"guide"),el("h3",titles[result.status]),el("p",desc[result.status]));out.append(card);
  if(ci && gap!==null){
    const group=el("div",undefined,"gap");
    group.append(el("span","Estimated win-probability edge"),el("strong","+"+pp(gap)+" pp"));out.append(group);
    out.append(el("p",rows[0].player+" over "+rows[1].player+" after one minute.","note"));
    const band=el("div",undefined,"interval");band.setAttribute("aria-hidden","true");
    const min=Math.min(0,ci[0],gap),max=Math.max(0,ci[1],gap),pad=Math.max(.015,(max-min)*.12);
    const pos=x=>(x-min+pad)/(max-min+2*pad)*100;
    const zero=el("i"),bar=el("b"),point=el("em");zero.style.left=pos(0)+"%";bar.style.left=pos(ci[0])+"%";bar.style.width=(pos(ci[1])-pos(ci[0]))+"%";point.style.left=pos(gap)+"%";band.append(zero,bar,point);
    out.append(band,el("p","95% model interval: "+pp(ci[0])+" to "+pp(ci[1])+" pp. Vertical mark = zero edge.","note"));
  }
  out.append(el("h3","Compare reserves"));
  const table=el("table"),head=table.createTHead().insertRow(),body=table.createTBody();
  for(const label of ["Reserve","Gap behind first¹","Training games"])head.append(el("th",label));
  for(const row of rows){
    const tr=body.insertRow();
    for(const v of [row.player,row.gap_behind_first_pp===null?"—":pp(row.gap_behind_first_pp)+" pp",row.training_games]) tr.insertCell().textContent=v;
  }
  const box=el("div",undefined,"tablebox");box.append(table);out.append(box);
  out.append(el("p","¹ Relative to the highest modeled option. A missing estimate means the player has no training history.","note"));
  if(!recommendation && rows.length>1) out.append(el("p","Shortlist: "+shortlist.join(", ")+".","short"));
  if(result.unmodeled_on_court.length) out.append(el("p","Pooled estimates used for "+result.unmodeled_on_court.join(", ")+".","note"));
}
function update() {
  modified=true;request.period=Number($("period").value);
  const m=$("clock").value.trim().match(/^(\d{1,2}):([0-5]\d)$/);
  request.clock=m?Number(m[1])*60+Number(m[2]):NaN;
  request.lead=$("margin").value===""?NaN:Number($("margin").value);draw();
}
$("team").onchange=start;$("mode").onchange=start;$("reset").onclick=start;
for(const id of ["period","clock","margin"]) $(id).addEventListener("input",update);
for(const btn of document.querySelectorAll("[data-lead]"))btn.onclick=()=>{$("period").value="4";$("clock").value="4:00";$("margin").value=btn.dataset.lead;update();};
$("method").onclick=()=>$("about").showModal();
for(const btn of document.querySelectorAll("[data-close]")) btn.onclick=()=>$(btn.dataset.close).close();
function addName(parent,value,list,label,removable=false) {
  const wrap=el("div",undefined,"entry"),input=el("input");input.setAttribute("list",list);input.value=value;input.required=true;input.setAttribute("aria-label",label);
  wrap.append(input);
  if(removable){const b=el("button","×","close");b.type="button";b.setAttribute("aria-label","Remove reserve");b.onclick=()=>wrap.remove();wrap.append(b);}
  parent.append(wrap);return input;
}
function names(id) {return [...$(id).querySelectorAll("input")].map(n=>n.value.trim());}
$("edit").onclick=()=>{
  const r=request,own=[...new Set([...model.historical_rosters[r.team],r.starter_resting,...r.teammates,...r.reserves])].sort();
  $("own-names").replaceChildren(...own.map(n=>new Option(n,n)));
  $("all-names").replaceChildren(...[...new Set(Object.values(model.historical_rosters).flat().concat(r.opponent_five))].sort().map(n=>new Option(n,n)));
  $("e-rest").value=r.starter_resting;$("e-venue").value=r.venue;$("e-pace").value=r.pace;
  for(const [id,players,list,label] of [["e-four",r.teammates,"own-names","Teammate"],["e-opps",r.opponent_five,"all-names","Opponent"],["e-bench",r.reserves,"own-names","Reserve"]]){
    $(id).replaceChildren();players.forEach((p,i)=>addName($(id),p,list,label+" "+(i+1),id==="e-bench"));
  }
  text("edit-error","");$("editor").showModal();
};
$("add").onclick=()=>addName($("e-bench"),"","own-names","Additional reserve",true).focus();
$("edit-form").onsubmit=e=>{
  e.preventDefault();const proposed={...request,starter_resting:$("e-rest").value.trim(),venue:$("e-venue").value,pace:Number($("e-pace").value),teammates:names("e-four"),opponent_five:names("e-opps"),reserves:names("e-bench")};
  try{compare(model,proposed);request=proposed;modified=true;$("editor").close();draw();}
  catch(err){text("edit-error",err.message);}
};
start();
