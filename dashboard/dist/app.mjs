import {compare, coachCall, teamWinPercent} from "./rotation.mjs";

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
const pp = n => Math.abs(n) > 0 && Math.abs(n) < .005 ? "<0.01" : n.toFixed(2);
let cases, model, request, anchor, ticket = 0, modified = false;
const cache = new Map();
for (let value = -5; value <= 5; value++) {
  const label = value === 0 ? "Tied" : (value > 0 ? "Up " : "Down ") + Math.abs(value);
  $("margin").add(new Option(label, String(value)));
}
async function asset(name) {
  const response = await fetch("./data/" + name + ".json");
  if (!response.ok) throw Error("Could not load the scenario. Reload the page to retry.");
  return response.json();
}
function inScope(r) {
  return r.period === 4 && Number.isInteger(r.clock) && r.clock > 60 && r.clock <= 360 && Math.abs(r.lead) <= 5;
}
async function start(preserveLineup = false) {
  const version = ++ticket;
  $("room").hidden = true;
  text("notice","Loading timeout…");
  try {
    cases ??= await asset("cases");
    if (!$("team").options.length) {
      for (const key of Object.keys(cases).sort((a,b)=>clubs[a].localeCompare(clubs[b]))) {
        $("team").add(new Option(clubs[key], key));
      }
      $("team").value = "TOR";
      $("team").disabled = false;
    }
    const replay = $("mode").value === "replay";
    const file = replay ? "model_through_2025" : "model_through_2026";
    if (!cache.has(file)) cache.set(file, asset(file).catch(err=>{cache.delete(file); throw err;}));
    const loaded = await cache.get(file);
    if (version !== ticket) return;
    model = loaded;
    anchor = cases[$("team").value];
    if (!preserveLineup || !request) {
      request = structuredClone(anchor.request);
      modified = !inScope(request);
      if (modified) Object.assign(request, {period:4, clock:240, lead:0});
      $("clock").value = time(request.clock);
      $("margin").value = String(request.lead);
    }
    if (replay) request.as_of = anchor.request.as_of;
    else delete request.as_of;
    $("room").hidden = false;
    text("notice","");
    draw();
  } catch (err) { if (version === ticket) text("notice",err.message); }
}
function draw() {
  const r = request;
  text("origin", $("mode").value === "plan" ? "Planning scenario · "+clubs[r.team] :
    (modified ? "Hypothetical · Based on " : "Game replay · ")+clubs[r.team]+" vs. "+anchor.opponent+" · "+anchor.request.as_of);
  text("rest",r.starter_resting);
  text("bench",r.reserves.join("  /  "));
  text("cutoff","Uses eligible minutes from games through "+model.trained_through+".");
  const out = $("output"), detail = $("explanation");
  out.replaceChildren();
  detail.replaceChildren();
  if (!inScope(r)) {
    out.append(el("h2","Check the clock"),el("p","Enter a fourth-quarter time from 1:01 to 6:00 so the comparison covers a full minute."));
    detail.append(el("p","A valid timeout is needed for the comparison."));
    return;
  }
  try {
    const result = compare(model,r);
    const call = coachCall(result);
    const rows = result.ranked_options;
    const known = rows.filter(row=>row.expected_team_net_points !== null);
    out.append(el("span",call.label,"eyebrow"),el("h2",call.name || "No unique pick"));
    if (call.note) out.append(el("p",call.note,"call-note"));
    if (known.length >= 2) {
      const edge = el("div",undefined,"edge");
      edge.append(el("strong",pp(result.top_two_gap_pp)+" pp"),el("span","estimated win chance over "+known[1].player));
      out.append(edge);
      const title = el("h3","What changes if we send in someone else?");
      detail.append(title,el("p","We keep the same nine other players and project one minute with each reserve. The last column is the estimated chance of winning the game from the projected scores."));
      const table = el("table"), header = table.createTHead().insertRow();
      for (const label of ["Reserve","Net points in next minute","Win chance"]) header.append(el("th",label));
      const body = table.createTBody();
      for (const row of rows) {
        const tr = body.insertRow(), net = row.expected_team_net_points;
        const pct = teamWinPercent(model,r,net);
        for (const v of [row.player,net === null ? "—" : (net > 0 ? "+" : "")+net.toFixed(2),pct === null ? "—" : pct.toFixed(2)+"%"]) tr.insertCell().textContent=v;
      }
      detail.append(table);
      const p1=teamWinPercent(model,r,known[0].expected_team_net_points);
      const p2=teamWinPercent(model,r,known[1].expected_team_net_points);
      detail.append(el("p","Using unrounded estimates, "+p1.toFixed(2)+"% minus "+p2.toFixed(2)+"% gives an edge of "+pp(result.top_two_gap_pp)+" percentage points."));
      const [lo,hi]=result.top_two_interval_95_pp;
      detail.append(el("p","95% model interval for that edge: "+lo.toFixed(2)+" to "+hi.toFixed(2)+" percentage points.","fine"));
    } else detail.append(el("p",call.note));
    detail.append(el("p","Four staying in: "+r.teammates.join(", ")+". Opponents: "+r.opponent_five.join(", ")+".","fine"));
    if (result.unmodeled_on_court.length) detail.append(el("p","League-average adjustment used for "+result.unmodeled_on_court.join(", ")+".","fine"));
  } catch (err) { out.append(el("p",err.message,"alert")); }
}
function update() {
  modified = true;
  const m = $("clock").value.trim().match(/^(\d{1,2}):([0-5]\d)$/);
  request.clock = m ? Number(m[1])*60+Number(m[2]) : NaN;
  request.lead = Number($("margin").value);
  draw();
}
$("team").onchange = ()=>start();
$("mode").onchange = ()=>start(true);
$("reset").onclick = ()=>start();
$("clock").oninput = update;
$("margin").onchange = update;
$("method").onclick=()=>$("about").showModal();
for(const btn of document.querySelectorAll("[data-close]")) btn.onclick=()=>$(btn.dataset.close).close();
function addName(parent,value,list,label,removable=false) {
  const wrap=el("div",undefined,"entry"),picker=el("select"),input=el("input");
  picker.setAttribute("aria-label",label);
  picker.add(new Option("Choose player",""));
  for(const option of $(list).options) picker.add(new Option(option.value,option.value));
  picker.add(new Option("Enter another name…","__custom"));
  picker.value=value;
  input.value=value;input.required=true;input.hidden=true;input.setAttribute("aria-label",label+" name");
  picker.required=true;
  picker.onchange=()=>{
    input.hidden=picker.value!=="__custom";
    input.value=input.hidden?picker.value:"";
    if(!input.hidden) input.focus();
  };
  wrap.append(picker,input);
  if(removable){const b=el("button","×","close");b.type="button";b.setAttribute("aria-label","Remove reserve");b.onclick=()=>wrap.remove();wrap.append(b);}
  parent.append(wrap);return picker;
}
function names(id) {return [...$(id).querySelectorAll("input")].map(n=>n.value.trim());}
$("edit").onclick=()=>{
  const r=request,own=[...new Set([...model.historical_rosters[r.team],r.starter_resting,...r.teammates,...r.reserves])].sort();
  $("own-names").replaceChildren(...own.map(n=>new Option(n,n)));
  $("all-names").replaceChildren(...[...new Set([...(model.historical_rosters[anchor.opponent]||[]),...r.opponent_five])].sort().map(n=>new Option(n,n)));
  $("e-rest").replaceChildren();addName($("e-rest"),r.starter_resting,"own-names","Starter coming out");$("e-venue").value=r.venue;$("e-pace").value=r.pace;
  for(const [id,players,list,label] of [["e-four",r.teammates,"own-names","Teammate"],["e-opps",r.opponent_five,"all-names","Opponent"],["e-bench",r.reserves,"own-names","Reserve"]]){
    $(id).replaceChildren();players.forEach((p,i)=>addName($(id),p,list,label+" "+(i+1),id==="e-bench"));
  }
  text("edit-error","");$("editor").showModal();
};
$("add").onclick=()=>addName($("e-bench"),"","own-names","Additional reserve",true).focus();
$("edit-form").onsubmit=e=>{
  e.preventDefault();const proposed={...request,starter_resting:names("e-rest")[0],venue:$("e-venue").value,pace:Number($("e-pace").value),teammates:names("e-four"),opponent_five:names("e-opps"),reserves:names("e-bench")};
  try{compare(model,proposed);request=proposed;modified=true;$("editor").close();draw();}
  catch(err){text("edit-error",err.message);}
};
start();
