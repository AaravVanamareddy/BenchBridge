// Browser implementation of benchbridge.compare, evaluated against the saved Python results.
export const person = name => name.normalize("NFKD").replace(/[^\x00-\x7F]/g, "").toLowerCase().replace(/[^a-z0-9]/g, "");
const clip = x => Math.max(-2, Math.min(2, x));
const sum = values => values.reduce((a,b) => a+b, 0);
function quantile(values, fraction) {
  const ordered = [...values].sort((a,b) => a-b);
  const pos = (ordered.length-1)*fraction, i = Math.floor(pos);
  return ordered[i] + (pos-i)*((ordered[i+1] ?? ordered[i])-ordered[i]);
}
function winCurve(m, secondsAfter) {
  const minutes = secondsAfter / 60;
  const [a, b, c] = m.win_coefficients;
  const slope = (a + c / (1 + minutes / 5)) / Math.sqrt(minutes + .45);
  const offset = m.win_intercept + b * Math.sqrt(minutes / 48);
  return homeMargin => {
    let total = 0;
    for (const error of m.residuals) total += 1 / (1 + Math.exp(-slope * (homeMargin + error) - offset));
    return total / m.residuals.length;
  };
}

export function teamWinPercent(model, request, netPoints) {
  if (netPoints === null) return null;
  const home = request.venue === "home";
  const margin = request.lead + netPoints;
  const win = winCurve(model, (4 - request.period) * 720 + request.clock - 60);
  const pHome = win(home ? margin : -margin);
  return 100 * (home ? pHome : 1 - pHome);
}

export function coachCall(result) {
  const known = result.ranked_options.filter(row => row.expected_team_net_points !== null);
  if (result.status === "only_available_option") return {label:"Only available reserve", name:result.ranked_options[0].player, note:"The bench list contains one player."};
  if (!known.length) return {label:"No player estimate", name:null, note:"The listed reserves have no recorded minutes in this model."};
  if (known.length === 1) return {label:"Only modeled reserve", name:known[0].player, note:"The other reserves have no player estimate, so a comparison is unavailable."};
  if (known[0].expected_team_net_points === known[1].expected_team_net_points || result.top_two_gap_pp === 0) return {label:"Even projection", name:null, note:"The leading reserves have the same projected win chance."};
  if (result.recommendation) return {label:"Recommended substitution", name:result.recommendation, note:"This player leads the available bench options after accounting for model uncertainty."};
  if (result.status === "limited_history") return {label:"Model lean · Limited history", name:known[0].player, note:"Highest projection among modeled reserves. At least one option has limited history."};
  return {label:"Model lean · Close call", name:known[0].player, note:"This player has the highest estimate. The difference is small enough that another choice could be just as effective."};
}

export function compare(m, r) {
  const {team, venue, period, clock, lead, teammates, opponent_five, reserves} = r;
  const pace = r.pace ?? m.default_pace;
  if (!Object.hasOwn(m.historical_rosters,team) || !["home","away"].includes(venue)) throw Error("Choose a team and venue.");
  if (r.as_of && r.as_of <= m.trained_through) throw Error("Choose a model trained before the replay.");
  if (!Number.isInteger(period) || period<1 || period>4 || !Number.isInteger(clock) || clock<60 || clock>720 || (period===4 && clock===60)) throw Error("Allow a full minute in the quarter, ending before the final buzzer.");
  if (!Number.isInteger(lead) || !Number.isFinite(pace) || pace<=0) throw Error("Enter a whole-number margin and a positive pace.");
  if (teammates.length!==4 || opponent_five.length!==5 || !reserves.length) throw Error("Choose four teammates, five opponents and at least one reserve.");
  const names = [r.starter_resting,...teammates,...opponent_five,...reserves].map(person);
  if (names.includes("") || new Set(names).size!==names.length) throw Error("Give each slot a different player name.");
  const sign = venue==="home" ? 1 : -1;
  const seconds=(4-period)*720+clock, l=clip(sign*lead/10), late=1-seconds/2880, close=late*Math.exp(-Math.abs(l));
  const factors=[1,l,late,l*late,clip((pace-100)/15),close,l*close];
  const col=n=>Object.hasOwn(m.players,person(n)) ? 7+m.players[person(n)] : null;
  const own=teammates.map(col).filter(i=>i!==null), opp=opponent_five.map(col).filter(i=>i!==null);
  const common=b=>sum(factors.map((v,i)=>v*b[i]))+sign*(sum(own.map(i=>b[i]))-sum(opp.map(i=>b[i])));
  const base=common(m.parameters);
  const win = winCurve(m, seconds - 60);
  const rows=reserves.map(player=>{
    const i=col(player), id=person(player);
    const [training_minutes,training_games]=m.history[id]??[0,0];
    const key=[...teammates,player].map(person).sort().join("|");
    const [same_five_minutes,same_five_games]=m.team_fives[team][key]??[0,0];
    return {player,training_minutes,training_games,same_five_minutes,same_five_games,
      expected_team_net_points:i===null?null:sign*base+m.parameters[i],gap_behind_first_pp:null};
  });
  rows.sort((x,y)=>(y.expected_team_net_points??-Infinity)-(x.expected_team_net_points??-Infinity) || person(x.player).localeCompare(person(y.player),"en"));
  const known=rows.filter(x=>x.expected_team_net_points!==null);
  if (known.length) {
    const top=win(sign*(lead+known[0].expected_team_net_points));
    for (const x of known) x.gap_behind_first_pp=100*sign*(top-win(sign*(lead+x.expected_team_net_points)));
  }
  let interval=null;
  if (known.length>=2) {
    const [first,second]=known.slice(0,2).map(x=>col(x.player));
    const gaps=m.bootstrap.map(draw=>{
      const baseline=sign*lead+common(draw);
      return 100*sign*(win(baseline+sign*draw[first])-win(baseline+sign*draw[second]));
    });
    interval=[quantile(gaps,.025),quantile(gaps,.975)];
  }
  const exp=known.filter(x=>x.training_games>=5 && x.training_minutes>=12);
  let shortlist=rows.map(x=>x.player), preferred=null;
  if (exp.length>=2 && m.league_gate) {
    const cols=exp.map(x=>col(x.player));
    const widths=m.bootstrap.map(draw=>{
      const err=cols.map(i=>draw[i]-m.parameters[i]);
      return Math.max(...err)-Math.min(...err);
    });
    const width=quantile(widths,.95);
    const retained=exp.filter(x=>exp[0].expected_team_net_points-x.expected_team_net_points<=width).map(x=>x.player);
    if (retained.length===1) preferred=retained[0];
    shortlist=[...retained,...rows.filter(x=>!exp.includes(x)).map(x=>x.player)];
  }
  const gap=known[1]?.gap_behind_first_pp??null;
  let status="no_clear_preference";
  if (rows.length===1) status="only_available_option";
  else if (exp.length<rows.length) status="limited_history";
  else if (!m.league_gate) status="league_validation_inconclusive";
  else if (preferred && gap>0) status="model_preference";
  return {status,recommendation:status==="model_preference"?preferred:null,shortlist,preference_among_experienced:preferred,
    ranked_options:rows,top_two_gap_pp:gap,top_two_interval_95_pp:interval,
    unmodeled_on_court:[...teammates,...opponent_five].filter(n=>col(n)===null),trained_through:m.trained_through,pace_used:pace};
}
