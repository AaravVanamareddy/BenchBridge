import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {compare} from "../dashboard/dist/rotation.mjs";

const read=file=>JSON.parse(readFileSync(file,"utf8"));
const base="build/results/";
const model=read(base+"model_through_2025.json");
function same(actual,expected) {
  if(typeof expected==="number") assert.ok(Math.abs(actual-expected)<1e-8,actual+" vs "+expected);
  else if(expected!==null && typeof expected==="object") {
    assert.deepEqual(Object.keys(actual).sort(),Object.keys(expected).sort());
    for(const key of Object.keys(expected)) same(actual[key],expected[key]);
  } else assert.equal(actual,expected);
}
const cases=[...Object.values(read(base+"team_examples.json")),read(base+"pressure_example.json")];
for(const item of cases) same(compare(model,item.request),item.result);
const planning=read(base+"model_through_2026.json");
for(const {request} of cases) {
  const scenario={...request};delete scenario.as_of;
  const result=compare(planning,scenario);
  assert.equal(result.ranked_options.length,scenario.reserves.length);
  assert.throws(()=>compare(planning,request));
  assert.throws(()=>compare(planning,{...scenario,clock:12}));
  const unknown=compare(planning,{...scenario,reserves:[...scenario.reserves,"Unknown rookie"]});
  assert.equal(unknown.status,"limited_history");
  assert.equal(unknown.ranked_options.at(-1).gap_behind_first_pp,null);
}
console.log("Matched all 31 archived Python results. Checked planning and invalid inputs for all 30 teams.");
