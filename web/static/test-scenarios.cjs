'use strict';
const assert = require('node:assert/strict');
const {assessment,validDate,pct,validScenario}=require('./scenarios-ru.js');

const d={symbol:'DEMO',snapshot:'demo',demo:true,asOf:'2026-12-18',close:100,policy:'level-until-event-v1',horizon:null};
const e={key:'s1',target:105,cancel:96,boundary:'strict',status:'active',direction:'up'};
const a={symbol:'DEMO',snapshot:'demo',demo:true,asOf:d.asOf,knownThrough:'2026-12-17',target:105,cancel:96,boundary:'strict',direction:'up',policy:d.policy,horizon:null,eventKey:'s1',passed:true,state:'validated',p:.43,lo:.36,hi:.51,hits:82,n:200,testN:160};
const check=(change={})=>assessment({...e,estimate:{...a,...change}},d);
assert.equal(check().estimate.p,.43);
assert.equal(check({state:'frequency'}).history.n,200);
assert.equal(pct(.43),'43 %');
for(const change of [{p:1.1},{p:1},{p:0},{p:NaN},{p:.68},{lo:.51},{hi:null},{testN:0},{n:0},{hits:220},{n:1.5},{passed:false},{knownThrough:'2026-12-20'},{knownThrough:'2026-11-31'},{asOf:'2026-12-01'},{eventKey:'s2'},{symbol:'SBER'},{snapshot:'other'},{target:108},{cancel:95},{boundary:'touch'},{horizon:21},{direction:'down'},{demo:false},{state:'frequency'}]){
  assert.equal(check(change).estimate,undefined,JSON.stringify(change));
}
for(const state of ['archive','no_target','inactive','diagnostic','already_hit'])assert(!assessment({...e,status:state,estimate:a},d).estimate);
assert(!assessment({...e,score:1,coverage:1},d).estimate);
assert(!validScenario({...e,cancel:101},d));assert(!validScenario({...e,cancel:100,boundary:'touch'},d));
assert(validScenario({...e,direction:'down',target:94,cancel:104},d));
assert(validDate('2024-02-29'));assert(!validDate('2025-02-29'));
console.log('Проверки допуска, границ, дат и привязки к прогнозу пройдены.');
