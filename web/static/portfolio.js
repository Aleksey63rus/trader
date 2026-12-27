(() => {
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("bundle").textContent);
const offline = document.body.dataset.offline === "yes";
const esc = v => String(v ?? "—").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num = (v, n=2) => v == null ? "—" : Number(v).toLocaleString("ru-RU",{maximumFractionDigits:n});
const rub = v => v == null ? "—" : num(v) + " ₽";
const date = d => d.slice(0,10).split("-").reverse().join(".");
const when = d => date(d)+" "+d.slice(11,16);
const names = {decision:"Решение",buy:"Покупка",sell:"Продажа",credit:"Выплата",settle:"Расчёт",split:"Дробление",
  right:"Право",skip:"Пропуск",warning:"Внимание",pending:"Ожидание",wait:"Задержка",blocked:"Отказ",ambiguous:"Два касания",expired:"Срок истёк"};
const states = {enter:"вход",exit:"выход",hold:"держать",unknown:"нет данных",flat:"вне позиции"};
const step = {cash:2,actions:6,both:3,delay:4,priority:3,halt:5,limits:2};
const labels = {
  capital:"Начальный капитал, ₽", trade_pct:"Риск сделки, %",budget:"Предел сделки, ₽ (необязательно)",
  portfolio_pct:"Риск портфеля, %",issuer_pct:"Эмитент, %",sector_pct:"Отрасль, %",group_pct:"Связанные бумаги, %",
  slots:"Число позиций",drawdown_pct:"Остановка при просадке, %",participation_pct:"Доля объёма, %",
  commission_pct:"Комиссия на сторону, %",fixed_per_lot:"Доплата за лот на сторону, ₽",
  half_spread:"Половина спреда, шагов",slippage:"Проскальзывание, шагов",gap_pct:"Гэп ниже защиты, %",
  delay_minutes:"Задержка человека, мин",cash:"Свободные деньги, ₽",open:"Цена открытия, ₽",stop:"Защитный уровень, ₽",
  lot:"Акций в лоте",tick:"Шаг цены, ₽",available:"Доступный объём, акций",ceiling:"Верхняя граница цены",floor:"Нижняя граница цены",
  symbol:"Код бумаги",issuer:"Эмитент",sector:"Отрасль",group:"Группа связанных бумаг"
};
const textKeys = ["symbol","issuer","sector","group"];
const integers = ["slots","half_spread","slippage","delay_minutes","lot","available"];
let current, at, active, custom, busy=false;
const currentDay = () => current.days[at-1];
const msg = (message="", error=false) => {
  $("message").textContent=message;
  $("message").hidden=!message;
  $("message").className=error?"error":"";
};
function read(key){try{return localStorage.getItem(key)||"";}catch{return "";}}
function remember(key,value){try{localStorage.setItem(key,value);}catch{msg("Хранилище браузера недоступно. Сохраните результат в файл.",true);}}
function download(name, obj){
  const tag=document.createElement("a");
  tag.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:"application/json"}));
  tag.download=name+".json"; tag.click();
  setTimeout(()=>URL.revokeObjectURL(tag.href),2000);
}
async function api(route,body){
  const response=await fetch("/api/m4/"+route,{method:"POST",headers:{"Content-Type":"application/json","X-Investor-Lab":"m4"},body:JSON.stringify(body)});
  const result=await response.json();
  if(!response.ok){
    const err=result.detail;
    const detail=Array.isArray(err)?err.map(e=>(labels[e.loc.at(-1)]||e.loc.slice(1).join(" / "))+" — "+e.msg).join(". "):err;
    throw Error(detail || "Не удалось выполнить расчёт");
  }
  return result;
}
async function submit(action){
  if(busy) return;
  busy=true; msg();
  document.querySelectorAll("button, select, input").forEach(el=>{if(!el.disabled){el.dataset.lock="1";el.disabled=true;}});
  try{await action();}
  catch(e){msg(e.message,true);$("message").scrollIntoView({block:"center"});}
  finally{
    document.querySelectorAll("[data-lock]").forEach(el=>{el.disabled=false;delete el.dataset.lock;});
    busy=false;
    $("prev").disabled=at===1; $("next").disabled=at===current.days.length;
  }
}
function fields(id, prefix, values){
  $(id).innerHTML=Object.entries(values).map(([k,v])=>{
    const attr=textKeys.includes(k)?'type="text" pattern="[A-Z0-9][A-Z0-9_\\-]{0,23}" maxlength="24"':
      `type="number" min="0" step="${integers.includes(k)?1:"any"}" ${k.endsWith("_pct")?'max="100"':""}`;
    return `<label>${labels[k]}<input id="${prefix+k}" ${attr} value="${esc(v??"")}" ${k==="budget"?"":"required"} ${offline?"disabled":""}></label>`;
  }).join("");
}
function readFields(prefix, keys){
  return Object.fromEntries(keys.map(k=>{
    const value=$(prefix+k).value;
    return [k, value===""?null:integers.includes(k)?Number(value):value];
  }));
}
const line=(label,value,cls="")=>`<div class="line ${cls}"><span>${label}</span><b>${value}</b></div>`;
const stat=(label,value,color="")=>`<div class="stat"><span>${color?'<i class="key" style="background:'+color+'"></i>':""}${label}</span><b>${rub(value)}</b></div>`;
const cell=(label,value)=>`<td class="num" data-label="${label}">${value}</td>`;
const table=(head,rows)=>`<div class="scroll"><table><thead><tr>${head.map(t=>`<th>${t}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
function planHTML(p){
  const limits=Object.entries(p.caps).map(([k,n])=>line(data.limits[k],num(n)+" лот.",n===p.lots?"min":"")).join("");
  if(p.lot_risk==null) return `<div class="warn">Покупка заблокирована. ${esc(p.reason)}</div>`;
  return `<div class="amount">${num(p.lots)} лот. · ${num(p.shares)} акц.</div>
    <p>${p.lots?"Ограничивает размер":"Покупка заблокирована"} · ${esc(p.reason)}</p>
    ${line("Цены входа и выхода с учётом спреда и проскальзывания",num(p.entry,6)+" / "+num(p.exit_price,6))}
    ${line("Бюджет / риск лота",rub(p.budget)+" / "+rub(p.lot_risk))}
    ${line("Списание за покупку",rub(p.cost))}${line("Плановый риск",rub(p.risk))}
    ${line("Риск портфеля до → после",rub(p.before)+" → "+rub(p.after))}
    ${line("Свободно после входа",rub(p.cash_left))}
    ${line("Комиссии за обе стороны",rub(+p.fee_in + +p.fee_out))}
    ${line("Спред и проскальзывание",rub(p.friction))}
    <div class="warn">При открытии по ${num(p.gap_open,6)} ₽ ниже защиты расчётный убыток <b>${rub(p.gap_risk)}</b>. ${p.gap_in_band?"":"Цена за границей исполнения. "}Исполнение не гарантировано.</div>
    <h3>Предел по каждому условию</h3>${limits}`;
}
function eventHTML(e,day){
  let info=esc(e.reason);
  if(e.votes) info+=`<small>Инерция · ${states[e.votes.momentum]} / Средние · ${states[e.votes.average]} / Канал · ${states[e.votes.channel]}</small>
    <small>Расчёт ${when(e.ready)} · С задержкой ${when(e.eligible)}${e.stop?" · Защита "+num(e.stop,6):""}</small>`;
  else if(e.eligible) info+=`<small>С учётом задержки · ${when(e.eligible)}</small>`;
  if(e.expires) info+=`<small>Срок входа до ${when(e.expires)}</small>`;
  if(e.quantity) info+=`<small>${num(e.quantity)} акц. × ${num(e.price,6)} ₽ · Комиссия ${rub(e.fee)}</small>`;
  if(e.amount!=null) info+=`<small>Сумма ${rub(e.amount)}${e.settles?" · Расчёт "+date(e.settles):""}</small>`;
  if(e.pnl!=null) info+=`<small>Результат ${rub(e.pnl)}</small>`;
  if(e.ambiguous) info+=`<strong class="bad">Границы ${rub(e.pnl)} … ${rub(e.upper)} · Учтено ${rub(e.pnl)}</strong>`;
  if(e.stop && !e.votes) info+=`<small>Защита ${num(e.stop,6)}${e.target?" · Цель "+num(e.target,6):""}</small>`;
  if(e.plan) info+=`<details><summary>Расчёт лотов</summary>${planHTML(e.plan)}</details>`;
  if(e.source && !e.votes) info+=`<small>Основание · ${esc(e.source)}</small>`;
  return `<tr><td>${date(day)}<small>${esc(e.symbol)}</small></td><td><b>${names[e.kind]}</b><br>${info}</td>
    ${cell("Свободно",rub(e.cash))}${cell("Ожидается",rub(e.due))}
    <td>${Object.entries(e.shares).map(([k,q])=>esc(k)+" × "+num(q)).join("<br>")||"Без позиций"}</td></tr>`;
}
function draw(){
  const d=currentDay(), a=d.account, s=d.summary, q=current.case.sessions[at-1];
  $("date").textContent=date(d.day)+" · Закрытие";
  $("timeline").max=current.days.length; $("timeline").value=at;
  $("step").textContent="Сессия "+at+" из "+current.days.length;
  $("prev").disabled=at===1; $("next").disabled=at===current.days.length;
  const width=v=>100*Number(v)/Math.max(.01,Number(s.equity));
  $("balance").innerHTML=`<div class="grid">${stat("Стоимость портфеля",s.equity)}${stat("Свободные деньги",s.cash,"#006d66")}
    ${stat("К получению",s.due,"#d4932c")}${stat("Акции",s.holdings,"#4469a2")}</div>
    <div class="stack">${[s.cash,s.due,s.holdings].map(x=>`<i style="width:${width(x)}%"></i>`).join("")}</div>
    <div class="grid">${stat("Открытый риск",s.risk)}${stat("Закрытые сделки",s.realized)}${stat("Переоценка акций",s.unrealized)}${stat("Права на выплаты¹",s.income)}</div>
    <div class="sub">Лимит риска ${rub(s.risk_limit)} · Просадка ${num(s.drawdown)}% · Комиссии ${rub(s.fees)} · Спред и проскальзывание ${rub(s.friction)} · ¹ Включая полученные</div>`;
  const warnings=[];
  if(s.paused) warnings.push("Достигнут предел просадки. Покупки остановлены.");
  if(+s.risk > +s.risk_limit) warnings.push("Открытый риск превысил лимит. Новые покупки заблокированы.");
  if(Object.values(a.positions).some(p=>p.stale)) warnings.push("Есть устаревшая оценка. Проверьте доступность выхода.");
  if(d.events.some(e=>e.kind==="ambiguous")) warnings.push("Порядок касаний неизвестен. При доступном объёме учтён защитный выход.");
  $("warning").innerHTML=warnings.length?`<div class="warn">${warnings.join(" ")}</div>`:"";
  const rows=current.days.slice($("history").checked?0:at-1,at).flatMap(day=>day.events.map(e=>eventHTML(e,day.day)));
  $("ledger").innerHTML=rows.length?table(["Дата и бумага","Действие и основание","Свободно","К получению","Акции после"],rows):"<p>Операций за сессию нет. Позиции переоценены по доступным ценам.</p>";
  const positions=Object.entries(a.positions).map(([k,p])=>`<tr><td>${esc(k)}<small>${p.stale?"Последняя цена":"Открыто"} · ${date(p.marked)}</small></td>
    <td>${num(p.shares)} шт. · ${num(Math.floor(p.shares/p.lot))} лот.</td>
    <td>${num(p.mark,6)} / ${num(p.stop,6)}</td><td>${rub(p.cost)}</td><td>${rub(s.marks[k])}</td>
    <td>${rub(+s.marks[k]-p.cost)}</td><td>${rub(s.risks[k])}</td></tr>`);
  $("positions").innerHTML=positions.length?table(["Бумага","Объём","Цена / защита","Затраты","Оценка","Переоценка","Риск"],positions)+"<p>Исход открытой позиции ещё неизвестен.</p>":"<p>На выбранную дату акций нет.</p>";
  const pending=Object.entries(a.orders).flatMap(([k,list])=>list.map(o=>line(esc(k)+" · "+esc(o.reason),"после "+when(o.eligible))));
  for(const r of a.sales) pending.push(line(esc(r.symbol)+" · расчёт "+date(r.settle),rub(r.amount)));
  for(const [k,v] of Object.entries(a.rights)) pending.push(line(esc(k)+" · ждём подтверждения выплаты",rub(v)));
  $("pending").innerHTML=pending.join("")||"<p>Нет незавершённых операций.</p>";
  $("session").textContent=JSON.stringify(q,null,2);
  if(!offline && $("linked").checked) updateLink();
}
function show(report, index, description){
  current=report; at=Math.min(index,current.days.length);
  $("description").textContent=description;
  $("conditions").textContent="Капитал "+rub(report.case.capital)+" · "+report.version+" · Код расчёта "+report.proof.slice(0,12);
  if(!offline) fields("policy","p_",{capital:report.case.capital,...report.case.policy});
  else $("conditions").textContent+=" · "+Object.entries(report.case.policy).map(([k,v])=>labels[k]+" "+(v??"—")).join(" · ");
  draw();
}
function choose(name,index){
  active=name; custom=false; $("case").value=name;
  $("case").querySelector('option[value="custom"]')?.remove();
  msg(); $("history").checked=false;
  show(data.cases[name],index||step[name],data.cases[name].description);
}
function edited(result,index){
  if(!custom) $("case").add(new Option("Свой расчёт","custom"));
  custom=true; $("case").value="custom";
  show(result,index,"Изменённые учебные условия. Сверка по эталонным суммам доступна в исходных примерах.");
}
function tab(id){
  document.querySelectorAll(".tab").forEach(e=>e.hidden=e.id!==id);
  document.querySelectorAll("[data-tab]").forEach(e=>e.setAttribute("aria-pressed",String(e.dataset.tab===id)));
  msg();
}
for(const [key,item] of Object.entries(data.cases)) $("case").add(new Option(item.title,key));
$("case").onchange=()=>choose($("case").value);
$("timeline").oninput=e=>{at=Number(e.target.value);draw();};
$("prev").onclick=()=>{at--;draw();};
$("next").onclick=()=>{at++;draw();};
$("history").onchange=draw;
$("download").onclick=()=>download("investor-m4",current);
document.querySelectorAll("[data-tab]").forEach(e=>e.onclick=()=>tab(e.dataset.tab));

const defaults=data.calculator;
const policyKeys=Object.keys(data.standard);
const quoteKeys=["open","tick","lot","available","floor","ceiling","issuer","sector","group"];
const selectKeys=(obj,keys)=>Object.fromEntries(keys.map(k=>[k,obj[k]]));
function resetCalc(){
  const q=defaults.quote, s=defaults.policy;
  fields("baseInputs","c_",{cash:defaults.cash,budget:s.budget,open:q.open,stop:defaults.protection.stop,lot:q.lot,tick:q.tick,available:q.available,symbol:defaults.symbol});
  const {budget,...rest}=s;
  fields("moreInputs","c_",{...rest,...selectKeys(q,quoteKeys.slice(4))});
  $("result").innerHTML=planHTML(data.result);
  if(!offline){$("linked").checked=false;$("linkedInfo").hidden=true;}
}
function updateLink(){
  const linked=$("linked").checked;
  ["cash",...policyKeys].forEach(k=>{
    const field=$("c_"+k);
    field.disabled=linked;
    const ref=linked?current.case.policy:defaults.policy;
    field.value=k==="cash"?(linked?currentDay().account.cash:defaults.cash):(ref[k]??"");
  });
  $("linkedInfo").hidden=!linked;
  $("linkedInfo").textContent="Остаток на "+date(currentDay().day)+" · Учитываются все открытые позиции. Укажите новый код бумаги и её группу.";
  $("result").innerHTML="<p>Нажмите «Рассчитать» для новых условий.</p>";
}
if(!offline){
  $("defaults").onclick=()=>fields("policy","p_",{capital:100000,...data.standard});
  $("original").onclick=()=>choose(active);
  $("settings").onsubmit=e=>{
    e.preventDefault();
    const request={...current.case,capital:$("p_capital").value,policy:readFields("p_",policyKeys)};
    submit(async()=>{
      const result=await api("run",{case:request});
      edited(result,at);
      msg("Портфель пересчитан с начала. Параметры изменены только в учебном примере.");
      $("book").scrollIntoView();
    });
  };
  $("source").onclick=()=>download("m4-input",current.case);
  $("import").onchange=e=>{
    const file=e.target.files[0]; e.target.value="";
    if(!file) return;
    submit(async()=>{
      if(file.size>2000000) throw Error("Выберите JSON до 2 МБ");
      const example=JSON.parse(await file.text());
      const result=await api("run",{case:example.case||example});
      edited(result,1); $("book").scrollIntoView();
    });
  };
  $("token").value=read("m4-last");
  $("savePoint").onclick=()=>submit(async()=>{
    const point=await api("run",{case:current.case,save_at:at});
    $("token").value=point.key;remember("m4-last",point.key);
    $("pointStatus").textContent="Точка сохранена на "+date(currentDay().day)+". Продолжение использует исходные условия этой точки.";
  });
  $("restore").onclick=()=>submit(async()=>{
    const result=await api("restore",{key:$("token").value.trim()});
    const same=result.proof===current.proof;
    const match=Object.keys(data.cases).find(k=>data.cases[k].proof===result.proof);
    if(match) choose(match,result.days.length); else edited(result,result.days.length);
    $("pointStatus").textContent="Восстановлено сессий — "+result.restored+". Досчитано — "+(result.days.length-result.restored)+". "+
      (same?"Результат полностью совпал с исходным расчётом.":"Загружена другая история.");
  });
  $("linked").onchange=updateLink;
  $("calculator").oninput=()=>{$("result").innerHTML="<p>Нажмите «Рассчитать» для новых условий.</p>";};
  $("resetCalc").onclick=resetCalc;
  $("calculator").onsubmit=e=>{
    e.preventDefault();
    const payload={symbol:$("c_symbol").value,cash:$("c_cash").value,
      policy:readFields("c_",policyKeys),quote:readFields("c_",quoteKeys),protection:{stop:$("c_stop").value}};
    if($("linked").checked) Object.assign(payload,{case:current.case,through:at});
    submit(async()=>{
      $("result").innerHTML=planHTML(await api("size",payload));
      if(window.innerWidth<830) $("result").scrollIntoView();
    });
  };
}
const checks=[
  ["calc","Риск лота","Бюджет допускает 22 лота. Денег хватает на 12 лотов, или 120 акций. Плановый риск 540 ₽."],
  ["cash","Общий остаток","Из 12 030 ₽ первая покупка использует 8 020 ₽, вторая 4 010 ₽. На руках 80 и 40 акций."],
  ["actions","Дивиденд, дробление и гэп","После выплаты 240 ₽ свободно 88 210 ₽. После гэпа к получению 10 500 ₽. На последней дате 98 710 ₽."],
  ["both","Два касания","При границах −450 и +750 ₽ в стоимости отражено −450 ₽. Осталось 99 550 ₽ с учётом расчётов."],
  ["delay","Время решения","Расчёт готов в 09:50, решение принято в 10:05. Первый вход истёк. По новой идее вход в сессию 4, продажа только в сессию 5."],
  ["priority","Сначала выход","Продажа приносит 10 175 ₽ к получению. Покупка в ту же сессию блокируется. После расчёта свободно 150 ₽ за вычетом покупки."],
  ["halt","Остановка и частичный выход","В сессиях 3 и 4 продажи нет. Затем продано 40 и 60 акций. Окончательный остаток 99 930 ₽."],
  ["limits","Лимиты и открытый результат","Приобретено 190 и 100 акций. Третья покупка отклонена. На последнюю дату переоценка +729,41 ₽, закрытых сделок нет."],
  ["restart","Восстановление","Сохраните точку после сессии 4 в примере с выплатой. После восстановления итог составляет 98 710 ₽. В автономной версии см. число проверенных перезапусков."]
];
const storageKey="m4-review-"+Object.values(data.cases).map(v=>v.proof.slice(0,8)).join("");
let answers={};
try{answers=JSON.parse(read(storageKey)||"{}")||{};}catch{answers={};}
if(data.audit){
  const a=data.audit;
  $("audit").innerHTML=`<div class="note">Сверено операций — ${a.operations}, сессий — ${a.days}. Успешных перезапусков — ${a.restored}. Изменение порядка бумаг проверено в ${a.reversed} сценариях.</div>`;
}
for(const [id,title,description] of checks){
  const row=document.createElement("div");row.className="review";
  row.innerHTML=`<div><b>${title}</b><p>${description}</p><button>Открыть проверку</button></div>
    <div><label>Решение<select><option>Без решения</option><option>Принято</option><option>Замечание</option></select></label>
    <textarea aria-label="Замечание · ${title}" placeholder="Комментарий" maxlength="2000" rows="2"></textarea></div>`;
  $("checklist").append(row);
  row.querySelector("button").onclick=()=>{
    if(id==="calc"){resetCalc();tab("calc");}
    else{
      const restart=id==="restart";
      choose(restart?"actions":id,restart?4:step[id]);tab("book");
      $("history").checked=true;draw();
      if(restart&&!offline) $("points").open=true;
    }
    window.scrollTo(0,0);
  };
  const select=row.querySelector("select"),note=row.querySelector("textarea");
  select.value=answers[id]?.decision||"Без решения";note.value=answers[id]?.note||"";
  function collect(){
    answers[id]={title,decision:select.value,note:note.value};
    remember(storageKey,JSON.stringify(answers));
  }
  select.onchange=collect;note.oninput=collect;
  answers[id]={title,decision:select.value,note:note.value};
}
$("exportReview").onclick=()=>download("m4-review",{checks:answers,proofs:Object.fromEntries(Object.entries(data.cases).map(([k,c])=>[k,c.proof]))});
resetCalc();choose("cash");
})();
