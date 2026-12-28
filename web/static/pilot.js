(() => {
"use strict";
const $=id=>document.getElementById(id);
const report=JSON.parse($("source").textContent);
const names={momentum:"Инерция",average:"Средние",channel:"Канал Дончиана",hold:"Удержание",cash:"Деньги"};
const color={momentum:"#8255ad",average:"#b05214",channel:"#00766b",hold:"#3359ac",cash:"#758794"};
const labels={base:"Базовые условия",cost:"Двойные расходы",late:"Вход и выход в 10:15",lag:"Перенос на сессию",short:"Меньшие окна",long:"Большие окна"};
const active=["momentum","average","channel"], all=[...active,"hold","cash"];
const num=(x,n=2)=>x==null?"—":Number(x).toLocaleString("ru-RU",{maximumFractionDigits:n,minimumFractionDigits:n});
const pct=x=>x==null?"—":num(x)+"%";
const rub=x=>x==null?"—":num(x)+" ₽";
const date=d=>d?d.split("-").reverse().join("."):"—";
const signed=x=>(x>0?"+":"")+num(x);
const amount=x=>`<b class="${x>0?"good":x<0?"bad":""}">${signed(x)}%</b>`;
const escape=s=>String(s??"—").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const table=(head,rows)=>`<div class="scroll"><table><thead><tr>${head.map((h,i)=>`<th class="${i?"num":""}">${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
const row=(title,rest,cls="")=>`<tr class="${cls}"><td>${title}</td>${rest.map(x=>`<td class="num">${x}</td>`).join("")}</tr>`;
const line=(label,x)=>`<div class="line"><span>${label}</span><b>${x}</b></div>`;
const stat=(label,x)=>`<div class="stat"><span>${label}</span><b>${x}</b></div>`;
function get(rule,profile=$("profile").value){
  if(rule==="cash"||(rule==="hold"&&["short","long"].includes(profile)))profile="base";
  return report.results[[$("universe").value,rule,profile].join("/")];
}
function label(rule){
  if(rule!=="hold")return names[rule];
  return $("universe").value==="SBER+GAZP"?"Удержание 50/50":"Удержание 100%";
}
function share(curve){
  return 100*curve.reduce((s,r)=>s+1-(Number(r.cash)+Number(r.due))/Number(r.equity),0)/curve.length;
}
function total(){
  $("scores").innerHTML=table(["Портфель","Стоимость","За период","Просадка","В акциях","Покупки","Издержки"],all.map(k=>{
    const {metrics:m,curve}=get(k);
    return row(label(k),[rub(m.final),amount(m.net_pct),pct(m.drawdown_pct),pct(share(curve)),m.buys,rub(m.fees+m.friction)],k===$("rule").value?"chosen":"");
  }));
  const item=get($("rule").value), m=item.metrics;
  $("explain").textContent=names[item.rule]+" · Разность с удержанием "+signed(item.delta)+" п. п. за период.";
  const sells=item.curve.flatMap(d=>d.events.filter(e=>e.kind==="sell"));
  const bySymbol={};
  for(const e of sells)bySymbol[e.symbol]=(bySymbol[e.symbol]||0)+Number(e.pnl);
  const breakdown=Object.entries(bySymbol).map(([s,v])=>escape(s)+" "+signed(v)+" ₽").join(" · ");
  $("finding").textContent=!m.buys?
    "Покупок нет. Истёкших входов — "+m.expired+", отказов по условиям — "+m.blocked+". Нулевой результат означает сохранение денег.":
    "Закрытых сделок — "+m.closed+". "+(breakdown||"Финансовый результат закрытых сделок отсутствует.")+
    (m.open?" · Переоценка открытых позиций "+rub(m.unrealized):"");
  $("detail").textContent=names[item.rule]+" · Операции";
  $("outcome").textContent=labels[item.profile];
  $("numbers").innerHTML=stat("Закрытый результат",rub(m.realized))+stat("Переоценка",rub(m.unrealized))+stat("Комиссии",rub(m.fees))+stat("Спред и проскальзывание",rub(m.friction));
  const moves=[];
  for(const d of item.curve)for(const e of d.events){
    if(!["buy","sell","blocked","expired","pending"].includes(e.kind))continue;
    const why={buy:"Покупка",sell:"Продажа",expired:"Срок истёк",blocked:"Отказ",pending:"Ожидание"}[e.kind];
    const info=e.kind==="buy"?"Защита "+num(e.stop):escape(e.reason);
    moves.push(row(date(d.day)+" · "+e.time,[escape(e.symbol),why+"<small>"+info+"</small>",e.quantity??"—",num(e.price),rub(e.fee),rub(e.pnl)]));
  }
  $("statement").innerHTML=moves.length?table(["Дата и время","Бумага","Действие","Акций","Цена, ₽","Комиссия","Результат"],moves):"<p>Исполнений и отказов нет.</p>";
  $("closing").textContent="Свободно "+rub(m.cash)+" · К получению "+rub(m.due)+" · Открытых позиций "+m.open+" · Ожидающих решений "+m.pending+". Пропуски и ожидания не считаются сделками.";
  const u=item.uncertainty;
  $("more").innerHTML=line("Август – сентябрь",pct(m.first_period))+line("Октябрь – декабрь",pct(m.second_period))+
    line("От пика до дна",m.trough?date(m.peak)+" → "+date(m.trough):"—")+
    line("Восстановление",m.trough?(m.recovery?date(m.recovery):"К концу периода нет"):"—")+
    line("Волатильность за год",pct(m.volatility_pct))+line("Коэффициент Шарпа",num(m.sharpe))+
    line("Оборот к начальному счёту",pct(m.turnover_pct))+line("Доля закрытий с акциями",pct(m.exposure_pct))+
    line("Средний результат закрытой сделки",rub(m.average))+line("Пропуск среди покупок и отказов",pct(m.missed_pct))+
    line("Годовая разность с удержанием",signed(u.annual_difference)+" п. п.")+
    line("Нижняя граница годовой разности",num(u.lower)+" п. п.")+
    `<p>Всего ${u.observations} изменений и ${u.blocks} полных блоков по 20. Независимость блоков не установлена. Использованы 10 000 парных выборок и односторонняя граница 95% с поправкой на ${u.tests} сравнений. На таком коротком участке годовое приведение усиливает разброс. Граница относится к разности двух вариантов, а не к убытку по счёту.</p>`;
  $("stress").innerHTML=table(["Вариант",...active.map(k=>names[k]),"Удержание"],Object.entries(labels).map(([key,title])=>
    row(title,[...active,"hold"].map(k=>amount(get(k,key).metrics.net_pct)),key===$("profile").value?"chosen":"")));
  $("legend").innerHTML=all.map(k=>`<span><i style="background:${color[k]}"></i>${label(k)}</span>`).join("");
  plot();
}
const values=k=>get(k).curve.map(d=>100*(Number(d.equity)/report.initial-1));
const cursor=$("cursor");
cursor.max=report.days-1;cursor.value=report.days-1;
let geometry;
function focus(){
  const i=Number(cursor.value);
  const {x,y}=geometry;
  $("focus").innerHTML=`<line x1="${x(i)}" x2="${x(i)}" y1="12" y2="218" stroke="#728392" stroke-dasharray="4 3"/>`+
    all.map(k=>`<circle cx="${x(i)}" cy="${y(values(k)[i])}" r="3" fill="${color[k]}"/>`).join("");
  $("readout").innerHTML="<b>"+date(get("cash").curve[i].day)+"</b>"+
    all.map(k=>`<span>${label(k)} <b>${signed(values(k)[i])}%</b></span>`).join("");
}
function plot(){
  const el=$("plot"),w=Math.max(260,el.clientWidth);
  const allValues=all.flatMap(values);
  const hi=Math.max(1,Math.ceil(Math.max(...allValues))),lo=Math.min(-1,Math.floor(Math.min(...allValues)));
  const x=i=>46+(w-52)*i/(report.days-1), y=a=>12+206*(hi-a)/(hi-lo);
  geometry={x,y};
  el.setAttribute("viewBox",`0 0 ${w} 250`);
  let svg="";
  for(let i=0;i<=4;i++){
    const v=lo+(hi-lo)*i/4;
    svg+=`<line x1="46" x2="${w-6}" y1="${y(v)}" y2="${y(v)}" stroke="#dae3e8"/><text x="0" y="${y(v)+4}" font-size="12">${num(v,1)}</text>`;
  }
  for(const i of [0,Math.floor(report.days/2),report.days-1]){
    svg+=`<text x="${x(i)}" y="240" font-size="12" text-anchor="${i===0?"start":i===report.days-1?"end":"middle"}">${date(get("cash").curve[i].day).slice(0,5)}</text>`;
  }
  const chosen=$("rule").value;
  for(const k of [...all.filter(t=>t!==chosen),chosen]){
    const points=values(k).map((v,i)=>x(i)+","+y(v)).join(" ");
    svg+=`<polyline points="${points}" stroke="${color[k]}" fill="none" stroke-width="${k===chosen?2.7:1.6}" stroke-linejoin="round" ${k==="cash"?'stroke-dasharray="4 4"':""}/>`;
  }
  el.innerHTML=svg+'<g id="focus"></g>';focus();
}
function point(e){
  const box=$("plot").getBoundingClientRect();
  cursor.value=Math.round((e.clientX-box.left-46)/(box.width-52)*(report.days-1));focus();
}
$("plot").onpointermove=point;$("plot").onpointerdown=point;
cursor.oninput=focus;
window.addEventListener("resize",plot);
for(const key of ["rule","profile","universe"])$(key).onchange=total;
function download(name,data){
  const el=document.createElement("a");
  el.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:"application/json"}));
  el.download=name+".json";el.click();setTimeout(()=>URL.revokeObjectURL(el.href),2000);
}
$("export").onclick=()=>download("investor-m5",report);
const questions=["Совпадают условия учебного счёта и защиты","Проверены входы, выходы и истёкшие сигналы","Проверены издержки, переоценка и просадка","Сопоставлены варианты и вклад отдельных акций","Ограничения и статус изученных дат понятны"];
$("reviewList").innerHTML=questions.map(q=>`<label><select><option>Без решения</option><option>Принято</option><option>Замечание</option></select>${q}</label>`).join("");
$("save").onclick=()=>download("m5-review",{protocol:report.protocol,notes:$("memo").value,answers:[...$("reviewList").querySelectorAll("select")].map((e,i)=>[questions[i],e.value])});
total();
})();
