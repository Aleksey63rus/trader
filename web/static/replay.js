"use strict";
(() => {
const el = id => document.getElementById(id);
const data = JSON.parse(el("data").textContent);
const fmt = (x,n=2) => x==null ? "—" : x.toLocaleString("ru-RU",{minimumFractionDigits:n,maximumFractionDigits:n});
const price = x => x==null?"—":x.toLocaleString("ru-RU",{minimumFractionDigits:2,maximumFractionDigits:8});
const signed = x => x==null?"—":(x>0?"+":"")+fmt(x);
const pct = x => x==null?"—":signed(x)+"%";
const date = d => d ? d.slice(0,10).split("-").reverse().join(".")+d.slice(10) : "—";
const side = n => n===1?"Long":"Short";
const owner = {channel:"Канал",average:"Средние",pa_turn:"Price Action",pullback:"Отбой",sweep:"Пробой"};
const unique = a => Array.from(new Set(a.map(t=>t.symbol))).sort();
const opt = (id,rows) => el(id).replaceChildren(...rows.map(([v,t])=>new Option(t,v)));
const set = (id,str) => el(id).innerHTML=str;
const list = (id,labels,rows,pick=-1) => {
  const row = (a,tag) => a.map(v=>"<"+tag+">"+(v??"—")+"</"+tag+">").join("");
  set(id,rows.length?"<table><thead><tr>"+row(labels,"th")+"</tr></thead><tbody>"+
    rows.map((r,i)=>"<tr"+(i===pick?' class="pick"':"")+">"+row(r,"td")+"</tr>").join("")+"</tbody></table>":
    "<p>Нет наблюдений для этого отбора.</p>");
};
const tiles = (id,items) => set(id,items.map(([title,value,sub])=>"<div><small>"+title+"</small><b>"+
        value+"</b><small>"+sub+"</small></div>").join(""));
const svg = (w,h,body,title) => '<svg role="img" aria-label="'+title+'" viewBox="0 0 '+w+' '+h+
  '" xmlns="http://www.w3.org/2000/svg">'+body+'</svg>';
function curve(a,b,dates){
  const w=el("curve").clientWidth||680,h=w<520?197:231;
  const lo=Math.floor(Math.min(...a,...b)/5000)*5,hi=Math.ceil(Math.max(...a,...b)/5000)*5;
  const x=i=>38+i*(w-50)/(a.length-1),y=v=>13+(hi-v/1000)*(h-44)/(hi-lo||1);
  let body="";
  for(let i=0;i<=4;i++){
    const value=lo+(hi-lo)*i/4,top=y(value*1000);
    body+='<path d="M38 '+top+'H'+(w-12)+'" stroke="#dfE8ec"/><text x="0" y="'+(top+4)+'">'+Math.round(value)+'</text>';
  }
  for(const [seq,color] of [[a,"#4c66b0"],[b,"#00826c"]]){
    const path=seq.map((v,i)=>x(i).toFixed(1)+","+y(v).toFixed(1)).join(" ");
    body+='<polyline fill="none" stroke="'+color+'" stroke-width="1.85" points="'+path+'"/>';
  }
  for(const f of [0,.5,1]){
    const j=Math.round(f*(dates.length-1));
    body+='<text text-anchor="'+(f===1?"end":f?"middle":"start")+'" x="'+x(j)+'" y="'+(h-6)+'">'+date(dates[j]).slice(3)+'</text>';
  }
  set("curve",svg(w,h,body,"Капитал двух счетов в тысячах рублей"));
}
const periods={C:"2024–2026",all:"2017–2026","2022":"2022"};
function accounts(){
  const p=el("period").value,f=el("fee").value,m=el("mode").value;
  const key=(k,mode=m,g="both",q=p)=>[q,f,g,mode,k].join("/");
  const score=(...args)=>data.scores[key(...args)];
  const a=score("base"), b=score("noPL");
  const summary=r=>[r.n,pct(r.pct),fmt(r.dd)+"%"];
  const label=periods[p]+" · "+(f==="investor"?"Инвестор":"Трейдер");
  document.querySelectorAll(".context").forEach(e=>e.textContent=label+(e.closest("#levels")?" · "+data.modes[m]:" · 1М"));
  tiles("summary",[["Полный H9",pct(a.pct),a.n+" сделок"],["Без покупок PA",pct(b.pct),b.n+" сделок"],
    ["Разница дохода",signed(b.pct-a.pct)+" п. п.","Без покупок PA минус H9"],
    ["Просадка",fmt(a.dd)+" → "+fmt(b.dd)+"%","Полный состав → без покупок PA"]]);
  curve(data.curves[key("base")],data.curves[key("noPL")],data.dates[p]);
  const waiting=(k,n)=>data.waiting.find(r=>r.tariff===f&&r.period===p&&r.model===k&&r.window===n);
  set("timing",'<div class="scroll" id="timeTable"></div>');
  list("timeTable",["Окно","H9","Без PA Long"],[1,5,15].map(n=>[n+" мин",pct(waiting("base",n).pct),pct(waiting("noPL",n).pct)]),m==="mm"?0:-1);
  const modes=["hh","hm","mh","mm"];
  list("matrix",["Вход → выход","Сделки H9","Доход H9","Просадка","Без PA Long, сделок","Доход","Просадка"],
       modes.map(k=>[data.modes[k],...summary(score("base",k)),...summary(score("noPL",k))]),modes.indexOf(m));
  list("bySide",["Счёт","Сделки H9","Доход H9","Просадка","Без PA Long, сделок","Доход","Просадка"],
    ["long","short","both"].map(k=>[({long:"Long",short:"Short",both:"Общий"})[k],...summary(score("base",m,k)),...summary(score("noPL",m,k))]));
  list("byYear",["Год","Сделки H9","Доход H9","Просадка","Без PA Long, сделок","Доход","Просадка"],
    Array.from({length:10},(_,i)=>String(2017+i)).map(q=>[q,...summary(score("base",m,"both",q)),...summary(score("noPL",m,"both",q))]));
  const u=el("basket").value, group=el("slice").value;
  const paired=data.paired.filter(r=>r.account===key(u,"mm")&&r.group===group);
  list("matched",["Правило","Входов","Лучше","Хуже","Итог, ₽","К H9, ₽","Среднее R","Взято хода","Сверх бюджета"],
    paired.map(r=>[data.results[r.method],r.n,r.better,r.worse,fmt(r.net),signed(r.delta),fmt(r.avg_r,3),pct(r.capture),r.over]));
  const risk=score(u,"mm");
  el("riskNote").textContent="По всему выбранному составу "+risk.risk_over+" сделок с потерей свыше расстояния до первого SL в рублях. Лимит заявки превышен в "+risk.over+" сделках. Сумма превышений "+fmt(risk.excess)+" ₽. При расчёте учтены комиссии, заём и корпоративные выплаты.";
  function populate(id,names,mode){
    list(id,["Правило","Сделок","Доход","Просадка","Среднее R","Выходы по SL","Закрытия по развороту","Перевороты"],names.map(k=>{
      const r=score(k,mode);return [data.results[k],...summary(r),fmt(r.avg_r,3),r.sl,r.closed_turns,r.flips];
    }),0);
  }
  populate("rerun",["base","fixed","cost","half"],"mm");
  populate("filters",["level","pa","volume","together","clean","base","add15","addPA"],m);
  populate("reversals",["base","now","nowFlip","wait","waitFlip","strong","strongFlip"],m);
  list("sequences",["Акция","Вариант","Предупреждение","Выход","Следующий шаг","Встречный вход","Итог новой сделки, ₽"],
    data.turns.filter(t=>t.account.startsWith([p,f,"both","mm",""].join("/"))&&t.account.endsWith("Flip"))
       .map(t=>[t.symbol,data.results[t.account.split("/")[4]],date(t.warning),date(t.exit),t.reason,date(t.entry),signed(t.reverse_net)]));
}
list("quality",["Оценка","Группа","Событий","Смена","Смешанная структура","Доля смен"],
  data.validation.filter(q=>q.key==="group").map(q=>[q.stage==="t"?"В день сигнала":"Через две сессии",["Нижняя","Средняя","Верхняя"][+q.label],q.n,q.hits,q.mixed,fmt(q.frequency*100)+"%"]));
function orders(){
  const x=el("difference").value,s=el("orderSymbol").value;
  const rows=data.orders.filter(q=>(s==="all"||q.symbol===s)&&(x==="diff"?q.different:x==="same"?q.hour_qty&&q.minute_qty:true));
  el("nOrders").textContent="Заявок · "+rows.length;
  list("ordersList",["Бумага","Дата","Сторона","Запрос","1Ч","Цена 1Ч","Акций","1М","Цена 1М","Акций","Объём 1М"],
    rows.map(q=>[q.symbol,date(q.day),side(q.side),q.requested,q.hour,price(q.hour_px),q.hour_qty,q.minute,price(q.minute_px),q.minute_qty,fmt(q.minute_volume,0)]));
}
const reasons=[...new Set(data.after.map(r=>r.reason))];
list("afterStats",["Причина","Сделки","Отдано, ₽","Окно проверено","Сначала по позиции","Сначала против","Внутри 1 R"],
  ["Все",...reasons].map(k=>{
    const group=data.after.filter(t=>k==="Все"||t.reason===k);
    return [k,group.length,fmt(group.reduce((s,t)=>s+t.giveback,0)),group.filter(t=>t.status==="Проверено").length,
       ...["По позиции","Против","Внутри 1 R"].map(v=>group.filter(t=>t.first===v).length)];
  }),0);
let focus="stop";
function chart(t){
  const entry=focus==="entry";
  const stamp=entry?t.entry:t.touch||t.first_fill;
  const stop=entry?t.sl:t.last;
  const bars=data.minutes[t.id].filter(r=>r[0].slice(0,10)===stamp.slice(0,10));
  const center=bars.findIndex(r=>r[0]===stamp);
  const seq=bars.slice(Math.max(0,center-7),center+8);
  const w=el("chart").clientWidth||700,h=222;
  const step=(w-84)/seq.length,x=i=>70+step*(i+.5);
  const lo=Math.min(...seq.map(r=>r[3])),hi=Math.max(...seq.map(r=>r[2]));
  const y=v=>16+(hi-v)/(hi-lo||1)*(h-50);
  let body="";
  for(let i=0;i<4;i++){
    let v=lo+(hi-lo)*i/3;
    body+='<path d="M68 '+y(v)+'H'+(w-8)+'" stroke="#e1eaef"/><text x="0" y="'+(y(v)+4)+'">'+price(+v.toPrecision(6))+'</text>';
  }
  if(stop>=lo&&stop<=hi)body+='<path d="M68 '+y(stop)+'H'+(w-8)+'" stroke="#cc472d" stroke-width="1.6" stroke-dasharray="5 4"/>';
  const inform=i=>{
    const [d,o,h,l,v]=seq[i];
    el("quote").textContent=d.slice(11)+" · Открытие "+price(o)+" · Макс. "+price(h)+" · Мин. "+price(l)+" · Объём "+fmt(v,0);
  };
  let chosen=0;
  seq.forEach(([d,o,high,low],i)=>{
    if(d===stamp)chosen=i;
    const color=d===t.touch?"#bc3c29":d===t.entry||d===t.first_fill||d===t.exit?"#007660":"#50749b";
    body+='<g data-bar="'+i+'" tabindex="0" role="button" aria-label="'+d+'"><rect width="'+step+'" height="'+(h-20)+'" x="'+(x(i)-step/2)+'" fill="'+(d===stamp?"#ebb64f":"transparent")+'" fill-opacity=".2"/>'+
      '<path stroke="'+color+'" stroke-width="4" stroke-linecap="round" d="M'+x(i)+' '+y(high)+'V'+y(low)+'"/><circle cx="'+x(i)+'" cy="'+y(o)+'" r="4" fill="'+color+'" stroke="white"/></g>';
    if(i%(w<540?4:2)===0)body+='<text x="'+x(i)+'" y="216" text-anchor="middle">'+d.slice(11)+'</text>';
  });
  set("chart",svg(w,h,body,"Минутные диапазоны цен"));
  el("minuteTitle").textContent=date(stamp)+" МСК";
  el("showEntry").classList.toggle("active",entry);
  el("showStop").classList.toggle("active",!entry);
  el("chart").querySelectorAll("g[data-bar]").forEach(g=>{
    for(const ev of ["click","focus","mouseenter"])g.addEventListener(ev,()=>inform(+g.dataset.bar));
  });
  inform(chosen);
}
function position(){
  const t=data.trades.find(q=>q.id===el("position").value);
  if(!t)return;
  tiles("stats",[["Цена входа",price(t.price)+" ₽",t.qty+" акций · "+side(t.side)],["Лучший уровень",price(t.peak)+" ₽","Ход "+price(t.mfe)+" ₽"],
    ["Взято на акцию",(t.taken>0?"+":"")+price(t.taken)+" ₽",t.mfe?fmt(t.share)+"% хода":"Нет положительного хода"],["Итог сделки",signed(t.net)+" ₽",signed(t.r)+" R"]]);
  const later=data.after.find(r=>r.id===t.id);
  el("after").textContent="После выхода. "+(later.status==="Проверено"?
    (later.first==="Внутри 1 R"?"Ни одно из пяти закрытий не удалилось от цены выхода на 1 R.":
      "Первое закрытие на расстоянии от 1 R "+date(later.known)+(later.first==="Против"?" было против позиции.":" было в сторону позиции."))+
     " Результат на пятое закрытие по направлению позиции "+signed(later.at5)+" R. Цены после выхода в прибыль не включены.":
     "Нет сопоставимого окна из пяти сессий. Причина — "+later.status.toLowerCase()+".");

  const moves=data.moves.filter(q=>q.id===t.id);
  set("story","<h3>"+t.symbol+" · "+owner[t.owner]+"</h3><p>Сигнал "+date(t.signal)+". "+t.rule+". Первый SL "+price(t.sl)+" ₽.</p><p>"+
      (t.touch?"Касание SL "+date(t.touch)+". ":"")+ "Выход "+date(t.exit)+" по "+price(t.exit_price)+" ₽. Причина — "+t.reason+".</p><small>Движение до расходов "+signed(t.gross)+" ₽. Комиссии "+fmt(t.fee)+" ₽, заём "+fmt(t.borrow)+" ₽, выплаты "+signed(t.rights)+" ₽.</small>"+
      "<p>Бюджет "+fmt(t.budget)+" ₽. Ценовой риск "+fmt(t.risk)+" ₽.</p>"+(t.over_budget?'<p class="warning">Превышение бюджета на '+fmt(t.over_budget)+" ₽.</p>":""));
  list("steps",["Защита","Действует с","SL, ₽","Опора известна","Источник"],moves.map((r,i)=>["SL"+(i+1),date(r.active),price(r.level),date(r.known),i?date(r.center):"Вход"]));
  list("options",["Сопровождение","Дата выхода","Цена","Выход","Переносы","Чистыми, ₽","Разница, ₽"],data.pairs.filter(r=>r.id===t.id)
    .map(q=>[data.results[q.method],date(q.exit),price(q.exit_price),q.reason,q.steps,signed(q.net),signed(q.delta)]),0);
  list("fills",["Момент","Акций","Цена, ₽","Основание"],data.fills.filter(r=>r.id===t.id).map(r=>[date(r.stamp),r.qty,price(r.price),r.reason]));
  list("tape",["Минута","Открытие","Максимум","Минимум","Объём"],data.minutes[t.id].map(([d,o,h,l,v])=>[date(d),price(o),price(h),price(l),fmt(v,0)]));
  chart(t);
}
function choose(id){
  if(id)el("symbol").value=data.trades.find(t=>t.id===id).symbol;
  opt("position",data.trades.filter(t=>t.symbol===el("symbol").value).map(t=>[t.id,date(t.entry)+" · "+side(t.side)]));
  if(id)el("position").value=id;
  focus="stop";position();
}
opt("symbol",unique(data.trades).map(s=>[s,s]));
opt("orderSymbol",[["all","Все"],...unique(data.orders).map(s=>[s,s])]);
for(const id of ["period","fee","mode","basket","slice"])el(id).onchange=accounts;
el("orderSymbol").onchange=el("difference").onchange=orders;
el("symbol").onchange=()=>choose();
el("position").onchange=position;
el("example").onclick=()=>choose("SBER/2026-03-04");
el("risk").onclick=()=>choose(data.trades.find(t=>t.over_budget>0).id);
el("partial").onclick=()=>choose(data.trades.find(t=>t.parts>1).id);
el("showEntry").onclick=()=>{focus="entry";position()};
el("showStop").onclick=()=>{focus="stop";position()};
document.querySelector(".jump").onclick=()=>el("funds").scrollIntoView();
orders();choose("SBER/2026-03-04");accounts();
let resize;
window.addEventListener("resize",()=>{clearTimeout(resize);resize=setTimeout(()=>{accounts();position()},120)});
})();
