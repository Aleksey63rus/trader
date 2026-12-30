"use strict";
(()=>{
const $=id=>document.getElementById(id),d=JSON.parse($("meta").textContent),stats=d.results;
const fmt=(n,k=2)=>n==null?"—":Number(n).toLocaleString("ru-RU",{maximumFractionDigits:k});
const R=n=>n==null?"—":fmt(n,4)+"R",rub=n=>fmt(n)+" ₽",pct=n=>fmt(n)+"%";
const date=t=>t.slice(0,10).split("-").reverse().join(".")+t.slice(10,16);
const put=(id,s)=>{$(id).textContent=s;};
const el=(name,s)=>Object.assign(document.createElement(name),{textContent:s});
const why={SL:"Стоп",TP:"Цель"},model={channel:"Пробой канала",average:"Пересечение средних",pa_turn:"Разворот PA",pullback:"Срыв отскока"};
function table(id,heads,rows,active=-1){
 const t=document.createElement("table"),h=t.createTHead().insertRow(),b=t.createTBody();
 heads.forEach(x=>h.append(el("th",x)));
 rows.forEach((row,i)=>{
  const tr=b.insertRow();if(i===active)tr.className="active";
  for(const text of row){const c=tr.insertCell();c.textContent=text;if(String(text).startsWith("-"))c.className="bad";}
 });
 $(id).replaceChildren(t);$(id).scrollTop=0;
}
function cards(id,items){
 $(id).replaceChildren(...items.map(([label,x])=>{const s=el("span",label);s.append(el("b",x));return s;}));
}
const modes=["constant","trained","rule","classifier","regression","ml","hybrid"];
const quotes=Array.from(new Set(d.choices.map(x=>x.ticker))).sort();
$("ticker").append(new Option("Все бумаги","*"),...quotes.map(s=>new Option(s,s)));
const params=new URLSearchParams(location.search);
const initial=d.choices.find(x=>x.id===params.get("trade"))||d.choices.find(x=>x.ticker==="SBER");
$("ticker").value=initial.ticker;
let current;
function filter(want){
 const side=+$("side").value,ticker=$("ticker").value;
 const pool=d.choices.filter(x=>(!side||x.side===side)&&(ticker==="*"||x.ticker===ticker));
 $("candidate").replaceChildren(...pool.map(x=>new Option(x.ticker+" · "+date(x.signal)+" · "+model[x.owner],x.id)));
 $("none").hidden=!!pool.length;$("decision").hidden=!pool.length;
 if(pool.some(x=>x.id===want))$("candidate").value=want;
 if(pool.length)show();
}
function hide(){
 $("reveal").textContent="Показать результат и все выходы";$("reveal").setAttribute("aria-expanded","false");
 $("answerBox").hidden=true;$("results").replaceChildren();
}
function show(){
 hide();current=d.choices.find(x=>x.id===$("candidate").value);
 const x=current,f=x.features,p=x.plan;
 cards("cards",[["Сигнал",x.ticker+(x.side===1?" · лонг":" · шорт")],["Цена закрытия",rub(f.level_close)],["ATR за 14 дней",pct(100*f.atrp)],["Изменение IMOEX, 20 дней",pct(100*Math.expm1(f.market20))]]);
 put("state",date(x.signal)+" · "+model[x.owner]+". Направление рынка — "+(f.bull?"рост":f.bear?"снижение":"боковое движение")+
   ". Сила тренда по ADX "+fmt(f.adx)+". Объём к среднему за 20 дней "+fmt(f.relative)+"×. Импульс в сторону сделки "+fmt(f.impulse)+" ATR.");
 put("reference","Обучение по "+date(x.train_before)+". Среди "+x.k+" похожих прошлых входов с выбранным выходом прибыльных было "+
   Math.round(x.local_win*x.k)+", средний итог "+R(x.expected)+". При стопе 4% без дополнительного сопровождения до 1R дошли "+
   Math.round(x.hit_frequency*x.k)+" из "+x.k+". Это частоты в истории. Их точность для новой сделки не подтверждена.");
 put("name",x.method);
 put("setup","Расчёт по закрытию сигнала. Стоп "+rub(p.stop)+", размер "+p.quantity+" шт., ценовой риск "+rub(p.price_risk)+". Цель — "+p.target+
   "."+(p.trailing==="parts"?" "+p.partial+".":"")+" При сравнении всех выходов размер позиции ограничен по самому широкому стопу.");
 put("reason",x.hybrid===x.rule?"Гибрид сохранил правило. Оценка модели не дала достаточного преимущества для замены.":
    "Гибрид сменил правило «"+d.labels[x.rule]+"». Прогноз преимущества после поправки на разброс превысил 0,15.");
}
function reveal(){
 if(!$("answerBox").hidden){hide();return;}
 const x=current;
 $("answerBox").hidden=false;$("reveal").textContent="Скрыть результат";$("reveal").setAttribute("aria-expanded","true");
 cards("outcome",[["Вход",rub(x.price)],["Выход",rub(x.close)],["Результат",R(x.r)],["Контроль",R(x.base_r)]]);
 put("why",date(x.entry)+", "+x.qty+" шт. · первый стоп от исполненного входа "+rub(x.stop)+" · риск "+rub(x.risk)+
   ". "+date(x.exit)+" · "+(why[x.reason]||x.reason)+" · итог "+rub(x.pnl)+". "+(x.selected?"Входит в портфельный тест.":"Только парное сравнение."));
 table("results",["Вариант","Первый SL","Результат","Рубли","Выход","Причина","Цена","Макс. ход","Против нас"],
   x.comparison.map(([r,net,sl,end,reason,px,mfe,mae],i)=>[d.labels[i],rub(sl),R(r),rub(net),date(end),why[reason]||reason,rub(px),R(mfe),R(mae)]),x.hybrid);
}
function graph(){
 const m=$("model").value,a=d.curves[m],b=d.curves.constant,svg=$("equity"),w=svg.clientWidth,h=svg.clientHeight;
 const max=Math.max(...a,...b)+350,min=Math.min(...a,...b)-350;
 const n=a.length,X=i=>66+(w-78)*i/(n-1),Y=p=>12+(h-43)*(max-p)/(max-min);
 svg.replaceChildren();svg.setAttribute("viewBox","0 0 "+w+" "+h);
 const add=(type,attrs,s="")=>{
  const q=document.createElementNS("http://www.w3.org/2000/svg",type);
  for(const [k,v] of Object.entries(attrs))q.setAttribute(k,v);
  q.textContent=s;svg.append(q);return q;
 };
 for(let j=0;j<=4;j++){
   const v=min+(max-min)*j/4;
   add("line",{x1:66,x2:w-12,y1:Y(v),y2:Y(v),stroke:"#dae6ea"});
   add("text",{x:60,y:Y(v)+4,"text-anchor":"end"},fmt(v,0));
 }
 for(const year of ["2024","2025","2026"]){
   const i=d.dates.findIndex(t=>t.startsWith(year));add("text",{x:X(i),y:h-7},year);
 }
 for(const [q,color] of [[b,"#987541"],[a,"#006d60"]]){
   add("polyline",{points:q.map((z,i)=>X(i)+","+Y(z)).join(" "),fill:"none",stroke:color,"stroke-width":2});
 }
 put("line",d.models[m]);
 const marker=add("line",{class:"marker",y1:12,y2:h-31});
 const info=i=>{marker.setAttribute("x1",X(i));marker.setAttribute("x2",X(i));put("read",date(d.dates[i])+" · "+rub(a[i])+" · контроль "+rub(b[i]));};
 svg.onpointermove=e=>info(Math.min(n-1,Math.max(0,Math.round((e.clientX-svg.getBoundingClientRect().left-66)*(n-1)/(w-78)))));
 info(n-1);
}
function rank(){
 const group=$("family").value,k=$("sort").value;
 const list=d.labels.map((_,i)=>i).filter(i=>group==="all"||group==="learn"&&i<24||group==="init"&&
   (i===0||i===8||i===16||i>=24&&i<38)||group==="trail"&&(i<8||i>=38));
 list.sort((a,b)=>(stats[a][k]-stats[b][k])*(k==="dd"?1:-1));
 table("ranking",["Метод","Среднее R","Медиана","PF","Итог счёта","Просадка","Взято","Интервал ΔR","p Холма"],
   list.map(i=>{const x=stats[i];return [x.name,R(x.mean_r),R(x.median_r),fmt(x.profit_factor),rub(x.total),pct(x.dd),pct(x.capture),
     x.lo==null?"Контроль":fmt(x.lo,3)+" … "+fmt(x.hi,3),fmt(x.holm,4)];}),list.indexOf(1));
}
const groups={vol:"Волатильность",structure:"Структура",signal:"Сигнал",volume:"Объём и оборот",regime:"Режим рынка",relative:"Сила, сектор и календарь"};
table("variants",["Метод","Среднее R","Медиана","В плюсе","PF","Взято","Итог счёта","Просадка","CAGR"],
 modes.map(m=>{const x=stats[m];return [x.name,R(x.mean_r),R(x.median_r),pct(x.win),fmt(x.profit_factor,3),pct(x.capture),rub(x.total),pct(x.dd),pct(x.cagr)];}),6);
table("parts",["Условие","Среднее R","Медиана","Итог счёта","Просадка"],d.attribution.map(x=>[x.name,R(x.mean_r),R(x.median_r),rub(x.total),pct(x.dd)]));
table("conditions",["Группа","Входов","Контроль","Правила","Гибрид","Разница"],d.segments.map(x=>[x.name,x.n,R(x.control),R(x.rule),R(x.hybrid),R(x.delta)]));
table("effect",["Признаки","Только группа","Без группы","Вклад"],d.next.groups.map(x=>[groups[x.group],R(x.alone),R(x.without),R(x.added)]));
table("walk",["Год","Обучение","Проверка","Контроль","Правила","Прогноз полезности","Гибрид"],d.wf.map(x=>[x.year,x.learn,x.n,R(x.constant),R(x.rule),R(x.ml),R(x.hybrid)]));
$("model").replaceChildren(...modes.slice(1).map(k=>new Option(d.models[k],k)));
$("model").value="hybrid";
$("ticker").onchange=$("side").onchange=()=>filter();
$("candidate").onchange=show;$("reveal").onclick=reveal;
$("sort").onchange=$("family").onchange=rank;
$("model").onchange=graph;window.addEventListener("resize",graph);
filter(initial.id);rank();graph();
})();
