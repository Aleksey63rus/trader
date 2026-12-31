"use strict";
const by=id=>document.getElementById(id);
const v=JSON.parse(by("data").textContent);
const nf=new Intl.NumberFormat("ru-RU",{minimumFractionDigits:2,maximumFractionDigits:2});
const num=x=>nf.format(x),sign=x=>x>0?"+":"",pct=x=>sign(x)+num(x)+"%",cash=x=>sign(x)+num(x)+" ₽";
const day=x=>x.slice(0,10).split("-").reverse().join(".")+x.slice(10);
const text=(id,s)=>by(id).textContent=s;
const periods={C:"2024–2026",all:"2017–2026",A:"2017–2020",B:"2021–2023","2022":"Только 2022"};
const tariff={investor:"Инвестор",trader:"Трейдер"};
const eventNotes={
 "2026-07-20":["20 июля · новый минимум","На графике уже есть минимум 2 484,50 ₽. До подтверждения нужны ещё три свечи."],
 "2026-07-23":["23 июля · подтверждение","Уровень 2 484,50 ₽ теперь можно использовать как опору. Обе пары экстремумов снижаются."],
 "2026-08-18":["18 августа · сигнал H9","Бычий PPR при растущих максимумах и минимумах. Простой фильтр ZigZag разрешил бы эту покупку."],
 "2026-08-24":["24 августа · пробой","OZON пробил уровень 2 484,50 ₽. Закрытие ниже него. Признаков возврата пока нет. По позиции H9 зафиксирован убыток 2 299,68 ₽."],
 "2026-08-27":["27 августа · минимум подтверждён","Теперь известен минимум 2 112,50 ₽. Подтверждение нового минимума само по себе не даёт сигнала к покупке."],
 "2026-09-03":["3 сентября · возврат с PA","Девятая сессия. Закрытие выше 2 484,50 ₽, CPPR и бар силы. Вход за 2 688 ₽ требует защиты 2 111,50 ₽. Риск с коридором исполнения 22,45% при лимите 10%."],
 "2026-09-11":["11 сентября · повторный тест","Минимум 2 472,50 ₽, закрытие 2 531,50 ₽. Порог покупки 2 630,50 ₽. Стоп под тестом 2 471,50 ₽. Цена исполнения ещё неизвестна."],
 "2026-09-14":["14 сентября · исполнение","В 14:54 пройден порог. На следующей минуте цена ниже него. Строгое правило H9 не даёт купить. В дополнительной модели с коридором ±1% вход по 2 625 ₽."],
 "2026-09-22":["22 сентября · пробой канала","Закрытие выше максимума 4 сентября. Сформирован самостоятельный сигнал канальной стратегии H9."],
 "2026-11-10":["10 ноября · итог опыта","Модельная позиция в пять акций с более широким коридором закрылась в 09:00 по 3 752 ₽. Достигнут предел срока удержания."]
};
function options(id,rows,key){
 const el=by(id);el.replaceChildren();
 for(const [k,name] of Object.entries(rows))el.add(new Option(name,k));
 el.value=key;
}
function node(tag,s){
 const e=document.createElement(tag);if(s!=null)e.textContent=s;return e;
}
function table(id,head,rows,active=-1){
 const t=node("table"),h=t.createTHead().insertRow(),body=t.createTBody();
 head.forEach(s=>h.append(node("th",s)));
 rows.forEach((r,i)=>{
  const line=body.insertRow();
  if(i===active)line.className="active";
  r.forEach(s=>{const cell=line.insertCell();cell.textContent=s;
   if(typeof s==="string"&&/^[+-]\d/.test(s))cell.className=s.startsWith("+")?"good":"bad";});
 });
 by(id).replaceChildren(t);
}
function stats(id,rows){
 by(id).replaceChildren(...rows.map(([label,value])=>{
  const block=node("span",label);block.append(node("b",value));return block;
 }));
}
const days=v.ozon,slider=by("date"),chart=by("candles");
slider.max=days.length-1;
options("event",{"free":"По выбранной дате",...Object.fromEntries(Object.entries(eventNotes).map(([k,a])=>[k,a[0]]))},"2026-09-11");
function plot(){
 const i=+slider.value,a=days[i],W=chart.clientWidth,H=chart.clientHeight;
 const start=Math.max(0,i-(W<540?39:94)),series=days.slice(start,i+1),w=W-72,bar=w/series.length;
 const piv=[];
 for(const r of days.slice(0,i+1))if(r.center){
  if(piv.length&&piv.at(-1).sign===r.sign)piv.pop();
  piv.push(r);
 }
 const floor=a.day>="2026-07-23";
 const lo=Math.min(...series.map(r=>r.low),floor?2484.5:Infinity),hi=Math.max(...series.map(r=>r.high));
 const x=k=>6+(k+.5)*bar,y=value=>24+(H-55)*(hi-value)/(hi-lo);
 const f=n=>n.toFixed(1),label=value=>value.toLocaleString("ru-RU",{maximumFractionDigits:1});
 let svg="";
 for(let j=0;j<5;j++){
  const p=lo+j*(hi-lo)/4,yp=y(p);
  if(floor&&Math.abs(yp-y(2484.5))<15)continue;
  svg+='<path stroke="#dfe9eb" d="M6 '+yp+'h'+w+'"/><text x="'+(w+11)+'" y="'+(yp+4)+'">'+label(p)+'</text>';
 }
 if(floor){
  const xp=Math.max(6,x(series.findIndex(r=>r.day==="2026-07-20")));
  svg+='<path stroke="#00766b" stroke-dasharray="5 4" d="M'+xp+' '+y(2484.5)+'H'+(w+6)+'"/><text x="'+(w+11)+'" y="'+(y(2484.5)+4)+'">2 484,5</text>';
 }
 series.forEach((r,k)=>{
  const c=r.close>=r.open?"#078477":"#c94f49",xp=x(k),b=Math.max(1.8,bar*.66);
  svg+='<g fill="'+c+'"><title>'+day(r.day)+' · '+num(r.close)+'</title><path stroke="'+c+'" d="M'+f(xp)+' '+f(y(r.high))+'V'+f(y(r.low))+'"/><rect x="'+f(xp-b/2)+'" y="'+f(y(Math.max(r.open,r.close)))+'" width="'+b+'" height="'+Math.max(1,Math.abs(y(r.open)-y(r.close)))+'"/></g>';
  if(k%Math.ceil(series.length/(W<540?3:7))===0)
   svg+='<text x="'+Math.max(4,xp-15)+'" y="'+(H-8)+'">'+day(r.day).slice(0,5)+'</text>';
 });
 const points=piv.map(r=>[series.findIndex(t=>t.day===r.center),r.pivot]).filter(p=>p[0]>=0);
 svg+='<polyline fill="none" stroke="#b57612" stroke-width="1.8" points="'+points.map(([k,q])=>f(x(k))+","+f(y(q))).join(" ")+'"/>';
 if(a.center)svg+='<circle fill="white" stroke="#95560b" stroke-width="2" cx="'+x(i-start-3)+'" cy="'+y(a.pivot)+'" r="4"/>';
 chart.innerHTML=svg;
 by("quote").replaceChildren(node("b",day(a.day)),...["Откр.","Макс.","Мин.","Закр."].map((n,j)=>node("span",n+" "+num(a[["open","high","low","close"][j]]))),
  node("b",a.trend===1?"Рост":a.trend===-1?"Снижение":"Смешанная структура"));
 const status=a.pivot?"Подтверждён "+(a.sign>0?"максимум":"минимум")+" "+num(a.pivot)+" ₽ от "+day(a.center)+".":"Новых подтверждённых узлов нет.";
 text("verdict",eventNotes[a.day]?.[1]||status);
 by("event").value=eventNotes[a.day]?a.day:"free";
 by("prev").disabled=i<=+slider.min;by("next").disabled=i>=+slider.max;
}
function setday(){const k=days.findIndex(t=>t.day===by("event").value);if(k>=0)slider.value=k;plot();}
by("event").onchange=setday;slider.oninput=plot;
by("prev").onclick=()=>{slider.stepDown();plot();};by("next").onclick=()=>{slider.stepUp();plot();};
new ResizeObserver(plot).observe(chart);
setday();
table("minute",["Сессия","Порог","SL 1","Касание","След. минута","Открытие","Строгий вход","Коридор ±1%"],v.examples.map(q=>[day(q.day),num(q.trigger),num(q.sl),q.touch,q.next,num(q.opening),q.strict.status,q.symmetric.price?num(q.symmetric.price):q.symmetric.status]));
const ex=v.examples[1].symmetric;
text("example","В отдельном минутном опыте с коридором ±1% куплено "+ex.qty+" акций по "+num(ex.price)+" ₽. Стопы по 1Д двигались так — "+ex.changes.map(r=>num(r[1])).join(" → ")+" ₽. Выход по сроку "+day(ex.exit)+" по "+num(ex.exit_price)+" ₽. Результат "+cash(ex.net)+" после комиссии. Пример не включён в основной счёт.");

for(const id of ["period","term"])options(id,periods,"C");
for(const id of ["fee","cost"])options(id,tariff,"investor");
const codeName=code=>[...code].map(k=>v.names[k]).join(" + ");
function portfolio(){
 const b=by("base").value,p=by("period").value,t=by("fee").value,pre=[b,p,t,""].join("/");
 const keys=Object.keys(v.mix).filter(k=>k.startsWith(pre)).map(k=>k.split("/").pop());
 const chosen=v.chosen[b],code=keys.includes(by("basket").value)?by("basket").value:chosen;
 options("basket",Object.fromEntries(keys.map(k=>[k,codeName(k)])),code);
 const base=v.mix[pre+"MKPS"],alt=v.mix[pre+code];
 stats("stats",[["Четыре стратегии",pct(base.pct)],["Состав для сравнения",pct(alt.pct)],["Изменение дохода",sign(alt.pct-base.pct)+num(alt.pct-base.pct)+" п.п."],["Просадка состава",num(alt.dd)+"%"]]);
 const drop=v.delta.filter(x=>x.version===b&&x.period===p&&x.tariff===t);
 table("drop",["Участник","Доход с ним","Без него","Вклад, п.п.","Просадка с ним","Без него","Выигрыш при изъятии"],drop.map(x=>[x.strategy,pct(x.with_pct),pct(x.without_pct),sign(x.delta)+num(x.delta),num(x.with_dd)+"%",num(x.without_dd)+"%",x.omit?"Да":"Нет"]));
 text("model","По результатам до конца 2023 года выбран состав «"+codeName(chosen)+"». В выбранном периоде он даёт "+pct(v.mix[pre+chosen].pct)+" при просадке "+num(v.mix[pre+chosen].dd)+"%. Состав для сравнения меняется в поле выше.");
 table("sets",["Состав","Сделок","Доход","Просадка","Покупки","Шорты","Комиссии","Абонплата"],keys.map(k=>{const a=v.mix[pre+k];return [codeName(k),a.n,pct(a.pct),num(a.dd)+"%",cash(a.long_net),cash(a.short_net),num(a.fee),num(a.monthly)];}),keys.indexOf(code));
}
for(const id of ["period","fee","basket","base"])by(id).onchange=portfolio;
portfolio();
const plans=["base","close","reverse","trend","trim","flip","trimPA","flipPA",...Object.keys(v.results).filter(k=>!["base","close","reverse","trend","trim","flip","trimPA","flipPA"].includes(k))];
options("plan",Object.fromEntries(plans.map(k=>[k,v.results[k]])),"reverse");
function changes(){
 const pre=by("term").value+"/"+by("cost").value+"/",model=by("plan").value,key=pre+model,a=v.scores[key];
 stats("rot",[["Доход за период",pct(a.pct)],["Просадка",num(a.dd)+"%"],["Обратных входов",a.flipped],["Их результат",cash(a.flip_net)]]);
 text("flipdetail","Всего сделок "+a.n+". Закрытий по встречному сигналу "+a.turned+". В очередь обратного входа попало "+a.requested+", исполнено "+a.flipped+". Результат обратных позиций учитывает сделочные расходы. Абонплата относится ко всему счёту.");
 const list=v.turns.filter(t=>t.account===key&&(by("mode").value==="all"||t.entry));
 by("flips").replaceChildren();
 if(list.length)table("flips",["Бумага","Что закрыто","Выход","Итог, ₽","Решение","Обратный вход","Цена","SL","Выход","Итог, ₽"],list.map(r=>[r.symbol,r.side>0?"Покупка":"Шорт",day(r.exit),cash(r.net),r.reason,r.entry?day(r.entry):"—",r.entry?num(r.price):"—",r.entry?num(r.sl):"—",r.entry?day(r.end):"—",r.entry?cash(r.reverse_net):"—"]));
 table("variants",["Вариант","Сделок","Доход","Просадка","Закрытия по смене","Перевороты","Итог обратных, ₽"],plans.map(k=>{const t=v.scores[pre+k];return [v.results[k],t.n,pct(t.pct),num(t.dd)+"%",t.turned,t.flipped,cash(t.flip_net)];}),plans.indexOf(model));
}
for(const id of ["term","cost","mode","plan"])by(id).onchange=changes;
changes();
function filter(){
 const p=by("span").value,q=v.check[p];
 table("filters",["Метод","Сделок","Инвестор","Просадка","Сделок","Трейдер","Просадка"],["local","localPA","counter","counterPA","test","testPA","base","addLocal"].map(k=>{
 const rows=["investor","trader"].flatMap(t=>{const r=v.scores[p+"/"+t+"/"+k];return [r.n,pct(r.pct),num(r.dd)+"%"];});
 return [v.results[k],...rows];}),1);
 text("control","При случайном отборе того же числа сигналов каждого направления в каждом году медиана составила "+pct(q.median)+". Не хуже фильтра PA оказались "+q.at_least+" из "+q.n+" выборок. Самый слабый результат при исключении одного эмитента — "+pct(q.worst)+" без "+q.issuer+". Сравнение выполнено на тарифе «Инвестор».");
 table("lags",["День возврата","Отбор по PA","Сигналов","Входов","Среднее","Медиана"],v.gaps.filter(x=>x.period===p).map(x=>[x.lo===1?"Первый":x.lo+"–"+x.hi,{all:"Все",yes:"Есть PA",no:"Нет PA"}[x.pa],x.n,x.filled,x.filled?pct(x.mean):"—",x.filled?pct(x.median):"—"]));
}
by("span").onchange=filter;filter();
