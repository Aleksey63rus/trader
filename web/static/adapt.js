(() => {
"use strict";
const el = id => document.getElementById(id), val = id => el(id).value;
const d = JSON.parse(el("data").textContent);
const n = (x,k=2) => x==null?"—":x.toLocaleString("ru-RU",{minimumFractionDigits:k,maximumFractionDigits:k});
const sig = (x,k=2) => x==null?"—":(x>0?"+":"")+n(x,k);
const rate = x => x==null?"—":sig(x)+"%";
const tone = x => '<span class="'+(x==null||x===0?"quiet":x>0?"good":"bad")+'">'+rate(x)+'</span>';
const rub = x => x==null?"—":n(x)+" ₽";
const dt = t => t?t.slice(0,10).split("-").reverse().join(".")+t.slice(10,16):"—";
const side = q => q.side===1?"Покупка":"Шорт";
const tag = x => dt(x).slice(0,5);
const periods = {all:"2017–2026",A:"2017–2020",B:"2021–2023","2022":"2022",C:"2024–2026"};
function options(id,rows,preferred){
  const box=el(id),sel=preferred??box.value;
  box.replaceChildren(...rows.map(([key,title])=>new Option(title,key)));
  if(rows.some(([key])=>key===sel))box.value=sel;
}
function table(id,head,rows,index=-1){
  el(id).innerHTML="<table><thead><tr>"+head.map(k=>"<th>"+k+"</th>").join("")+"</tr></thead><tbody>"+
    rows.map((row,i)=>'<tr class="'+(i===index?"active":"")+'">'+row.map(k=>"<td>"+k+"</td>").join("")+"</tr>").join("")+"</tbody></table>";
}
function stats(id,rows){
  el(id).innerHTML=rows.map(([a,b])=>"<span>"+a+"<b>"+b+"</b></span>").join("");
}
const teal="#006d60",red="#b24039",orange="#b85f0a",navy="#345675",muted="#dfe8ea";
const line=(x,y,u,v,c,w=1,dash="")=>'<line x1="'+x+'" x2="'+u+'" y1="'+y+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>';
const label=(x,y,t,anchor="start")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+t+'</text>';
const poly=(a,c,w=2)=>'<polyline points="'+a.join(" ")+'" fill="none" stroke="'+c+'" stroke-linejoin="round" stroke-width="'+w+'"/>';
function axes(svg,dates,bottom,top,k){
  const w=svg.clientWidth,h=svg.clientHeight,l=w<500?46:58,r=w-14,base=h-26;
  const x=i=>l+(r-l)*(i+.5)/dates.length,y=p=>base-(base-18)*(p-bottom)/(top-bottom);
  let html="";
  for(let i=0;i<=4;i++){
    const p=bottom+i*(top-bottom)/4;
    html+=line(l,y(p),r,y(p),muted)+label(l-6,y(p)+4,n(p,k),"end");
  }
  const ticks=Math.min(dates.length-1,Math.max(2,Math.floor(w/135)));
  for(let i=0;i<=ticks;i++){
    const j=Math.round(i*(dates.length-1)/ticks);
    html+=label(x(j),h-5,dates.length>200?dates[j].slice(5,7)+"."+dates[j].slice(2,4):tag(dates[j]),i===0?"start":i===ticks?"end":"middle");
  }
  return {x,y,l,r,html,dx:(r-l)/dates.length};
}
const title=m=>d.results[m],frames=d.periods,stop=d.stops;
const tariffs={investor:"Инвестор",trader:"Трейдер"};
const px=x=>x==null?"—":x.toLocaleString("ru-RU",{minimumFractionDigits:2,maximumFractionDigits:6});
const methods={base:"Без переноса",h4:"Фракталы 4Ч",h8:"Фракталы 8Ч",day:"Фракталы 1Д",week:"Фракталы 1Н",rule:"Правило рынка"};
const list=[["C",periods.C],["all",periods.all],["A",periods.A],["B",periods.B],["2022","2022"]];
const cards=new Map(d.cards.map(q=>[q.id,q]));
const account=(k,p="C",t="investor",s="both")=>d.accounts[[p,t,s,k].join("/")];
const diff=(a,b)=>sig(a-b)+" п. п.";
function portfolio(){
  const p=val("period"),fee=val("fee"),sideBox=el("side");
  sideBox.disabled=!["C","all"].includes(p);
  if(sideBox.disabled)sideBox.value="both";
  const base=p+"/"+fee+"/",prefix=base+val("side")+"/";
  const available=d.models.filter(k=>d.accounts[prefix+k]);
  options("method",available.map(k=>[k,title(k)]),available.includes(val("method"))?val("method"):"main");
  const m=val("method"),a=d.accounts[prefix+m],cash=["cash","h7cash","h8cash"].includes(m);
  const comp=m==="control"?"main":cash?(m==="h7cash"?"cash":"h7cash"):"control";
  const b=d.accounts[prefix+comp];
  const choices=[...available.filter(k=>![m,comp].includes(k)).map(k=>[k,title(k)]),...Object.entries(d.benchmarks)];
  options("bench",choices);
  const f=val("bench"),third=d.accounts[prefix+f]?d.curves[prefix+f]:d.passive[base+f];
  stats("stats",[["Доходность",rate(a.pct)],["Макс. просадка",n(a.dd)+"%"],["Итоговый капитал",rub(a.nav)],["Сделок / по SL",a.n+" / "+a.sl]]);
  const series=[[d.curves[prefix+m],teal,title(m)],[d.curves[prefix+comp],navy,title(comp)],[third,orange,title(f)||d.benchmarks[f]]];
  el("legend").innerHTML=series.map(([,c,t])=>'<span style="color:'+c+'">━ '+t+"</span>").join("");
  const dates=d.dates[p],navs=series.flatMap(r=>r[0]),svg=el("equity");
  const grid=axes(svg,dates,Math.floor(Math.min(100000,...navs)/1000)-1,Math.ceil(Math.max(100000,...navs)/1000)+1,0);
  svg.innerHTML=grid.html+line(grid.l,grid.y(100),grid.r,grid.y(100),navy,.9,"4 4")+
    [...series].reverse().map(([seq,color])=>poly(seq.map((v,i)=>grid.x(i).toFixed(2)+","+grid.y(v/1000).toFixed(2)),color,color===teal?2.4:1.6)).join("");
  function read(i){
    el("read").innerHTML=dt(dates[i])+" · тыс. ₽ &nbsp; "+series.map(([values,c,t])=>'<span style="color:'+c+'">'+t+" &nbsp;"+n(values[i]/1000)+"</span>").join(" &nbsp;·&nbsp; ");
  }
  svg.onpointermove=e=>read(Math.max(0,Math.min(dates.length-1,Math.floor((e.clientX-svg.getBoundingClientRect().left-grid.l)/grid.dx))));
  svg.onpointerleave=()=>read(dates.length-1);read(dates.length-1);
  el("balances").textContent="Разница с «"+title(comp)+"» по доходности "+diff(a.pct,b.pct)+", по просадке "+diff(a.dd,b.dd)+". Средняя загрузка "+n(a.gross)+"%, свободно "+n(a.free_pct)+"%.";
  el("load").textContent="Заявок "+a.sent+" из "+a.signals+" предложений. Комиссии "+rub(a.fee)+", месячная плата "+rub(a.monthly)+", заём "+rub(a.borrow)+", начислено на остаток "+rub(a.interest)+". Убыток превысил начальный ценовой риск в "+a.risk_over+" сделках.";
  table("compare",["Вариант","Доходность","Просадка","Сделок","По SL","Загрузка","Комиссии, ₽","Худшая, ₽"],available.map(k=>{
    const r=d.accounts[prefix+k];return ['<button data-select="'+k+'">'+title(k)+"</button>",tone(r.pct),n(r.dd)+"%",r.n,r.sl,n(r.gross)+"%",n(r.fee+r.monthly),n(r.worst)];
  }),available.indexOf(m));
  el("compare").querySelectorAll("button").forEach(btn=>btn.onclick=()=>{el("method").value=btn.dataset.select;portfolio();el("portfolio").scrollIntoView();});
  table("references",["Ориентир","Доходность","Просадка","Выбранная модель минус ориентир"],Object.entries(d.benchmarks).map(([k,t])=>{
    const r=d.bench[base+k];return [t,tone(r.pct),n(r.dd)+"%",diff(a.pct,r.pct)];
  }));
}
function signals(id){
  const selected=cards.get(id),owner=selected?.owner||val("owner");
  el("owner").value=owner;
  const pool=d.cards.filter(c=>c.owner===owner);
  options("symbol",[...new Set(pool.map(c=>c.symbol))].sort().map(k=>[k,k]),selected?.symbol);
  const tick=pool.filter(c=>c.symbol===val("symbol")).reverse();
  options("signal",tick.map(c=>[c.id,dt(c.day)+" · "+side(c)]),id);
  show(false);
}
function show(open){
  const c=cards.get(val("signal")),q=c.fixed;
  stats("signalStats",[["Закрытие, ₽",px(c.signal)],["Первый SL, ₽",px(c.levels[q.stop])],["Выбор сопровождения",frames[q.frame]],["Дат для сравнения",q.n]]);
  const strength=c.trend>0?"попутная":c.trend<0?"встречная":"нейтральная";
  el("state").textContent=c.symbol+" · "+side(c)+" · "+dt(c.day)+". Структура "+strength+", ADX "+n(c.adx,1)+", ATR "+n(100*c.atrp)+"%, объём "+n(c.relative)+" от среднего. Базовый период "+frames[q.rule]+". "+q.reason+".";
  const why=q.n<25?"Недостаточно прошлых дат, действует базовое правило.":"Последний завершённый горизонт "+dt(q.last)+". Поправка на разброс учтена. Преимущество при выборе SL "+sig(q.stop_margin,3)+", периода "+sig(q.frame_margin,3)+". Для замены нужно больше 0,05.";
  el("selection").textContent=why+" При ежегодном обновлении получились бы SL "+px(c.levels[c.rolling.stop])+" ₽ и "+frames[c.rolling.frame]+".";
  const codes=["own","pad","zone"];
  table("levels",["Защита","Уровень, ₽","От закрытия","Решение"],codes.map(k=>[stop[k],px(c.levels[k]),n(Math.abs(c.levels[k]/c.signal-1)*100)+"%",k===q.stop?"Выбрано":"—"]),codes.indexOf(q.stop));
  el("answer").hidden=!open;el("reveal").setAttribute("aria-expanded",String(open));
  el("reveal").textContent=open?"Скрыть результат":"Показать исполнение и альтернативы";
  if(!open)return;
  const book=d.portfolio[c.owner==="sweep"?"blend":"main"];
  const order=book.decisions.find(r=>r.id===c.id),trade=book.trades.find(r=>r.id===c.id),paired=d.info[c.id];
  const model=c.owner==="sweep"?"Пять стратегий":"Основной H9";
  el("actual").textContent=model+" · 2024–2026 · Инвестор. "+(order?"Место в очереди "+order.rank+". "+order.action+". ":"Сигнал вне этого окна. ")+
    (trade?"Исполнено "+trade.qty+" акций по "+px(trade.price)+" ₽. Последний SL "+px(trade.last)+" ₽. Выход "+dt(trade.exit)+" по "+px(trade.exit_price)+" ₽ ("+trade.reason+"). Итог "+rub(trade.net)+".":"");
  el("reason").textContent=paired?"Независимый парный опыт по "+paired.qty+" акций с входом "+dt(paired.entry)+" по "+px(paired.price)+" ₽. Подсвечен заранее выбранный вариант.":"Нет общей цены и количества для всех вариантов. "+d.exclusions[c.id]+".";
  el("alternatives").replaceChildren();
  if(paired)table("alternatives",["Защита","Период","На позицию","R","Выход","Цена, ₽","Причина","Переносов"],paired.results.map(([pct,r,t,p,why,j],i)=>{
    const [a,b]=d.labels[i].split("/");return [stop[a],frames[b],tone(pct),sig(r,3),dt(t),px(p),why,j];
  }),paired.selected);
}
function pairs(){
  const p=val("window"),owner=val("group");
  const rows=d.groups.filter(r=>r.owner===owner&&r.period===p);
  const b=d.blocks.find(q=>q.period===p&&q.owner===owner&&q.versus===val("against"));
  el("uncertainty").textContent=b?"Средняя разница на вход "+sig(b.delta,3)+" п. п. Из "+b.n+" пар улучшились "+b.up+", ухудшились "+b.down+". При повторной выборке целых кварталов центральные 95% оценок от "+sig(b.lo,3)+" до "+sig(b.hi,3)+" п. п. Это проверка устойчивости на истории.":"В этом периоде сравнение квартальных блоков не выполнялось.";
  table("pairGrid",["Правило","Входов","Среднее","Медиана","Худший исход","Среднее R","По SL"],rows.map(r=>[title(r.method),r.n,tone(r.mean),tone(r.median),tone(r.worst),sig(r.mean_r,3),r.sl]),rows.findIndex(q=>q.method==="main"));
}
const conditions={"Все":()=>true,"До 0,25 ATR":q=>q.depth<=.25,"0,25–0,75 ATR":q=>q.depth>.25&&q.depth<=.75,
  "Более 0,75 ATR":q=>q.depth>.75,"Объём ≥ 1,5":q=>q.volume>=1.5,"Объём < 1,5":q=>q.volume<1.5,
  "Дивергенция":q=>q.divergence,"Без дивергенции":q=>q.divergence===false,
  "Геометрия 5 / 3":q=>q.wave,"Волна 5 короче 1":q=>q.wave&&q.wave_ratio<1,"5 / 3 и RSI":q=>q.wave&&q.divergence,
  "Цена за порогом":q=>q.entry&&(q.price-q.trigger)*q.side>=0,"Цена вернулась":q=>q.entry&&(q.price-q.trigger)*q.side<0};
function minute(){
  const q=d.signals.find(t=>t.id===val("ticket"));
  el("minute").replaceChildren();
  if(!q){el("setup").textContent="По этим условиям сигналов нет.";el("evidence").textContent="Попробуйте другой фильтр.";return;}
  el("setup").textContent=side(q)+" · "+q.symbol+". Прокол "+dt(q.breached)+" уровня "+px(q.prior)+" ₽ от "+dt(q.prior_day)+", возврат "+dt(q.day)+". Экстремум "+px(q.extreme)+" ₽, порог "+px(q.trigger)+" ₽, первый SL "+px(q.sl)+" ₽.";
  el("evidence").textContent="Глубина "+n(q.depth,3)+" ATR, объём "+n(q.volume)+" от среднего. "+(q.divergence?"Есть дивергенция. ":"")+
    (q.wave?"Точки 0–4 по порядку "+q.points.map(t=>px(t[1])).join(" → ")+". Длина 5 к 1 равна "+n(q.wave_ratio)+". ":"")+
    "Исходное правило "+frames[q.selected]+". "+(q.entry?"Вход "+dt(q.entry)+" по "+px(q.price)+" ₽ × "+q.qty+". "+(q.complete?"":"Срок наблюдения не завершён."):"Без входа · "+q.status+".");
  if(q.entry)table("minute",["Сопровождение","Доход","Результат R","Выход","Цена, ₽"],Object.entries(methods).map(([k,t])=>{
    const [pct,r,x,y]=q.results[k];return [t,tone(pct),sig(r,3),dt(x),px(y)];
  }),5);
}
function filters(preferred){
  const group=val("condition"),lag=+val("lag"),s=+val("direction"),p=val("sample");
  const rows=d.filters.filter(r=>r.group===group&&r.lag===lag&&r.side===s&&r.window===p),r=rows[0];
  const selected=d.signals.filter(t=>t.lag===lag&&(!s||s===t.side)&&(p==="all"||(p==="C"?t.day>="2024":t.day.startsWith("2022")))&&conditions[group](t)).sort((a,b)=>b.day.localeCompare(a.day));
  if(selected.length!==r.n)throw Error("Выборка возвратов");
  stats("counts",[["Сигналов",r.n],["Входов",r.filled],["Полных пар",r.pairs],["Прибыльны на 1Д",rows.find(t=>t.method==="day").wins]]);
  table("filters",["Сопровождение","Среднее","Медиана","Худший исход","Среднее R","Прибыльных"],rows.map(t=>[methods[t.method],tone(t.mean),tone(t.median),tone(t.worst),sig(t.mean_r,3),t.wins]),3);
  options("ticket",selected.map(q=>[q.id,dt(q.day)+" · "+q.symbol+" · "+side(q)+" · "+q.status]),preferred);
  minute();
}
function focusWave(wave){
  el("condition").value=wave?"Геометрия 5 / 3":"Все";el("lag").value=el("direction").value="0";el("sample").value="all";
  filters(wave?"GAZP/D/2024-06-20/1/fractal":"GAZP/D/2026-08-24/1/fractal");
}
function mix(){
  const p=val("mixPeriod"),groups={};
  for(const t of d.bridge.filter(q=>q.period===p)){
    groups[t.group]??=[0,0,0,0];const a=groups[t.group];a[0]++;a[1]+=t.old||0;a[2]+=t.new||0;a[3]+=t.diff;
  }
  const a=account("main",p),b=account("blend",p);
  table("composition",["Часть изменений","Идей","Четыре стратегии, ₽","Пять стратегий, ₽","Разница, ₽"],Object.entries(groups).map(([name,g])=>[name,g[0],...g.slice(1).map(t=>sig(t))]));
  el("bridge").textContent="Общее изменение капитала "+sig(b.nav-a.nav)+" ₽. Изменяется и размер общих позиций. В дополнительных вариантах «Пробой последним» сначала распределяются исходные сигналы. Пробой может занять максимум одно оставшееся место.";
  table("budgets",["Условие","Доходность","Просадка","Загрузка","Сделок","Пробоев"],["core","released","directions","three","main","twenty","relax","blend","buy","volume","depth","focused","after","afterBuy","afterFocus"].map(k=>{
    const t=account(k,p);return [title(k),tone(t.pct),n(t.dd)+"%",n(t.gross)+"%",t.n,t.sweep];
  }),4);
  const drop=d.drops.filter(q=>q.period===p&&q.model==="main").sort((a,b)=>a.pct-b.pct);
  el("drop").textContent="При поочерёдном исключении "+drop.length+" эмитентов из очереди доходность H9 от "+rate(drop[0].pct)+" без "+drop[0].issuer+" до "+rate(drop.at(-1).pct)+" без "+drop.at(-1).issuer+". Обучение оставалось прежним.";
  table("tests",["Сравнение H9","Период","Тариф","Δ доходности, п. п.","Δ просадки, п. п.","Критерий"],d.tests.map(t=>[title(t.versus),periods[t.period],tariffs[t.fee],sig(t.gain),sig(t.draw),t.passed?"Пройден":"Не пройден"]));
  table("stress",["Год с отдельным стартом","H9","Контроль H7","Сборка H8","Правило рынка"],["2024","2025","2026"].map(y=>[y,...["main","control","core","rule"].map(m=>tone(d.stress.find(t=>t.model===m&&t.test===y&&t.tariff==="investor").pct))]));
}
options("method",d.models.map(k=>[k,title(k)]),"main");
options("period",list,"C");options("window",list,"C");
options("bench",[["core",title("core")]]);
options("owner",Object.entries(d.owners));
options("group",[["four","Четыре исходные"],...Object.entries(d.owners)]);
options("condition",Object.keys(conditions).map(k=>[k,k]),"Все");
for(const id of ["period","fee","method","side","bench"])el(id).onchange=portfolio;
for(const id of ["group","window","against"])el(id).onchange=pairs;
for(const id of ["condition","lag","direction","sample"])el(id).onchange=()=>filters();
for(const id of ["owner","symbol","signal"])el(id).onchange=()=>signals();
el("ticket").onchange=minute;el("mixPeriod").onchange=mix;
el("august").onclick=()=>focusWave(false);el("wave").onclick=()=>focusWave(true);
el("gazp").onclick=()=>signals("GAZP/2026-08-24/FB");
el("sber").onclick=()=>signals("SBER/2024-02-07");el("ozon").onclick=()=>signals("OZON/2026-08-18");
el("reveal").onclick=()=>show(el("answer").hidden);
portfolio();signals("GAZP/2026-08-24/FB");pairs();focusWave(false);mix();
let timer;
window.addEventListener("resize",()=>{clearTimeout(timer);timer=setTimeout(portfolio,100);});
})();
