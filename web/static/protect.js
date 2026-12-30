"use strict";
(()=>{
const $=id=>document.getElementById(id), meta=JSON.parse($("meta").textContent);
const store=$("embedded")&&JSON.parse($("embedded").textContent), names=Object.fromEntries(meta.labels);
const params=new URLSearchParams(location.search), version=document.querySelector("footer").dataset.proof;
const fmt=(x,d=2)=>x==null?"—":Number(x).toLocaleString("ru-RU",{maximumFractionDigits:d});
const pct=x=>x==null?"—":fmt(x)+"%",rub=x=>x==null?"—":fmt(x)+" ₽";
const date=x=>x?x.slice(0,10).split("-").reverse().join(".")+x.slice(10,16):"—";
const el=(t,s)=>Object.assign(document.createElement(t),{textContent:s});
const put=(id,s)=>{$(id).textContent=s;};
const opts=(id,values,want)=>{
  const list=$(id);
  list.replaceChildren(...values.map(([key,title])=>new Option(title,key)));
  if(values.some(v=>v[0]===want))list.value=want;
};
function button(label,click){const b=el("button",label);b.onclick=click;return b;}
function table(id,heads,rows,selected=-1){
  const t=document.createElement("table"),h=t.createTHead().insertRow(),body=t.createTBody();
  heads.forEach(x=>h.append(el("th",x)));
  rows.forEach((row,i)=>{
    const r=body.insertRow();
    if(i===selected)r.className="active";
    for(const v of row){
      const cell=r.insertCell();
      cell.append(v??"—");
      if(typeof v==="string"&&/^-.*[%₽]/.test(v))cell.className="bad";
    }
  });
  $(id).replaceChildren(t);
  $(id).scrollTop=0;
}

function cards(id,pairs){
  $(id).replaceChildren(...pairs.map(([label,value])=>{
    const s=el("span",label);s.append(el("b",value));return s;
  }));
}
const periods={all:"Весь период",A:"До 2022",B:"С 2022",2022:"Только 2022",index:"С августа 2020"};
const scenarios={base:"Основной расчёт",double:"Заём 28%",block22:"Без новых шортов в 2022",matched:"Подтверждённые выплаты",no_rights:"Без выплат"};
for(const s in meta.daily)scenarios["no-"+s]="Без "+s;
const entry={channel:"Пробой канала за 20 дней",average:"Пересечение средних 50 и 200",pa_turn:"Разворот PA в зоне Фибоначчи",pullback:"Срыв отскока слабой акции"};
const methods={
 add:"Штатные выходы дневных стратегий с исходным стопом.",
 even:"При ходе в нашу сторону на один начальный риск стоп переносится к цене входа.",
 eight:"Защита за дальним из двух последних подтверждённых фракталов 8Ч.",
 safe8:"Пара 8Ч может менять защиту сразу после входа. Перенос к входу действует независимо от неё.",
 relay:"После хода на 1R стоп переносится к входу. Далее его могут подтянуть только новые подтверждения пары фракталов 8Ч.",
 combo:"После 1R действует более строгий из двух стопов. Первый сохраняет 70% хода, второй идёт по паре 8Ч.",
 target:"Цель от входа на 2, 3 или 4 ATR в зависимости от тренда. Ближайший непройденный уровень может приблизить цель до 1R. Пересчёт после закрытия дня.",
 profit:"После 1R добавляется защита по 8Ч. Цель зависит от ATR, тренда и подтверждённых уровней.",
 again:"После стопа по каналу или средним ждём закрытия выше максимума дня выхода в течение пяти сессий.",
 repa:"К пробою максимума дня стопа добавлено подтверждение дневным Price Action.",
 refrac:"К пробою максимума дня стопа добавлено подтверждение нижним фракталом 8Ч.",
 either:"Повторная покупка после пробоя и подтверждения дневным PA или фракталом 8Ч.",
 both:"Повторная покупка после пробоя при наличии обоих подтверждений, PA и фрактала 8Ч.",
 union:"После 1R действуют пара 8Ч и отдача 30%. Для повтора после пробоя достаточно PA или фрактала 8Ч."
};
for(const i of [20,30,40,50])methods["give"+i]="После 1R стоп защищает "+(100-i)+"% лучшего движения от входа. Реальный выход зависит от следующей доступной цены.";
const val=id=>$(id).value, title=id=>$(id).selectedOptions[0].text;
const key=(m,p="all",s="both",c="base")=>[val("mode"),p,val("fee"),m,s,1,c].join("/");
const file=(m,f=val("fee"),mode=val("mode"))=>[mode,f,m].join("-")+".json";
const cache=new Map();
async function get(name){
 if(!Object.hasOwn(meta.assets,name))throw Error("Нет данных выбранной модели");
 if(store)return store[name];
 if(!cache.has(name))cache.set(name,fetch("/protect/data/"+name+"?edition="+version).then(r=>{
   if(!r.ok)throw Error("Выпуск недоступен. Обновите страницу H5.");
   return r.json();
 }).catch(e=>{cache.delete(name);throw e;}));
 return cache.get(name);
}
let account,ref,visible=[],current,sequence=0;
const reason=x=>x.reason==="Защита"?"Стоп-лосс":x.reason;
function selectRule(m){$("rule").value=m;refresh();$("overview").scrollIntoView();}
function matrix(reset=false){
 const mode=val("mode");
 if(reset)opts("period",["all","A","2022","B",...(mode==="minute"?["index"]:[])].map(k=>[k,periods[k]]),val("period"));
 const full=val("period")==="all"&&mode!=="bridge";
 opts("side",[["both","Обе стороны"],...(full?[["long","Покупки"],["short","Шорты"]]:[])],val("side"));
 const allowed=full&&val("side")==="both";
 opts("scenario",Object.entries(scenarios).filter(([k])=>k==="base"||allowed&&(
   ["block22","double"].includes(k)||(mode==="minute"?k.startsWith("no-"):["matched","no_rights"].includes(k)))),val("scenario"));
 const pull=m=>meta.results[key(m,val("period"),val("side"),val("scenario"))];
 const list=Object.keys(names),sort=val("sort");
 if(sort)list.sort((a,b)=>(pull(a)[sort]-pull(b)[sort])*(sort==="net_pct"?-1:1));
 table("matrix",["Правило","Итог","Просадка","Капитал","Закрыто","Остатки","К ориентиру, п. п.","Ориентир"],
 list.map(m=>{
   const x=pull(m);
   return [button(names[m],()=>selectRule(m)),pct(x.net_pct),pct(x.drawdown_pct),rub(x.final),x.completed,x.open_positions,
     m==="add"?"—":fmt(x.delta),m==="add"?"—":names[meta.references[m]]];
 }),list.indexOf(val("rule")));
 put("matrixNote",title("mode")+" · "+title("fee")+". Фильтры периода, стороны и допущений относятся только к этой таблице. Разница рассчитана до округления.");
}
function checks(){
 const g=meta.gates[val("mode")],passed=Object.values(g).filter(x=>x.passed).length;
 put("verdict",title("mode")+". Все условия выполнили "+passed+" из 17 вариантов. Дневной контроль служит исходным ориентиром.");
 table("checks",["Метод","Доход выше","Просадка не выросла","Интервал выше нуля","Доп. проверки"],
 Object.entries(g).map(([m,x])=>[names[m],x.gain+" / 4",x.risk+" / 4",x.interval+" / 4",x.total?x.stress+" / "+x.total:"—"]));
 const f=val("fee");
 put("sameNote",title("fee")+". Воспроизведены исполненные входы дневного контроля. Показана разница в рублях при неизменных объёмах без повторного вложения. Счета с дополнительными входами исключены.");
 table("direct",["Способ выхода","К контролю","Сделок","Лучше","Хуже","Без изменения"],
 Object.keys(names).flatMap(m=>{
   const x=meta.direct[f+"-"+m];
   return x?[[names[m],rub(x.delta),x.count,x.better,x.worse,x.count-x.better-x.worse]]:[];
 }));
 table("correction",["Профиль H3","Расходы","Ранее","После проверки","Разница, п. п."],meta.corrected.map(x=>{
   const [,fee,m]=x.key.split("/");
   return [names[m],fee==="investor"?"Инвестор":"Трейдер",pct(x.before),pct(x.corrected),fmt(x.corrected-x.before)];
 }));
}
function members(){
 const g=meta.months[val("month")];
 put("anchor","Веса IMOEX на "+date(g.date)+" · 30 бумаг");
 $("members").replaceChildren(...Object.entries(g.weights).sort((a,b)=>b[1]-a[1]).map(([s,w])=>{
   const row=el("div",s);row.append(el("b",pct(w)));return row;
 }));
}
function graph(id,dates,lo,hi,paint,caption){
 const svg=$(id),w=Math.max(270,svg.clientWidth),h=svg.clientHeight,n=dates.length;
 const left=w<480?54:76,right=w-8,top=14,bottom=h-30;
 const x=i=>left+(i+.5)*(right-left)/n,y=p=>bottom-(p-lo)/(hi-lo||1)*(bottom-top);
 function add(tag,attrs,text){
   const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
   for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
   if(text!=null)node.textContent=text;
   svg.append(node);return node;
 }
 svg.setAttribute("viewBox",[0,0,w,h].join(" "));svg.replaceChildren();
 for(let j=0;j<=4;j++){
   const q=lo+(hi-lo)*j/4;
   add("line",{x1:left,x2:right,y1:y(q),y2:y(q),stroke:"#dfe9ec"});
   add("text",{x:left-6,y:y(q)+4,"text-anchor":"end"},id==="curve"?fmt(q/1000,1)+" т.":fmt(q,q<50?3:2));
 }
 const steps=w<540?2:5;
 for(let j=0;j<=steps;j++){
   const i=Math.round(j*(n-1)/steps),d=dates[i];
   add("text",{x:x(i),y:h-6,"text-anchor":j===0?"start":j===steps?"end":"middle"},id==="curve"?d.slice(0,4):date(d).slice(0,5));
 }
 paint(add,x,y,(right-left)/n);
 const cursor=add("line",{class:"marker",y1:top,y2:bottom});
 const move=i=>{cursor.setAttribute("x1",x(i));cursor.setAttribute("x2",x(i));caption(i);};
 svg.onpointermove=e=>move(Math.max(0,Math.min(n-1,Math.floor((e.clientX-svg.getBoundingClientRect().left-left)*n/(right-left)))));
 move(n-1);
}
function equity(){
 const a=account.curve,b=ref.curve,q=[...a,...b].map(v=>v[1]);
 graph("curve",a.map(v=>v[0]),Math.min(...q)*.97,Math.max(...q)*1.03,(add,x,y)=>{
  for(const [line,color] of [[b,"#987541"],[a,"#006d60"]]){
    add("polyline",{points:line.map((p,i)=>x(i)+","+y(p[1])).join(" "),fill:"none",stroke:color,"stroke-width":1.9});
  }
 },i=>put("read",date(a[i][0])+" · выбранное правило "+rub(a[i][1])+" · ориентир "+rub(b[i][1])));
}
function price(x){
 const series=meta.daily[x.symbol],lo=series.findIndex(q=>q[0]>=x.start.slice(0,10)),last=series.findIndex(q=>q[0]>=x.end.slice(0,10));
 const rows=series.slice(Math.max(lo-4,0),last+4),dates=rows.map(q=>q[0]);
 const stops=[+x.firstSL],goals=[null];
 let sl=+x.firstSL,tp=null;
 const actions=new Map();
 for(const e of x.log){
   if(e.kind!=="move"&&e.kind!=="plan")continue;
   const i=dates.indexOf(e.day)+(e.time?0:1);
   if(!actions.has(i))actions.set(i,[]);
   actions.get(i).push(e);
 }
 rows.forEach(([d],i)=>{
   for(const e of actions.get(i)||[]){if(e.kind==="move")sl=+e.stop;else tp=+e.levels?.[0]?.[0]||null;}
   const active=d>=x.start.slice(0,10)&&d<=x.end.slice(0,10);
   stops[i]=active?sl:null;goals[i]=active?tp:null;
 });
 const values=rows.flatMap(q=>[q[2],q[3]]).concat(stops,goals,x.entry,x.exit).filter(v=>v!=null);
 const loPx=Math.min(...values),hi=Math.max(...values),pad=(hi-loPx)*.08;
 graph("price",dates,loPx-pad,hi+pad,(add,X,Y,dx)=>{
   rows.forEach(([,o,h,l,c],i)=>{
     const color=c>=o?"#208474":"#bd6850",width=Math.max(1,Math.min(16,.65*dx));
     add("line",{x1:X(i),x2:X(i),y1:Y(h),y2:Y(l),stroke:color});
     add("rect",{x:X(i)-width/2,y:Y(Math.max(c,o)),width,height:Math.max(1,Math.abs(Y(c)-Y(o))),fill:color});
   });
   for(const [arr,color] of [[stops,"#ad3b2a"],[goals,"#3759ab"]]){
      let d="";
      arr.forEach((p,i)=>{if(p!=null)d+=(d?"V"+Y(p):"M"+X(i-.5)+" "+Y(p))+"H"+X(i+.5);});
      if(d)add("path",{d,stroke:color,"stroke-width":2,fill:"none"});
   }
   for(const f of x.fills)add("circle",{cx:X(dates.indexOf(f.day)),cy:Y(+f.price),r:5,fill:"#142f42",stroke:"white","stroke-width":1.5});
 },i=>put("quote",date(dates[i])+" · O "+fmt(rows[i][1])+" · H "+fmt(rows[i][2])+" · L "+fmt(rows[i][3])+
    " · C "+fmt(rows[i][4])+" · SL "+fmt(stops[i])+" · TP "+fmt(goals[i])));
}
function timeline(x){
 const rows=[];
 const add=(e,label,px,desc)=>rows.push([e.day+" "+(e.time||"23:59"),label,rub(px),desc,e.time]);
 for(const f of x.fills)add(f,f.kind==="entry"?"Вход":reason(f),f.price,fmt(f.quantity)+" шт. · комиссия "+rub(f.fee)+" · стоп "+rub(f.stop));
 let k=1;
 for(const e of x.log){
   if(e.kind==="arm")add(e,"Достигнут 1R",e.best,"Первоначальный риск "+rub(e.risk));
   if(e.kind==="move")add(e,"SL"+(++k),e.stop,e.frame?"Фрактал "+date(e.center)+" · подтверждён "+date(e.known)+" · уровни "+fmt(e.previous)+" и "+fmt(e.level):"Лучший ход до цены "+rub(e.best));
   if(e.kind==="plan")add(e,"Цель TP",e.levels[0]?.[0],e.skip||("ATR "+fmt(e.atr,4)+" × "+e.multiple+" · минимум 1R"+(e.cap?" · ограничена уровнем "+rub(e.cap):"")));
   if(e.kind==="target")add(e,"Касание TP",e.price,"Первая попытка исполнения на следующем интервале");
   if(e.kind==="retry")add(e,e.candidate?"Повторный сигнал":"Наблюдение завершено",e.edge,e.reason+" · PA "+date(e.pa)+" · 8Ч "+date(e.fractal));
 }
 if(x.touch)rows.push([x.touch,"Касание SL",rub(x.lastSL),"Окончательное исполнение указано отдельно",true]);
 rows.sort((a,b)=>a[0].localeCompare(b[0]));
 table("events",["Дата, МСК","Событие","Цена","Основание"],rows.map(([t,l,v,s,f])=>[f?date(t):date(t.slice(0,10))+" · итог дня",l,v,s]));
}
function show(){
 current=visible.find(x=>x.source===val("trade"));
 $("empty").hidden=!!current;$("card").hidden=!current;
 if(!current)return;
 const x=current;
 cards("tradeStats",[[x.side>0?"Покупка":"Шорт",rub(x.entry)],[x.end?reason(x):"Остаток",x.end?rub(x.exit):x.remaining+" шт."],
   ["Объём на входе",x.quantity+" шт."],[x.end?"Итог сделки":"С переоценкой",rub(x.net)]]);
 put("why",(x.parent?"Повторный вход после стопа. ":"")+entry[x.model]+". Сигнал "+date(x.source.split("/")[1])+
   ", вход "+date(x.start)+(x.end?", выход "+date(x.end):", позиция открыта на конец периода")+
   ". Исходный SL "+rub(x.firstSL)+"."+(x.mfe!=null?" Лучшая цена "+rub(x.best)+" · возможный ход "+rub(x.mfe)+
   " · взято до затрат "+rub(x.move)+" на акцию · доля "+pct(x.capture)+".":""));
 $("links").replaceChildren();
 const related=x.parent||x.log.find(e=>e.kind==="retry"&&e.filled)?.candidate;
 if(related)$("links").append(button(x.parent?"Предыдущий стоп":"Повторная покупка",()=>{
   $("ticker").value=x.symbol;$("outcome").value="all";filter(related);
 }));
 $("chartBox").hidden=val("mode")!=="minute";
 if(!$("chartBox").hidden)price(x);
 timeline(x);
 put("fees","Комиссии "+rub(x.fees)+" · заём "+rub(x.borrow)+" · выплаты с учётом стороны "+rub(x.rights)+". Абонентская плата учтена на уровне счёта.");
}
function filter(want){
 if(!account)return;
 const result=val("outcome"),match={all:()=>true,plus:x=>x.end&&x.net>0,minus:x=>x.end&&x.net<0,open:x=>!x.end,buy:x=>x.side>0,short:x=>x.side<0,retry:x=>!!x.parent};
 visible=account.rows.filter(x=>(val("ticker")==="*"||x.symbol===val("ticker"))&&match[result](x));
 opts("trade",visible.map(x=>[x.source,x.symbol+" · "+date(x.start)+" · "+(x.end?rub(x.net):"открыта")]),want);
 show();
}
async function refresh(want,go=false){
 const guard=++sequence,rule=val("rule"),base=meta.references[rule];
 const r=meta.results[key(rule)],s=meta.stats[key(rule)],mode=val("mode");
 account=null;current=null;
 $("card").hidden=$("empty").hidden=true;
 $("curve").replaceChildren();put("read","Получение данных…");put("status","");
 $("position").setAttribute("aria-busy","true");
 cards("totals",[["Доходность за весь срок",pct(r.net_pct)],["Дневная просадка",pct(r.drawdown_pct)],["Капитал на конец",rub(r.final)],["Закрыто / открыто",r.completed+" / "+r.open_positions]]);
 put("line",names[rule]);put("base",names[base]);
 put("method",methods[rule]);
 const notes=[rule==="add"?"Исходное правило.":"Разница с ориентиром по доходности "+fmt(r.delta)+" п. п., по просадке "+fmt(r.change_dd)+" п. п."];
 if(!rule.startsWith("give")&&!["add","even","target"].includes(rule))notes.push("Переносов по фракталам 8Ч — "+s.fractals+".");
 if(["target","profit"].includes(rule))notes.push("Пересмотров цели — "+s.revisions+", выходов по TP — "+s.target_exits+".");
 if(["again","both","either","repa","refrac","union"].includes(rule))notes.push("Сигналов повтора — "+s.requests+", закрытых повторов — "+s.returned+
   (s.returned?", из них в плюсе "+s.positive_retries+". Итог всех закрытых повторов "+rub(s.retry_net):"")+".");
 put("result",notes.join(" "));
 put("scope",title("mode")+" · "+title("fee")+" · "+names[rule]+" · весь срок");
 matrix(true);checks();
 try{
   const [a,b]=await Promise.all([get(file(rule)),get(file(base))]);
   if(guard!==sequence)return;
   account=a;ref=b;equity();
   const symbols=Array.from(new Set(a.rows.map(x=>x.symbol))).sort();
   opts("ticker",[["*","Все бумаги"],...symbols.map(s=>[s,s])],want?want.split("/")[0]:val("ticker")||"SBER");
   $("outcome").value="all";
   filter(want);
   if(go)$("position").scrollIntoView();
 }catch(error){
   if(guard===sequence){put("status",error.message);put("read","Не удалось получить данные.");}
 }finally{
   if(guard===sequence)$("position").setAttribute("aria-busy","false");
 }
}
function example(rule,source){
 $("mode").value="minute";$("fee").value="investor";$("rule").value=rule;refresh(source,true);
}
async function samples(){
 const src="SBER/2017-07-10";
 const rows=await Promise.all(["even","relay","profit","give30"].map(async m=>{
   const x=(await get(file(m,"investor","minute"))).rows.find(t=>t.source===src);
   if(!x||x.entry!==155.95||x.quantity!==120)throw Error("Входы в примере изменились");
   return [button(names[m],()=>example(m,src)),date(x.end),reason(x),rub(x.exit),rub(x.best),pct(x.capture),rub(x.net)];
 }));
 table("sample",["Вариант","Выход","Причина","Цена","Максимум","Доля хода","Результат"],rows);
}
opts("rule",meta.labels,params.get("rule")||"relay");
for(const id of ["fee","mode"])if([...$(id).options].some(o=>o.value===params.get(id)))$(id).value=params.get(id);
opts("month",Object.keys(meta.months).sort().reverse().map(m=>[m,m.split("-").reverse().join(".")]));
members();$("month").onchange=members;
for(const id of ["rule","mode","fee"])$(id).onchange=()=>refresh();
for(const id of ["side","scenario","sort","period"])$(id).onchange=()=>matrix();
for(const id of ["ticker","outcome"])$(id).onchange=()=>filter();
$("trade").onchange=show;
for(const b of $("examples").querySelectorAll("button"))b.onclick=()=>example(b.dataset.m,b.dataset.s);
window.addEventListener("resize",()=>{if(account)equity();if(current&&!$("chartBox").hidden)price(current);});
samples().catch(e=>put("sample",e.message));
const start=params.get("trade")||(val("rule")==="relay"&&val("mode")==="minute"?"SBER/2017-07-10":undefined);
refresh(start).then(()=>{const anchor=location.hash.slice(1);if(anchor&&$(anchor))$(anchor).scrollIntoView();});
})();
