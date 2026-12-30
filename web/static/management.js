"use strict";
(()=>{
const $=id=>document.getElementById(id), data=JSON.parse($("data").textContent), paper=JSON.parse($("paperData").textContent);
const methods=["even","regime","guard","switch","combo","trained","give30","relay","skip05","skip1","skip2","skip3"];
const title=k=>data.labels[k],fmt=(n,p=2)=>n==null?"—":Number(n).toLocaleString("ru-RU",{maximumFractionDigits:p});
const signed=(n,p=2)=>n==null?"—":(n>0?"+":"")+fmt(n,p), cash=n=>fmt(n)+" ₽",R=n=>signed(n,4)+"R";
const day=t=>t?t.slice(0,10).split("-").reverse().join(".")+t.slice(10,16).replace("EOD","закр."):"—";
const put=(id,x)=>{$(id).textContent=x;},el=(tag,s)=>Object.assign(document.createElement(tag),{textContent:s});
const nameOf={pa_turn:"Разворот PA",average:"Средние",pullback:"Срыв отскока",channel:"Канал"};
const reason=y=>({SL:"Стоп",TP:"Цель",Правило:"Условие выхода",Режим:"Движение IMOEX"})[y.reason]||y.reason;
function cards(id,items){
 $(id).replaceChildren(...items.map(([text,value])=>{const box=el("span",text);box.append(el("b",value));return box;}));
}
function grid(id,cols,rows,selected=-1){
 const t=document.createElement("table"), head=t.createTHead().insertRow(), body=t.createTBody();
 cols.forEach(s=>head.append(el("th",s)));
 rows.forEach((row,i)=>{
  const tr=body.insertRow();if(i===selected)tr.className="active";
  row.forEach(v=>{const td=tr.insertCell();if(v instanceof Node)td.append(v);else td.textContent=v;
    if(String(v).startsWith("-"))td.className="bad";});
 });
 $(id).replaceChildren(t);
}
function chart(id,dates,a,b,index,cb){
 const svg=$(id),w=svg.clientWidth||620,h=svg.clientHeight;
 const left=w<480?59:76,right=w-10,top=14,bottom=h-28;
 const low=Math.min(...a,...b),high=Math.max(...a,...b),pad=Math.max((high-low)*.07,1);
 const x=i=>left+(right-left)*i/Math.max(1,dates.length-1);
 const y=v=>top+(bottom-top)*(high+pad-v)/(high-low+2*pad);
 svg.setAttribute("viewBox","0 0 "+w+" "+h);svg.replaceChildren();
 const add=(tag,attrs,text)=>{
  const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [key,val] of Object.entries(attrs))n.setAttribute(key,val);
  if(text)n.textContent=text;svg.append(n);
 };
 for(let j=0;j<=4;j++){
  const q=low-pad+(high-low+2*pad)*j/4,yy=y(q);
  add("line",{x1:left,x2:right,y1:yy,y2:yy,stroke:"#e2ebee"});
  add("text",{x:left-7,y:yy+4,"text-anchor":"end"},fmt(q,0));
 }
 const ticks=[0];if(dates.length>4&&w>440)ticks.push(Math.floor(dates.length/2));
 if(dates.length>1)ticks.push(dates.length-1);
 for(const i of ticks)add("text",{x:x(i),y:h-6,"text-anchor":i===0?"start":i===dates.length-1?"end":"middle"},day(dates[i]));
 add("line",{x1:x(index),x2:x(index),y1:top,y2:bottom,stroke:"#789298","stroke-dasharray":"2 3"});
 for(const [values,color,dash] of [[b,"#a47845","5 3"],[a,"#007665","none"]]){
  add("polyline",{points:values.map((n,i)=>x(i).toFixed(2)+","+y(n).toFixed(2)).join(" "),
    stroke:color,fill:"none","stroke-width":2,"stroke-dasharray":dash});
  add("circle",{cx:x(index),cy:y(values[index]),r:3.8,fill:color});
 }
 svg.onclick=e=>cb(Math.min(dates.length-1,Math.max(0,Math.round((e.clientX-svg.getBoundingClientRect().left-left)/(right-left)*(dates.length-1)))));
}
function port(){
 const p=$("window").value,t=$("fee").value, single=p!=="C"&&p!=="all";
 $("direction").disabled=single;if(single)$("direction").value="both";
 const start=[p,t,$("direction").value,""].join("/");
 const keys=methods.filter(m=>data.accounts[start+m]), old=$("method").value;
 $("method").replaceChildren(...keys.map(m=>new Option(title(m),m)));
 $("method").value=keys.includes(old)?old:"combo";
 const m=$("method").value,q=data.accounts[start+m],ref=data.accounts[start+"even"];
 const dates=data.dates[p],sel=data.curves[start+m],bench=data.curves[start+"even"];
 cards("accountStats",[["Итоговый капитал",cash(q.nav)],["За весь период",signed(q.pct)+"%"],["Просадка",fmt(q.dd)+"%"],["Закрыто позиций",q.closed]]);
 put("lineName",title(m));
 put("verdict","Разница с контролем "+signed(q.pct-ref.pct)+" п. п. доходности и "+signed(q.dd-ref.dd)+" п. п. просадки. Пропущено "+q.rejected+" из "+(q.accepted+q.rejected)+" допустимых входов. Отрицательная разница просадок означает снижение риска по этой мере.");
 $("day").max=dates.length-1;
 const draw=i=>{
  $("day").value=i;put("navRead",day(dates[i])+" · Выбранное правило "+cash(sel[i])+" · Контроль "+cash(bench[i]));
  chart("plot",dates,sel,bench,i,draw);
 };
 draw(dates.length-1);$("day").oninput=()=>draw(+$("day").value);
 grid("portfolioRows",["Сопровождение","Итог, ₽","Доходность","Просадка","Входы","Отказы"],keys.map(k=>{
  const b=el("button",title(k)),x=data.accounts[start+k];b.onclick=()=>{$("method").value=k;port();};
  return [b,fmt(x.nav),signed(x.pct)+"%",fmt(x.dd)+"%",x.accepted,x.rejected];
 }),keys.indexOf(m));
}
for(const id of ["window","method","fee","direction"])$(id).onchange=port;

const options=new URLSearchParams(location.search);
const first=data.picks.find(c=>c.id===options.get("trade"))||data.picks.find(c=>c.id==="SBER/2025-02-06")||data.picks[0];
$("ticker").append(new Option("Все бумаги","*"),...Array.from(new Set(data.picks.map(x=>x.symbol))).sort().map(s=>new Option(s,s)));
$("ticker").value=first.symbol;
function filter(want){
 const side=+$("side").value,sym=$("ticker").value;
 const pool=data.picks.filter(x=>(sym==="*"||x.symbol===sym)&&(!side||x.side===side));
 $("trade").replaceChildren(...pool.map(x=>new Option(x.symbol+" · "+day(x.day)+" · "+nameOf[x.owner],x.id)));
 $("empty").hidden=pool.length>0;$("case").hidden=!pool.length;
 if(pool.some(x=>x.id===want))$("trade").value=want;
 if(pool.length)trade();
}
function trade(){
 const c=data.picks.find(x=>x.id===$("trade").value);
 if(!c)return;
 const m=$("mode").value,q=c.options[m],b=c.options.even,start=data.dates.C.indexOf(c.start);
 const days=data.dates.C.slice(start,start+Math.max(q.days,b.days));
 $("step").max=days.length-1;$("compare").open=false;
 cards("tradeStats",[["Сигнал "+day(c.day),c.symbol+(c.side>0?" · лонг":" · шорт")],["Вход "+day(c.start)+" 11:00",cash(c.px)],["Стоп при входе",cash(q.sl)],["Риск на "+c.quantity+" шт.",cash(Math.abs(q.sl-c.px)*c.quantity)]]);
 put("tradeTitle","Результат по дням в рублях");
 const draw=j=>{
  $("step").value=j;$("prev").disabled=j===0;$("next").disabled=j===days.length-1;
  put("session",day(days[j])+" · "+(j+1)+" из "+days.length);
  const marks=x=>days.slice(0,j+1).map((_,i)=>x.marks[Math.min(i,x.days-1)]);
  chart("path",days.slice(0,j+1),marks(q),marks(b),j,draw);
  const message=x=>x.days<=j+1?cash(x.net)+" · "+reason(x)+" "+day(x.exit)+" по "+cash(x.price):cash(x.marks[j])+" · открыта";
  put("outcome",title(m)+" — "+message(q)+". Контроль — "+message(b)+".");
  const rows=q.stops.map(([t,s],i)=>[t,i?"Новый стоп действует":"Исходная защита","—","—","—","—",cash(s)]);
  for(const e of q.events)rows.push([e.stamp,e.action==="ступень"?"Ступень "+fmt(e.stage)+"R":e.action,data.states[e.state],fmt(e.best,3)+"R",
    e.market===null?"—":fmt(100*e.market)+"%",fmt(100*e.rs)+"%",e.rounded?fmt(e.rounded,5)+" ₽":"—"]);
  if(q.days<=j+1)rows.push([q.exit,"Выход · "+reason(q),"—","—","—","—",cash(q.price)]);
  const visible=rows.filter(row=>row[0].slice(0,10)<=days[j]).sort((x,y)=>x[0].localeCompare(y[0]));
  grid("events",["Момент","Событие","Состояние","Лучший ход","Индекс","Сила","Уровень"],visible.map(([t,...r])=>[day(t),...r]));
  $("events").scrollTop=$("events").scrollHeight;
 };
 $("prev").onclick=()=>draw(Math.max(0,+$("step").value-1));
 $("next").onclick=()=>draw(Math.min(days.length-1,+$("step").value+1));
 $("last").onclick=()=>draw(days.length-1);
 $("step").oninput=()=>draw(+$("step").value);
 draw(days.length-1);
 grid("alternatives",["Правило","Итог, ₽","Итог, R","Лучшая амплитуда","Против позиции","Выход","Причина","Цена, ₽"],
  methods.map(k=>{const y=c.options[k];return [title(k),signed(y.net),signed(y.r,3),fmt(y.mfe,3)+"R",fmt(y.mae,3)+"R",day(y.exit),reason(y),fmt(y.price,4)];}),methods.indexOf(m));
}
$("trade").onchange=trade;$("mode").onchange=trade;
$("ticker").onchange=$("side").onchange=()=>filter($("trade").value);
port();filter(first.id);
grid("comparison",["Правило","Среднее R","Медиана R","Прибыльные","PF","Доля хода","95% для разницы","Без лучших 5 разниц","p Холма, R","p Холма, U"],methods.map(m=>{
 const q=data.results[m],c=data.checks[m];
 return [title(m),R(q.mean),R(q.median),fmt(q.win)+"%",fmt(q.pf,3),fmt(q.capture)+"%",
  c?R(c.lo)+" … "+R(c.hi):"—",c?R(c.no5):"—",fmt(c?.holm,4),fmt(c?.u_holm,4)];
}),methods.indexOf("combo"));
grid("progress",["При достижении","Зарождение тренда","Импульс","Затухание","Неопределённость"],[.5,1,2,3].map(g=>[fmt(g)+"R",...["trend","impulse","fade","wait"].map(s=>{
 const v=data.progress.find(x=>x.state===s&&x.gate===g);
 return v.n?v.hits+" / "+v.n+" · "+fmt(v.pct,1)+"%":"—";
})]));
grid("sensitivity",["Правило","С чем сравнили","Лучше","Хуже","Так же","Разница"],data.changes.map(q=>[title(q.method),title(q.base),q.better,q.worse,q.same,R(q.delta)]));
put("status",paper.failed?"Проверка журнала не пройдена. Показ данных остановлен.":!paper.enabled?"Журнал на этом компьютере не включён.":
 "Регистрация "+day(paper.created.replace("T"," "))+" МСК. Данные по "+day(paper.through)+". Своевременных сессий "+paper.timely+", запоздалых "+paper.late+", сигналов "+paper.signals+".");
if(paper.enabled&&paper.through)grid("paperTable",["Правило","Капитал, ₽","Открыто","Закрыто","Просадка"],data.live.map(m=>{
 const a=paper.accounts[m];return [title(m),fmt(a.nav),a.positions.length,a.closed,fmt(a.dd)+"%"];
}));
window.addEventListener("resize",()=>{$("day").oninput();if(!$("case").hidden)$("step").oninput();});
})();
