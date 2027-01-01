"use strict";
const $=id=>document.getElementById(id);
const report=JSON.parse($("data").textContent);
const dec=(x,n=2)=>x==null?"—":x.toLocaleString("ru-RU",{maximumFractionDigits:n,minimumFractionDigits:n});
const px=x=>x==null?"—":x.toLocaleString("ru-RU",{maximumFractionDigits:6});
const color=x=>x>0?"up":x<0?"down":"";
const cash=x=>dec(x)+" ₽";
const pct=x=>x==null?"—":dec(x)+"%";
const date=d=>d?d.slice(0,10).split("-").reverse().join(".")+d.slice(10):"—";
const sign=x=>x===1?"Рост":x===-1?"Снижение":x===0?"Смешанный":"—";
const word=s=>s===1?"вверх":"вниз";
const names={both:"Обе стороны",long:"Long",short:"Short",channel:"Канал",average:"Средние",pa_turn:"Price Action",pullback:"Отбой вниз"};
const model=k=>report.results[k];
const text=(x,s)=>'<span class="'+color(x)+'">'+s+'</span>';
const opts=(el,a)=>{$(el).replaceChildren(...a.map(([v,name])=>new Option(name,v)))};
function table(id,headers,rows){
  $(id).innerHTML="<table><thead><tr>"+headers.map(x=>"<th>"+x+"</th>").join("")+
  "</tr></thead><tbody>"+rows.map(({values,focus})=>'<tr class="'+(focus?'pick':'')+'">'+
  values.map(x=>'<td>'+x+'</td>').join("")+"</tr>").join("")+"</tbody></table>";
}
function tiles(id,list){
  $(id).innerHTML=list.map(([a,b,c])=>'<div><small>'+a+'</small><b>'+b+'</b><small>'+c+'</small></div>').join("");
}
const guide={"08-13":"Отказ от пробоя 3 218 ₽. Цена закрылась ниже минимума предыдущей растущей свечи.",
  "08-24":"Прокол 2 484,50 ₽. Закрытие ниже. Уровень ещё не возвращён, сегодняшняя впадина не подтверждена.",
  "08-31":"Закрытие выше максимума последней медвежьей свечи 2 241 ₽. Поддержка 2 484,50 ₽ всё ещё выше цены.",
  "09-03":"Риск при худшей цене 22,45% порога. Лимит 10% превышен.",
  "09-07":"Два следующих закрытия выше 2 484,50 ₽. Эту информацию нельзя было использовать 3 сентября.",
  "09-11":"Опора 2 484,50 ₽ протестирована утром. Точка 2 472,50 ₽ пока не подтверждена как узел ZigZag.",
  "09-14":"В 14:54 порог пройден. В 14:55 цены 2 624–2 627 ₽ уже ниже коридора H9. Исполнения нет.",
  "09-16":"Подтверждён повышающийся минимум 11 сентября. Сравниваем цену с вершиной отскока 2 809,50 ₽.",
  "09-22":"Цена закрылась на три шага выше 2 809,50 ₽. Обратите внимание на объём минуты 11:41.",
  "09-29":"Обе пары дневных экстремумов направлены вверх. Недельная структура ещё снижается.",
  "10-14":"Второе закрытие выше внешней границы 3 325 ₽."};
function series(){return report.charts[$("symbol").value]}
function chooseDay(day){
  const data=series();
  const i=data.findIndex(r=>r[0]===day);
  $("slider").max=data.length-1;
  $("slider").value=i>=0?i:data.length-1;
  showDay();
}
function chooseStock(s,day){
  $("symbol").value=s;
  opts("day",series().map(r=>[r[0],date(r[0])]));
  chooseDay(day);
}
function candle(rows,i){
  const svg=$("price"), W=Math.max(280,svg.clientWidth), H=W<470?240:304;
  const data=rows.slice(Math.max(0,i-(W<470?35:68)),i+1);
  const end=data.at(-1), left=W-71, dx=left/data.length, bottom=H-79;
  const x=j=>dx*(j+.5);
  const max=Math.max(...data.map(q=>q[2])), min=Math.min(...data.map(q=>q[3]));
  const y=v=>12+(max-v)/(max-min||1)*(bottom-18);
  const vol=Math.max(2,...data.map(q=>q[5]||0));
  const line=(x1,y1,x2,y2,c,w=1)=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" stroke-width="'+w+'"/>';
  const label=(x,y,t,c="#4a6476",a="start")=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="11" text-anchor="'+a+'">'+t+'</text>';
  let html="";
  for(let j=0;j<=4;j++){
    const v=min+(max-min)*j/4;
    html+=line(0,y(v),left,y(v),"#dbe5e8")+label(W-1,y(v)+4,px(+v.toPrecision(5)),undefined,"end");
  }
  for(const [level,c] of [[end[10],"#526ea9"],[end[11],"#a87321"]]){
    if(level>=min&&level<=max) html+='<g stroke-dasharray="4 3">'+line(0,y(level),left,y(level),c)+'</g>';
  }
  data.forEach(([d,o,h,l,c,v],j)=>{
    const col=c>=o?"#007b64":"#c44f36";
    html+='<g><title>'+date(d)+' · O '+px(o)+' · H '+px(h)+' · L '+px(l)+' · C '+px(c)+' · '+dec(v)+'×</title>';
    html+=line(x(j),y(h),x(j),y(l),col)+line(x(j),y(o),x(j),y(c)+(c===o?1:0),col,Math.min(13,dx*.69));
    if(v!=null) html+=line(x(j),H-22,x(j),H-22-44*v/vol,col,Math.min(13,dx*.69));
    html+='</g>';
  });
  // В видимую часть попадают только узлы, подтверждённые к выбранному закрытию.
  const legs=[];
  let nodes=[];
  for(const q of data){
    if(q[10]==null&&q[11]==null&&nodes.length){legs.push(nodes);nodes=[]}
    if(q[16]==null)continue;
    const j=data.findIndex(r=>r[0]===q[15]);
    if(j<0)continue;
    const peak=q[16]===data[j][2];
    if(nodes.at(-1)?.peak===peak)nodes.pop();
    nodes.push({x:x(j),y:y(q[16]),peak,title:date(q[15])+" · "+px(q[16])+" ₽ · подтверждение "+date(q[0])});
  }
  for(const leg of [...legs,nodes]){
    html+='<polyline fill="none" stroke="#71519a" stroke-width="1.4" stroke-dasharray="4 2" points="'+leg.map(p=>p.x+","+p.y).join(" ")+'"/>';
    for(const p of leg)html+='<circle cx="'+p.x+'" cy="'+p.y+'" r="3.2" fill="#71519a" stroke="white"><title>'+p.title+'</title></circle>';
  }
  html+=line(0,H-22-44/vol,left,H-22-44/vol,"#92acb7",.8)+label(left+6,H-22-44/vol+4,"1×");
  html+=label(0,H-4,date(data[0][0]))+label(left,H-4,date(end[0]),undefined,"end");
  svg.setAttribute("viewBox","0 0 "+W+" "+H); svg.innerHTML=html;
}
function marker(q){
  let action={return:"Возврат",test:"Повторный тест",held:"Два закрытия за уровнем",lost:"Удержание не подтверждено",outer:"Два закрытия за внешней границей"}[q.kind];
  let message="<p><b>"+action+" "+word(q.side)+"</b> · "+px(q.value)+" ₽</p>";
  if(q.lag)message+="<small>Сессия от прокола "+q.lag+". Внешняя граница "+px(q.outer)+".</small>";
  if(q.pa)message+="<small>PA сегодня · "+(q.pa.join(", ")||"нет")+(q.parent?" · на возврате "+(q.parent.join(", ")||"нет"):"")+"</small>";
  if(q.plan_price)message+="<p>Порог "+px(q.plan_price)+" ₽ · SL "+px(q.initial_sl)+" ₽</p><small>Преграда "+px(q.barrier)+" · запас "+dec(q.room)+" R, с издержками "+dec(q.net_room)+" R</small>";
  return message;
}
function showDay(){
  const s=$("symbol").value, i=+$("slider").value, rows=series(), a=rows[i];
  const [day,o,h,l,c,v,w1,d1,h8,h4,top,bottom,warning,cross,pa,center,point,wTime,t8,t4,events]=a;
  $("day").value=day;
  $("prev").disabled=i===0; $("next").disabled=i===rows.length-1;
  const frames=[["Неделя",w1,wTime],["День",d1,day],["8 часов",h8,t8],["4 часа",h4,t4]];
  $("frames").innerHTML=frames.map(([name,dir,t])=>'<div class="'+color(dir)+'"><span>'+name+'</span><strong>'+sign(dir)+'</strong><small>'+date(t)+'</small></div>').join("");
  $("quote").innerHTML="<b>"+s+" · "+date(day)+"</b><span>O "+px(o)+" · H "+px(h)+" · L "+px(l)+" · C "+px(c)+" ₽</span><b>Объём "+dec(v)+"×</b>";
  candle(rows,i);
  $("watchTitle").textContent="Известно "+date(day);
  const up=frames.filter(q=>q[1]===1).length, down=frames.filter(q=>q[1]===-1).length;
  const vote=up>=2&&up>down?"Рост":down>=2&&down>up?"Снижение":"Нет перевеса";
  let note='<p><b>'+vote+'</b> · вверх '+up+' из 4, вниз '+down+' из 4</p>';
  note+='<small>Вершина '+px(top)+' ₽ · впадина '+px(bottom)+' ₽</small>';
  if(point)note+="<p>Подтверждён узел "+px(point)+" ₽ от "+date(center)+".</p>";
  if(cross)note+="<p>Закрытие за локальным уровнем "+word(cross)+".</p>";
  if(warning)note+="<p>Закрытие за краем встречной свечи "+word(warning)+".</p>";
  if(pa)note+="<small>Price Action · "+pa.toUpperCase()+"</small>";
  note+=events.map(marker).join("");
  if(s==="OZON"&&guide[day.slice(5)])note+='<p class="warning">'+guide[day.slice(5)]+'</p>';
  if(!cross&&!warning&&!events.length&&!point)note+="<p>Новых подтверждений по выбранной схеме нет.</p>";
  $("watch").innerHTML=note;
  $("dates").innerHTML=s==="OZON"?Object.keys(guide).map(d=>'<button data-day="2026-'+d+'" class="'+(day.endsWith(d)?"active":"")+'">'+date("2026-"+d).slice(0,5)+'</button>').join(""):"";
}
const sets={
  key:["control","base","main","soft","aligned","hard","fixed","trail8","gate8","early","close","flip"],
  trend:["d1","w1","h4","h8","aligned","four","bonus"],
  risk:["soft","hard","fixed","trail4","gate4","trail8","gate8","trail24","gate24","early"],
  return:["return","pa","high","volumePA","one","two","multi","clean","shortATR","atr14","wait","waitPA","held","heldPA","heldVolume"],
  test:["test","testPA","quiet","testRoom","local","localPA","reserve","close","flip"],
  all:Object.keys(report.results)};
function equity(p,fee,side){
  const box=$("performance");
  box.innerHTML="";
  if(!report.dates[p]||fee!=="investor"||side!=="both")return;
  const colors={control:"#355b9a",base:"#a65420",main:"#006958"};
  const data=Object.keys(colors).map(k=>report.equity[p+"/investor/both/"+k]);
  const W=Math.max(260,box.clientWidth), H=W<500?144:185, max=Math.max(...data.flat()),min=Math.min(...data.flat());
  const y=v=>(max-v)/(max-min||1)*(H-32)+10;
  const labels=[min,100000,max].filter(v=>v===100000||Math.abs(y(v)-y(100000))>=15).map(v=>'<text x="0" y="'+(y(v)+3)+'" fill="#50637a" font-size="11">'+dec(v,0)+'</text><path d="M56 '+y(v)+'H'+W+'" stroke="#d6e1e8"/>').join("");
  const lines=data.map((values,j)=>'<polyline fill="none" stroke="'+Object.values(colors)[j]+'" stroke-width="1.5" points="'+values.map((v,i)=>(56+(W-58)*i/(values.length-1)).toFixed(2)+','+y(v).toFixed(2)).join(" ")+'"/>').join("");
  box.innerHTML='<p><span>Капитал, ₽</span>'+["H7","H9","H11"].map((s,i)=>'<span style="color:'+Object.values(colors)[i]+'">'+s+'</span>').join("")+'</p><svg role="img" aria-label="Капитал в динамике" viewBox="0 0 '+W+' '+H+'">'+labels+lines+'<text x="56" y="'+(H-2)+'" font-size="11">'+date(report.dates[p][0])+'</text><text x="'+W+'" y="'+(H-2)+'" font-size="11" text-anchor="end">'+date(report.dates[p].at(-1))+'</text></svg>';
}
function accounts(){
  const [p,f,s,group]=["period","fee","side","models"].map(id=>$(id).value);
  const score=name=>report.scores[[p,f,s,name].join("/")];
  const v=score("main"), base=score("base");
  tiles("metric",[["Доход H11",pct(v.pct),"Капитал "+cash(v.nav)],["Просадка H11",pct(v.dd),"У H9 "+pct(base.dd)],
    ["Сделки H11",v.n,"Long "+v.buyers+" · Short "+v.sellers],["Доля хода",pct(v.capture),"Средняя сделка "+dec(v.avg_r)+" R"]]);
  equity(p,f,s);
  const keys=[...new Set(["control","base","main",...sets[group]])].filter(k=>score(k));
  table("accounts",["Вариант","Доход","Просадка","Входы","Среднее R","Доля хода","Комиссии, ₽","Заём, ₽","Абонплата, ₽","Права, ₽"],
    keys.map(k=>{const t=score(k);return {focus:k==="main",values:[model(k),text(t.pct,pct(t.pct)),pct(t.dd),t.n,dec(t.avg_r),pct(t.capture),dec(t.fee),dec(t.borrow),dec(t.monthly),dec(t.rights)]}}));
  $("comparison").textContent="Разница H11 с H9 для выбранного счёта по доходу "+dec(v.pct-base.pct)+" п. п., по просадке "+dec(v.dd-base.dd)+" п. п. "+(s==="both"?"Прибыль сделок H11 до абонплаты по сторонам. Long "+cash(v.long_net)+", Short "+cash(v.short_net)+".":"Сторона торгуется на отдельном счёте со стартом 100 000 ₽.");
}
function pairs(){
  const u=report.matched.filter(r=>r.period===$("matchPeriod").value&&r.fee===$("matchFee").value&&r.group===$("matchSide").value);
  const v=u.find(t=>t.model==="gate8");
  $("pairInfo").textContent="На "+v.n+" входах перенос после обновления экстремума по 8Ч дал разницу "+cash(v.delta)+". Улучшений "+v.better+", ухудшений "+v.worse+", без изменения "+(v.n-v.changed)+".";
  const order=["base","fixed","trail4","gate4","trail8","gate8","trail24","gate24","early"];
  table("pairs",["Правило","Разница, ₽","Лучше","Хуже","Переносы","Среднее R","Доля хода"],order.map(k=>{
    const q=u.find(r=>r.model===k);return {focus:k==="gate8",values:[model(k),text(q.delta,dec(q.delta)),q.better,q.worse,q.moves,dec(q.avg_r),pct(q.capture)]};
  }));
}
function observations(){
  const v=report.counts[$("cohort").value];
  const rate=q=>q.n?pct(100*q.turn/q.n):"—";
  const labels={total:"Все",hold:"Удержание",no_hold:"Без удержания",pa:"С Price Action",no_pa:"Без Price Action",
    high:"Высокий объём",normal:"Объём ниже 1,5×",hold_high:"Удержание и высокий объём",hold_normal:"Удержание и объём ниже 1,5×"};
  $("rates").textContent="При удержании уровня направление сменилось в "+rate(v.hold)+" случаев, без удержания в "+rate(v.no_hold)+".";
  table("observations",["Условие","Возвраты","Смена","Смешанная структура","Старый тренд","Доля смен"],Object.entries(labels).map(([key,name])=>{
    const q=v[key];
    return {focus:key==="hold",values:[name,q.n,q.turn,q.mixed,q.n-q.mixed-q.turn,rate(q)]};
  }));
}
function trade(){
  const t=report.trades.find(r=>r.id===$("order").value);
  $("goSignal").hidden=!t||!report.charts[t.symbol]?.some(q=>q[0]===t.signal);
  $("goSignal").onclick=()=>{chooseStock(t.symbol,t.signal);$("trend").scrollIntoView()};
  if(!t){$("tradeData").innerHTML="<p>Для выбранного сочетания нет сделок.</p>";$("moves").innerHTML="";return}
  $("tradeData").innerHTML="<p>Сигнал "+date(t.signal)+" · "+names[t.owner]+" · "+t.qty+" шт. · выход "+date(t.exit)+" по причине «"+t.reason+"»</p><div class='tiles' id='tradeTiles'></div>";
  $("tradeData").insertAdjacentHTML("beforeend","<p>Правило первого стопа · "+t.rule+". Первоначальный риск "+cash(t.risk)+".</p>");
  tiles("tradeTiles",[["Вход",px(t.price)+" ₽",date(t.entry)],["Лучший ход",px(t.mfe)+" ₽","Цена "+px(t.peak)+" ₽"],
    ["Выход",px(t.exit_price)+" ₽","Ход "+px(+(t.side*(t.exit_price-t.price)).toFixed(6))+" ₽"],
    ["Итог сделки",cash(t.net),"С учётом затрат · "+dec(t.r)+" R"]]);
  table("moves",["Защита","Цена, ₽","Центр фрактала","Опора известна","Час обновления","Стоп действует"],report.moves.filter(r=>r.id===t.id).map((v,i)=>({values:["SL"+(i+1),px(v.level),i?date(v.center):"Вход",date(v.known),date(v.extension),date(v.active)]})));
}
function orders(){
  const selection=report.trades.filter(t=>t.symbol===$("stock").value&&(!+$("tradeSide").value||t.side===+$("tradeSide").value));
  opts("order",selection.map(t=>[t.id,date(t.entry)+" · "+names[t.owner]+" · "+(t.side>0?"Long":"Short")]));
  const active=selection.reduce((best,t)=>t.moves>(best?.moves??-1)?t:best,null);
  if(active)$("order").value=active.id;
  trade();
}
function init(){
  opts("symbol",Object.keys(report.charts).sort().map(k=>[k,k]));
  $("symbol").onchange=()=>chooseStock($("symbol").value,$("day").value);
  $("day").onchange=()=>chooseDay($("day").value);
  $("slider").oninput=showDay;
  $("prev").onclick=()=>{$("slider").stepDown();showDay()};
  $("next").onclick=()=>{$("slider").stepUp();showDay()};
  for(const id of ["dates","minute"])$(id).onclick=e=>{
    if(e.target.dataset.day){
      chooseStock("OZON",e.target.dataset.day);
      if(id==="minute")$("trend").scrollIntoView();
    }
  };
  chooseStock("OZON","2026-09-11");
  table("minute",["Дата","Время МСК","Сессия","Уровень, ₽","Акций","Среднее 20","Объём 1М","Объём 1Д"],report.minutes.filter(q=>q.offset===0).map(q=>({
    focus:q.day==="2026-09-11",values:['<button data-day="'+q.day+'">'+date(q.day)+'</button>',q.time,q.phase==="primary"?"Основная":"Утренняя",px(q.level),dec(q.volume,0),dec(q.mean,1),dec(q.relative)+"×",dec(report.charts.OZON.find(x=>x[0]===q.day)[5])+"×"]})));
  table("verdict",["Период","Тариф","Контроль","Δ дохода, п.п.","Δ просадки, п.п.","Пройдено"],report.verdict.map(r=>({focus:r.passed,values:[r.period==="C"?"2024–2026":"2017–2026", r.fee==="investor"?"Инвестор":"Трейдер",r.reference==="control"?"H7":"H9",dec(r.profit,3),dec(r.draw,3),r.passed?"Да":"Нет"]})));
  opts("matchSide",Object.entries(names));
  ["period","fee","side","models"].forEach(k=>$(k).onchange=accounts);
  ["matchPeriod","matchFee","matchSide"].forEach(k=>$(k).onchange=pairs);
  opts("stock",[...new Set(report.trades.map(r=>r.symbol))].sort().map(x=>[x,x]));
  $("stock").value="SBER";
  $("stock").onchange=$("tradeSide").onchange=orders;
  $("order").onchange=trade;
  $("ozonTrade").onclick=()=>{
    $("stock").value="OZON";
    $("tradeSide").value="1";
    orders();
    $("order").value="OZON/2026-09-22";
    trade();
  };
  $("cohort").onchange=observations;
  observations();accounts();pairs();orders();
  window.addEventListener("resize",()=>{showDay();accounts()});
}
init();
