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
const choice=id=>$(id).value;
const phases={breach:"Прокол",return:"Возврат",test:"Повторный тест",local:"Локальный поиск"};
const frame=n=>n===60?"1Ч":n+"М";
const feeName=s=>s==="investor"?"Инвестор":"Трейдер";
const windowName=s=>s==="C"?"2024–2026":"2017–2026";
const series=Object.entries(report.cards);
const fills=new Map(report.execution.map(q=>[q.id,q]));
const tickers=[...new Set(series.map(([,v])=>v.symbol))].sort();
const yes=v=>v==null?"—":v?"Да":"Нет";
function jump(uid){
  $("symbol").value=report.cards[uid].symbol;
  events(uid);
}
function events(uid){
  const rows=series.filter(([,v])=>v.symbol===choice("symbol")).sort((a,b)=>b[1].day.localeCompare(a[1].day));
  opts("event",rows.map(([k,q])=>[k,date(q.day)+" · "+phases[q.phase]+" "+(q.side>0?"↑":"↓")]));
  $("event").value=uid||rows.find(([,q])=>q.phase==="return"&&q.bars[1][5]!=null)?.[0]||rows[0][0];
  volume();
}
function volume(){
  const key=choice("event"), q=report.cards[key];
  const list=[1,5,15,60].map(n=>[n,...q.bars[n]]);
  const top=Math.max(1,...list.map(r=>r[6]||0));
  $("quote").innerHTML="<b>"+q.symbol+" · "+date(q.day)+"</b><b>Уровень "+px(q.level)+" ₽</b><span>"+(q.side>0?"Возврат вверх":"Возврат вниз")+"</span>";
  $("hist").innerHTML=list.map(([n,status,t,end,v,mean,ratio,ok])=>'<div><b>'+frame(n)+'</b><div class="track"><i class="'+(ok?"yes":"")+'" style="width:'+100*(ratio||0)/top+'%"></i></div><b>'+(ratio==null?"—":dec(ratio)+"×")+'</b></div>').join("");
  table("bars",["Блок","Начало","Известно","Акций","Среднее","База, дней","Закрытие, ₽","Реакция","Статус"],list.map(([n,status,t,end,v,m,r,ok,amb,gap,days,close])=>({
    focus:ok&&r>=2,values:[frame(n),t||"—",end||"—",dec(v,0),dec(m,1),days,px(close),yes(ok),status+(amb?" · в одном баре":"")+(gap?" · за уровнем":"")]})));
  const info=[];
  if(q.daily!=null)info.push("Объём дня "+dec(q.daily)+"×. PA на выбранной свече "+(q.pa.join(", ")||"отсутствует")+".");
  if(q.parent)info.push("PA исходного возврата "+(q.parent.join(", ")||"отсутствует")+".");
  if(list.some(row=>row[8]))info.push("Прокол и обратное достижение цены попали в один бар. Порядок крайних цен неизвестен.");
  if(list.some(row=>row[9]))info.push("Бар целиком за уровнем. Цена касания не подтверждена.");
  if(q.phase==="breach")info.push("Показан прокол из истории состоявшихся возвратов. В день прокола будущий возврат неизвестен.");
  $("note").textContent=info.join(" ");
  const order=["test","return"].includes(q.phase)?fills.get(key.split("|")[0]):null;
  const reason=!order?"По этому эпизоду нет парной проверки заявки.":order.why;
  function action(k){
    const time=order[k+"_time"],touch=order[k+"_touch"];
    return "<p><b>"+(k==="minute"?"1М":"1Ч")+"</b> · "+order[k]+(time?" в "+time+" по "+px(order[k+"_price"])+" ₽":touch?" · "+touch:"")+"</p>";
  }
  $("orderInfo").innerHTML=(order?"<p>"+date(order.start)+" · "+(q.side>0?"Long":"Short")+"</p><p>Порог "+px(order.trigger)+" ₽<br>Первый SL "+px(order.sl)+" ₽</p>":"")+
    (reason?"<p>"+reason+"</p>":action("minute")+action("hour"))+"<small>Отдельный расчёт на свободном счёте. Время МСК.</small>";
}
function warning(){
  const stage=choice("stage"), rows=report.warnings.filter(q=>q.stage===stage);
  const z=rows[0],ok=report.accepted[stage];
  tiles("quality",[["Оценено",z.n,"2021–2026"],["Смена на t+20",z.hits,pct(100*z.frequency)],["Ошибка Brier",dec(z.brier,5),"База "+dec(z.baseline,5)],["Проверка модели",ok?"Пройдена":"Не пройдена","Только исследование"]]);
  $("calibration").textContent=ok?"Удержание известно после двух следующих закрытий. Средняя и верхняя группы по фактической частоте почти совпадают.":"На возвратах вверх ошибка модели выше ошибки общей частоты. Индивидуальная вероятность не выводится.";
  const matrix=(target,items)=>table(target,["Срез","Случаев","Смена","Без подтверждения","Из них смешанные","Частота смены","Brier","Brier базы"],items.map(q=>({
    focus:q.key==="group"&&q.label==="2",values:[q.key==="group"?(stage==="t"?["0–1 балл","2 балла","3–4 балла"]:["0–2 балла","3 балла","4–6 баллов"])[+q.label]:q.key==="cut"?q.label.slice(0,4):q.label==="1"?"Вверх":"Вниз",q.n,q.hits,q.miss,q.mixed,pct(100*q.frequency),dec(q.brier,5),dec(q.baseline,5)]})));
  matrix("groups",rows.filter(r=>r.key==="group"));
  matrix("years",rows.filter(r=>["cut","side"].includes(r.key)));
}
const sets={
 core:["control","base","main","pulse","noPL","core","annual","annualExit","cap","reserveTwo"],
 return:["local","localPA","return","pa","one","dayOnePA","two","dayTwoPA","multi","laterPA","test","testPA","testOnly","sourceOnly","twice","neither","warn","counter","strong","wait","held","counterWait","ready"],
 volume:["covered","spike","response","responsePA","unambiguous","bothT","testReaction","coverage15","response15"],
 stop:["base","main","pulse","soft","exit","fixed","late","gate8","noPL","annual","annualExit","cap"],
 all:Object.keys(report.results)};
function chart(prefix){
  const lines=[["control","H7","#526aa6"],["base","H9","#a65726"],["pulse","H12","#00745e"],["noPL","H9 без PA Long","#7a4ea7"]].map(([k,n,c])=>[n,c,report.curves[prefix+k]]);
  if(!lines[0][2]){$("chart").innerHTML="";return}
  const width=Math.max(240,$("chart").clientWidth),w=width-52,dates=report.dates[choice("period")];
  const low=Math.floor(Math.min(...lines.flatMap(t=>t[2]))/10000)*10;
  const high=Math.ceil(Math.max(...lines.flatMap(t=>t[2]))/10000)*10;
  const y=x=>10+(high-x)*158/(high-low);
  let html='<svg role="img" aria-label="Капитал в тысячах рублей" viewBox="0 0 '+width+' 196">';
  for(const v of new Set([low,100,high])){
    html+='<path d="M0 '+y(v)+'h'+w+'" stroke="#cbd9e2"/><text x="'+(w+4)+'" y="'+(y(v)+4)+'" fill="#4a6476" font-size="11">'+v+' тыс.</text>';
  }
  for(const [,c,values] of lines){
    html+='<polyline stroke="'+c+'" stroke-width="1.45" fill="none" points="'+values.map((v,i)=>(w*i/(values.length-1)).toFixed(2)+","+y(v/1000).toFixed(2)).join(" ")+'"/>';
  }
  html+='<g fill="#4a6476" font-size="11"><text y="191">'+date(dates[0])+'</text><text x="'+w+'" text-anchor="end" y="191">'+date(dates.at(-1))+'</text></g></svg>';
  $("chart").innerHTML=lines.map(([n,c])=>'<span style="color:'+c+'">━ '+n+'</span>').join("")+html;
}
function accounts(){
  const prefix=[choice("period"),choice("tariff"),choice("side"),""].join("/");
  const q=report.scores[prefix+"pulse"];
  tiles("metrics",[["Итог H12",pct(q.pct),cash(q.nav)],["Просадка H12",pct(q.dd),"По закрытиям"],["Сделки H12",q.n,"Long "+q.buyers+" · Short "+q.sellers],["Взято хода",pct(q.capture),"Среднее "+dec(q.avg_r,3)+" R"]]);
  chart(prefix);
  table("accounts",["Вариант","Доход","Просадка","Сделки","Среднее R","Доля хода","Комиссия, ₽","Заём, ₽","За месяцы, ₽"],sets[choice("set")].map(k=>{
    const v=report.scores[prefix+k];return {focus:k==="pulse",values:[model(k),text(v.pct,pct(v.pct)),pct(v.dd),v.n,dec(v.avg_r,3),pct(v.capture),dec(v.fee),dec(v.borrow),dec(v.monthly)]};
  }));
}

function pairs(){
  const rows=report.paired.filter(t=>t.tariff===choice("cost")&&t.period===choice("window")&&t.group===choice("part"));
  table("pairs",["Выход","Входы","Лучше","Хуже","Изменение, ₽","Среднее R","Доля хода"],rows.map(t=>({focus:t.model==="exit",
    values:[report.pairNames[t.model],t.n,t.better,t.worse,text(t.delta,dec(t.delta)),dec(t.avg_r,3),pct(t.capture)]})));
}
function showTrade(){
  const id=choice("trade"),t=report.trades.find(t=>t.id===id),p=report.picked[id];
  $("tradeData").innerHTML='<p>'+t.rule+' · '+p.reason+' · '+(t.frame?t.frame+"Ч после нового экстремума":"без переносов")+'.</p><div id="tradeTiles" class="tiles"></div>';
  tiles("tradeTiles",[["Вход",px(t.price)+" ₽",date(t.entry)],["Лучший ход",px(t.mfe)+" ₽","Цена "+px(t.peak)+" ₽"],["Полученный ход",dec((t.exit_price-t.price)*t.side)+" ₽","Выход "+px(t.exit_price)+" ₽"],["Итог сделки",cash(t.net),date(t.exit)+" · "+t.reason]]);
  table("moves",["Защита","Цена, ₽","Фрактал","Подтверждение","Час обновления","Действует с"],report.moves.filter(r=>r.id===id).map((v,i)=>({values:["SL"+(i+1),px(v.level),i?date(v.center):"Вход",date(v.known),date(v.extension),date(v.active)]})));
}
function composition(){
  const items=report.effects.filter(q=>q.period===choice("yearsMix")&&q.fee===choice("feeMix"));
  const max=Math.max(...items.map(q=>Math.abs(q.mean_pct)));
  $("contribution").innerHTML=items.map(q=>{
    const len=Math.abs(q.mean_pct)/max*49;
    return '<div class="band"><span>'+q.title+'</span><div class="track"><i class="'+(q.mean_pct<0?"negative":"yes")+'" style="width:'+len+'%;margin-left:'+(q.mean_pct<0?50-len:50)+'%"></i></div><b>'+dec(q.mean_pct)+'</b></div>';
  }).join("");
  table("effects",["Компонент","Вклад в доход, п. п.","Вклад в просадку","Доход с ним минус без него","Изменение просадки"],items.map(q=>({
    values:[q.title,text(q.mean_pct,dec(q.mean_pct)),dec(q.mean_dd),text(q.remove_pct,dec(q.remove_pct)),dec(q.remove_dd)]})));
}
function init(){
  opts("symbol",tickers.map(k=>[k,k]));
  $("symbol").onchange=()=>events();
  $("event").onchange=volume;
  $("sber").onclick=()=>jump("SBER/2026-06-19/return|return");
  $("ozon").onclick=()=>jump("OZON/2026-09-03/return|return");
  const example=report.execution.find(q=>q.budget&&q.day>="2024"&&q.hour!=="Вход"&&q.minute==="Вход");
  $("disagreement").onclick=()=>jump(example.id+"|"+example.id.split("/").at(-1));
  $("sber").click();
  table("coverage",["Фаза","Блок","Все","Есть база","Кодов","От 2×","От 5×","От 2× и реакция"],report.summary.map(q=>({
    values:[phases[q.phase],frame(q.size),q.requested,q.n,q.stocks,q.spike,q.extreme,q.response]})));
  const usable=report.execution.filter(q=>q.budget),hit=(flag,alt)=>usable.filter(q=>(q.minute==="Вход")===flag&&(q.hour==="Вход")===alt).length;
  $("matchInfo").innerHTML='<p>После проверки бюджета осталось '+usable.length+' из '+report.execution.length+' заявок. В обеих моделях исполнено '+hit(true,true)+', только по минутам '+hit(true,false)+', только по часам '+hit(false,true)+'. Обе модели пропустили '+hit(false,false)+'.</p>';
  $("stage").onchange=warning;
  warning();
  ["period","side","tariff","set"].forEach(k=>$(k).onchange=accounts);
  accounts();
  table("verdict",["Период","Тариф","База","Разница, ₽","Δ дохода, п. п.","Δ просадки, п. п.","Пройдено"],report.verdict.map(q=>({values:[
    windowName(q.period),feeName(q.tariff),model(q.reference).split(" ·")[0],dec(q.net),dec(q.gain),dec(q.draw),yes(q.passed)]})));
  opts("part",Object.entries({both:"Все",long:"Long",short:"Short",...report.parts}));
  ["window","cost","part"].forEach(k=>$(k).onchange=pairs);
  pairs();
  const deals=report.trades.slice().sort((a,b)=>a.symbol.localeCompare(b.symbol)||a.entry.localeCompare(b.entry));
  opts("trade",deals.map(q=>[q.id,q.symbol+" · "+date(q.entry.slice(0,10))+" · "+names[q.owner]+" · "+(q.side>0?"Long":"Short")]));
  $("trade").value="SBER/2026-03-04";
  $("trade").onchange=showTrade;
  showTrade();
  ["yearsMix","feeMix"].forEach(k=>$(k).onchange=composition);
  composition();
  table("annual",["Год","Последняя дата","Выбор на год","Сделки в обучении по тарифам"],report.annual.map(q=>({
    values:[q.year,date(q.cutoff),[...q.code].map(c=>report.parts[c]).join(", "),q.investor+" / "+q.trader]})));
  window.addEventListener("resize",accounts);
}
init();
