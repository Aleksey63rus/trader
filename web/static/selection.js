"use strict";
(()=>{
 const $=id=>document.getElementById(id),data=JSON.parse($("data").textContent),paper=JSON.parse($("paperData").textContent);
 const val=id=>$(id).value,put=(id,s)=>{$(id).textContent=s;};
 const num=(v,p=2)=>Number(v).toLocaleString("ru-RU",{minimumFractionDigits:p,maximumFractionDigits:p});
 const plus=(v,p=2)=>(v>0?"+":"")+num(v,p),pct=v=>plus(v)+"%",money=v=>num(v)+" ₽";
 const dt=s=>s.slice(0,10).split("-").reverse().join(".")+s.slice(10);
 const dir=s=>s>0?"Long":"Short",price=v=>Number(v).toLocaleString("ru-RU",{maximumFractionDigits:7});
 const ticket=q=>q.id.split("/")[0]+" · "+dt(q.day)+" · "+dir(q.side);
 const params=new URLSearchParams(location.search);
 function options(id,items,chosen){
   const el=$(id);
   el.replaceChildren(...items.map(([key,label])=>new Option(label,key)));
   if(items.some(q=>q[0]===chosen))el.value=chosen;
 }
 function table(id,headers,rows){
   const t=document.createElement("table"),head=t.createTHead().insertRow(),body=t.createTBody();
   headers.forEach(s=>{const cell=document.createElement("th");cell.textContent=s;head.append(cell);});
   for(const row of rows){
     const tr=body.insertRow();
     if(row.active)tr.className="active";
     for(const v of row){
       const td=tr.insertCell();
       if(v instanceof Node)td.append(v);
       else td.textContent=v;
     }
   }
   $(id).replaceChildren(t);
 }
 const main=["total","even","regime","qualityIndex"];
 const sorted=[...new Set([...main,...Object.keys(data.labels).filter(k=>!data.results[k].extra),...Object.keys(data.labels)])];
 const prefix=()=>[val("period"),val("fee"),val("side"),""].join("/");
 const label=m=>(data.results[m].extra?"* ":"")+data.labels[m];
 const colors=["#006d60","#b96b20","#5a6e9b"];
 let lines=[],dates=[];
 function plot(){
    const svg=$("equity"),w=Math.max(260,svg.clientWidth),h=svg.clientHeight;
    const area=w-63,bottom=h-29,top=18;
    svg.setAttribute("viewBox","0 0 "+w+" "+h);
    const vals=lines.flatMap(q=>q.values),low=Math.min(100000,...vals),high=Math.max(100000,...vals);
    const x=i=>53+area*i/Math.max(1,dates.length-1),y=v=>bottom-(bottom-top)*(v-low)/Math.max(1,high-low);
    const out=[];
    for(let i=0;i<=4;i++){
      const p=low+(high-low)*i/4;
      out.push('<path d="M53 '+y(p)+' H'+(w-8)+'" stroke="#e0eaee"/><text x="45" y="'+(y(p)+4)+'" text-anchor="end">'+num(p/1000,1)+'</text>');
    }
    out.push('<text x="2" y="10">тыс. ₽</text>');
    const n=w>700?5:2;
    for(let i=0;i<=n;i++){
      const j=Math.round((dates.length-1)*i/n);
      out.push('<text text-anchor="'+(i===0?"start":i===n?"end":"middle")+'" x="'+x(j)+'" y="'+(h-5)+'">'+dt(dates[j]).slice(3)+'</text>');
    }
    const idx=+$("session").value;
    out.push('<path d="M'+x(idx)+' 14 V'+bottom+'" stroke="#7d949a" stroke-dasharray="3 3"/>');
    for(const [j,q] of [...lines.entries()].reverse()){
      const points=q.values.map((v,i)=>x(i).toFixed(2)+","+y(v).toFixed(2)).join(" ");
      out.push('<polyline fill="none" stroke="'+colors[j]+'" stroke-width="'+(j?1.4:2.35)+'" points="'+points+'"/>');
      out.push('<circle cx="'+x(idx)+'" cy="'+y(q.values[idx])+'" r="4" fill="'+colors[j]+'"/>');
    }
    svg.innerHTML=out.join("");
    put("read",dt(dates[idx])+" · "+lines.map(q=>q.label+" "+money(q.values[idx])).join(" · "));
 }
 function account(){
   const p=val("period"),side=$("side");
   side.disabled=!["C","all"].includes(p);
   if(side.disabled)side.value="both";
   const key=prefix(),available=sorted.filter(m=>data.accounts[key+m]);
   options("method",available.map(m=>[m,label(m)]),val("method")||params.get("method")||"total");
   const m=val("method"),a=data.accounts[key+m],s=data.results[m];
   const stats=[["Конечный капитал",money(a.nav)],["Доход за период",pct(a.pct)],["Макс. просадка",num(a.dd)+"%"],["Входы / заявки",a.n+" / "+a.sent]];
   $("stats").innerHTML=stats.map(([title,v])=>"<span>"+title+"<b>"+v+"</b></span>").join("");
   const gate={history:"фильтр по истории",market:"фильтр по рынку",none:"без фильтра"};
   put("spec",(s.extra?"* Дополнительная проверка. ":"Основной план. ")+data.ranks[s.rank]+" · "+data.exitNames[s.exit]+" · "+
    s.slots+" × "+s.weight+"% · максимум "+Math.min(s.sector,s.slots)+" на отрасль · "+gate[s.gate]+(s.omit?" · исключена стратегия «"+data.owners[s.omit]+"»":""));
   put("funds","Из "+a.candidates+" предложений "+a.busy+" пропущено из-за занятых мест, "+a.issuer+" из-за эмитента, "+
     a.sector+" из-за отрасли, "+a.filtered+" по фильтру, "+(a.lot+a.no_open)+" по условиям заявки. Без исполнения "+a.miss+
     ". Вклад Long "+money(a.buyers)+", Short "+money(a.sellers)+". Отдельная плата за месяцы "+money(a.monthly)+".");
   dates=data.dates[p];
   lines=[...new Set([m,"regime","even"])].map(k=>({label:data.labels[k],values:data.curves[key+k]}));
   $("legend").innerHTML=lines.map((q,i)=>'<b><i style="background:'+colors[i]+'"></i>'+q.label+'</b>').join("");
   $("session").max=dates.length-1;$("session").value=dates.length-1;
   plot();
   table("compare",["Вариант · * после основного опыта","Сделки","Доход","Просадка","Средняя загрузка","Пик отрасли¹"],available.map(k=>{
     const z=data.accounts[key+k],b=document.createElement("button");
     b.textContent=label(k);b.onclick=()=>{$("method").value=k;account();$("portfolio").scrollIntoView();};
     const row=[b,z.n,pct(z.pct),num(z.dd)+"%",num(z.used)+"%",num(z.peak_sector)+"%"];
     row.active=k===m;return row;
   }));
   const note=document.createElement("p");note.textContent="¹ Номинал по ценам входа к капиталу накануне, после входов до выходов. Это не текущая рыночная оценка.";
   $("compare").append(note);
 }
 for(const k of ["method","period","side","fee"])$(k).onchange=account;
 $("session").oninput=plot;
 window.addEventListener("resize",plot);
 account();

 const c=data.competition.C,picks=new Map(data.picks.map(q=>[q.id,q]));
 const batches=new Map(),trades=new Map(data.focus.trades.map(t=>[t.id,t]));
 const byEntry=[...trades.values()].sort((a,b)=>a.entry.localeCompare(b.entry)||a.id.localeCompare(b.id));
 const stopKey=t=>t.owner+"/"+t.side;
 const stopGroups=new Map(byEntry.map(t=>[stopKey(t),data.owners[t.owner]+" · "+dir(t.side)]));
 options("stopGroup",[["*","Все сделки"],...stopGroups],"*");
 function stopInfo(){
   const t=trades.get(val("stopTrade")),q=picks.get(t.id);
   const amount=Math.abs(t.price-t.sl)*t.qty;
   const stats=[["Цена входа",price(t.price)+" ₽"],["Первый стоп",price(t.sl)+" ₽"],["Риск на позицию",money(amount)],["Итог с расходами",plus(t.net)+" ₽"]];
   $("stopStats").innerHTML=stats.map(([title,v])=>"<span>"+title+"<b>"+v+"</b></span>").join("");
   const factor=t.side===1 ? .96 : 1.04;
   put("stopCalc",stopGroups.get(stopKey(t))+". "+price(t.price)+" × "+num(factor)+" = "+price(t.price*factor)+
    " ₽. После округления "+(t.side===1?"вниз":"вверх")+" до шага "+price(q.tick)+" ₽ получаем "+price(t.sl)+
    " ₽. Риск без расходов — "+price(Math.abs(t.price-t.sl))+" ₽ × "+t.qty+" акций.");
   const reason={SL:"стоп-лосс",Режим:"движение IMOEX против позиции",Сигнал:"сигнал стратегии",Срок:"срок шорта",Выбытие:"выбытие из состава",Горизонт:"предельный срок"};
   put("stopExit","Выход "+dt(t.exit)+" МСК по "+price(t.end)+" ₽. Причина — "+(reason[t.reason]||t.reason)+". "+
     (t.reason==="SL"?"Отличие от уровня стопа на акцию — "+price(Math.abs(t.end-t.sl))+" ₽. ":"")+
     "Комиссия "+money(t.fee)+", заём "+money(t.borrow)+", права "+money(t.rights)+".");
 }
 function stopTrades(){
   const list=byEntry.filter(t=>val("stopGroup")==="*"||stopKey(t)===val("stopGroup"));
   options("stopTrade",list.map(t=>[t.id,picks.get(t.id).symbol+" · "+dt(t.entry)+" · "+dir(t.side)]),
    params.get("stop")||"SBER/2024-06-26");
   stopInfo();
 }
 $("stopTrade").onchange=stopInfo;$("stopGroup").onchange=stopTrades;stopTrades();
 for(const r of data.focus.orders){
   if(!batches.has(r.day))batches.set(r.day,[]);
   batches.get(r.day).push(r);
 }
 const tickers=[...new Set(data.picks.map(q=>q.symbol))].sort();
 options("symbol",[["*","Все бумаги"],...tickers.map(s=>[s,s])],"*");
 function book(show=false){
   const date=val("orderDay"),items=batches.get(date),done=items.filter(x=>x.qty);
   const reserved=items.filter(x=>x.requested).length;
   const held=data.focus.trades.filter(q=>q.entry<date&&date<=q.exit.slice(0,10)).map(q=>picks.get(q.id).symbol);
   put("booking","Капитал накануне "+money(items[0].nav)+". Занятые бумаги — "+(held.join(", ")||"нет")+". Подано заявок — "+reserved+".");
   table("batch",["Бумага","Сторона","Приоритет","В 10:00","Заказано","Решение в 10:00","В 11:00","Получено"],items.map(r=>{
     const q=picks.get(r.id),row=[q.symbol,dir(q.side),num(r.score),price(r.opening),r.requested,r.requested?"Заявка":r.action,
       r.requested?(show?r.action:"Скрыто"):"—",r.requested&&show?r.qty:"—"];
     row.active=!!r.requested;return row;
   }));
   put("showFill",show?"Вернуться к заявкам в 10:00":"Перейти к исполнению в 11:00");
   $("closed").hidden=!show;
   if(show){
     $("settled").hidden=done.length===0;
     table("settled",["Бумага","Вход","Стоп","Выход МСК","Цена","Причина","Чистыми, ₽"],done.map(r=>{
       const t=trades.get(r.id);
       return [picks.get(r.id).symbol,price(t.price),price(t.sl),dt(t.exit),price(t.end),t.reason,plus(t.net)];
     }));
     put("bookingResult","Получено позиций — "+done.length+". Без исполнения — "+(reserved-done.length)+". Для прошедших заявок указан итог при закрытии. Пустующее место доступно для новых сигналов со следующей сессии.");
   }
 }
 function bookingDays(){
   const visible=[...batches.entries()].filter(([,items])=>val("symbol")==="*"||items.some(q=>picks.get(q.id).symbol===val("symbol")));
   options("orderDay",visible.map(([d,a])=>[d,dt(d)+" · "+a.length+" канд."]),params.get("day")||"2024-01-09");book();
 }
 $("symbol").onchange=bookingDays;$("orderDay").onchange=()=>book();
 $("showFill").onclick=()=>book($("closed").hidden);bookingDays();
 const preferred=c.days.find(q=>q.ids.some(k=>k.startsWith("SBER/"))&&q.chosen.alpha.join()!==q.chosen.blend.join());
 options("contest",c.days.map(q=>[q.day,dt(q.day)+" · "+q.ids.length+" канд."]),preferred?.day);
 options("order",Object.entries(data.ranks),"blend");
 let visible=false;
 function choice(show=false){
   visible=show;
   const i=$("contest").selectedIndex,m=val("order"),v=c.values[i],day=c.days[i];
   const ids=day.ids.map(k=>picks.get(k)).sort((a,b)=>b[m]-a[m]||a.symbol.localeCompare(b.symbol));
   put("places","Свободно мест — "+day.slots+". Занятые эмитенты — "+(day.held.join(", ")||"нет")+".");
   $("before").disabled=!i;$("after").disabled=i===c.days.length-1;
   put("reveal",show?"Скрыть результат":"Показать результат");
   table("offers",["Бумага","Сторона","Стратегия","Рынок","Баллы","Прошлых входов","Приоритет","Решение","Итог R"],ids.map(q=>{
     const selected=day.chosen[m].includes(q.id);
     const row=[q.symbol,dir(q.side),data.owners[q.owner],data.regimes[q.state],num(q.quality,1),q.n,
        m==="alpha"?q.symbol:num(q[m],3),selected?"Вход":"Пропуск",visible?plus(q.r,3):"Скрыт"];
     row.active=selected;return row;
   }));
   put("verdict",show?"Выбранные дали в среднем "+plus(v[m],3)+"R. По тикеру "+plus(v.alpha,3)+"R. Разница "+plus(v[m]-v.alpha,3)+"R.":
     "Цветом отмечен выбор до раскрытия итогов. Смените порядок и проверьте, кому досталось место.");
   const st=c.stats.find(z=>z.method===m);
   put("rankTest",st?"За 61 день разница к алфавиту "+plus(st.delta,3)+"R на день выбора. Квартальный интервал 95% от "+plus(st.lo,3)+" до "+plus(st.hi,3)+"R. Дней с изменением состава — "+st.changed+".":"Среднее по дням выбора "+plus(c.counts.alpha,3)+"R.");
 }
 for(const k of ["contest","order"])$(k).onchange=()=>choice();
 $("before").onclick=()=>{$("contest").selectedIndex--;choice();};
 $("after").onclick=()=>{$("contest").selectedIndex++;choice();};
 $("reveal").onclick=()=>choice(!visible);
 choice();
 function warning(){
    const q=data.alerts.find(x=>x.id===val("ticket"));
    put("warning",data.owners[q.owner]+" · "+dir(q.side)+" · вход "+price(q.px)+" ₽. К "+dt(q.alert)+" экстремум "+price(q.peak)+" ₽, закрытие "+price(q.close)+" ₽.");
    table("outcomes",["Решение","Выход МСК","Цена выхода","Итог R"],[
      ["Первый откат",dt(q.fast_exit),price(q.fast_px),plus(q.fast,3)],["Подтверждение",dt(q.wait_exit),price(q.wait_px),plus(q.wait,3)]]);
    put("difference","Эффект ожидания "+plus(q.delta,3)+"R, или "+plus(q.rub)+" ₽. "+(q.new_peak?"Экстремум обновился.":"Обновления экстремума не зафиксировано.")+" Причина выхода — "+(q.reason==="Правило"?"подтверждение разворота":q.reason)+".");
    table("events",["День","Закрытие","Экстремум","Отдача","Сила к IMOEX","Решение"],q.events.map(x=>[
      dt(x.day),price(x.close),price(x.peak),num(x.drop*100,1)+"%",pct(x.rs*100),x.action]));
 }
 function tickets(){
    const k=val("kind"),rows=data.alerts.filter(q=>q.delayed&&({any:true,gain:q.delta>0,loss:q.delta<0,long:q.side>0,short:q.side<0})[k]);
    options("ticket",rows.map(q=>[q.id,ticket(q)]),params.get("trade")||"SBER/2025-02-06");warning();
 }
 $("ticket").onchange=warning;$("kind").onchange=tickets;tickets();
 options("state",Object.entries(data.regimes),"flat");
 options("window",Array.from($("period").options,q=>[q.value,q.text]),"C");
 function matrix(){
    const rows=data.states.filter(r=>r.period===val("window")&&r.state===val("state"));
    const out=[];
    for(const [m,name] of Object.entries(data.owners)){
      for(const s of (m==="pa_turn"?[1,-1]:[m==="pullback"?-1:1])){
        const v=rows.find(r=>r.owner===m&&r.side===s);
        out.push([name,dir(s),v?(v.n<20?v.n+" · мало":v.n):"—",...["even","regime","sides"].map(k=>v?plus(v[k],3):"—")]);
      }
    }
    table("matrix",["Стратегия","Сторона","Входы","Перенос 1R","IMOEX, R","Раздельно, R"],out);
 }
 $("window").onchange=matrix;$("state").onchange=matrix;matrix();
 table("stress",["Период","Баллы и IMOEX","Только IMOEX","Медиана случайных","Не хуже баллов","Преимущество без одной бумаги"],["C","all"].map(p=>{
   const n=data.noise[p],key=p+"/investor/both/";
   return [p==="C"?"2024–2026":"2017–2026",pct(data.accounts[key+"qualityIndex"].pct),pct(data.accounts[key+"regime"].pct),pct(n.quantiles[1]),n.above+" / 250",n.wins+" / "+n.n];
 }));
 if(paper.enabled){
   put("status","Регистрация "+dt(paper.created.slice(0,16).replace("T"," "))+" МСК. Подготовка по "+dt(paper.after)+". Своевременных дней — "+paper.timely+", просроченных — "+paper.late+", сигналов — "+paper.signals+", ожидают расчёта — "+paper.backlog+".");
   table("watch",["Правило","Капитал","Входы","Открыто","Закрыто","Просадка"],data.live.map(m=>{
     const a=paper.accounts[m];
     return a?[label(m),money(a.nav),a.accepted,a.positions.length,a.closed,num(a.dd)+"%"]:[label(m),"—","—","—","—","—"];
   }));
 }else put("status",paper.failed?"Нарушена проверка локального журнала.":"Журнал ещё не зарегистрирован.");
})();
