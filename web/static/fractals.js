"use strict";
(() => {
  const el = id => document.getElementById(id);
  const db = JSON.parse(el("payload").textContent);
  const names = Object.fromEntries(db.labels);
  const params = new URLSearchParams(location.search);
  const num = (x,d=2) => x==null ? "—" : Number(x).toLocaleString("ru-RU",{maximumFractionDigits:d});
  const pct = x => x==null ? "—" : num(x)+"%";
  const rub = x => num(x)+" ₽";
  const date = s => s ? s.slice(0,10).split("-").reverse().join(".")+s.slice(10,16) : "—";
  const key = (rule,fee,p="all",side="both",scenario="base") => [p,fee,rule,side,1,scenario].join("/");
  const direction = side => side>0 ? "Покупка" : "Шорт";
  const put = (id,text) => { el(id).textContent=text; };
  const tag = (t,text) => Object.assign(document.createElement(t),{textContent:text});
  function table(id,headers,values) {
    const t = document.createElement("table");
    const tr=t.createTHead().insertRow();
    headers.forEach(title=>tr.append(tag("th",title)));
    const b=t.createTBody();
    for(const row of values) {
      const r=b.insertRow();
      for(const value of row) {
        const cell=r.insertCell();
        cell.append(value);
        if(typeof value==="string" && /%$|₽$/.test(value)) {
          cell.className=value.startsWith("-")?"negative":"";
        }
      }
    }
    el(id).replaceChildren(t);
  }
  const fee=el("fee"), model=el("model"), ticker=el("ticker"), selector=el("trade"), event=el("event");
  const records=new Map();
  let current, changes=[];
  function trades(prefer) {
    const k=key(model.value,fee.value);
    const next=prefer||selector.value;
    records.clear();
    const options=[];
    for(const data of db.positions[k]) {
      const x=Object.fromEntries(db.cols.map((c,i)=>[c,data[i]]));
      if(ticker.value && x.symbol!==ticker.value) continue;
      records.set(x.source,x);
      options.push(new Option(x.symbol+" · "+date(x.start.slice(0,10))+" · "+direction(x.side),x.source));
    }
    selector.replaceChildren(...options);
    if(records.has(next)) selector.value=next;
    else if(options.length) selector.selectedIndex=options.length-1;
    show();
  }
  function show() {
    current=records.get(selector.value);
    if(!current) {
      put("dates","Нет закрытых сделок по этому фильтру.");
      el("move").replaceChildren();
      el("walk").hidden=el("eventList").hidden=true;
      return;
    }
    el("walk").hidden=el("eventList").hidden=false;
    const x=current;
    const k=key(model.value,fee.value);
    put("dates",direction(x.side)+" · "+x.symbol+" · "+x.quantity+" шт. · "+date(x.start)+" — "+date(x.end)+" МСК · "+x.reason);
    const stats=[["Вход → выход",num(x.entry,4)+" → "+num(x.exit,4)],
      [x.side>0?"Максимум за время сделки":"Минимум за время сделки",rub(x.best)],
      ["Взяли из доступного хода",num(x.move)+" из "+num(x.mfe)+" ₽"],["Доля движения",pct(x.capture)]];
    el("move").replaceChildren(...stats.map(([label,value])=>{
      const block=tag("span",label);
      block.append(tag("b",value));
      return block;
    }));
    changes=db.logs.filter(r=>r.key===k && r.source===x.source);
    event.replaceChildren(...changes.map((r,i)=>new Option(date(r.day+" "+(r.time||"")),i)));
    event.disabled=!changes.length;
    if(changes.length) event.selectedIndex=changes.length-1;
    el("eventList").hidden=!changes.length;
    table("events",["Применён, МСК","Центр свечи","Доступен с","Уровень","Стоп, ₽"],changes.map(r=>[
      date(r.day+" "+(r.time||"")),date(r.center),date(r.known),r.cause||num(r.level,4),num(r.stop,4)]));
    const f=db.fixed.find(r=>r.model===model.value && r.tariff===fee.value && r.source===x.source && r.side===x.side);
    el("fixedTrade").hidden=!f;
    if(f) put("fixedTrade","При исходном объёме "+f.qty+" шт. результат контроля "+rub(f.net)+
      ", результат с этим стопом "+rub(f.changed)+". Разница "+rub(f.delta)+". Суммы относятся к неизменным входам.");
    put("decision","Итог этой позиции с расходами и выплатами "+rub(x.net)+
      ". Лучшая цена отмечена "+date(x.best_at)+". Вернули рынку "+rub(x.mfe-x.move)+" на акцию.");
    pattern();
  }
  function pattern() {
    const x=current, r=changes[event.selectedIndex];
    const svg=el("pattern");
    svg.replaceChildren();
    svg.toggleAttribute("hidden",!r?.frame);
    if(!r?.frame) {
      put("patternTitle",r?"Изменение позиции":"Стоп не переносился");
      put("chartnote",r?.cause?"Основание выхода или ужесточения — "+r.cause:
          r?"Лучший уровень к этому моменту "+rub(r.best):"До выхода не было переноса действующего стопа.");
      put("eventText",r?.stop?"Новый стоп "+rub(r.stop)+" начинает действовать со следующей минуты.":
          "Для этого события нет нового фрактального стопа. Выше показан итог выбранной сделки.");
      put("why","Правило сопровождения");
      return;
    }
    const pair=["four","eight","two","daily","safe4","safe8","ride"].includes(model.value);
    const tf=r.frame===24?"1Д":r.frame+"Ч";
    const type=x.side>0?"минимум":"максимум";
    put("why","Подтверждение · "+tf);
    put("patternTitle",x.symbol+" · "+tf);
    const elapsed=(Date.parse(r.known.replace(" ","T")+"Z")-Date.parse(r.center.replace(" ","T")+"Z"))/3600000;
    put("eventText","Свеча "+date(r.center)+" дала "+type+" "+rub(r.level)+
        ". Две правые свечи закрылись к "+date(r.known)+" МСК, через "+num(elapsed)+" ч от начала центральной. "+
        (pair?"Предыдущий "+type+" — "+rub(r.previous)+". ":"")+
        "С учётом шага "+num(r.tick,5)+" ₽ стоп изменился с "+num(r.before,4)+" до "+num(r.stop,4)+" ₽.");
    put("chartnote","Центр выделен синим. Пунктир показывает рассчитанный стоп. Он доступен только после пятой свечи. Время московское.");
    const bars=db.samples[x.symbol+"/"+r.frame+"/"+r.center];
    const w=Math.max(260,svg.clientWidth),h=svg.clientHeight||220;
    svg.setAttribute("viewBox",[0,0,w,h].join(" "));
    const hi=Math.max(...bars.map(b=>b[2]),+r.stop),lo=Math.min(...bars.map(b=>b[3]),+r.stop);
    const y=v=>17+(hi-v)/(hi-lo)*(h-62),step=(w-69)/5;
    function draw(t,props,txt) {
      const obj=document.createElementNS("http://www.w3.org/2000/svg",t);
      for(const [k,v] of Object.entries(props)) obj.setAttribute(k,v);
      if(txt!=null) obj.textContent=txt;
      svg.append(obj);
      return obj;
    }
    const line=(x1,y1,x2,y2,stroke,attrs={})=>draw("line",{x1,x2,y1,y2,stroke,...attrs});
    draw("rect",{x:step*2+2,y:2,width:step,height:h-39,rx:5,fill:"#d9e9f6"});
    for(const value of [lo,(hi+lo)/2,hi]) {
      if(Math.abs(y(value)-y(r.stop))<15) continue;
      line(0,y(value),w-65,y(value),"#d4dfe4");
      draw("text",{x:w-2,y:y(value)+4,"text-anchor":"end"},num(value,3));
    }
    bars.forEach(([ts,o,high,low,c],i)=>{
      const cx=(i+.5)*step+2,ink=c>=o?"#006d60":"#b24039";
      line(cx,y(high),cx,y(low),ink,{"stroke-width":2});
      const body=draw("rect",{x:cx-step*.21,y:y(Math.max(o,c)),width:step*.42,
        height:Math.max(2,Math.abs(y(c)-y(o))),fill:ink,rx:1.5});
      const title=document.createElementNS(svg.namespaceURI,"title");
      title.textContent=[date(ts),o,high,low,c].join(" · ");
      body.append(title);
      draw("text",{x:cx,y:h-18,"text-anchor":"middle"},date(ts).slice(0,5));
      if(r.frame!==24) draw("text",{x:cx,y:h-3,"text-anchor":"middle"},ts.slice(11));
    });
    line(0,y(r.stop),w-62,y(r.stop),"#995516",{"stroke-dasharray":"5 3","stroke-width":1.7});
    draw("text",{x:w-2,y:y(r.stop)+4,"text-anchor":"end","font-weight":"bold"},num(r.stop,4));
  }
  function compare() {
    const wide=el("scope").value==="wide", period=el("period"), side=el("side");
    const accounts=wide?db.wide:db.results;
    period.querySelector('[value="index"]').disabled=wide;
    if(wide && period.value==="index") period.value="all";
    side.disabled=period.value!=="all";
    if(side.disabled) side.value="both";
    const f=el("tariff").value;
    const scores=[], sensitivity=[];
    for(const [rule,title] of db.labels) {
      const k=key(rule,f,period.value,side.value);
      const a=accounts[k];
      if(!a) continue;
      scores.push([title,pct(a.net_pct),pct(a.drawdown_pct),num(a.delta),a.buys,a.opened,pct(db.stats[k]?.capture)]);
      const cases=wide?["double","block22","matched","no_rights"]:["double","block22",...db.symbols.map(s=>"no-"+s)];
      const row=cases.map(c=>accounts[key(rule,f,"all","both",c)]);
      if(row.every(Boolean)) sensitivity.push([title,...row.map(a=>pct(a.net_pct))]);
    }
    table("comparison",["Сопровождение","Доходность","Просадка","Разница, п. п.","Покупки","Шорты","Доля хода"],scores);
    table("stress",["Доходность","Заём 28%","Без шортов в 2022",
      ...wide?["Сверенные выплаты","Без выплат"]:db.symbols.map(s=>"Без "+s)],sensitivity);
    put("warning",wide?"119 составов по 30 акций. Вход в час с 11:00, выход после касания со следующего доступного часа. Вне семи бумаг параметры оценены по прошлым часам. Доля минутного движения здесь не рассчитывалась.":
      "При смене стопа меняются длительность, размер следующих сделок и доступность мест. Изолированный эффект выхода показан ниже.");
    const changes=[],impact=[];
    for(const [m,title] of db.labels) {
      const xs=db.fixed.filter(r=>r.tariff===f && r.model===m);
      if(!xs.length) continue;
      const total=xs.reduce((s,x)=>s+x.delta,0);
      changes.push([title,xs.length,xs.filter(x=>x.delta>0).length,xs.filter(x=>x.delta<0).length,rub(total)]);
      if(m==="eight") {
        const rows=xs.filter(x=>x.delta).sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta));
        for(const x of rows.slice(0,12)) impact.push([x.symbol,date(x.start),date(x.end),date(x.early),x.qty,rub(x.delta)]);
        put("impact","Семь акций · "+el("tariff").selectedOptions[0].text+" · 8Ч. Самое сильное изменение дала сделка "+
          rows[0].symbol+" от "+date(rows[0].start)+". Разница "+rub(rows[0].delta)+". Остальные сделки вместе дали "+rub(total-rows[0].delta)+".");
      }
    }
    table("direct",["Весь срок · два направления","Входы","Улучшили","Ухудшили","Разница"],changes);
    table("outliers",["Пара 8Ч","Вход","Выход контроля","С фракталом","Штук","Разница"],impact);
  }
  function paper(state,live) {
    put("status",(live?"Локальный журнал":"Снимок выпуска")+" по "+date(state.through)+
      ". Своевременных сессий — "+state.timely+", пропущено по времени — "+state.late+
      ". Отсчёт после "+date(state.after)+".");
    const rows=[],fills=[];
    for(const [m] of db.labels) {
      const a=state.accounts[m];
      if(!a) continue;
      rows.push([names[m],rub(a.equity),a.pending,a.fills.length,Object.entries(a.positions).map(([s,n])=>s+" × "+n+" · "+a.stops[s]).join(", ")||"—"]);
      for(const e of a.fills) fills.push([names[m],date(e.day+" "+e.time),e.symbol,e.reason,e.quantity,rub(e.price)]);
    }
    table("paper",["Счёт","Капитал","Планы входа","Исполнения","Акции и стопы"],rows);
    el("fills").hidden=!fills.length;
    table("fills",["Счёт","Время","Бумага","Действие","Штук","Цена"],fills);
  }
  model.value=Object.hasOwn(names,params.get("model"))?params.get("model"):"eight";
  if(params.get("fee")==="trader") fee.value=el("tariff").value="trader";
  for(const select of [ticker,model]) select.onchange=()=>trades();
  fee.onchange=()=>{el("tariff").value=fee.value;trades();compare();};
  el("tariff").onchange=()=>{fee.value=el("tariff").value;trades();compare();};
  for(const id of ["period","scope","side"]) el(id).onchange=compare;
  selector.onchange=show;
  event.onchange=pattern;
  window.addEventListener("resize",()=>{if(current) pattern();});
  trades(params.get("trade")||"ROSN/2023-02-16");
  compare();
  paper(db.paper,false);
  if(location.protocol!=="file:") fetch("/fractals/paper",{cache:"no-store"}).then(r=>{
    if(!r.ok) throw Error("journal");
    return r.json();
  }).then(state=>paper(state,true)).catch(()=>el("status").append(" Не удалось обновить журнал. Оставлен снимок выпуска."));
})();
