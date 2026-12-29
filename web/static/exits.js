(() => {
  "use strict";
  const $=id=>document.getElementById(id);
  const data=JSON.parse($("input").textContent), fmt=(v,n=2)=>v==null?"—":v.toLocaleString("ru-RU",{maximumFractionDigits:n});
  const pct=v=>v==null?"—":(v>0?"+":"")+fmt(v)+"%", rub=v=>fmt(v)+" ₽", px=v=>fmt(v,8);
  const ru=s=>s.slice(0,10).split("-").reverse().join(".")+s.slice(10);
  const row=arr=>arr.map(x=>"<td>"+x+"</td>").join("");
  const stat=(label,v)=>"<span>"+label+"<b>"+v+"</b></span>";
  const dir=x=>x.side>0?"Покупка":"Шорт";
  const key=(rule,period=$("period").value,side=$("side").value,mode="base")=>
    [period,$("fee").value,rule,period==="all"||rule==="vcp"?side:"both",1,mode].join("/");
  let all=[],selected=null;
  function drawScale(x){
    const svg=$("scale"),w=svg.clientWidth,h=svg.clientHeight,span=x.high-x.low||1;
    const offset=Math.min(78,w*.23);
    const pos=v=>offset+(v-x.low)*(w-2*offset)/span;
    const mid=h/2;
    const label=(cost,name,y,col)=>'<path d="M'+pos(cost)+' '+mid+' V'+(y<mid?y+8:y-17)+'" stroke="'+col+'"/>'+
       '<circle cx="'+pos(cost)+'" cy="'+mid+'" r="5" fill="'+col+'" stroke="white"/>'+
       '<text x="'+pos(cost)+'" y="'+y+'" text-anchor="middle" style="font-weight:600;fill:'+col+'">'+name+" "+px(cost)+'</text>';
    let html='<path d="M'+offset+' '+mid+' H'+(w-offset)+'" stroke="#dfebeb" stroke-width="11" stroke-linecap="round"/>';
    html+='<path d="M'+pos(x.entry)+' '+mid+' H'+pos(x.best)+'" stroke="#afdacf" stroke-width="10"/>';
    html+='<path d="M'+pos(x.entry)+' '+mid+' H'+pos(x.exit)+'" stroke="'+(x.move>=0?"#006d60":"#b24039")+'" stroke-width="7"/>';
    svg.innerHTML=html+label(x.low,"Мин.",mid+33,"#486471")+label(x.high,"Макс.",mid+33,"#486471")+
      label(x.entry,"Вход",mid-45,"#153548")+label(x.exit,"Выход",mid-21,x.move>=0?"#006d60":"#b24039");
  }
  function card(i){
    selected=all[i]||null;
    $("card").hidden=!selected;
    document.querySelectorAll("#list tr").forEach((el,j)=>el.classList.toggle("active",i===j));
    if(!selected){$("name").textContent="Нет сделок по фильтру";return;}
    const x=selected;
    $("name").textContent=x.symbol+" · "+dir(x)+" · "+ru(x.start).slice(0,10);
    $("move").innerHTML=stat("Лучший ход",px(x.mfe)+" ₽")+stat("Взяли по цене",px(x.move)+" ₽")+
        stat("Разница",px(x.back)+" ₽")+stat("Доля движения",pct(x.capture));
    $("dates").textContent="Вход "+ru(x.start)+", выход "+ru(x.end)+". Лучшая цена "+px(x.best)+" ₽, "+ru(x.best_at)+
      ". Неблагоприятный ход "+px(x.mae)+" ₽. С граничными минутами верхняя оценка хода "+px(x.upper)+" ₽.";
    $("money").textContent="Количество "+fmt(x.quantity)+" акц. По цене "+rub(x.gross)+", комиссии "+rub(x.fees)+
      ", заём "+rub(x.borrow)+", права и компенсации "+rub(x.rights)+". Итог до обслуживания "+rub(x.net)+
      ". Выход — "+x.reason.toLowerCase()+(x.partial?", с частичной фиксацией.":".");
    const fixed=$("model").value==="add"&&$("period").value==="all"&&$("side").value==="both"&&data.fixedRows[$("fee").value+"/"+x.source];
    $("whatif").textContent=fixed?(fixed.early?"При том же входе и объёме перенос после 1R дал бы выход с "+
      ru(fixed.early)+" по "+px(fixed.after)+" ₽. Разница "+rub(fixed.delta)+".":fixed.armed?
      "Цена прошла 1R. Перенос стопа не ускорил бы выход.":"Для переноса стопа при 1R не было подтверждения до выхода."):"";
    drawScale(x);
  }
  function list(){
    const rule=$("model").value,ticker=$("ticker").value,how=$("sort").value;
    all=data.data[key(rule)].map(values=>Object.fromEntries(data.cols.map((k,i)=>[k,values[i]])))
        .filter(x=>(!ticker||x.symbol===ticker)&&(how!=="lost"||x.mfe>0&&x.move<=0)&&
            (how!=="stops"||x.reason==="Защита")&&(how!=="partial"||x.partial));
    if(how!=="time")all.sort((a,b)=>(b.peak_cash-b.gross)-(a.peak_cash-a.gross));
    $("list").innerHTML=all.map((x,i)=>"<tr>"+row(['<button data-i="'+i+'">'+x.symbol+" · "+ru(x.start).slice(0,10)+" · "+dir(x)+'</button>',
       px(x.entry),px(x.best),px(x.exit),px(x.mfe),px(x.move),pct(x.capture),rub(x.net)])+"</tr>").join("");
    $("trades").scrollTop=0;
    card(0);
  }
  function curve(){
    const svg=$("curve"),w=svg.clientWidth,h=svg.clientHeight;
    const a=data.curves[key("even")],b=data.curves[key("add")],low=Math.min(...a,...b),high=Math.max(...a,...b);
    const x=i=>64+i*(w-80)/(a.length-1),y=v=>15+(high-v)*(h-30)/(high-low||1);
    let html="";
    for(let i=0;i<4;i++){
      const v=low+(high-low)*i/3;
      html+='<path d="M63 '+y(v)+'H'+(w-16)+'" stroke="#e1e9eb"/><text x="56" y="'+(y(v)+4)+'" text-anchor="end">'+fmt(v,0)+'</text>';
    }
    const line=arr=>arr.map((v,i)=>(i?"L":"M")+x(i).toFixed(1)+" "+y(v).toFixed(1)).join(" ");
    svg.innerHTML=html+'<path d="'+line(b)+'" fill="none" stroke="#5d7885" stroke-width="2" stroke-dasharray="5 3"/>'+
        '<path d="'+line(a)+'" fill="none" stroke="#006d60" stroke-width="2.5"/>';
    const dates=data.timeline[$("period").value];
    const point=i=>$("periodName").textContent=ru(dates[i])+" · "+fmt(a[i],0)+" / "+fmt(b[i],0)+" ₽";
    svg.onpointermove=e=>point(Math.min(a.length-1,Math.max(0,Math.round((e.clientX-svg.getBoundingClientRect().left-64)*(a.length-1)/(w-80)))));
    svg.onpointerleave=()=>point(a.length-1);
    point(a.length-1);
  }
  function update(){
    const rule=$("model").value,wide=rule==="vcp";
    const period=$("period");
    if(wide&&period.value==="index")period.value="all";
    period.querySelector("option[value=index]").disabled=wide;
    $("side").disabled=!wide&&period.value!=="all";
    if($("side").disabled)$("side").value="both";
    const k=key(rule),a=wide?data.wide[k]:data.results[k],q=data.stats[k];
    $("stats").innerHTML=stat("Доходность",pct(a.net_pct))+stat("Макс. просадка",fmt(a.drawdown_pct)+"%")+
        stat("Удержали всего",pct(q.capture))+stat("Прибыльные по цене",pct(q.win_capture));
    $("readout").textContent="Закрыто "+q.n+". Суммарный лучший ход "+rub(q.peak)+", взято по цене "+rub(q.gross)+
        ". Из "+q.one_r+" позиций с ходом от 1R у "+q.gave_r+" выход по цене не лучше входа. Капитал "+rub(a.final)+
        ". Обслуживание "+rub(a.monthly)+". Открыто на конец периода "+(a.buys+a.opened-q.n)+".";
    const tickers=[...new Set(data.data[k].map(x=>x[data.cols.indexOf("symbol")]))].sort();
    $("ticker").replaceChildren(new Option("Все бумаги",""),...tickers.map(t=>new Option(t,t)));
    $("sort").value="back";
    $("scope").textContent=(wide?"У дополнительных бумаг внутри позиции использованы и полные десятиминутные интервалы. Время экстремума соответствует началу интервала. ":"")+
      "В расчёте только основной торговый период. Экстремумы минут входа и выхода не учитываются, сами цены исполнения включены.";
    $("rules").innerHTML=data.labels.map(([r,title])=>{
      const b=data.results[key(r)],s=data.stats[key(r)];
      return '<tr class="'+(r===rule?"active":"")+'">'+row(['<button data-rule="'+r+'">'+title+"</button>",pct(b.net_pct),
        fmt(b.drawdown_pct)+"%",fmt(b.delta),s.n,pct(s.capture),s.stops])+"</tr>";
    }).join("");
    const f=data.fixed[$("fee").value],omit=data.results[key("even","all","both","no-ROSN")];
    $("effect").innerHTML="За весь период на обеих сторонах из "+f.count+" исходных сделок "+f.early+
       " закрылись раньше. Лучше — "+f.better+", хуже — "+f.worse+". Разница <strong>"+rub(f.delta)+"</strong>.";
    $("sensitivity").innerHTML="Без ROSN перенос при 1R изменил итог на <strong>"+fmt(omit.delta)+" п. п.</strong> за весь период. Общий критерий устойчивости не выполнен.";
    const p=period.value==="index"?"all":period.value;
    $("wideRows").innerHTML=[["both","Общий счёт"],["long","Только покупки"],["short","Только шорты"]].map(([d,title])=>{
      const k=key("vcp",p,d),v=data.wide[k];
      return "<tr>"+row(['<button data-side="'+d+'">'+title+"</button>",pct(v.net_pct),fmt(v.drawdown_pct)+"%",
        v.buys,v.opened,pct(data.stats[k].capture)])+"</tr>";
    }).join("");
    $("coverage").textContent="Период для тридцатки — "+(p==="all"?"вся история":period.selectedOptions[0].text)+
      ". 839 сигналов, из них 688 прошли проверку срока, отсечек и данных открытия за весь период. Изменения цены при дроблениях проверены отдельно.";
    curve();list();
  }
  $("list").onclick=e=>{
    const b=e.target.closest("button");
    if(b){card(Number(b.dataset.i));$("trade").scrollIntoView();}
  };
  $("rules").onclick=e=>{
    const b=e.target.closest("button");
    if(b){$("model").value=b.dataset.rule;update();$("accounts").scrollIntoView();}
  };
  $("wideRows").onclick=e=>{
    const b=e.target.closest("button");if(!b)return;
    $("model").value="vcp";$("side").value=b.dataset.side;update();$("accounts").scrollIntoView();
  };
  function forward(r){
    $("live").textContent=r.enabled?"По состоянию на "+(r.latest?ru(r.latest):"первый запуск")+" своевременных дней — "+
        r.timely+", решений по бумагам — "+r.decisions+", сигналов — "+r.items.length+", оценено — "+r.completed+
        ", дней с опозданием — "+r.late+".":"Локальный сбор пока не включён.";
    if(r.enabled)$("new").textContent=r.items.slice(-5).map(x=>ru(x.day)+" · "+x.symbol+" · "+x.method+" · "+
        dir(x)+" · "+(x.state==="done"?pct(x.movement):x.state==="gap"?"разрыв данных":"ожидаем")).join(" / ");
  }
  ["model","fee","period","side"].forEach(id=>$(id).addEventListener("change",update));
  ["ticker","sort"].forEach(id=>$(id).addEventListener("change",list));
  addEventListener("resize",()=>{curve();if(selected)drawScale(selected);});
  const query=new URLSearchParams(location.search);
  if(data.labels.some(([id])=>id===query.get("rule")))$("model").value=query.get("rule");
  update();
  const at=all.findIndex(x=>x.source===query.get("trade"));
  if(at>=0){
    card(at);
    $("trades").scrollTop=Math.max(0,$("list").rows[at].offsetTop-75);
  }
  if(location.protocol==="file:")forward(data.forward);
  else fetch("/exits/forward",{cache:"no-store"}).then(r=>{if(!r.ok)throw Error();return r.json();})
    .then(forward).catch(()=>$("live").textContent="Не удалось подтвердить журнал наблюдений.");
})();
