(() => {
  "use strict";
  const $=id=>document.getElementById(id);
  const lab=JSON.parse($("data").textContent), labels=new Map(lab.labels);
  const view=(v,d=2)=>v.toLocaleString("ru-RU",{minimumFractionDigits:d,maximumFractionDigits:d});
  const money=v=>view(v,0)+" ₽", sign=v=>(v>0?"+":"")+view(v), pct=v=>sign(v)+"%";
  const ru=d=>d.split("-").reverse().join(".");
  const key=(model,side=$("side").value)=>[$("period").value,$("fee").value,model,side,1,"base"].join("/");
  const selected=()=>lab.results[key($("variant").value)];
  const stat=(text,v)=>"<span>"+text+"<b>"+v+"</b></span>";
  const cells=values=>values.map(x=>"<td>"+x+"</td>").join("");
  const count=r=>r.buys+r.opened;
  function chart(){
    const r=selected(), svg=$("curve"), a=lab.curves[r.key], b=lab.curves[r.reference];
    const dates=lab.timeline[r.period],w=Math.max(260,svg.clientWidth),h=svg.clientHeight;
    const left=w<430?58:70,end=w-6;
    const low=Math.floor(Math.min(...a,...b)/5000)*5000;
    const high=Math.max(low+5000,Math.ceil(Math.max(...a,...b)/5000)*5000);
    const x=i=>left+i*(end-left)/(dates.length-1), y=v=>15+(high-v)*(h-48)/(high-low);
    let content="";
    for(let j=0;j<=4;j++){
      const v=low+(high-low)*j/4;
      content+='<path d="M'+left+' '+y(v)+'H'+end+'" stroke="#dce6e9"/><text x="'+(left-7)+'" y="'+(y(v)+4)+'" text-anchor="end">'+view(v,0)+'</text>';
    }
    const ticks=w<510?2:5;
    for(let n=0;n<=ticks;n++){
      const i=Math.round((dates.length-1)*n/ticks),label=n?dates[i]:lab.dates[r.period][0];
      content+='<text x="'+x(i)+'" y="'+(h-7)+'" text-anchor="'+(n===0?"start":n===ticks?"end":"middle")+'">'+ru(label).slice(3)+'</text>';
    }
    const line=arr=>arr.map((v,i)=>(i?"L":"M")+x(i).toFixed(1)+" "+y(v).toFixed(1)).join(" ");
    svg.innerHTML=content+'<path fill="none" stroke-dasharray="5 4" stroke="#607591" stroke-width="2" d="'+line(b)+'"/>'+
      '<path fill="none" stroke="#006d60" stroke-width="2.4" d="'+line(a)+'"/><g id="cursor"></g>';
    function point(i){
      $("read").textContent=ru(dates[i])+" · "+money(a[i])+" / "+money(b[i]);
      $("cursor").innerHTML='<path d="M'+x(i)+' 15V'+(h-32)+'" stroke="#7fa1a7"/><circle cx="'+x(i)+'" cy="'+y(a[i])+'" r="4" fill="#006d60"/>';
    }
    svg.onpointermove=e=>point(Math.max(0,Math.min(a.length-1,Math.round((a.length-1)*(e.clientX-svg.getBoundingClientRect().left-left)/(end-left)))));
    svg.onpointerleave=()=>point(a.length-1);
    point(a.length-1);
  }
  function update(){
    const only=$("period").value!=="all";
    $("side").disabled=only;
    if(only)$("side").value="both";
    const r=selected(),b=lab.results[r.reference],trades=count(r);
    $("metrics").innerHTML=stat("За период",trades?pct(r.net_pct):"Нет входов")+stat("К контролю",trades?sign(r.delta)+" п. п.":"—")+
      stat("Макс. просадка",view(r.drawdown_pct)+"%")+stat("Из 100 000 ₽",money(r.final));
    $("line").textContent="━ "+labels.get(r.model);
    $("baseline").textContent="┄ "+labels.get(b.model);
    $("comparison").textContent=trades?"Покупки — "+r.buys+", шорты — "+r.opened+". Сопоставимый контроль дал "+pct(b.net_pct)+
      ". Изменение просадки "+sign(r.dd_delta)+" п. п. Интервал 95% для разницы средних дневных изменений в годовом выражении от "+
      sign(r.ci_low)+" до "+sign(r.ci_high)+" п. п.":"На этих датах нет исполненных входов. Оценить правило по таким данным нельзя.";
    $("costs").textContent="Комиссии "+money(r.fees)+", обслуживание "+money(r.monthly)+", заём "+money(r.borrow)+
      ", компенсации "+money(r.compensation)+", дивидендные права "+money(r.income)+".";
    $("rules").innerHTML=lab.labels.map(([model,name])=>{
      const q=lab.results[key(model)];
      return '<tr class="'+(r.model===model?"active":"")+'"><td><button data-id="'+model+'" aria-pressed="'+(r.model===model)+'">'+name+'</button></td>'+
        cells([count(q)?pct(q.net_pct):"—",count(q)?sign(q.delta):"—",view(q.drawdown_pct)+"%",q.buys,q.opened,money(q.monthly)])+"</tr>";
    }).join("");
    const t=lab.results[key("chain")],e=lab.extra[key("basket")];
    $("timing").textContent="Утренних резервов — "+t.reserved+". Из них с подтверждением — "+t.ready+
      ", с исполнением — "+t.filled+". Результат цепочки "+pct(t.net_pct)+", дневного PA "+pct(lab.results[t.reference].net_pct)+".";
    $("extra").textContent=e?"Доходность "+pct(e.net_pct)+", изменение "+sign(e.delta)+" п. п. Просадка "+
      view(e.drawdown_pct)+"%, изменение "+sign(e.dd_delta)+" п. п.":"Дополнение содержит только покупки VCP. Для проверки выберите покупки или обе стороны.";
    chart();
  }
  const available=Object.keys(lab.matrix).sort();
  const input=$("date");
  input.min=available[0];input.max=input.value=available.at(-1);
  function ranks(){
    const day=available.findLast(x=>x<=input.value);
    if(!day||input.value>input.max){
      $("ranking").replaceChildren();$("asof").textContent="Выберите дату с "+ru(input.min)+" по "+ru(input.max)+".";return;
    }
    const names=lab.matrix[day];
    $("asof").textContent="Срез на "+ru(day)+". Состав IMOEX на "+ru(lab.months[day.slice(0,7)].date)+". В рейтинге "+names.length+" из 30 бумаг.";
    $("ranking").innerHTML=names.map(([n,s,score,group,mode,close])=>'<tr class="'+(group>0?"good":group<0?"bad":"")+'">'+
      cells([n,s,view(close,close<1?5:2),sign(score),group===1?"Лидер":group===-1?"Отстаёт":"Середина",mode===1?"Вверх":mode===-1?"Вниз":"—"])+"</tr>").join("");
  }
  function study(){
    const entries=lab.stats.filter(r=>r.period===$("year").value);
    const result=x=>[x.complete+" / "+x.n,x.mean===null?"—":pct(x.mean)];
    $("observations").innerHTML=entries.filter(x=>x.side===1).map(q=>"<tr>"+cells([labels.get(q.model),...result(q),...result(entries.find(t=>t.model===q.model&&t.side===-1))])+"</tr>").join("");
  }
  $("spread").textContent="В среднем за пять сессий лидеры опередили отстающих на "+view(lab.spread.mean,3)+
    " п. п. за весь доступный период. Положительная разница в "+lab.spread.positives+" из "+lab.spread.n+" сопоставимых дат. Сравниваются движения цен без затрат.";
  $("rules").addEventListener("click",e=>{
    const button=e.target.closest("button");if(!button)return;
    $("variant").value=button.dataset.id;update();$("variant").focus({preventScroll:true});$("balance").scrollIntoView();
  });
  for(const k of ["variant","fee","period","side"])$(k).addEventListener("change",update);
  input.addEventListener("change",ranks);$("year").addEventListener("change",study);
  window.addEventListener("resize",chart);
  update();ranks();study();
})();
