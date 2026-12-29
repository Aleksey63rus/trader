(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const report = JSON.parse(el("data").textContent);
  const num = (x, digits = 2) => x.toLocaleString("ru-RU", {maximumFractionDigits:digits,minimumFractionDigits:digits});
  const signed = x => (x > 0 ? "+" : "") + num(x);
  const pct = x => signed(x) + "%";
  const money = x => num(x, 0) + " ₽";
  const inputs = ["model","period","fee","side"].map(el);
  const key = m => [el("period").value,el("fee").value,m,el("side").value,"base"].join("/");
  const selected = m => report.results[key(m)];
  const metric = (label,value) => "<div>"+label+"<strong>"+value+"</strong></div>";

  function draw() {
    const svg = el("curve");
    const w = Math.max(270,svg.clientWidth), h = svg.clientHeight;
    const dates = report.timeline[el("period").value];
    const a = report.curves[key(el("model").value)], b = report.curves[key("base")];
    const left = w < 530 ? 57 : 72, right = w-9;
    const top = Math.ceil(Math.max(...a,...b)/5000)*5000;
    const low = Math.floor(Math.min(...a,...b)/5000)*5000;
    const x = i => left+(right-left)*i/(dates.length-1);
    const y = n => 16+(h-48)*(top-n)/(top-low || 1);
    let html = "";
    for(let i=0;i<=4;i++){
      const v = top-(top-low)*i/4;
      html += '<path d="M'+left+' '+y(v)+' H'+right+'" stroke="#dce5e6"/>';
      html += '<text x="'+(left-7)+'" y="'+(y(v)+4)+'" text-anchor="end">'+num(v,0)+'</text>';
    }
    const ticks = w<520?2:5;
    for(let j=0;j<=ticks;j++){
      const i = Math.round(j*(dates.length-1)/ticks);
      const anchor = j===0?"start":j===ticks?"end":"middle";
      const parts = (i===0 ? report.dates[el("period").value][0] : dates[i]).split("-");
      html += '<text text-anchor="'+anchor+'" x="'+x(i)+'" y="'+(h-7)+'">'+parts[1]+'.'+parts[0]+'</text>';
    }
    const path = arr => arr.map((v,i)=>(i===0?"M":"L")+x(i).toFixed(1)+" "+y(v).toFixed(1)).join(" ");
    svg.innerHTML = html+'<path fill="none" stroke="#62769c" stroke-width="2" stroke-dasharray="5 3" d="'+path(b)+'"/>'+
      '<path fill="none" stroke="#006e61" stroke-width="2.4" d="'+path(a)+'"/>';
  }

  function update() {
    const single = el("period").value!=="all";
    if(single) el("side").value = "both/1";
    el("side").disabled = single;
    const m = el("model").value, r = selected(m);
    el("label").textContent = "━ "+el("model").selectedOptions[0].text;
    el("stats").innerHTML = metric("Доходность за период",pct(r.net_pct))+
      metric("К контролю",signed(r.delta)+" п. п.")+
      metric("Макс. просадка",num(r.drawdown_pct)+"%")+metric("Итог",money(r.final));
    el("list").innerHTML = report.labels.map(([code,label])=>{
      const row = selected(code);
      const values = [pct(row.net_pct),signed(row.delta),pct(row.cagr),num(row.drawdown_pct)+"%",row.buys,row.opened,row.early];
      return '<tr class="'+(code===m?"active":"")+'"><td><button data-id="'+code+'" aria-pressed="'+(code===m)+'">'+label+'</button></td>'+
        values.map(v=>"<td>"+v+"</td>").join("")+"</tr>";
    }).join("");
    el("detail").textContent = "Вклад покупок "+money(r.long_net)+", шортов "+money(r.short_net)+
      ". Обслуживание счёта отдельно "+money(r.monthly)+". Максимальная доля шортов "+num(100*r.actual_peak)+
      "%. Число досрочных выходов по PA — "+r.early+".";
    const hold = report.hold.find(h=>h.tariff===r.tariff && h.period===r.period);
    el("hold").textContent = "Удержание семи акций за этот период дало "+pct(hold.net_pct)+
      " при просадке "+num(hold.drawdown_pct)+"%. Денежный остаток после покупки — "+money(hold.cash)+".";
    const am = report.supplement[[r.period,r.tariff,"8H","both",1,"morning"].join("/")];
    el("overnight").textContent = "Совместный счёт 1× · "+el("fee").selectedOptions[0].text+" · "+
      el("period").selectedOptions[0].text+". Доходность "+pct(am.net_pct)+", изменение к контролю "+
      signed(am.delta)+" п. п., просадка "+num(am.drawdown_pct)+"%. Досрочных выходов — "+am.early+
      ". При отдельном старте до 2022 года эффект был отрицательным на обоих тарифах.";
    el("cost").textContent = "В результат уже включены комиссии "+money(r.fees)+", заём "+money(r.borrow)+
      " и компенсация дивидендов "+money(r.compensation)+". Если дополнительно списать 0,2% оборота при тех же исполнениях, останется "+
      pct(r.net_20bp)+" за период. Интервал 95% для разницы средних дневных изменений в пересчёте на год от "+
      signed(r.ci_low)+" до "+signed(r.ci_high)+" п. п.";
    draw();
  }
  inputs.forEach(s=>s.addEventListener("change",update));
  el("list").addEventListener("click",event=>{
    const button = event.target.closest("button");
    if(!button) return;
    el("model").value = button.dataset.id;
    update();
    el("model").focus({preventScroll:true});
    el("model").scrollIntoView({block:"start"});
  });
  window.addEventListener("resize",draw);
  update();
})();
