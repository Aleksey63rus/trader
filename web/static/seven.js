(() => {
  'use strict';
  const $=id=>document.getElementById(id), data=JSON.parse($('seven').textContent);
  const rules={hold:'Удержание',momentum:'Инерция',average:'Средние',channel:'Канал',cash:'Деньги'};
  const colors={hold:'#254169',momentum:'#ba4e24',average:'#007668',channel:'#7753a8'};
  const lines=Object.keys(colors), active=lines.slice(1);
  const modes={base:'Базовый',cost:'Двойные расходы',late:'Вход в 10:15',strict:'Лимит 1%',price:'Без выплат',short:'Меньшие окна',long:'Большие окна'};
  const ranges={A:'2017–2021',B:'2023–2026'};
  let period='B', chart={}, current='portfolio';
  const txt=(id,str)=>{$(id).textContent=str;};
  function el(tag,value,cls) {
    const t=document.createElement(tag);
    if (cls) t.className=cls;
    t.textContent=value;
    return t;
  }
  const fmt=(v,n=0,sign=false)=>v==null?'—':Number(v).toLocaleString('ru-RU',{
    minimumFractionDigits:n,maximumFractionDigits:n,signDisplay:sign?'exceptZero':'auto'
  });
  const pct=(v,n=2)=>v==null?'—':fmt(v,n)+'%';
  const money=v=>fmt(v,2)+' ₽';
  const day=s=>s.split('-').reverse().join('.');
  const gain=v=>el('b',fmt(v,2,true)+'%',v>0?'good':v<0?'bad':'');
  const row=(p,model,mode='base',group='all')=>data.results[[p,group,mode,model].join('/')];
  function table(id,rows) {
    const body=$(id).tBodies[0];
    body.replaceChildren();
    for (const values of rows) {
      const tr=body.insertRow();
      tr.className=values.style||'';
      for (const value of values) {
        const cell=tr.insertCell();
        if (value instanceof Node) cell.append(value);
        else cell.textContent=value??'—';
      }
    }
  }
  function label(name) {
    const box=el('span','');
    const dot=el('i','','key');
    dot.style.background=colors[name];
    box.append(dot,rules[name]);
    return box;
  }
  function draw() {
    if(current!=='portfolio')return;
    const canvas=$('equity'),w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w)return;
    const c=canvas.getContext('2d'),ratio=Math.min(devicePixelRatio||1,2);
    canvas.width=w*ratio;canvas.height=h*ratio;c.scale(ratio,ratio);
    const max=chart.hold.length-1, at=Number($('cursor').value);
    const prices=Object.values(chart).flat().map(q=>+q.equity);
    const lo=Math.floor(Math.min(...prices)/10000)*10000,hi=Math.ceil(Math.max(...prices)/10000)*10000;
    const X=i=>45+(w-62)*i/max,Y=v=>12+(h-44)*(hi-v)/(hi-lo);
    c.font='12px Segoe UI, sans-serif';c.textBaseline='middle';
    for (let z=lo;z<=hi;z+=Math.ceil((hi-lo)/50000)*10000){
      c.fillStyle='#4c6274';c.fillText(fmt(z/1000)+' т.',2,Y(z));
      c.strokeStyle='#d8e2e8';c.beginPath();c.moveTo(43,Y(z));c.lineTo(w-12,Y(z));c.stroke();
    }
    c.setLineDash([4,3]);c.strokeStyle='#8d9ba9';c.beginPath();c.moveTo(43,Y(100000));c.lineTo(w-12,Y(100000));c.stroke();c.setLineDash([]);
    let lastYear='';
    for (let i=0;i<=max;i++) {
      const y=chart.hold[i].day.slice(0,4);
      if(y!==lastYear){c.fillText(y,X(i),h-11);lastYear=y;}
    }
    c.strokeStyle='#738696';c.beginPath();c.moveTo(X(at),6);c.lineTo(X(at),h-27);c.stroke();
    $('values').replaceChildren(el('strong',day(chart.hold[at].day)));
    for(const id of lines){
      c.beginPath();c.lineWidth=1.8;c.strokeStyle=colors[id];
      chart[id].forEach((q,i)=>i?c.lineTo(X(i),Y(q.equity)):c.moveTo(X(i),Y(q.equity)));
      c.stroke();
      const value=chart[id][at].equity;
      c.beginPath();c.arc(X(at),Y(value),3.6,0,2*Math.PI);c.fillStyle=colors[id];c.fill();
      const box=label(id);box.append(' ',el('b',money(value)));$('values').append(box);
    }
  }
  $('equity').addEventListener('pointermove',e=>{
    const rect=e.currentTarget.getBoundingClientRect();
    $('cursor').value=Math.round((e.clientX-rect.left-45)/(rect.width-62)*Number($('cursor').max));draw();
  });
  $('cursor').oninput=draw;
  window.addEventListener('resize',draw);
  function portfolio() {
    document.querySelectorAll('[data-period]').forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.period===period)));
    const base=id=>row(period,id);
    const h=base('hold'),b=base('average');
    txt('span',day(h.first)+' — '+day(h.last)+' · '+fmt(h.days)+' дат оценки');
    txt('takeaway','Удержание дало '+pct(h.net_pct)+', средние — '+pct(b.net_pct)+'. У всех трёх стратегий ниже доходность и просадка. Сравнение на уже изученных датах.');
    for(const id of lines) chart[id]=data.curves[period+'/all/base/'+id];
    $('cursor').max=chart.hold.length-1;$('cursor').value=$('cursor').max;
    draw();
    table('core',[...lines,'cash'].map(id=>{
      const x=base(id);
      return [id==='cash'?rules.cash:label(id),fmt(x.final,2),gain(x.net_pct),pct(x.drawdown_pct),
              fmt(x.income,2),fmt(x.fees+x.friction,2),x.buys,pct(x.exposure_pct,1),x.paused];
    }));
    const problem=active.find(s=>base(s).beyond);
    txt('risk','На каждом открытии М4 запрещает покупки при просадке от 10%. Если бумаг больше нет, денежный счёт со ставкой 0% уже не может восстановиться сам. '+
      (problem?'По правилу «'+rules[problem]+'» есть исполнение сверх 10% объёма минуты. Подробности на вкладке «Ликвидность».':''));
    table('stalled',active.map(s=>{
      const x=base(s);
      return [rules[s],x.cash_pause?day(x.cash_pause):'Нет',x.idle,x.open,x.pending];
    }));
    table('income',lines.map(id=>{
      const x=base(id),no=row(period,id,'price');
      return [rules[id],gain(no.net_pct),gain(x.net_pct),fmt(x.net_pct-no.net_pct,2,true),x.rights,fmt(x.cash,2)];
    }));
    table('riskTable',active.map(id=>{
      const x=base(id);
      return [rules[id],fmt(x.paired.annual_difference,2,true),fmt(x.paired.lower,2,true),fmt(x.sharpe,2),
        pct(x.volatility_pct),x.missed,x.sparse+' / '+x.held_days];
    }));
  }
  function annotated(x,metric) {
    const n=metric==='net_pct'?gain(x[metric]):el('span',metric==='drawdown_pct'?pct(x[metric]):fmt(x[metric],metric==='buys'?0:2));
    if(x.beyond)n.append(' †');
    if(x.blocked && x.key==='hold')n.append(' ‡');
    return n;
  }
  function annual() {
    const key=$('metric').value, group=$('stock').value;
    table('years',Object.keys(data.periods).filter(p=>p.length===4).sort().map(y=>
      [y,...[...lines,'cash'].map(id=>annotated({...row(y,id,'base',group),key:id},key))]));
  }
  function stress() {
    const p=$('window').value, s=$('model').value;
    const variants=[...Object.entries(modes).map(([key,name])=>[key,'all',name]),
      ...data.symbols.map(x=>['base','no-'+x,'Без '+x])];
    const rows=variants.map(([m,g,name])=>{
      const x=row(p,s,m,g),h=row(p,'hold',['long','short'].includes(m)?'base':m,g);
      const cells=[name+(x.over_volume?' ×':''),annotated(x,'net_pct'),annotated({...h,key:'hold'},'net_pct'),
          fmt(x.delta,2,true),pct(x.drawdown_pct),x.closed,x.beyond];
      cells.style=x.over_volume?'failed':m==='base'&&g==='all'?'selected':'';
      return cells;
    });
    table('stress',rows);
    const times=data.symbols.filter(name=>row(p,s,'base','no-'+name).delta>0).length;
    txt('stressNote','При исключении одной бумаги стратегия обошла удержание в '+times+' из 7 случаев. † Сверх 10% объёма минуты. ‡ Базовый портфель купил только часть выбранных бумаг.');
  }
  function volume() {
    const x=data.liquidity[$('sample').value][$('ticker').value];
    txt('coverage','Проверено наблюдений — '+fmt(x.days)+'. Общих для трёх методов — '+fmt(x.shared)+'. Без цены на открытии — '+fmt(x.metrics.low.missing)+'.');
    table('methods',Object.entries({low:'Второе из 20',early:'Объём 09:49',median:'Медиана 20'}).map(([k,title])=>{
      const a=x.metrics[k];return [title,fmt(a.available),pct(a.coverage),fmt(a.exceeded),pct(a.rate),pct(x.matched[k].rate)];
    }));
    table('gates',data.symbols.map(s=>{
      const a=data.liquidity.A[s],b=data.liquidity.B[s],ok=a.passes&&b.passes;
      return [s,pct(a.metrics.low.coverage),pct(a.metrics.low.rate,3),pct(b.metrics.low.coverage),pct(b.metrics.low.rate,3),el('b',ok?'Да':'Нет',ok?'good':'bad')];
    }));
    txt('exceptionNote','Из '+fmt(data.fills)+' исполнений '+data.exceptions.length+' превысили 10% объёма минуты. Это затронуло '+data.flagged+' расчёта. В двух случаях заявленное количество оказалось больше всего объёма минуты. Оба варианта исключены из выводов.');
    table('flags',data.exceptions.filter(e=>$('allExceptions').checked||e.quantity>e.actual_volume).map(e=>{
      const [p,g,m,s]=e.run.split('/');
      const cells=[(ranges[p]||p)+' · '+(g==='all'?'семь':g.replace('no-','без '))+' · '+rules[s]+' · '+modes[m],
        day(e.day)+' '+e.time,e.symbol,fmt(e.quantity),fmt(e.actual_volume),pct(e.quantity*100/e.actual_volume,1)];
      if(e.quantity>e.actual_volume)cells.style='failed';return cells;
    }));
  }
  function source(url) {
    if(!url)return 'Реконструкция';
    const link=el('a','Мосбиржа');link.href=url;link.target='_blank';link.rel='noopener noreferrer';return link;
  }
  function registry() {
    const s=$('issuer').value;
    table('terms',data.conditions.filter(x=>x.symbol===s).map(x=>[day(x.effective),x.lot,x.tick.replace('.',','),source(x.lot_reference),source(x.tick_reference)]));
    const events=data.dividends.filter(x=>x.symbol===s).reverse();
    txt('divTitle','Календарь выплат · '+s+' · '+events.length+' записей');
    const evidence={issuer:'Реестр и первоисточник',two:'Два календаря',declared:'Сверен размер',single:'Один календарь'};
    table('calendar',events.map(x=>[day(x.record),day(x.last),day(x.ex),x.amount.replace('.',','),evidence[x.evidence],ranges[x.period]||'Вне расчёта']));
  }
  const tabs=Array.from(document.querySelectorAll('[data-view]'));
  function show() {
    current=(tabs.find(t=>'#'+t.dataset.view===location.hash)||tabs[0]).dataset.view;
    for (const t of tabs){
      const on=t.dataset.view===current;t.setAttribute('aria-pressed',String(on));$(t.dataset.view).hidden=!on;
    }
    $('periodControl').hidden=current!=='portfolio';draw();
  }
  for (const t of tabs) t.onclick=()=>{history.replaceState(null,'','#'+t.dataset.view);show();};
  document.querySelectorAll('[data-period]').forEach(b=>b.onclick=()=>{period=b.dataset.period;portfolio();});
  for (const [handler,ids] of [[annual,['stock','metric']],[stress,['window','model']],[volume,['ticker','sample','allExceptions']],[registry,['issuer']]]) {
    ids.forEach(id=>$(id).onchange=handler);handler();
  }
  window.addEventListener('hashchange',show);
  portfolio();show();
})();
