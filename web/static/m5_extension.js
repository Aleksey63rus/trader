(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const data = JSON.parse($('data').textContent);
  const history = data.history;
  const names = {channel:'Канал', momentum:'Инерция', average:'Средние'};
  const hours = [24,48,72];
  const fmt = (x,d=0,sign=false) => x == null ? '—' : Number(x).toLocaleString('ru-RU',{
    minimumFractionDigits:d, maximumFractionDigits:d, signDisplay:sign?'exceptZero':'auto'
  });
  const pct = x => fmt(x,3,true)+'%';
  const date = d => d && d.split('-').reverse().join('.');
  const sum = xs => xs.reduce((a,b)=>a+b,0);
  const text = (el, value) => { el.textContent = value; return el; };
  function node(tag, label, cls) {
    const el = document.createElement(tag);
    if (cls) el.className=cls;
    return text(el, label);
  }
  function table(id, rows) {
    const body = $(id).tBodies[0];
    body.replaceChildren();
    for (const cells of rows) {
      const tr = body.insertRow();
      for (const value of cells) {
        const cell = tr.insertCell();
        if (value instanceof Node) cell.append(value);
        else text(cell, value ?? '—');
      }
      if (cells.active) tr.className='active';
    }
  }
  function gain(value, suffix='%', digits=3) {
    return node('b',fmt(value,digits,true)+suffix, value>0?'good':value<0?'bad':'');
  }
  function bar(x, max) {
    const box = node('span','','plot');
    const fill = node('i','',x<0?'loss':'');
    const w = Math.abs(x)/max*50;
    fill.style.width = w+'%';
    fill.style.left = (x<0 ? 50-w : 50)+'%';
    box.append(fill);
    box.setAttribute('aria-hidden','true');
    return box;
  }
  const get = (rule,h) => data.results[$('universe').value+'/'+rule+'/'+$('cost').value+'-'+h+'h'];
  function trials() {
    const rule = $('rule').value;
    const entries = Object.keys(names).flatMap(n=>hours.map(h=>get(n,h)));
    const max = Math.max(1,...entries.map(r=>Math.abs(r.metrics.net_pct)));
    text($('benchmark'),'Удержание '+pct(entries[0].hold)+'  ·  Деньги 0%');
    const equal = Object.keys(names).every(n=>get(n,48).delta===0 && get(n,48).metrics.buys===get(n,24).metrics.buys);
    const extra = sum(entries.filter(r=>r.hours===72).map(r=>r.metrics.buys-get(r.rule,24).metrics.buys));
    text($('conclusion'),(equal?'При 48 часах число покупок и доходность не изменились. ':'')+
      'Дополнительных покупок при 72 часах по трём правилам — '+extra+'. Оснований менять рабочие 24 часа пока нет.');
    table('terms',entries.map(r=>{
      const m=r.metrics;
      const cells=[names[r.rule],r.hours+' ч',m.buys,m.expired,gain(m.net_pct),bar(m.net_pct,max),
        r.hours===24?'база':gain(r.delta,''),fmt(m.drawdown_pct,3)+'%',fmt(m.fees+m.friction,2)];
      cells.active = r.rule===rule;
      return cells;
    }));
    const long = get(rule,72);
    const from24 = get(rule,24).metrics;
    text($('explain'),names[rule]+' · при переходе с 24 на 72 часа доходность изменилась на '+
      fmt(long.delta,3,true)+' п. п., просадка — на '+fmt(long.metrics.drawdown_pct-from24.drawdown_pct,3,true)+' п. п.');
    const rows = long.moves.filter(m=>m.kind==='buy').map(buy=>{
      const signal = buy.source.split('/')[1];
      const exits = long.moves.filter(e=>e.kind==='sell' && e.entry_source===buy.source);
      const total = sum(exits.map(e=>Number(e.pnl)));
      const age = (Date.parse(buy.day)-Date.parse(signal))/3600000-24+10;
      const outcomes = hours.map(h=>{
        const m=get(rule,h).moves.find(e=>e.source===buy.source && ['buy','expired','blocked'].includes(e.kind));
        return m?{buy:'вход',expired:'истёк',blocked:'отказ'}[m.kind]:'—';
      });
      return [date(signal),buy.symbol,date(buy.day),fmt(age)+' ч',date(exits.at(-1)?.day),
        exits.length?gain(total,'',2):'открыто',...outcomes];
    });
    table('moves',rows.length?rows:[['Покупок по этому правилу не было']]);
    table('intervals',hours.map(h=>{
      const r=get(rule,h);
      return [h+' ч',pct(r.metrics.first_period),pct(r.metrics.second_period),
        fmt(r.vs_control?.annual_difference,3,true),fmt(r.vs_control?.lower,3,true),
        fmt(r.vs_hold.annual_difference,3,true),fmt(r.vs_hold.lower,3,true)];
    }));
  }
  function stocks(symbol) {
    const types = {lot:'Лот, шт.',records:'Реестр, ₽ на акцию',declarations:'Объявление, ₽ на акцию',
      suspension:'Приостановка',resume:'Возобновление',morning_closed:'Нет утренней сессии',
      weekend_closed:'Нет сессии выходного дня'};
    const symbols = Array.from($('instrument').options).slice(1).map(o=>o.value);
    table('assets',symbols.map(s=>{
      const d=history.symbols[s], a=d.stats;
      const btn=node('button',s,'ticker');
      btn.setAttribute('aria-pressed',String(symbol===s));
      btn.onclick=()=>{ stocks(s); $('assets').querySelector('[aria-pressed="true"]').focus({preventScroll:true}); };
      const cells=[btn,['SBER','GAZP'].includes(s)?'Пилот':'Кандидат',fmt(a.daily),a.replaced,
        d.card.LOTSIZE,fmt(d.card.MINSTEP,2),fmt(d.median/1e6,1),fmt(a.pre),fmt(a.opens)];
      cells.active=symbol===s;
      return cells;
    }));
    const info=history.symbols[symbol];
    text($('assetName'),symbol+' · '+info.card.SHORTNAME);
    text($('card'),info.card.ISIN+' · '+date(info.first)+' — '+date(info.last)+
      ' · '+fmt(info.stats.pass_days)+' из '+fmt(info.stats.main)+' дней с доступным открытием. Нажмите код другой бумаги для сравнения.');
    table('annual',Object.entries(info.annual).reverse().map(([year,a])=>
      [year,a.daily,a.main,a.weekend,a.pre,a.opens,a.pass_days,a.full,a.jumps]));
    text($('eventTitle'),'Корпоративные события и условия торгов · '+info.events.length);
    table('events',info.events.slice().reverse().map(r=>{
      const link=node('a','Первоисточник');
      link.href=r.source;
      link.target='_blank';
      link.rel='noopener noreferrer';
      return [date(r.date),types[r.type],fmt(r.value,r.type==='lot'?0:2),link];
    }));
  }
  function periods() {
    const p=history.segments;
    const totals=[['Дневные свечи',history.total.daily],['Общие торговые дни',sum(p.map(x=>x.common))],
      ['Открытие у всех',sum(p.map(x=>x.ready))],['Также все минуты',sum(p.map(x=>x.full))]];
    for (const [label,value] of totals) {
      const el=node('div','','stat');
      el.append(node('span',label),node('b',fmt(value)));
      $('totals').append(el);
    }
    table('periods',p.map(r=>{
      const cell=node('span',fmt(r.ready));
      const outer=node('span','','fill'), inner=node('i','');
      inner.style.width=(100*r.ready/r.common)+'%';
      outer.append(inner);
      cell.append(outer);
      return [date(r.start)+' — '+date(r.end),fmt(r.common),cell,fmt(r.full)];
    }));
  }
  function availability() {
    const chosen=$('instrument').value, model=$('screenRule').value;
    table('availability',hours.map(h=>{
      const results={};
      for (const [symbol,d] of Object.entries(history.symbols)) {
        if (chosen!=='all' && chosen!==symbol) continue;
        for (const [name,states] of Object.entries(d.by_rule)) {
          if (model!=='all' && model!==name) continue;
          for (const [k,v] of Object.entries(states[h])) results[k]=(results[k]||0)+v;
        }
      }
      const count=(...reasons)=>sum(reasons.map(k=>results[k]||0));
      return [h+' ч',sum(Object.values(results)),count('observed'),count('expired'),
        count('09:49','10:00'),count('warmup','liquidity'),count('cancelled','break'),count('pending')];
    }));
  }
  const tabs=Array.from(document.querySelectorAll('[data-page]'));
  function show() {
    const current=tabs.find(b=>'#'+b.dataset.page===location.hash)||tabs[0];
    for (const tab of tabs) {
      tab.setAttribute('aria-pressed',String(tab===current));
      $(tab.dataset.page).hidden=tab!==current;
    }
  }
  for (const btn of tabs) btn.onclick=()=>{
    window.history.replaceState(null,'','#'+btn.dataset.page);
    show();
  };
  window.addEventListener('hashchange',show);
  for (const id of ['rule','universe','cost']) $(id).onchange=trials;
  for (const id of ['instrument','screenRule']) $(id).onchange=availability;
  trials();
  stocks('LKOH');
  periods();
  availability();
  show();
})();
