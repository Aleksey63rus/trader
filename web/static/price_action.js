(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const {events, prices} = JSON.parse($('study').textContent);
  const date = value => value ? value.split('-').reverse().join('.') : '—';
  const num = v => v.toLocaleString('ru-RU', {maximumFractionDigits: 4});
  const states = {target_first: 'Ориентир достигнут первым', invalidated: 'Сначала пройдена обратная граница',
    expired: 'За 20 свечей ни одно условие не выполнено', ambiguous: 'Обе границы в одной свече. Порядок неизвестен',
    pending: 'В конце ряда нет 20 свечей. Случай не оценивался'};
  const plot = $('plot');
  let options = [], pos = 0, ahead = 0, cursor = null;
  const current = () => options[pos];
  const matches = x => ({all: true, pa: x.pa, early: x.pa && !x.simple, none: !x.pa})[$('signal').value];
  function update(prefer) {
    options = events.filter(x => x.symbol === $('ticker').value && matches(x)
      && ($('sample').value === 'all' || (x.selected && x.deadline)));
    $('date').replaceChildren(...options.map((x, i) => new Option(date(x.date), i)));
    const found = options.findIndex(x => x.date === prefer);
    select(found < 0 ? options.length - 1 : found);
  }
  function select(i) {
    pos = i; ahead = 0; cursor = null;
    $('date').selectedIndex = pos;
    render();
  }
  function example(when) {
    $('ticker').value = 'SBER';
    $('signal').value = 'all';
    $('sample').value = 'all';
    $('equal').checked = false;
    update(when);
  }
  function paragraph(title, text, cls='') {
    const p = document.createElement('p'), b = document.createElement('b');
    p.className = cls; b.textContent = title;
    p.append(b, document.createElement('br'), text);
    $('signals').appendChild(p);
  }
  function render() {
    const a = current();
    const full = prices[a.symbol], equal = $('equal').checked;
    const limit = Math.min(20, full.length - a.index - 1);
    $('counter').textContent = (pos+1)+' из '+options.length+' · '+(a.selected && a.deadline ? 'Основная выборка' : 'Вся лента');
    $('prev').disabled = pos === 0;
    $('next').disabled = pos === options.length - 1;
    $('reveal').disabled = $('step').disabled = ahead >= limit;
    $('reveal').textContent = limit === 20 ? 'Открыть следующие 20 свечей' : 'Открыть до конца ряда';
    $('reset').disabled = ahead === 0;
    $('headline').textContent = a.symbol+' · '+date(a.date)+' · D';
    $('shown').textContent = ahead ? 'Открыто свечей после решения · '+ahead : 'Будущие свечи скрыты';
    $('signals').replaceChildren();
    const side = a.side > 0 ? 'минимум' : 'максимум';
    const message = a.pa ? 'Возможен откат '+(a.side > 0 ? 'вверх' : 'вниз') :
      a.wait ? 'После PPR сжатие' : a.oppose.length ? 'Встречный сигнал' : 'Без предупреждения';
    paragraph(date(a.e)+' · '+side+' '+num(a.extreme), a.on_e.join(' · ') || 'Нет фигуры');
    paragraph(date(a.date)+' · '+message, (a.on_t.join(' · ') || 'Нет новой фигуры')+
      (a.simple ? '. Закрытие вышло за край.' : '. Закрытие не вышло за край.'), a.pa ? 'teal' : '');
    $('signals').append(document.createElement('hr'));
    if (!ahead) {
      paragraph('Что проверяем', 'Дойдёт ли цена до '+num(a.target)+' раньше, чем '+
        (equal ? 'коснётся уровня '+num(a.mirror) : 'обновит '+side+' '+num(a.extreme))+'?');
    } else {
      const end = full[a.index+ahead][0], until = equal ? a.equal_until : a.until;
      const state = equal ? a.equal : a.result;
      const outcome = until && until <= end ? states[state]+' · '+date(until) :
        ahead === limit && !a.deadline ? states.pending : 'Проверка продолжается';
      paragraph(outcome, 'Фрактал Вильямса на '+date(a.checked)+(a.fractal ? ' подтверждён.' : ' не подтвердился.'));
      if (a.e <= '2022-02-25' && end >= '2022-03-24') {
        paragraph('Остановка торгов', 'После 25 февраля следующая свеча датирована 24 марта.', 'warn');
      }
    }
    draw();
  }
  function draw() {
    const a = current(), equal = $('equal').checked;
    const w = plot.clientWidth, h = plot.clientHeight, dpr = window.devicePixelRatio || 1;
    const ctx = plot.getContext('2d');
    plot.width = w*dpr; plot.height = h*dpr; ctx.scale(dpr,dpr);
    const start = a.index-15, rows = prices[a.symbol].slice(start,a.index+ahead+1);
    const levels = [a.target, equal ? a.mirror : a.extreme];
    const low = Math.min(...rows.map(b => b[3]),...levels);
    const high = Math.max(...rows.map(b => b[2]),...levels);
    const right = w - (w < 400 ? 66 : 83), step = (right-8)/rows.length;
    const x = i => 8 + step*(i+.5), y = v => 27+(h-68)*(high-v)/(high-low||1);
    const text = (label, px, py, ink='#506577', align='center') => {
      ctx.fillStyle=ink; ctx.textAlign=align; ctx.font='12px Segoe UI, Arial'; ctx.fillText(label,px,py);
    };
    const line = (x1,y1,x2,y2,ink,width=1) => {
      ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.lineWidth=width;ctx.strokeStyle=ink;ctx.stroke();
    };
    ctx.fillStyle='#fdf2dc';ctx.fillRect(x(15)-step/2,10,step,h-37);
    for(let i=0;i<5;i++){
      const v=low+(high-low)*i/4, top=y(v);
      line(6,top,right,top,'#e6edef');
      if(levels.every(l=>Math.abs(y(l)-top)>15))text(num(v),w-6,top+4,undefined,'right');
    }
    rows.forEach(([,o,hi,lo,c],i) => {
      const ink = c>=o ? '#008776' : '#c45254';
      line(x(i),y(lo),x(i),y(hi),ink,1.3);
      line(x(i),y(o),x(i),y(c)+(c===o?1:0),ink,Math.max(2,Math.min(16,step*.68)));
    });
    levels.forEach((v,i) => {
      const ink=i===0?'#02655e':'#9b4815';
      ctx.setLineDash([5,3]);line(7,y(v),right,y(v),ink,1.2);ctx.setLineDash([]);
      text(num(v),w-6,y(v)+4,ink,'right');
    });
    text('E',x(14),15,'#7a4310');text('t',x(15),15,'#7a4310');
    const ticks=w<470?2:4;
    for(let i=0;i<=ticks;i++){
      const j=Math.round(i*(rows.length-1)/ticks);
      text(date(rows[j][0]),x(j),h-9,undefined,i===0?'left':i===ticks?'right':'center');
    }
    const j=cursor===null?rows.length-1:Math.max(0,Math.min(rows.length-1,Math.floor((cursor-8)/step)));
    if(cursor!==null)line(x(j),20,x(j),h-27,'#547284');
    const [when,o,hi,lo,c]=rows[j];
    $('readout').textContent=date(when)+'  ·  Откр. '+num(o)+'   Макс. '+num(hi)+'   Мин. '+num(lo)+'   Закр. '+num(c);
  }
  for(const key of ['ticker','sample','signal']) $(key).onchange=()=>update(current().date);
  $('date').onchange=()=>select($('date').selectedIndex);
  $('prev').onclick=()=>select(pos-1);
  $('next').onclick=()=>select(pos+1);
  $('equal').onchange=render;
  $('step').onclick=()=>{ahead++;render()};
  $('reset').onclick=()=>{ahead=0;render()};
  $('reveal').onclick=()=>{ahead=Math.min(20,prices[current().symbol].length-current().index-1);render()};
  document.querySelectorAll('[data-when]').forEach(b=>b.onclick=()=>example(b.dataset.when));
  plot.onpointermove=e=>{cursor=e.offsetX;draw()};
  plot.onpointerleave=()=>{cursor=null;draw()};
  window.addEventListener('resize',draw);
  example('2026-11-06');
})();
