(()=>{
'use strict';
const $=id=>document.getElementById(id), lab=JSON.parse($('lab').textContent);
const names={hold:'Удержание',cash:'Деньги',average:'Средние',channel:'Канал',momentum:'Инерция',mean:'Возврат',strength:'Сила',
  mix:'Три семейства',with_mean:'Средние и возврат',with_strength:'Средние и сила',volatility:'По волатильности',
  correlation:'Фильтр корреляции',regime:'По состоянию рынка',half:'Половина риска',strict:'Лимит объёма 1%',cost:'Двойные расходы',open:'Смена времени'};
const singles=['hold','average','momentum','channel','mean','strength','cash'];
const colors=['#173954','#00776a','#b34320','#7855ad'];
const views={ideas:['hold','average','mean','strength'],portfolio:['average','mix','with_mean','with_strength'],market:['mix','regime','half']};
const titles={ideas:'Стратегии на одном графике',portfolio:'Вклад новых семейств',market:'Сравнение ограничений риска'};
const date=s=>s?s.split('-').reverse().join('.'):'—';
const fmt=(x,n=0,sign=false)=>x==null?'—':x.toLocaleString('ru-RU',{minimumFractionDigits:n,maximumFractionDigits:n,signDisplay:sign?'exceptZero':'auto'});
const pct=x=>x==null?'—':fmt(x,2,true)+'%';
const dd=x=>fmt(x,2)+'%';
const text=(k,v)=>{$(k).textContent=v;};
const tabs=[...document.querySelectorAll('[data-id]')];
let section, period, curves, months, contexts;
const key=(id,p=period)=>lab.results[p+'/'+id+'/base']?p+'/'+id+'/base':p+'/mix/'+id;
const get=(id,p=period)=>lab.results[key(id,p)];
function node(tag,value){const e=document.createElement(tag);e.textContent=value;return e;}
function table(id,head,rows){
  const el=$(id);el.replaceChildren();
  const tr=el.createTHead().insertRow();
  for(const name of head)tr.append(node('th',name));
  const body=el.createTBody();
  for(const values of rows){
    const row=body.insertRow();
    if([names.mix,names.regime].includes(values[0]))row.className='focus';
    for(const val of values)row.insertCell().textContent=val;
  }
}
function cards(id,data){
  $(id).replaceChildren(...data.map(([name,value])=>{
    const box=document.createElement('div');box.className='stat';box.append(node('span',name),node('b',value));return box;
  }));
}
function draw(){
  const canvas=$('chart'),w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!curves)return;
  const c=canvas.getContext('2d'),dpr=Math.min(2,window.devicePixelRatio||1),at=Number($('when').value);
  canvas.width=w*dpr;canvas.height=h*dpr;c.scale(dpr,dpr);
  const series=curves[0][1], n=series.length-1;
  const prices=curves.flatMap(([id,rows])=>rows.map(q=>q.equity));
  const low=Math.min(...prices),high=Math.max(...prices),step=Math.max(1000,Math.ceil((high-low)/5000)*1000);
  const lo=Math.floor(low/step)*step,hi=Math.max(lo+step,Math.ceil(high/step)*step);
  const x=i=>49+(w-68)*i/n,y=v=>16+(h-48)*(hi-v)/(hi-lo);
  c.font='12px Segoe UI, sans-serif';c.textBaseline='middle';c.fillStyle='#455f71';
  for(let v=lo;v<=hi;v+=step){
    c.fillText(fmt(v/1000)+' т.',2,y(v));c.strokeStyle='#dbe6ec';c.beginPath();c.moveTo(46,y(v));c.lineTo(w-12,y(v));c.stroke();
  }
  c.setLineDash([5,4]);c.strokeStyle='#6b8092';c.beginPath();c.moveTo(46,y(100000));c.lineTo(w-12,y(100000));c.stroke();c.setLineDash([]);
  const count=w<500?3:6;
  for(let j=0;j<=count;j++){const i=Math.round(j*n/count);const d=series[i].day;
    c.textAlign=j===count?'right':j?'center':'left';c.fillText(period==='shift'?date(d).slice(0,5):d.slice(5,7)+'.'+d.slice(0,4),x(i),h-10);}
  c.beginPath();c.moveTo(x(at),8);c.lineTo(x(at),h-22);c.stroke();
  $('values').replaceChildren(node('strong',date(series[at].day)));
  curves.forEach(([id,bars],idx)=>{
    c.strokeStyle=colors[idx];c.lineWidth=1.8;c.beginPath();
    bars.forEach((r,i)=>i?c.lineTo(x(i),y(r.equity)):c.moveTo(x(i),y(r.equity)));c.stroke();
    const v=bars[at].equity;c.beginPath();c.arc(x(at),y(v),3.6,0,2*Math.PI);c.fillStyle=colors[idx];c.fill();
    const label=node('b',names[id]+'  '+fmt(v,2)+' ₽');label.style.color=colors[idx];$('values').append(label);
  });
}
function results(id,list){
 table(id,['Правило','Доходность','Просадка','Расходы, ₽','Покупки','Закрыто','Дней без входной идеи','Сверх 10%'],list.map(name=>{
  const v=get(name);
  return [names[name],pct(v.net_pct),dd(v.drawdown_pct),fmt(v.fees+v.friction,2),v.buys,v.closed,
      ['hold','cash'].includes(name)?'—':fmt(v.without_entry),v.beyond];
 }));
}
function month(){
  const q=months[$('month').selectedIndex];if(!q)return;
  text('picked',q.selected.join(' · ')+' из '+q.eligible.length+' бумаг. К '+date(q.until)+
    (q.leaders==null?' нет полного набора цен.':' тройка дала '+pct(q.leaders)+', весь список '+pct(q.uniform)+'.'));
}
function ideas(){
  results('individual',singles);
  const years=Object.keys(lab.ranges).filter(p=>/^20/.test(p)).sort();
  table('years',['Год',...singles.slice(0,-1).map(x=>names[x])],years.map(y=>[y,...singles.slice(0,-1).map(x=>pct(get(x,y).net_pct))]));
  months=lab.selection.filter(r=>r.period===period);
  const valid=months.filter(r=>r.leaders!=null);
  text('rankNote',months.length?'Лидеры опередили весь список в '+valid.filter(r=>r.leaders>r.uniform).length+' из '+valid.length+
    ' полных интервалов. Пропущено из-за неполных данных — '+(months.length-valid.length)+'.':'Сравнение по месяцам доступно для двух длинных участков.');
  $('monthly').hidden=!months.length;
  $('month').replaceChildren(...months.map(r=>node('option',date(r.day))));month();
}
function portfolio(){
  results('blend',['average','with_mean','with_strength','mix']);
  const x=get('mix');
  text('owners','Вклад в изменение счёта. '+['average','mean','strength'].map(id=>names[id]+' '+fmt(x.by_model[id]||0,2,true)+' ₽').join(' · ')+
    '. Конфликтов при распределении — '+x.conflicts+'. Начало паузы до конца периода без позиций — '+date(x.cash_pause)+'.');
  table('pairs',['Пара','Корреляция','Вместе в рынке','Та же акция','Общий сектор','Оба в убытке','В стресс / всего'],
    lab.pairs.filter(r=>r.period===period).map(r=>[names[r.x]+' и '+names[r.y],fmt(r.corr,2),r.both,r.same,r.sector,r.losses,r.stressed_losses+' / '+r.stress]));
  table('checks',['Уже есть','Семейств','Цель, лотов','Изменение','Ограничения'],lab.examples.map(r=>
    [r.actual,Object.keys(r.groups).length,r.target,fmt(r.delta,0,true),r.limits.join(', ')]));
  results('limits',['mix','volatility','correlation','cost','strict','open']);
}

function context(){
  const q=contexts[$('date').selectedIndex];if(!q)return;
  text('state',q.direction==='unknown'?'Недостаточно надёжных данных. Лимит сохранён.':
    (q.direction==='up'?'Индекс на уровне средней или выше':'Индекс ниже средней')+'. Дневная волатильность '+dd(q.vol_pct)+
    (q.reduce?'. Бюджет новой позиции уменьшен вдвое.':'. Бюджет сохранён.'));
}
function market(){
  results('filters',['mix','regime','half']);
  contexts=lab.context.filter(x=>x.day>=lab.ranges[period][0]&&x.day<=lab.ranges[period][1]).reverse();
  text('regime','Дат оценки — '+contexts.length+'. Режим неизвестен на '+contexts.filter(x=>x.direction==='unknown').length+
    ' датах. Условие снижения риска выполнено на '+contexts.filter(x=>x.reduce).length+' датах.');
  $('date').replaceChildren(...contexts.map(x=>node('option',date(x.day))));context();
}
function hours(){
  table('clock',['Вариант','В 10:00','В 09:00','Разница, п. п.','Покупки в 10:00 / 09:00'],
    ['hold','average','mean','strength','mix'].map(id=>{
      const a=get(id,'shift'),b=lab.results['shift/'+id+'/open'];
      return [names[id],pct(a.net_pct),pct(b.net_pct),fmt(b.delta,2,true),a.buys+' / '+b.buys];
    }));
  const x=lab.hours;
  text('hoursNote','На семи бумагах в 09:00 подтверждено '+x.seen_open+' из '+x.early_sessions+' открытий. Для проверки защиты добавлено '+
    fmt(x.early_minutes)+' минут до 10:00 и '+fmt(x.later_minutes)+' после 18:39. Из '+x.no_ten+' пропусков в 10:00 на перенос 7 ноября пришлось '+x.delay+'.');
}
function audit(){
 cards('counts',[['Расчёты',Object.keys(lab.results).length],['Исполнения',fmt(lab.fills)],['Дневные балансы',fmt(lab.daily)],['Файлы CSV',Object.keys(lab.files).length]]);
 const rows=[];
 for(const p of ['A','B'])for(const id of ['mean','strength','with_mean','with_strength','mix','volatility','correlation','regime','half']){
   const v=get(id,p);
   rows.push([names[id],p==='A'?'2017–2021':'2023–2026',names[v.reference.split('/')[1]],fmt(v.paired.annual_difference,2,true),fmt(v.paired.lower,2,true),fmt(v.dd_delta,2,true)]);
 }
 table('paired',['Вариант','Участок','Ориентир','Прирост за год, п. п.','Нижняя граница','Изменение просадки, п. п.'],rows);
}
function show(){
 section=(tabs.find(t=>'#'+t.dataset.id===location.hash)||tabs[0]).dataset.id;
 period=$('period').value;
 for(const t of tabs){const on=section===t.dataset.id;$(t.dataset.id).hidden=!on;t.setAttribute('aria-pressed',String(on));}
 $('summary').hidden=$('pick').hidden=!views[section];
 ({ideas,portfolio,market,hours,audit})[section]();
 if(!views[section])return;
 const list=views[section];curves=list.map(id=>[id,lab.graphs[key(id)]]);
 const first=curves[0][1];text('heading',titles[section]);
 text('span',date(first[1].day)+' — '+date(first.at(-1).day));
 cards('indicators',list.map(id=>[names[id],pct(get(id).net_pct)]));
 $('when').max=first.length-1;$('when').value=first.length-1;draw();
 const delta=(x,y)=>fmt(get(x).net_pct-get(y).net_pct,2,true)+' п. п.';
 text('conclusion',section==='ideas'?'Относительная сила к удержанию '+delta('strength','hold')+'. Возврат к удержанию '+delta('mean','hold')+'. Риск и время в рынке различаются.':
   section==='portfolio'?'Три семейства к средним '+delta('mix','average')+'. Максимальная просадка общего портфеля '+dd(get('mix').drawdown_pct)+'.':
   'Изменение доходности за период к общему портфелю при учёте индекса '+delta('regime','mix')+', при постоянном снижении риска '+delta('half','mix')+'.');
}
for(const t of tabs)t.onclick=()=>{history.replaceState(null,'','#'+t.dataset.id);show();};
$('period').onchange=show;$('when').oninput=draw;$('date').onchange=context;$('month').onchange=month;
$('chart').onpointermove=e=>{
 const box=e.currentTarget.getBoundingClientRect();
 $('when').value=Math.round((e.clientX-box.left-49)*Number($('when').max)/(box.width-68));draw();
};
window.addEventListener('resize',draw);window.addEventListener('hashchange',show);show();
})();
