(()=>{
'use strict';
const $=id=>document.getElementById(id),r=JSON.parse($('data').textContent);
const names={hold:'Удержание',cash:'Деньги',average:'Средние',momentum:'Инерция',channel:'Канал',mean:'Возврат',strength:'Сила',mix:'Три семейства',context:'С режимом рынка'};
const labels={volume:'Запрет М4',wait20:'Через 20 сессий',wait60:'Через 60 сессий',legacy:'Прежнее исполнение',cost:'Двойные расходы',strict:'Участие 1%',price:'Без дивидендов'};
const funds=['volume','wait20','wait60'],colors=['#23415e','#007665','#ab4427'];
const tickers=[...new Set(r.comparison.map(x=>x.symbol))],tabs=[...document.querySelectorAll('[data-tab]')];
const d=s=>s.split('-').reverse().join('.');
const f=(v,n=0,s=false)=>Number(v).toLocaleString('ru-RU',{minimumFractionDigits:n,maximumFractionDigits:n,signDisplay:s?'exceptZero':'auto'});
const pct=x=>f(x,2,true)+'%', cash=x=>f(x,2)+' ₽';
const row=(name,mode,p=$('period').value)=>r.results[p+'/'+name+'/'+mode];
const el=(tag,s)=>{const x=document.createElement(tag);x.textContent=s;return x;};
const txt=(id,s)=>{$(id).textContent=s;};
const add=(id,val,title)=>$(id).add(new Option(title,val));
let current,bars,ix,curves,dates;
for(const t of tickers){add('ticker',t,t);add('stock',t,t);}
for(const [k,v] of Object.entries(names))if(!['cash','hold'].includes(k))add('model',k,v);
for(let i=2017;i<=2026;i++)add('year',String(i),String(i));
$('ticker').value='SBER';$('year').value='2022';$('model').value='mix';
function table(id,heads,rows){
  const t=$(id);t.replaceChildren();
  const tr=t.createTHead().insertRow();
  for(const h of heads)tr.append(el('th',h));
  const body=t.createTBody();
  for(const cells of rows){
    const row=body.insertRow();
    if(cells[0]===names.mix||cells[0]===labels.volume)row.className='focus';
    for(const value of cells){const cell=row.insertCell();if(value instanceof Node)cell.append(value);else cell.textContent=value;}
  }
}
function setup(id,prices){
 const cnv=$(id),w=cnv.clientWidth,h=cnv.clientHeight,ratio=Math.min(devicePixelRatio||1,2);
 cnv.width=w*ratio;cnv.height=h*ratio;
 const c=cnv.getContext('2d');c.scale(ratio,ratio);
 const hi=Math.max(...prices),lo=Math.min(...prices),range=hi-lo||1,step=Math.ceil(range/5*10)/10;
 const y=v=>20+(h-55)*(hi-v)/range;
 c.font='12px Segoe UI, sans-serif';c.textBaseline='middle';
 for(let i=0;i<=5;i++){
  const value=hi-i*step;
  if(y(value)>h-30)continue;
  c.fillStyle='#455f71';c.fillText(id==='capital'?f(value/1000,1)+' т.':f(value,range<40?2:0),1,y(value));
  c.strokeStyle='#e0e9ec';c.beginPath();c.moveTo(54,y(value));c.lineTo(w-10,y(value));c.stroke();
 }
 return {c,w,h,y,x:z=>55+(w-74)*z};
}
function line(c,x1,y1,x2,y2,color){
 c.beginPath();c.strokeStyle=color;c.moveTo(x1,y1);c.lineTo(x2,y2);c.stroke();
}
function candles(){
 const prefix=$('provider').value;
 const at=Number($('cursor').value),cal=$('scale').value==='calendar';
 const val=(b,k)=>b[prefix+k],stamp=b=>Date.parse(b.day+'T00:00Z');
 const {c,w,h,x,y}=setup('bars',bars.flatMap(b=>[val(b,'high'),val(b,'low')]));
 const first=stamp(bars[0]),span=stamp(bars.at(-1))-first;
 ix=bars.map((b,i)=>x(cal?(stamp(b)-first)/span:i/(bars.length-1)));
 const left=ix[bars.findIndex(b=>b.day==='2022-02-25')],right=ix[bars.findIndex(b=>b.day==='2022-03-24')];
 if(cal){
  c.fillStyle='#fff1d4';c.fillRect(left+1,8,Math.max(1,right-left-2),h-35);
  if(right-left>65){c.fillStyle='#804400';c.textAlign='center';c.fillText('Пауза',(left+right)/2,h/2);}
 }else{c.setLineDash([3,3]);line(c,(left+right)/2,7,(left+right)/2,h-26,'#b47315');c.setLineDash([]);}
 const width=Math.min(14,Math.max(1,(w-74)/(cal?span/86400000:bars.length)*.65));
 line(c,ix[at],8,ix[at],h-28,'#7f95a6');
 bars.forEach((b,i)=>{
  const open=val(b,'open'),end=val(b,'close'),color=end>=open?'#00766b':'#b73820';
  line(c,ix[i],y(val(b,'high')),ix[i],y(val(b,'low')),color);
  c.fillStyle=color;c.fillRect(ix[i]-width/2,Math.min(y(open),y(end)),width,Math.max(1,Math.abs(y(end)-y(open))));
 });
 c.fillStyle='#455f71';let last=-1;
 for(let i=0;i<bars.length;i++){
   if(ix[i]-last<57||ix[i]>w-20)continue;
   c.textAlign='center';c.fillText(d(bars[i].day).slice(0,5),ix[i],h-12);last=ix[i];
 }
 const b=bars[at];
 $('reading').replaceChildren(el('strong',d(b.day)),...['open','high','low','close'].map((k,i)=>el('span',['Откр. ','Макс. ','Мин. ','Закр. '][i]+cash(val(b,k)))));
}
function pause(){
 const all=r.comparison.filter(b=>b.symbol===$('ticker').value);
 bars=all.filter(b=>$('view').value==='year'||b.day>='2022-02-10'&&b.day<='2022-04-08');
 $('cursor').max=bars.length-1;$('cursor').value=bars.findIndex(b=>b.day==='2022-03-24');
 candles();
 const a=all.find(b=>b.day==='2022-02-25'),b=all.find(b=>b.day==='2022-03-24');
 txt('gap','На закрытии 25 февраля '+cash(a.close)+'. Следующая свеча 24 марта открылась по '+cash(b.open)+'. Разрыв '+pct((b.open/a.close-1)*100)+'. Между ними 26 календарных дней без новой свечи.');
 table('versions',['Дата','Биржа, закр.','АЛОР, закр.','Биржа, макс.','АЛОР, макс.'],all.filter(b=>b.checked).map(b=>[d(b.day),...['close','alor_close','high','alor_high'].map(k=>cash(b[k]))]));
 const [before,after]=r.bridge.filter(x=>x.run==='2022/hold/volume');
 txt('during','Счёт со 100 000 ₽ в начале 2022 года. Стоимость 25 февраля '+cash(before.equity)+', на закрытии 24 марта '+cash(after.equity)+'.');
 table('held',['Бумага','25 февраля, шт.','24 марта, шт.'],tickers.map(s=>[s,before.shares[s]||0,after.shares[s]||0]));
}

function graph(){
 const at=Number($('when').value),{c,w,h,x,y}=setup('capital',curves.flat());
 ix=dates.map((d,i)=>x(i/(dates.length-1)));
 const a=dates.indexOf('2022-03-24');
 if(a>=0){line(c,ix[a],8,ix[a],h-30,'#ad7115');c.fillStyle='#834400';c.fillText('24.03.22',ix[a]+4,9);}
 line(c,ix[at],10,ix[at],h-27,'#879eac');
 $('values').replaceChildren(el('strong',d(dates[at])));
 for(let k=0;k<3;k++){
  const arr=curves[k];c.strokeStyle=colors[k];c.lineWidth=1.8;c.beginPath();
  arr.forEach((v,i)=>{if(!i||i===a)c.moveTo(ix[i],y(v));else c.lineTo(ix[i],y(v));});c.stroke();
  c.fillStyle=colors[k];c.beginPath();c.arc(ix[at],y(arr[at]),3,0,Math.PI*2);c.fill();
  const label=el('b',labels[funds[k]]+' '+cash(arr[at]));label.style.color=colors[k];$('values').append(label);
 }
 c.fillStyle='#455f71';
 const n=w<500?3:6;
 for(let j=0;j<=n;j++){const i=Math.round(j*(dates.length-1)/n);c.textAlign=j===0?'left':j===n?'right':'center';c.fillText(d(dates[i]).slice(3),ix[i],h-11);}
}
function risk(){
 const p=$('period').value,m=$('model').value;
 dates=r.paths[p];curves=funds.map(k=>r.paths[p+'/'+m+'/'+k]);
 $('when').max=dates.length-1;$('when').value=dates.length-1;graph();
 table('restart',['Вариант','Доходность','Просадка','Покупки','Перезапуски','Дней паузы без позиций в конце'],funds.map(k=>{
  const a=row(m,k);return [labels[k],pct(a.net_pct),f(a.drawdown_pct,2)+'%',a.buys,a.resume,a.idle];
 }));
 txt('again',funds.slice(1).map(k=>labels[k]+' — '+(row(m,k).resumed_on.map(d).join(', ')||'перезапусков не было')).join('. ')+'. На графике совпадающие линии перекрываются.');
 table('base',['Модель','Счёт, ₽','Доходность','Просадка','Покупки','Расходы, ₽','Права, ₽'],Object.keys(names).map(k=>{
   const a=row(k,k==='cash'?'legacy':'volume');
   return [names[k],f(a.final,2),pct(a.net_pct),f(a.drawdown_pct,2)+'%',a.buys,f(a.fees+a.friction,2),f(a.income,2)];
 }));
}
function execution(){
 table('costs',['Вариант','Доходность','Просадка','Исполнения','По частям','Остатки отменены','Расходы, ₽'],['legacy','volume','wait20','strict','cost','price'].map(k=>{
  const a=row($('model').value,k);return [k==='volume'?'По минутам':labels[k],pct(a.net_pct),f(a.drawdown_pct,2)+'%',a.slices,k==='legacy'?'—':a.partial,k==='legacy'?'—':a.cancel,f(a.fees+a.friction,2)];
 }));
 table('partial',['Дата','МСК','Бумага','Портфель','Объём минуты','Исполнено','Осталось'],r.examples.map(e=>[d(e.day),e.time,e.symbol,names[e.run.split('/')[1]],f(e.volume),e.quantity,e.remaining]));
}
function income(){
 const list=r.payouts.filter(q=>(!$('stock').value||q.symbol===$('stock').value)&&q.record.startsWith($('year').value)).sort((a,b)=>a.record.localeCompare(b.record));
 table('payouts',['Бумага','Реестр','На акцию, ₽','Последняя покупка','Без права','Подтверждение'],list.length?list.map(q=>{
   const a=el('a',{issuer:'Эмитент',amount:'Сумма у эмитента',two:'Два календаря'}[q.evidence]);
   a.href=q.evidence==='two'?q.source:q.issuer;a.target='_blank';a.rel='noopener';
   return [q.symbol,d(q.record),f(q.amount,Math.max(2,(q.amount.split('.')[1]||'').length)),d(q.last),d(q.ex),a];
 }):[['Нет записей','—','—','—','—','—']]);
}
function show(){
 current=(tabs.find(b=>'#'+b.dataset.tab===location.hash)||tabs[0]).dataset.tab;
 for(const b of tabs){const flag=b.dataset.tab===current;b.setAttribute('aria-pressed',String(flag));$(b.dataset.tab).hidden=!flag;}
 $('ranges').hidden=!['risk','execution'].includes(current);
 ({risk,pause,execution,income,files:()=>{}})[current]();
}
for(const b of tabs)b.onclick=()=>{history.replaceState(null,'','#'+b.dataset.tab);show();};
for(const id of ['period','model','ticker','scale','view','year','stock'])$(id).onchange=show;
$('provider').onchange=candles;
$('cursor').oninput=candles;$('when').oninput=graph;
for(const [cnv,slider,handler] of [['bars','cursor',candles],['capital','when',graph]]){
 $(cnv).onpointermove=e=>{
   const px=e.clientX-e.currentTarget.getBoundingClientRect().left;
   $(slider).value=ix.reduce((best,x,i)=>Math.abs(x-px)<Math.abs(ix[best]-px)?i:best,0);handler();
 };
}
window.addEventListener('resize',()=>{if(current==='pause')candles();if(current==='risk')graph();});
window.addEventListener('hashchange',show);show();
})();
