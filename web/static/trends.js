(() => {
'use strict';
const $=id=>document.getElementById(id);
const host=$('trends'),view=$('m3view'),input=$('m3day'),message=$('m3message');
const archive=$('m3archive')?JSON.parse($('m3archive').textContent):null;
const symbols=['SBER','GAZP'], keys=['momentum','average','channel'];
const companies={SBER:'Сбербанк',GAZP:'Газпром'};
const groupNames={aligned:'Одна трендовая группа',inactive:'Нет активных моделей',incomplete:'Неполное сравнение',conflict:'Расхождение'};
const titles={momentum:'Инерция · 126',average:'Средние · 50 / 200',channel:'Дончиан · 20 / 10'};
const esc=x=>String(x??'—').replace(/[<>&"']/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[c]));
const date=x=>x?esc(x.slice(0,10).split('-').reverse().join('.')):'—';
const stamp=x=>x?date(x)+' '+esc(x.slice(11,16)):'—';
const number=x=>x===null?'—':Number(x).toLocaleString('ru-RU',{maximumFractionDigits:6});
const tag=(label,style='')=>'<span class="tag '+style+'">'+esc(label)+'</span>';
const note=s=>'<div class="notice">'+s+'</div>';
const table=(head,rows)=>'<div class="table" tabindex="0"><table><thead><tr>'+head.map(s=>'<th>'+s+'</th>').join('')+
 '</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const opt=(a,b)=>'<option value="'+a+'">'+esc(b)+'</option>';
const details=(title,text)=>'<details><summary>'+esc(title)+'</summary>'+text+'</details>';
let selected=null,generation=0,historySymbol='SBER',mode='all';
function summary(history){
 const groups={aligned:0,conflict:0,inactive:0,incomplete:0},models={momentum:{},average:{},channel:{}};
 for(const x of history){
  groups[x.group.status]++;
  for(const k of keys){const s=x.models[k].state;models[k][s]=(models[k][s]||0)+1}
 }
 return {total:history.length,comparable:history.length-groups.incomplete,groups,models};
}
function offlineDay(day){
 if(!day)return archive.report;
 const r=archive.report;
 const stocks={};
 for(const s of symbols){
  const history=r.stocks[s].history.filter(x=>x.day<=day);
  const selected=history.find(x=>x.day===day);
  stocks[s]={symbol:s,history,counts:summary(history),selected,restrictions:selected?[]:['Нет закрытой свечи за этот день.']};
 }
 return {...r,requested:day,stocks,assumed:true};
}
function signals(s){
 const q=selected.stocks[s],row=q.selected;
 let out='<article class="card" id="m3-'+s+'"><div class="topline"><div class="row"><h2>'+s+'</h2><span class="muted">'+companies[s]+'</span></div>'+
   (row?tag(groupNames[row.group.status],row.group.status):tag('Нет свечи','unknown'))+'</div>';
 if(!row)return out+'<p>'+q.restrictions.map(esc).join('. ')+'</p></article>';
 const g=row.group;
 out+='<p class="subtitle">Свеча '+date(row.day)+' · торговый день '+date(row.trade_day)+' · закрытие '+number(row.close)+'</p>'+
  '<p><b>'+esc(g.explanation)+'</b></p><small>Новых входов — '+g.entries+' · активных групп — '+g.groups+'</small>';
 if(q.restrictions.length&&!selected.requested)out+=note(q.restrictions.map(esc).join('. '));
 for(const k of keys){
  const item=row.models[k];
  out+='<div class="model"><div class="topline"><h4>'+titles[k]+'</h4>'+tag(selected.labels[item.state],item.state)+'</div>'+
   '<p>'+esc(item.reason)+'</p>'+
   (item.state==='hold'?'<small>Состояние с '+date(item.since)+'. Повторного входа нет.</small>':
    item.state==='exit'?'<small>Завершено состояние от '+date(item.since)+'</small>':
    item.state==='enter'?'<small>Срок исходной идеи до '+stamp(item.entry_expires)+' МСК</small>':'')+'</div>';
 }
 out+='<div class="end">'+details('Срез и основания расчёта', '<p>Закрытие D — '+stamp(row.closed_at)+'. Состояние до '+stamp(row.valid_until)+'.</p>'+
   ((!q.available||selected.assumed)?'<p>Доступность восстановлена по закрытию. Точное время получения не установлено.</p>':'<p>Снимок зафиксирован '+stamp(q.available)+'.</p>')+
   (selected.requested&&q.restrictions.length?'<p>'+q.restrictions.map(esc).join('. ')+'</p>':'')+
   (q.sha256?'<p>Строк — '+q.rows+'. Отпечаток входных данных</p><code>'+esc(q.sha256)+'</code>':'')+
   '<p>Выплаты не прибавлены. Дивидендный разрыв может менять состояние каждой модели.</p>')+
   '<div class="row"><button data-history="'+s+'">История '+s+'</button>'+
   (!archive&&q.can_record?'<button data-save="'+s+'">'+(selected.requested?'Записать разбор в М2':'Сохранить в М2')+'</button>':'')+
   '</div><div role="status" id="m3save-'+s+'"></div></div></article>';
 return out;
}
function breakdown(){
 const active=selected.stocks[historySymbol],c=active.counts,grp=c.groups;
 const data=active.history.filter(x=>mode==='all'||x.group.status===mode||(mode==='enter'&&x.group.entries>0)||
   (mode==='change'&&keys.some(k=>['enter','exit'].includes(x.models[k].state)))).reverse();
 $('m3breakdown').innerHTML='<p class="muted counts">Дат в ряду — <b>'+c.total+'</b>. После прогрева всех моделей — <b>'+c.comparable+
   '</b>. Из них с расхождением — <b>'+grp.conflict+'</b>, с тремя активными состояниями — <b>'+grp.aligned+
   '</b>, вне позиции по всем моделям — <b>'+grp.inactive+'</b>.</p>'+
   details('Сколько раз менялось состояние',table(['Модель','Вход','Держать','Выход','Вне позиции','Нет данных'],
     keys.map(k=>[titles[k],...['enter','hold','exit','flat','unknown'].map(x=>c.models[k][x]||0)]))+
    '<p>Подсчитаны состояния каждого закрытого дня. «Держать» продолжает уже открытое модельное состояние.</p>')+
   '<p class="muted">Дат по фильтру — '+data.length+'. Выберите день для разбора обеих акций.</p>'+
   (data.length?table(['Свеча D','Закрытие',...keys.map(k=>titles[k]),'Сопоставление'],
    data.map(x=>['<button data-day="'+esc(x.day)+'">'+date(x.day)+'</button>',number(x.close),
     ...keys.map(k=>tag(selected.labels[x.models[k].state],x.models[k].state)),tag(groupNames[x.group.status],x.group.status)])):
    '<p>На выбранном отрезке таких дней нет.</p>');
}
function history(){
 return '<section class="panel" id="m3history"><div class="topline"><h3>История состояний</h3><div class="row">'+
 '<select id="m3symbol" aria-label="Бумага">'+symbols.map(s=>opt(s,s)).join('')+'</select>'+
 '<select id="m3filter" aria-label="Фильтр по состоянию">'+opt('all','Все даты')+opt('enter','Новые входы')+opt('change','Входы и выходы')+
 Object.entries(groupNames).map(([k,v])=>opt(k,v)).join('')+'</select></div></div>'+
 '<p class="muted">Пересчёт по выбранной копии с '+date(selected.start)+'. Сведения о своевременных выпусках хранятся отдельно в журнале М2.</p>'+
 '<div id="m3breakdown"></div></section>';
}
function controls(){
 if(!archive)return '';
 const v=archive.audit;
 const rows=archive.examples.map(c=>[esc(c.name),c.tail.map(x=>x==null?'пропуск':x).join(' → '),
  ...c.actual.map((x,i)=>tag(selected.labels[x],x)+' / '+esc(selected.labels[c.expected[i]])),c.ok?'Совпало':'Проверить']);
 return '<section class="panel"><h2>Приёмка М3</h2><p>Пять ручных примеров. После 200 свечей по 100 указаны новые закрытия. В каждой ячейке показаны расчёт и ручной ответ.</p>'+
 table(['Пример','После базы','Инерция','Средние','Канал','Итог'],rows)+
 '<p>Сверено состояний на реальных данных — '+v.states+'. Проверено дневных срезов при добавлении и изменении будущих цен — '+v.prefixes+
 '. Расхождений с независимым расчётом — '+v.errors+'.</p><div class="grid review">'+
 checks.map((c,i)=>'<div class="card"><h4>'+(i+1)+'. '+esc(c.name)+'</h4><p class="muted">'+esc(c.help)+'</p>'+
 '<label>Решение<select data-review="'+i+'">'+['Без решения','Принято','Замечание'].map(a=>'<option '+(a===c.status?'selected':'')+'>'+a+'</option>').join('')+'</select></label>'+
 '<label>Комментарий<textarea data-note="'+i+'" maxlength="2000">'+esc(c.note)+'</textarea></label></div>').join('')+
 '</div><button class="primary" id="m3download">Скачать решения в JSON</button><p class="muted">Сохраните решения до перезагрузки вкладки.</p></section>';
}
const checks=[
 ['Логика правил','Сравните 15 состояний из пяти ручных примеров.'],
 ['Данные и время','Проверьте первые даты готовности и пропуск. Открытый день исключён.'],
 ['История без будущих цен','Сравните прежние состояния с пересчётом до указанного дня.'],
 ['Продолжение состояния','GAZP 26 декабря. Два удержания, новых входов нет.'],
 ['Единая группа и конфликт','GAZP 6 ноября. Три активных состояния дают одну группу. Сравните с 26 декабря.'],
 ['Экран и журнал','На /scan список доступен независимо от волн. Запись в М2 создаёт одну карточку без размера позиции.']
].map(([name,help])=>({name,help,status:'Без решения',note:''}));
function draw(){
 const h=selected.requested;
 const idx=selected.index;
 const heading=h?'Реконструкция · '+date(h):archive?'Снимок для приёмки':'Последняя копия М1';
 const shown=symbols.map(s=>selected.stocks[s].selected?.day).filter(Boolean).sort().at(-1);
 input.value=h||shown||'';
 view.innerHTML='<div class="topline meta"><div class="row">'+tag(heading,h?'unknown':'hold')+
  '<span class="muted">Копия от '+stamp(selected.observed)+' МСК</span></div><div class="row">'+
  '<button data-day="2026-11-06">Совпадение GAZP · 06.11.2026</button><button data-day="2026-12-26">Расхождение · 26.12.2026</button>'+
  (archive?'<button id="m3go">Приёмка</button>':'')+'</div></div>'+
  (h?note(archive?'Показана часть фиксированной копии до выбранной даты. Дата первого получения цен в прошлом неизвестна.':
   'Разбор по состоянию на '+stamp(selected.at)+' МСК. '+(selected.assumed?'Снимок тогда ещё не существовал. Использована первая полная копия, возможны поздние исправления.':'Использована версия, доступная к выбранной границе.')):'')+
  '<div class="grid">'+symbols.map(signals).join('')+'</div>'+
  '<div class="context"><b>IMOEX2</b> · '+(archive&&h?'Контекст для исторического префикса не пересчитывался.':
   'Свеча '+date(idx.day)+'. '+(idx.reasons.length?'Индексный фильтр заблокирован.':'Индекс учитывается отдельно.'))+
  ' Три правила работают независимо от индекса и волн.'+
  (!(archive&&h)&&idx.reasons.length?details('Ограничения индекса',idx.reasons.map(x=>'<p>'+esc(x)+'</p>').join('')):'')+
  details('Правила, срок и версия расчёта',keys.map(k=>{
   const r=selected.rules[k];return '<p><b>'+titles[k]+'</b> · '+esc(r.entry)+'. Выход — '+esc(r.exit)+'. Прогрев — '+r.warmup+' свечей.</p>';
  }).join('')+'<p>Канал исключает текущую свечу. Равенство границе сохраняет прежнее состояние. Разрыв требует нового прогрева. Срок входа — до следующей полуночи после закрытия D. Удержание его не продлевает.</p>'+
  '<p>Все модели относятся к одной трендовой группе. Совпадение условий не означает независимого подтверждения. Вместе в журнал записываются три результата без расчёта портфеля.</p>'+
  '<code>'+esc(selected.version)+' · '+esc(selected.snapshot)+'</code>')+'</div>'+
  history()+controls();
 $('m3symbol').value=historySymbol;$('m3filter').value=mode;breakdown();
}
async function api(url,body){
 const config={cache:'no-store'};
 if(body)Object.assign(config,{method:'POST',headers:{'Content-Type':'application/json','X-Investor-Journal':'m2'},body:JSON.stringify(body)});
 const response=await fetch(url,config);
 const value=await response.json();
 if(!response.ok)throw Error(typeof value.detail==='string'?value.detail:'Проверьте входные данные М1');
 return value;
}
async function load(day=null){
 const token=++generation;
 selected=null;view.replaceChildren();message.textContent='Проверяем снимок и закрытые свечи…';
 try{
  const report=archive?offlineDay(day):await api('/api/m3'+(day?'?day='+encodeURIComponent(day):''));
  if(token!==generation)return;
  if(report.requested!==day||symbols.some(s=>report.stocks[s]?.symbol!==s))throw Error('Не совпали дата или инструмент');
  selected=report;message.textContent='';draw();
 }catch(e){
  if(token===generation){view.replaceChildren();message.textContent='Список недоступен. '+e.message}
 }
}
async function save(s,button){
 const token=generation,div=$('m3save-'+s);
 if(!selected?.stocks[s].can_record||archive)return;
 button.disabled=true;div.textContent='Проверяем версию М1 перед записью…';
 try{
  const result=await api('/api/m3/record',{symbol:s,day:selected.requested,proof:selected.stocks[s].proof});
  if(token!==generation)return;
  div.innerHTML='<p>'+(result.duplicate?'Карточка уже в журнале.':'Карточка сохранена.')+
   ' <a href="/journal?stream='+encodeURIComponent(result.stream)+'">Открыть в М2 →</a></p>';
 }catch(e){if(token===generation)div.textContent=e.message}
 finally{button.disabled=false}
}
host.addEventListener('click',e=>{
 const b=e.target.closest('button');if(!b)return;
 const d=b.dataset;
 if(b.id==='m3latest'){mode='all';load()}
 if(b.id==='m3past'){
  if(!input.value||!input.checkValidity()){message.textContent='Выберите закрытую дату начиная с 01.01.2026.';return}
  mode='all';load(input.value);
 }
 if(d.day){mode='all';load(d.day);host.scrollIntoView({block:'start'})}
 if(d.save)save(d.save,b);
 if(d.history){historySymbol=d.history;mode='all';$('m3symbol').value=historySymbol;$('m3filter').value=mode;breakdown();$('m3history').scrollIntoView()}
 if(b.id==='m3go')host.querySelector('.review').parentElement.scrollIntoView();
 if(b.id==='m3download'){
  const data={snapshot:selected.snapshot,version:selected.version,decisions:checks};
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download='Investor-M3.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1200);
 }
});
host.addEventListener('input',e=>{
 const d=e.target.dataset;
 if('review' in d)checks[d.review].status=e.target.value;
 if('note' in d)checks[d.note].note=e.target.value;
 if(e.target.id==='m3day'){
  generation++;selected=null;view.replaceChildren();message.textContent='Для выбранной даты нажмите «Разобрать дату».';
 }
});
host.addEventListener('change',e=>{
 if(e.target.id==='m3symbol'){historySymbol=e.target.value;breakdown()}
 if(e.target.id==='m3filter'){mode=e.target.value;breakdown()}
});
if(archive)input.max=archive.report.stocks.SBER.selected.day;
load();
})();
