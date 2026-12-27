'use strict';
const $ = id => document.getElementById(id);
const archive=JSON.parse($('archive').textContent);
const example=!!archive || new URLSearchParams(location.search).get('example')==='1';
const base='/api/m2/'+(example?'example':'work');
const esc=x=>String(x??'—').replace(/[<>&"']/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[c]));
const date=x=>x?esc(x.slice(0,10).split('-').reverse().join('.')):'—';
const stamp=x=>x?date(x)+' '+esc(x.slice(11,19)):'—';
const number=x=>x==null?'—':Number(x).toLocaleString('ru-RU',{maximumFractionDigits:8});
const short=x=>esc(x?.slice(0,9));
const tag=(s,c='')=>'<span class="tag '+c+'">'+esc(s)+'</span>';
const facts=rows=>'<dl>'+rows.map(([k,v])=>'<dt>'+esc(k)+'</dt><dd>'+v+'</dd>').join('')+'</dl>';
const dump=(title,obj)=>'<details><summary>'+esc(title)+'</summary><pre>'+esc(JSON.stringify(obj,null,2))+'</pre></details>';
const mapText=x=>Object.entries(x).map(([k,v])=>esc(k)+' = '+esc(v)).join('\n')||'—';
const notice=s=>'<div class="notice">'+s+'</div>';
const group=body=>'<div class="group actions">'+body+'</div>';
const btn=(attr,label,cls='')=>'<button type="button" '+attr+' class="'+cls+'">'+esc(label)+'</button>';
const action=(kind,label,cls)=>archive?'':btn('data-form="'+kind+'"',label,cls);
const box=(title,body)=>'<article class="box"><h3>'+esc(title)+'</h3>'+body+'</article>';
const labels={issue:'Исходная карточка',revision:'Пересмотр',decision:'Решение человека',execution:'Факт сделки',
 portfolio:'Решение по портфелю',outcome:'Исход',experiment:'Замысел эксперимента',attempt:'Попытка',admission:'Решение о допуске'};
const acts={accept:'Принято',reject:'Отклонено',defer:'Отложено',modify:'Изменено',unanswered:'Без ответа'};
const dir={long:'Покупка',hold:'Удержание',exit:'Выход',observe:'Наблюдение'};
const outcomes={open:'Не завершён',completed:'Завершён',expired:'Срок истёк',cancelled:'Отменён'};
const verdict={pending:'Ожидает решения',research:'Для исследования',admitted:'Допущен',rejected:'Отклонён'};
const attempts={failed:'Ошибка',stopped:'Остановлена',finished:'Завершена'};
const origins={reconstruction:'Реконструкция',current:'Выпуск при записи',user:'Ручная запись',research:'Эксперимент'};
const formNames={...labels,issue:'Новая карточка',experiment:'Новый эксперимент',revision:'Пересмотреть карточку'};
const directions={buy:'Покупка',sell:'Продажа'};
const statusTag=a=>tag(acts[a],({accept:'teal',reject:'bad',modify:'blue',defer:'amber'})[a]);
const originTag=x=>tag(origins[x],x==='reconstruction'?'amber':'blue');
const stats=list=>'<div class="stats">'+list.map(([k,v])=>'<div><small>'+k+'</small><b>'+v+'</b></div>').join('')+'</div>';
const empty=(title,text,buttons='')=>'<div class="box empty"><h2>'+title+'</h2><p>'+text+'</p>'+buttons+'</div>';
const options=(items,value)=>Object.entries(items).map(([k,v])=>'<option value="'+esc(k)+'" '+(value===k?'selected':'')+'>'+esc(v)+'</option>').join('');
let tab='signals',items=[],selected=null,detail=null,step=0,search='',filter='',ticker='',origin='',generation=0;
let editing=null,job=null,busy=false;
function message(text='',err=false){
 $('status').className=err?'fail':'ok';$('status').textContent=text;
}
async function request(path,body){
 const config={cache:'no-store'};
 if(body)Object.assign(config,{method:'POST',headers:{'Content-Type':'application/json','X-Investor-Journal':'m2'},body:JSON.stringify(body)});
 const r=await fetch(path.startsWith('/')?path:base+'/'+path,config);
 const result=await r.json();
 if(!r.ok){
  const e=result.detail;
  if(Array.isArray(e)){
   const names={valid_until:'Срок действия',signals:'Сигналы',features:'Признаки',bars:'Число свечей',at:'Время',
    fraction:'Доля капитала',symbols:'Состав бумаг',metrics:'Метрики',price:'Цена',version:'Версия',model:'Модель',
    shares:'Количество акций',occurred:'Время сделки',parameters:'Параметры',reference:'Код исполнения'};
   throw Error(e.map(x=>{
    const label=names[x.loc.at(-1)]||'Поля записи';
    if(x.msg.startsWith('Value error, '))return x.msg.slice(13);
    if(x.type==='string_too_long')return label+' — не более '+x.ctx.max_length+' знаков';
    if(x.type==='too_short'||x.type==='missing'||x.type==='string_too_short')return label+' — заполните поле';
    if(x.type==='less_than_equal')return label+' — не больше '+x.ctx.le;
    if(x.type==='greater_than_equal')return label+' — не меньше '+x.ctx.ge;
    return label+' — проверьте значение и формат';
   }).join('. '));
  }
  throw Error(typeof e==='string'?e:'Запрос не выполнен');
 }
 return result;
}
function guard(fn){return (...args)=>Promise.resolve().then(()=>fn(...args)).catch(e=>message(e.message,true))}
function tools(){
 const n=items.filter(x=>x.kind==='issue').length;
 const tabs={signals:'Сигналы',experiments:'Эксперименты'};
 if(!archive){if(!example)tabs.legacy='Прежний архив';tabs.copies='Резервные копии'}
 if(example)tabs.tests='Приёмка';
 $('tabs').innerHTML=Object.entries(tabs).map(([key,title])=>'<button data-tab="'+key+'" aria-current="'+(tab===key)+'">'+title+
  (key==='signals'?'<span>'+n+'</span>':key==='experiments'?'<span>'+(items.length-n)+'</span>':'')+'</button>').join('');
 $('toolbar').innerHTML=(archive?'':btn('data-refresh','Обновить'))+
  (tab==='signals'?action('issue','Новая карточка','primary'):tab==='experiments'?action('experiment','Новый эксперимент','primary'):'');
}
async function refresh(openId=null){
 const token=++generation;
 const result=archive?{items:archive.records.map(r=>r.summary)}:await request('streams');
 if(token!==generation)return;
 items=result.items;
 selected=openId||selected;
 await show();
}
async function show(){
 generation++;tools();detail=null;
 if(tab==='tests')return acceptance();
 if(tab==='legacy')return legacy('SBER');
 if(tab==='copies')return showCopies();
 const ideas=tab==='signals';
 if(!items.some(x=>x.kind===(ideas?'issue':'experiment'))){
  $('screen').innerHTML=ideas?empty('Пока нет карточек','Создайте первую запись на основе данных М1. Можно начать с примеров в отдельном журнале.',
    example?'':'<a href="/journal?example=1">Открыть учебные карточки →</a>'):
    empty('Пока нет экспериментов','Сохраните замысел, состав бумаг и план оценки. Каждая попытка останется в истории.');
  return;
 }
 $('screen').innerHTML='<div class="filters"><input id="search" type="search" placeholder="Поиск по названию или коду" aria-label="Поиск" value="'+esc(search)+'">'+
 '<select id="ticker" aria-label="Бумага">'+options({'':'Все бумаги',SBER:'SBER',GAZP:'GAZP'},ticker)+'</select>'+
 '<select id="filter" aria-label="Решение">'+options({'':'Все решения',...(ideas?acts:verdict)},filter)+'</select>'+
 (ideas?'<select id="origin" aria-label="Источник">'+options({'':'Все режимы',current:'Выпуск при записи',reconstruction:'Реконструкция'},origin)+'</select>':'')+
 '<small id="count"></small></div><div class="split"><aside><div class="lead">'+(ideas?'Карточки по времени изменения':'История экспериментов')+'</div>'+
 '<div class="list" id="list"></div></aside><section id="detail" class="details"></section></div>';
 for(const key of ['search','ticker','filter','origin']){
  if($(key))$(key).oninput=guard(async()=>{
   search=$('search').value;ticker=$('ticker').value;filter=$('filter').value;origin=$('origin')?.value||'';
   await list();
  });
 }
 await list();
}
function ticket(x){
 const idea=x.kind==='issue';
 return '<button class="ticket" data-open="'+x.id+'" aria-current="'+(x.id===selected)+'"><div class="bar"><b>'+
  esc(idea?x.symbol:x.symbols.join(' · '))+'</b>'+(idea?statusTag(x.decision):tag(verdict[x.admission],'blue'))+'</div>'+
  '<span class="title">'+esc(x.title)+'</span><small>'+(idea?date(x.date)+' · '+origins[x.origin]:'Попыток — '+x.attempts)+'</small>'+
  '<small>'+(idea?'Версия '+x.revision+' · ':'')+'Записей — '+x.count+(x.quality==='observe'?' · Наблюдение':'')+'</small></button>';
}
async function list(){
 const entries=items.filter(x=>x.kind===(tab==='signals'?'issue':'experiment')&&(!ticker||(x.symbols||[x.symbol]).includes(ticker))&&
  (!filter||(x.decision||x.admission)===filter)&&(!origin||x.origin===origin)&&
  [x.title,x.id,x.symbol,x.date].join(' ').toLowerCase().includes(search.toLowerCase().trim()));
 $('count').textContent='Найдено — '+entries.length;
 if(!entries.some(x=>x.id===selected)){
  selected=(example&&tab==='signals'?entries.find(x=>x.revision>1):null)?.id||entries[0]?.id;
 }
 $('list').innerHTML=entries.map(ticket).join('');
 if(!selected){generation++;detail=null;$('detail').innerHTML=empty('Нет совпадений','Измените поиск или фильтры.');return}
 await openItem(selected);
}
async function openItem(id,scroll=false){
 const token=++generation;
 selected=id;detail=null;
 for(const b of document.querySelectorAll('.ticket'))b.setAttribute('aria-current',String(b.dataset.open===id));
 $('detail').innerHTML='<p>Проверяем историю…</p>';
 const data=archive?archive.records.find(r=>r.summary.id===id):await request('streams/'+id);
 if(token!==generation)return;
 if(!data||data.summary.id!==id)throw Error('Карточка недоступна');
 detail=data;step=data.events.length-1;drawDetail();
 if(scroll&&window.innerWidth<770)$('detail').scrollIntoView({block:'start'});
}
function brief(e){
 const b=e.body;
 switch(e.kind){
 case 'issue':return b.signals.map(s=>s.model).join(' · ');
 case 'revision':return b.reason;
 case 'portfolio':return b.conflict;
 case 'decision':return [acts[b.action],b.change,b.comment].filter(Boolean).join('. ');
 case 'outcome':return outcomes[b.status]+' · '+b.reason;
 case 'execution':return (b.corrects?'Исправление · ':'')+directions[b.side]+' · '+b.shares+' шт. · '+b.reference;
 case 'experiment':return b.idea;
 case 'attempt':return '№ '+b.number+' · '+attempts[b.status]+' · '+b.note;
 case 'admission':return verdict[b.verdict]+' · '+b.reason;
 }
}
function timeline(events){
 return box('История изменений','<p>Выберите запись, чтобы увидеть состояние на этот момент.</p><div class="timeline">'+events.map((e,i)=>
 '<button class="event" data-step="'+i+'" aria-current="'+(step===i)+'"><strong>'+(i+1)+'. '+labels[e.kind]+'</strong><small>'+stamp(e.saved_at)+
 '</small><small>'+origins[e.origin]+'</small><span>'+esc(brief(e))+'</span></button>').join('')+'</div>');
}
function showData(data){
 return box('Снимок М1',facts([['Инструмент',esc(data.identity)+' · '+data.board+' · '+data.interval],['Срез',stamp(data.as_of)],
 ['Закрытие дня',stamp(data.closed_at)],['Доступность',data.assumed?'Оценена по закрытию. Первое получение неизвестно':stamp(data.available_at)],
 ['Фиксация копии',stamp(data.observed)],['Календарь',esc(data.calendar)],['События',esc(data.events_version)],
 ['Состав',Object.entries(data.series).map(([k,v])=>esc(k)+' · '+v.count+' свечей').join('\n')]])+
 '<details><summary>Версии и отпечатки данных</summary>'+facts([['Снимок',esc(data.snapshot)],['Входные данные',esc(data.fingerprint)],
 ['Календарь',esc(data.calendar_hash)],['События',esc(data.events_hash)],['ISS',esc(data.iss_hash)]])+'</details>'+dump('Открыть использованные строки',data));
}
function signalBlock(s){
 return '<div class="block"><div class="bar"><h4>'+esc(s.model)+' · '+esc(s.version)+'</h4>'+tag(dir[s.direction],'blue')+'</div>'+
 facts([['Горизонт',esc(s.horizon)],['Вход',esc(s.entry)],['Выход',esc(s.exit)],['Отмена',esc(s.cancel)],['Действует до',stamp(s.valid_until)],
 ['Качество',esc(s.quality)],['Источник',esc(s.source)]])+'<details><summary>Параметры и признаки</summary>'+
 facts([['Параметры',mapText(s.parameters)],['Признаки',mapText(s.features)],['Код сигнала',esc(s.id)]])+'</details></div>';
}
function portfolioBlock(p){
 return box('Решение по портфелю',p?facts([['Текущая позиция',p.current_lots+' лот.'],['Желаемая',p.desired_lots+' лот.'],
  ['Ограничения',esc(p.constraints)],['Итог',p.final_lots+' лот. · '+number(p.rubles)+' ₽ · '+number(p.fraction*100)+' %'],
  ['Конфликт',esc(p.conflict)],['Сигналов',p.signals.length]])+'<p>Сохранённые значения внесены вручную.</p>':'<p>Решение по этой версии не записано.</p>');
}

function drawDetail(){
 const all=detail.events,events=all.slice(0,step+1),root=events[0],view=events.at(-1),b=root.body;
 const previous=step<all.length-1,edit=!(previous||archive);
 const find=(kind,data=events)=>data.findLast(x=>x.kind===kind);
 const banner=previous?notice('Показано состояние после записи '+(step+1)+' из '+all.length+'. '+btn('data-step="'+(all.length-1)+'"','К последней версии')):'';
 let main,panels;
 if(root.kind==='experiment'){
  const recent=events.findLast(r=>r.kind==='attempt'||r.kind==='admission');
  main=box('Эксперимент · '+short(root.id),'<h2>'+esc(b.idea)+'</h2>'+tag(verdict[recent?.body.verdict||'pending'],'blue')+
   facts([['Бумаги на '+date(b.universe_on),b.symbols.map(esc).join(', ')],['Версия кода',esc(b.code)],['Параметры',mapText(b.parameters)],
    ['Модель затрат',esc(b.cost_model)],['Периоды',b.periods.map(p=>esc(p.name)+' · '+date(p.start)+' — '+date(p.end)).join('\n')],
    ['Метрики',b.metrics.map(esc).join(', ')]])+(edit?group(action('attempt','Добавить попытку','primary')+action('admission','Решение о допуске')):''));
  panels=box('Попытки и допуск',events.slice(1).map(r=>'<div class="block"><b>'+esc(brief(r))+'</b>'+
    (r.kind==='attempt'?facts([['Версия',esc(r.body.code)],['Параметры',mapText(r.body.parameters)],['Метрики',mapText(r.body.metrics)]]):'')+
    '<small>'+stamp(r.saved_at)+'</small></div>').join('')||'<p>Попыток пока нет.</p>');
 }else{
  const release=events.findLast(r=>r.kind==='issue'||r.kind==='revision');
  const rev=events.filter(r=>r.kind==='issue'||r.kind==='revision').length;
  const current=events.slice(events.indexOf(release));
  const allocation=find('portfolio',current);
  const decision=find('decision',allocation?current.slice(current.indexOf(allocation)):current),outcome=find('outcome',current)?.body;
  const data=b.data,assess=data.checks,signals=release.body.signals;
  const trades=events.filter(r=>r.kind==='execution'&&!events.some(next=>next.body.corrects===r.id));
  const buttons=action('decision','Моё решение','primary')+action('revision','Пересмотр')+action('portfolio','Портфель')+
   action('outcome','Записать исход')+(root.origin==='current'?action('execution','Факт сделки'):'');
  const onTime=root.origin==='current'&&assess.status==='usable'&&data.available_at<=root.saved_at;
  main='<article class="box"><div class="bar"><div class="group">'+(onTime?tag('Своевременный выпуск','blue'):originTag(root.origin))+tag('Версия '+rev)+
   (rev>1?tag('Ручная правка','amber'):'')+'</div><small>Записано '+stamp(root.saved_at)+'</small></div>'+
   '<h2>'+esc(data.symbol)+' · '+signals.map(x=>esc(x.model)).join(' + ')+'</h2>'+
   stats([['Последний день',date(data.last)],['Закрытие',number(data.close)+' ₽'],['Решение',statusTag(decision?.body.action||'unanswered')]])+
   (assess.status!=='usable'?notice('<b>Только наблюдение.</b> '+assess.reasons.map(esc).join('. ')):
    '<p>'+tag('Проверка М1 пройдена','teal')+' На момент среза. Данные не обновляются внутри карточки.</p>')+
   (release.body.reason?'<p>Причина пересмотра — '+esc(release.body.reason)+'</p>':'')+
   (decision?'<p>'+esc(brief(decision))+' · '+stamp(decision.saved_at)+'</p>':'')+
   (edit?group(buttons):'')+'</article>';
  panels=box('Сигналы · '+signals.length,signals.map(signalBlock).join('')+
    (b.experiment?group(btn('data-link="'+b.experiment+'" data-version="'+b.experiment_version+'"','Связанный эксперимент →')):''))+
   portfolioBlock(allocation?.body||release.body.portfolio)+
   box('Исход по версии '+rev,outcome?facts([['Состояние',esc(outcomes[outcome.status])],['Правила',esc(outcome.rules)],
    ['Основание',esc(outcome.reason)],['Цены',outcome.prices.map(p=>stamp(p.at)+' · '+number(p.price)+' ₽').join('\n')||'—'],
    ['Расходы',outcome.expenses===null?'Не указаны':number(outcome.expenses)+' ₽'],['Результат',esc(outcome.result)]]):'<p>Исход ещё не зафиксирован.</p>')+
   box('Исполнения по карточке',trades.map(e=>'<div class="block"><b>'+esc(brief(e))+'</b><p>'+stamp(e.body.occurred)+' · '+number(e.body.price)+
    ' ₽ · расходы '+number(e.body.expenses)+' ₽</p><p>'+esc(e.body.comment)+'</p><small>Версия '+short(e.body.release)+'</small>'+
    (edit?group(btn('data-correct="'+e.id+'"','Исправить факт')):'')+'</div>').join('')||'<p>Записей о сделках нет. Решение человека сохраняется отдельно.</p>')+showData(data);
 }
 $('detail').innerHTML=banner+main+'<div class="lower"><div>'+panels+
  box('Выбранная запись','<p>'+esc(brief(view))+'</p>'+dump('Все поля и ссылки',view)+group(btn('data-export','Скачать историю до этой записи')))+
  '</div><div>'+timeline(all)+'</div></div>';
}
async function legacy(symbol){
 const id=++generation;
 $('screen').innerHTML='<div class="filters"><select id="oldSymbol" aria-label="Архивный инструмент">'+options({SBER:'SBER',GAZP:'GAZP',IMOEX2:'IMOEX2'},symbol)+'</select>'+
 '<small>Журнал сценариев · только чтение</small></div><div id="oldRows">Проверяем архив…</div>';
 $('oldSymbol').onchange=guard(()=>legacy($('oldSymbol').value));
 const {entries}=await request('/api/m2/archive/'+symbol);
 if(id!==generation)return;
 $('oldRows').innerHTML=box(symbol+' · записей '+entries.length,'<p>Исходный архив сохранён отдельно. У старых записей нет решений М2.</p>'+
  entries.map(e=>'<details class="block"><summary>'+date(e.as_of)+' · '+esc(({reconstruction:'Реконструкция',note:'Заметка',captured_now:'Фиксация'})[e.kind]||e.kind)+
  ' · '+short(e.id)+'</summary><p>'+esc(e.payload.note||e.payload.text||'')+'</p><pre>'+esc(JSON.stringify(e,null,2))+'</pre></details>').join(''));
}
async function showCopies(){
 const ticket=++generation;
 const {files}=await request('backups');
 if(ticket!==generation)return;
 $('screen').innerHTML='<div class="pair">'+box('Создать резервную копию','<p>Копия включает все версии карточек и сохранённые строки М1 в выбранном журнале. Прежний архив хранится отдельно.</p>'+
 group(btn('data-copy','Создать копию','primary')))+box('Восстановить в отдельный файл','<p>Проверим контрольные суммы и связи. Действующий журнал останется на месте.</p>'+
 (files.length?group('<select id="file" aria-label="Выберите копию">'+files.map(f=>'<option>'+esc(f)+'</option>').join('')+'</select>'+
 btn('data-restore','Восстановить копию')):'<p>В этом журнале пока нет копий.</p>'))+'</div><div id="copyResult"></div>';
}
async function copy(restore){
 const action=restore?'restore/'+encodeURIComponent($('file').value):'backups';
 const token=++generation;
 message('Идёт проверка целостности…');
 const data=await request(action,{});
 if(token!==generation)return;
 await showCopies();
 if(!$('copyResult'))return;
 message(restore?'Копия восстановлена и проверена. Рабочий файл не заменялся.':'Резервная копия создана и проверена.');
 $('copyResult').innerHTML=box(restore?'Результат восстановления':'Сохранённая копия',facts([
 ['Каталог журнала',(restore?'restored/':'backups/')+(example?'example/':'book/')],['Файл',esc(data.file)],['Историй',data.streams],
 ['Записей',data.events],['Отпечаток содержимого',esc(data.digest)]]));
}
function acceptance(){
 const rows=[
 ['Повтор задания','Повторное сохранение каждого из 19 исходных заданий вернуло тот же код записи. Дубликатов нет.'],
 ['Перезапуск','После перезапуска видны исходная карточка и история решений. Выберите SBER с двумя версиями.'],
 ['Связанный пересмотр','Откройте исходную запись и затем пересмотр. Уточнённое условие отмены видно только со второй версии.'],
 ['Происхождение','Сравните выпуск при записи, реконструкцию за 18 июля и последующую ручную правку.'],
 ['Независимость от кэша','В разделе «Снимок М1» доступны использованные строки, источники и контрольные суммы.'],
 ['Резервная копия','Восстановленная база содержит исходные карточки и изменения. В программе есть отдельная проверка копий.']
 ];
 $('screen').innerHTML='<div class="bar"><h2>Приёмка М2</h2>'+btn('data-review','Скачать мои решения','primary')+'</div>'+
 '<p>Примеры показывают проверку журнала. Решения по приёмке сохраняются в памяти вкладки до перезагрузки. Скачайте их в JSON.</p>'+
 '<div class="pair">'+rows.map(([k,v],i)=>'<article class="box"><h3>'+(i+1)+'. '+k+'</h3><p>'+v+'</p><label>Моя оценка<select data-review-field="decision" data-id="'+i+'">'+
 options({'Без решения':'Без решения','Принято':'Принято','Замечание':'Замечание'},reviews[i].decision)+'</select></label>'+
 '<label>Комментарий<textarea data-review-field="note" data-id="'+i+'" maxlength="3000">'+esc(reviews[i].note)+'</textarea></label></article>').join('')+'</div>'+
 (archive?dump('Проверка копии и число прежних записей',archive.verification):'');
 rows.forEach(([k],i)=>reviews[i].check=k);
}
const reviews=Array.from({length:6},()=>({decision:'Без решения',note:''}));
function saveJson(name,data){
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
 a.download=name+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1400);
}

const field=(name,label,value='',type='text',attributes='',optional=false)=>{
 const required=optional?'':' required';
 const wide=type==='area'?' wide':'';
 const values=' name="'+name+'" '+attributes+required;
 return '<label class="field'+wide+'">'+esc(label)+(type==='area'?'<textarea maxlength="2000"'+values+'>'+esc(value)+'</textarea>':
  '<input type="'+type+'" maxlength="2000"'+values+' value="'+esc(value)+'">')+'</label>';
};
const pick=(name,label,values,value='')=>'<label>'+esc(label)+'<select name="'+name+'">'+options(values,value)+'</select></label>';
const check=(name,label)=>'<label class="check"><input type="checkbox" name="'+name+'">'+esc(label)+'</label>';
const grid=html=>'<div class="formgrid">'+html+'</div>';
const block=(title,html,cls='')=>'<fieldset class="'+cls+'"><legend>'+esc(title)+'</legend>'+html+'</fieldset>';
const num=(name,label,value='',int=false,optional=false)=>field(name,label,value,'number','min="0" step="'+(int?'1':'any')+'"',optional);
function timeField(name,label,value='',optional=false){
 const attr='step="any" data-precise="'+esc(value)+'"';
 return field(name,label,value.slice(0,23),'datetime-local',attr,optional);
}
const mapField=(key,label,x={})=>field(key,label,Object.entries(x).map(([k,v])=>k+'='+JSON.stringify(v)).join('\n'),'area','',true);
const stampNow=()=>new Date(Date.now()+3*3600000).toISOString().slice(0,23);
function signalForm(s={}){
 return block('Сигнал',grid(field('model','Модель',s.model)+field('version','Версия модели',s.version)+
 pick('direction','Направление',dir,s.direction||'observe')+field('horizon','Горизонт',s.horizon)+
 field('entry','Условие входа',s.entry)+field('exit','Условие выхода',s.exit)+field('cancel','Условие отмены',s.cancel)+
 timeField('valid_until','Действует до, МСК',s.valid_until)+field('quality','Качество сигнала',s.quality)+
 field('source','Источник сигнала',s.source)+mapField('parameters','Параметры, по одному на строку',s.parameters)+
 mapField('features','Признаки, по одному на строку',s.features))+btn('data-remove','Убрать сигнал'),'signal');
}
function portfolioForm(p={}){
 return block('Итог по всем сигналам версии',grid(num('current_lots','Текущие лоты',p.current_lots,true)+
 num('desired_lots','Желаемые лоты',p.desired_lots,true)+num('final_lots','Итог в лотах',p.final_lots,true)+
 num('rubles','Сумма, ₽',p.rubles)+num('fraction','Доля капитала от 0 до 1',p.fraction)+
 field('constraints','Ограничения',p.constraints)+field('conflict','Конфликт и обоснование',p.conflict,'area')),'allocation');
}
function periodForm(){
 return block('Период',grid(field('name','Название')+field('start','Начало','','date')+field('end','Окончание','','date'))+btn('data-remove','Убрать период'),'period');
}
function formFields(kind,fix){
 const events=detail?.events||[];
 const release=events.findLast(e=>['issue','revision'].includes(e.kind));
 const exp=events[0]?.body;
 const lastPortfolio=events.findLast(r=>r.kind==='portfolio'&&r.body.release===release?.id)?.body||release?.body.portfolio;
 const hint='<p>Параметры, признаки и метрики вводите по одному на строку, например «окно=20». Пустое поле означает пустой набор.</p>';
 switch(kind){
 case 'issue':
 case 'revision':{
  const revising=kind==='revision';
  const data=revising?notice('Пересмотр сохраняет исходный срез. Предыдущие записи остаются в истории.')+
    field('reason','Что изменилось и почему','','area'):
    block('Снимок данных М1',grid(pick('symbol','Акция',{SBER:'SBER',GAZP:'GAZP'})+
    pick('mode','Происхождение',{current:'Выпуск при записи',reconstruction:'Реконструкция'})+
    timeField('at','На момент, МСК')+num('bars','Закрытых дневных свечей',20,true)+
    pick('experiment','Связанный эксперимент',{'':'Без эксперимента',...Object.fromEntries(items.filter(x=>x.kind==='experiment').map(x=>[x.id,x.title]))}))+
    '<p>От каких данных зависит сигнал</p>'+grid(check('index','Фильтр IMOEX2')+check('liquidity','Объём и оборот')+
    check('terms','Лот и шаг цены')+check('adjusted','Корпоративные действия'))+
    '<small>Сервер читает сохранённый снимок. При ограничениях М1 карточка останется под наблюдением.</small>');
  return data+hint+'<div id="signals">'+(revising?release.body.signals:[{}]).map(signalForm).join('')+'</div>'+
    group(btn('data-add="signal"','Добавить сигнал'))+check('has_portfolio','Добавить решение по портфелю')+portfolioForm(revising?lastPortfolio||{}:{});
 }
 case 'decision':return grid(pick('action','Выбор',acts,'unanswered')+field('change','Что изменить','','area')+field('comment','Комментарий','','area','',true))+
    '<p>Время решения фиксируется при сохранении. Выбор не создаёт запись о сделке.</p>';
 case 'portfolio':return notice('Запишите уже принятое решение. Программа не рассчитывает размер позиции.')+portfolioForm(lastPortfolio||{});
 case 'execution':{
  const t=fix?.body||{};
  return notice('Только запись состоявшегося исполнения. Для идентификации используйте локальный код без реквизитов счёта.')+
   grid(field('reference','Код исполнения',t.reference,'text',fix?'readonly':'')+timeField('occurred','Время сделки, МСК',t.occurred||stampNow())+
    pick('side','Сторона',directions,t.side)+num('shares','Количество акций, шт.',t.shares,true)+num('price','Цена, ₽',t.price)+
    num('expenses','Расходы, ₽',t.expenses)+field('comment','Комментарий',t.comment,'area','',true));
 }
 case 'outcome':{
  const o=events.findLast(e=>e.kind==='outcome'&&e.body.release===release.id)?.body||{};
  return grid(field('rules','Версия правил оценки',o.rules)+pick('status','Состояние',outcomes,o.status)+
   field('prices','Цены по порядку, одна на строку. Пример 2026-12-27T14:00=100',(o.prices||[]).map(r=>r.at+'='+r.price).join('\n'),'area','',true)+
   num('expenses','Расходы, ₽',o.expenses??'',false,true)+field('result','Результат',o.result??'','text','',true)+
   field('reason','Основание исхода',o.reason,'area'))+'<p>Для завершённого наблюдения нужны цены, расходы и результат. Пустые расходы остаются неизвестными.</p>';
 }
 case 'experiment':return grid(field('idea','Замысел','','area')+field('code','Версия кода')+
   field('universe_on','Состав бумаг на дату',stampNow().slice(0,10),'date')+check('SBER','SBER')+check('GAZP','GAZP')+
   field('cost_model','Модель затрат')+field('metrics','Метрики через запятую')+mapField('parameters','Параметры'))+
   hint+'<div id="periods">'+periodForm()+'</div>'+group(btn('data-add="period"','Добавить период'));
 case 'attempt':return grid(field('code','Версия кода',exp.code)+pick('status','Результат попытки',attempts)+
   mapField('parameters','Параметры',exp.parameters)+mapField('metrics','Метрики · '+exp.metrics.join(', '))+field('note','Что получилось','','area'))+hint;
 case 'admission':return grid(pick('verdict','Допуск',verdict)+field('reason','Основание','','area'))+'<p>Это запись решения. Она не включает стратегии и не меняет разрешения программы.</p>';
 }
}
function toggle(container,on){
 container.hidden=!on;
 for(const f of container.querySelectorAll('input,textarea,select,button'))f.disabled=!on;
}
function visibility(){
 const el=$('form').elements;
 if(el.mode)toggle(el.namedItem('at').closest('label'),el.mode.value==='reconstruction');
 if(el.action)toggle(el.change.closest('label'),el.action.value==='modify');
 if(el.has_portfolio)toggle($('form').querySelector('.allocation'),el.has_portfolio.checked);
}
function openForm(kind,fixId){
 if(archive||busy)return;
 const fresh=['issue','experiment'].includes(kind);
 if(!fresh&&(!detail||step!==detail.events.length-1))return;
 const fix=fixId?detail.events.find(x=>x.id===fixId):null;
 editing={kind,fix,previous:fresh?null:detail.summary.head};
 job=null;
 $('error').textContent='';
 $('formTitle').textContent=(example?'Пример · ':'')+(fix?'Исправить исполнение':formNames[kind]);
 $('sections').innerHTML=formFields(kind,fix);
 for(const f of $('sections').querySelectorAll('[data-precise]'))f.dataset.initial=f.value;
 if(kind==='revision'&&$('form').querySelector('[name="final_lots"]').value!=='')$('form').elements.has_portfolio.checked=true;
 visibility();$('editor').showModal();$('editor').scrollTop=0;
}
function values(element){
 const obj={};
 for(const f of element.querySelectorAll('input,textarea,select')){
  if(f.disabled)continue;
  obj[f.name]=f.type==='checkbox'?f.checked:
   f.dataset.precise&&f.dataset.initial===f.value?f.dataset.precise:f.value.trim();
 }
 return obj;
}
function lines(s){return s.split(/\r?\n/).filter(v=>v.trim()).map(line=>{
 const pos=line.indexOf('=');
 if(pos<=0||!line.slice(pos+1).trim())throw Error('Введите пары «название=значение» по одной на строку');
 return [line.slice(0,pos).trim(),line.slice(pos+1).trim()];
})}
function mapping(s){
 const a=lines(s).map(([key,val])=>{
  let value=val;
  try{value=JSON.parse(val)}catch{}
  if(value!==null&&typeof value==='object')throw Error('Используйте числа, текст или логические значения');
  return [key,value];
 });
 if(new Set(a.map(x=>x[0])).size!==a.length)throw Error('В списке повторяется название');
 return Object.fromEntries(a);
}
function allocation(){
 const p=values($('form').querySelector('.allocation'));
 for(const key of ['current_lots','desired_lots','final_lots'])p[key]=Number(p[key]);
 return p;
}
function formBody(){
 const {kind,fix}=editing,v=values($('form'));
 if(kind==='issue'||kind==='revision'){
  const signals=Array.from($('signals').children,node=>{
   const s=values(node);return {...s,features:mapping(s.features),parameters:mapping(s.parameters)};
  });
  const card={kind,signals,portfolio:v.has_portfolio?allocation():null};
  if(kind==='revision')return {...card,reason:v.reason};
  const {symbol,mode,at,index,terms,liquidity,adjusted}=v;
  return {...card,experiment:v.experiment||null,data:{symbol,mode,at:at||null,bars:Number(v.bars),index,terms,liquidity,adjusted}};
 }
 if(kind==='portfolio')return {kind,...allocation()};
 if(kind==='execution')return {kind,...v,shares:Number(v.shares),corrects:fix?.id||null};
 if(kind==='outcome')return {kind,...v,expenses:v.expenses||null,result:v.result||null,prices:lines(v.prices).map(([at,price])=>({at,price}))};
 if(kind==='experiment')return {kind,idea:v.idea,code:v.code,universe_on:v.universe_on,symbols:['SBER','GAZP'].filter(s=>v[s]),
  cost_model:v.cost_model,parameters:mapping(v.parameters),metrics:v.metrics.split(',').map(x=>x.trim()),
  periods:Array.from($('periods').children,values)};
 if(kind==='attempt')return {kind,...v,metrics:mapping(v.metrics),parameters:mapping(v.parameters)};
 return {kind,...v};
}

async function submit(e){
 e.preventDefault();
 if(busy||archive)return;
 let saved=false;
 try{
  const payload={previous:editing.previous,body:formBody()};
  const content=JSON.stringify(payload);
  if(job?.content!==content)job={id:crypto.randomUUID(),content};
  busy=true;$('submit').disabled=true;$('error').textContent='';$('submit').textContent='Проверяем и сохраняем…';
  $('sections').inert=true;
  const result=await request('events',{...payload,job:job.id});
  saved=true;$('editor').close();resetFilters();
  await refresh(result.stream);
  message(result.duplicate?'Эта запись уже сохранена. Повтора нет.':'Запись сохранена в '+(example?'учебном':'рабочем')+' журнале.');
 }catch(err){
  if(saved)message('Запись сохранена. Обновите список. '+err.message,true);
  else $('error').textContent=err.message;
 }finally{busy=false;$('submit').disabled=false;$('submit').textContent='Сохранить запись';$('sections').inert=false}
}
function resetFilters(){search=filter=ticker=origin='';selected=null}
$('form').onsubmit=submit;
$('form').onchange=visibility;
$('editor').oncancel=e=>{if(busy)e.preventDefault()};
document.addEventListener('input',e=>{
 const d=e.target.dataset;
 if(d.reviewField)reviews[d.id][d.reviewField]=e.target.value;
});
document.addEventListener('click',guard(async e=>{
 const b=e.target.closest('button');if(!b||busy)return;
 const d=b.dataset;
 if('close' in d){$('editor').close();return}
 if(d.tab){message();resetFilters();tab=d.tab;await show();return}
 if('refresh' in d){message();await refresh();return}
 if(d.open){message();await openItem(d.open,true);return}
 if('step' in d){step=Number(d.step);drawDetail();$('detail').scrollIntoView({block:'start'});return}
 if(d.link){
  resetFilters();tab='experiments';selected=d.link;await show();
  if(detail?.summary.id===d.link){
   const i=detail.events.findIndex(x=>x.id===d.version);
   if(i>=0){step=i;drawDetail()}
  }
  return;
 }
 if(d.form){openForm(d.form);return}
 if(d.correct){openForm('execution',d.correct);return}
 if(d.add){const sig=d.add==='signal';$(sig?'signals':'periods').insertAdjacentHTML('beforeend',sig?signalForm():periodForm());return}
 if('remove' in d){
  const row=b.closest('fieldset');
  if(row.parentElement.children.length>1)row.remove();
  else $('error').textContent='Оставьте хотя бы одну запись';
  return;
 }
 if('export' in d){saveJson('Investor-M2-'+detail.summary.id,{example,events:detail.events.slice(0,step+1)});return}
 if('review' in d){saveJson('Investor-M2-review',{decisions:reviews,streams:items.map(x=>x.head)});return}
 if('copy' in d||'restore' in d){
  b.disabled=true;
  try{await copy('restore' in d)}finally{b.disabled=false}
 }
}));
if(!archive)$(example?'example':'work').setAttribute('aria-current','true');
$('context').innerHTML=example?notice('<b>Учебный журнал.</b> Карточки основаны на копиях М1. Сигналы, решения и сделки вымышлены. '+
 (archive?'Файл доступен для чтения.':'Все изменения остаются в примерах.')):'';
const linked=new URLSearchParams(location.search).get('stream');
guard(refresh)(!archive&&/^[a-f0-9]{32}$/.test(linked||'')?linked:null);
