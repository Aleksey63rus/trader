'use strict';
const el = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const dateRu = value => value.split('-').reverse().join('.');
const num = (x,d=2) => x.toLocaleString('ru-RU',{minimumFractionDigits:d,maximumFractionDigits:d});
const money = x => num(x,panel.decimals) + (panel.unit === 'RUB' ? ' ₽' : ' п.');
const names = {SBER:'Сбербанк', IMOEX:'Индекс Мосбиржи'};
const ranks = ['Основной сценарий','Второй сценарий','Третий сценарий'];
const states = {
  active:'В силе', expired:'Проверка завершена', target_first:'Цель достигнута', invalidated:'Отменён',
  ambiguous:'Порядок неизвестен', no_target:'Нет цели', already_reached:'Уровни пройдены',
  completed_structure:'Завершённая форма разметки', diagnostic:'Разметка', missing_level:'Нет границы'
};
const reasons = {
  expired:'Срок прежней исследовательской проверки завершён.',
  target_first:'Цена достигла цели раньше отмены.',
  invalidated:'Цена пересекла границу отмены или коснулась её, когда этого было достаточно.',
  ambiguous:'Оба уровня пройдены в один день. Каким был порядок, по дневной свече установить нельзя.',
  no_target:'Программа пока не нашла подходящую цель в этом направлении.',
  already_reached:'До расчёта цена уже достигала всех подходящих уровней этой разметки.',
  completed_structure:'Предполагаемая разметка имеет завершённую форму. Прогноз по ней не выдавался.',
  missing_level:'Нет подходящей границы отмены для проверки этой цели.',
  diagnostic:'Есть только пояснение к графику.'
};
let data, panel, selected, size = 220, pending;

function setStatus(text) {
  el('message').textContent = text;
  el('result').hidden = Boolean(text);
}

function headline(e) {
  const heading = e.direction === 'up' ? 'Рост' : 'Снижение';
  if (e.status === 'completed_structure') return e.direction==='up'?'Рост завершился':'Снижение завершилось';
  return heading + (e.target ? ' до '+money(e.target) : ' без цели');
}

function card(e,index) {
  const up = e.direction === 'up';
  const button = document.createElement('button');
  button.className = 'card';
  button.innerHTML = `<span class="cardhead"><b>${ranks[e.rank-1]}</b><span class="state ${esc(e.status)}">${esc(states[e.status] || 'Сведения о сценарии')}</span></span>
    <span class="target"><svg width="23" height="23" class="${e.direction}" viewBox="0 0 24 24" aria-hidden="true">
      <path d="M3 18 20 4M7 4H20V17" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" transform="${up?'':'translate(0 24) scale(1 -1)'}"/></svg>
      ${headline(e)}</span>
    <span class="muted">${e.status==='active' ? 'Оценка вероятности пока не проверена' :
      e.ended ? 'Проверка завершена '+dateRu(e.ended) : 'Прогноз не выдавался'}</span>`;
  button.onclick = () => select(index);
  return button;
}

function historyInfo(e) {
  const stats = e.historical;
  if (!stats) return '';
  const active = e.status === 'active';
  const history = stats.n ? `<p>Похожих случаев — <b>${stats.n}</b>. Цель достигнута раньше отмены в <b>${stats.hits}</b> из них.</p>
    <details><summary>Из чего сложился результат</summary>
      <p>Сначала отмена — ${stats.invalidated}. Без достижения цели и без отмены — ${stats.expired}. Неизвестный порядок событий — ${stats.ambiguous}.</p>
      <p>История с ${dateRu(stats.from)} по ${dateRu(stats.knownThrough)}. Окна проверки не пересекаются.</p>
      <p>Сравниваем тот же инструмент, вид волны, стадию, направление, роль при выпуске и правило отмены. Расстояния до обеих границ сопоставляем с обычным дневным изменением цены.</p>
      ${stats.ambiguous?`<p>Если во все неоднозначные дни первой была цель, число успехов достигло бы ${stats.hits+stats.ambiguous} из ${stats.n}.</p>`:''}
    </details>` : '<p>К дате выпуска не было похожих случаев с завершённой проверкой.</p>';
  return `<div class="probability"><h3>${active?'Вероятность пока неизвестна':'Что было известно при выпуске'}</h3>
    ${stats.n?'<p>Недостаточно данных для оценки вероятности. Похожих случаев пока мало.</p>':''}${history}</div>`;
}

function facts(e) {
  const active = e.status === 'active';
  const issued = e.elapsed !== null;
  const touch = e.boundary === 'touch';
  const cancel = e.direction==='up'?'опустится ниже':'поднимется выше';
  const fired = e.direction==='up'?'опустилась ниже':'поднялась выше';
  const text = e.status==='invalidated' ? (touch?'Цена достигла уровня отмены.':`Цена ${fired} ${money(e.cancel)}.`) : reasons[e.status];
  const heading = active ? `Достигнет ли цена ${money(e.target)} раньше отмены?` : states[e.status];
  const weekly = e.weekly==='PASS'?'Недельная разметка совместима с этим вариантом.':
    e.weekly==='FAIL'?'Недельная разметка расходится с этим вариантом.':'Для сравнения с недельным графиком недостаточно данных.';
  const score = v => v == null ? 'нет данных' : num(v);
  el('facts').innerHTML = `<div class="eyebrow">${ranks[e.rank-1]} · ${dateRu(e.issued)}</div>
    <h2>${heading}</h2>
    ${active ? '' : `<p>${text}</p>`}
    ${issued ? `<div class="levels">
      <div class="up"><span>Цель</span><b>${money(e.target)}</b></div>
      <div class="down"><span>Отмена</span><b>${money(e.cancel)}</b></div>
      </div>
      ${active?`<p>Сценарий отменится, если цена ${touch?'коснётся уровня '+money(e.cancel)+' или пройдёт его.':cancel+' '+money(e.cancel)+'. Касание допустимо.'}</p>`:''}
      <p class="muted">Цена при выпуске — ${money(e.initialClose)}</p>
      ${panel.asOf!==e.issued?'<button class="plain" id="issued">Перейти к дате прогноза →</button>':''}` : ''}
    ${e.variants>1?`<p>К одному исходу ведут несколько разметок. Учитываем его один раз.</p>`:''}
    ${historyInfo(e)}
    <details><summary>Как получена разметка</summary>
      <p>Импульс, волна ${esc(e.wave)}. ${weekly} ${panel.weeklyConfirmed?'':'Структура недельной волны пока не подтверждена.'}</p>
      <p>При первом показе разметки ${dateRu(e.scoredAt)} совпадение проверенных признаков составило ${score(e.score)} из 1. Полнота проверки с учётом веса признаков — ${score(e.coverage)} из 1.</p>
      <p>Эти баллы задают порядок вариантов. По ним нельзя определить шанс достижения цели.</p>
      ${e.initialRole!==e.role?`<p>При выпуске этот вариант был ${e.initialRole==='primary'?'основным':'дополнительным'}. Смена места не начинает разметку заново.</p>`:''}
    </details>`;
  if (el('issued')) el('issued').onclick = () => load(panel.symbol,e.issued,e.key);
}

function renderChart() {
  const e = panel.scenarios[selected];
  const candles = data.candles.slice(-size);
  const first = candles[0][0], last = panel.asOf;
  const x = candles.map(c=>c[0]);
  const labeled = e.points.map((p,i)=>[p[0], p[1], i?String(i):'', i]);
  const visible = labeled.filter((p,i,all)=>{
    if (p[0]>=first && p[0]<=last) return true;
    const previous = i ? all[i-1][0] : '';
    const following = i+1<all.length ? all[i+1][0] : '';
    return (p[0]<first && following>=first) || (p[0]>last && previous<=last);
  });
  const traces = [{
    type:'candlestick', x, open:candles.map(c=>c[1]),high:candles.map(c=>c[2]),
    low:candles.map(c=>c[3]),close:candles.map(c=>c[4]),name:'Цена',
    increasing:{line:{color:'#098470',width:1.3},fillcolor:'#19967d'},
    decreasing:{line:{color:'#ce5944',width:1.3},fillcolor:'#d56853'},
    hoverinfo:'text',text:candles.map(([t,o,h,l,c])=>`<b>${dateRu(t)}</b><br>Открытие  ${money(o)}<br>Максимум  ${money(h)}<br>Минимум  ${money(l)}<br>Закрытие  ${money(c)}`)
  }];
  if (visible.length) traces.push({
    type:'scatter',x:visible.map(p=>p[0]),y:visible.map(p=>p[1]),mode:'lines+markers+text',
    line:{color:'#436aad',width:2}, marker:{size:8,line:{color:'white',width:1}},
    text:visible.map(p=>p[2]),textposition:visible.map((p,i,all)=>{
      const y=p[1], prev=i?all[i-1][1]:y, next=i+1<all.length?all[i+1][1]:y;
      return (y<=prev && y<=next)?'bottom center':'top center';
    }),textfont:{color:'#24497e',size:13},cliponaxis:false,
    hoverinfo:'text',hovertext:visible.map(p=>`Поворот ${p[3]} · ${dateRu(p[0])}<br>${money(p[1])}`)
  });
  const low = candles.map(c=>c[3]), high = candles.map(c=>c[2]);
  let min = Math.min(...low), max = Math.max(...high);
  const span = Math.max(max-min, Math.abs(max)*0.02, 1);
  const show = el('levels').checked && e.cancel!=null;
  if (show) {
    [e.cancel, e.target].forEach(value => {
      if (value==null) return;
      if (value >= min - span*0.2 && value <= max + span*0.2) {
        min = Math.min(min, value);
        max = Math.max(max, value);
      }
    });
  }
  const pad=(max-min)*0.085 || 1;
  const shapes=[],annotations=[];
  for (const [value,color,name] of [[e.target,'#087965','Цель'],[e.cancel,'#ad4832','Отмена']]) {
    if (e.cancel==null || value < min-pad || value > max+pad) continue;
    shapes.push({type:'line',xref:'paper',x0:0,x1:1,y0:value,y1:value,line:{color,width:1.5,dash:'dash'}});
    annotations.push({xref:'paper',x:0,xanchor:'left',y:value,yanchor:value>panel.close?'bottom':'top',
      text:`${name}  ${num(value)}`,font:{size:12,color},bgcolor:'rgba(255,255,255,.94)',showarrow:false});
  }
  if (e.cancel!=null && e.issued>=first) shapes.push({type:'line',x0:e.issued,x1:e.issued,yref:'paper',
    y0:0,y1:1,line:{width:1.5,color:'#536876',dash:'dot'}});
  el('goalKey').hidden = el('cancelKey').hidden = e.cancel==null;
  el('issueKey').hidden = e.cancel==null || e.issued<first;
  el('levels').disabled = e.cancel==null;
  const day = 86400000;
  const layout = {showlegend:false, autosize:true,margin:{t:16,b:34,l:6,r:65},separators:', ',
    font:{family:'Segoe UI, Arial, sans-serif',size:12,color:'#536876'},shapes,annotations,
    hoverlabel:{bgcolor:'#153643',font:{color:'#ffffff',size:13},align:'left'},
    xaxis:{type:'date',range:[Date.parse(first)-2*day,Date.parse(last)+2*day],rangeslider:{visible:false},
      tickformat:'%d.%m.%Y',hoverformat:'%d.%m.%Y',nticks:innerWidth<650?3:7,showgrid:false},
    yaxis:{side:'right',range:[min-pad,max+pad],tickformat:'.2f',gridcolor:'#e5ecee',zeroline:false},
    dragmode:'zoom',hovermode:'closest'};
  if (!window.Plotly) {
    el('chart').textContent='Не удалось загрузить график. Условия сценария указаны рядом.';
    return;
  }
  Plotly.react('chart',traces,layout,{responsive:true,locale:'ru',displayModeBar:false,showTips:false,
    displaylogo:false,scrollZoom:false,doubleClick:'reset'});
}

function select(index) {
  selected=index;
  [...el('cards').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(index===i)));
  facts(panel.scenarios[index]);
  renderChart();
}

function pressed(id, value) {
  el(id).querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(Object.values(b.dataset)[0]===value)));
}

function display(prefer) {
  el('name').textContent = names[panel.symbol] || panel.symbol;
  el('ticker').textContent = panel.symbol;
  el('asOf').textContent = 'Закрытие · '+dateRu(panel.asOf);
  el('lastClose').textContent = money(panel.close);
  const yesterday = Array.isArray(data.candles) && data.candles.length > 1 ? data.candles.at(-2)[4] : null;
  if (yesterday) {
    const change = (panel.close/yesterday-1)*100;
    el('change').textContent = (change>0?'+':'')+num(change)+' % за день';
    el('change').className = change>0?'up':change<0?'down':'';
  } else {
    el('change').textContent = 'нет предыдущей свечи';
    el('change').className = '';
  }
  Object.assign(el('date'), {min:data.first,max:data.last,value:panel.asOf});
  el('dayText').textContent = dateRu(panel.asOf);
  el('prev').disabled = !data.previous;
  el('next').disabled = el('latest').disabled = !data.next;
  pressed('symbols',panel.symbol);
  pressed('bars',String(size));
  // Архивный IMOEX не является активным IMOEX2 и не имеет рабочего графика.
  el('full').hidden = panel.symbol !== 'SBER';
  if (panel.symbol === 'SBER') el('full').href = '/chart/SBER/view';
  el('source').textContent = `Архив Мосбиржи до ${dateRu(data.last)} · В расчёте ${num(data.analysis_bars,0)} дневных свечей · Цены без поправок на выплаты.`;
  el('cards').replaceChildren(...panel.scenarios.map(card));
  if (!panel.scenarios.length) return setStatus('На эту дату подходящих сценариев нет.');
  setStatus('');
  let index = panel.scenarios.findIndex(e=>e.key===prefer);
  if(index<0) index = panel.scenarios.findIndex(e=>e.status==='active');
  select(Math.max(0,index));
  history.replaceState(null,'',`/scenarios?symbol=${panel.symbol}&as_of=${panel.asOf}`);
}

async function load(symbol, asOf, prefer) {
  pending?.abort();
  const controller = new AbortController();
  pending=controller;
  setStatus('Загружаем дневные свечи и сценарии…');
  el('prev').disabled=el('next').disabled=true;
  el('latest').disabled=false;
  pressed('symbols',symbol);
  try {
    const query = new URLSearchParams();
    if(asOf) query.set('as_of',asOf);
    const res = await fetch('/api/scenarios/'+encodeURIComponent(symbol)+'?'+query,{signal:controller.signal});
    const payload = await res.json();
    if(pending!==controller) return;
    if(!res.ok) return setStatus(typeof payload.detail==='string' ? payload.detail : 'Не удалось найти расчёт за эту дату.');
    const p=payload.scenario_panel, last=Array.isArray(payload.candles) ? payload.candles.at(-1) : null;
    if(!last) return setStatus('В ответе нет свечей.');
    if(p && (p.policy!=='level-until-event-v1' || p.horizon!==null))
      return setStatus('Для новой логики сценариев перезапустите приложение.');
    if(!p || p.demo!==false || p.symbol!==symbol || p.asOf!==last[0] ||
       (asOf && p.asOf!==asOf) || p.close!==last[4]) return setStatus('Дата или цена графика не совпадает с расчётом.');
    data=payload;
    panel=p;
    display(prefer);
  } catch(err) {
    if(err.name!=='AbortError') setStatus('Не удалось показать расчёт. Обновите страницу или выберите другую дату.');
  }
}
const symbolNow = () => el('symbols').querySelector('[aria-pressed=true]').dataset.symbol;
el('symbols').querySelectorAll('button').forEach(b=>b.onclick=()=>load(b.dataset.symbol));
el('bars').querySelectorAll('button').forEach(b=>b.onclick=()=>{
  size=Number(b.dataset.size);pressed('bars',String(size));renderChart();
});
el('help').onclick=()=>document.querySelector('dialog').showModal();
el('prev').onclick=()=>{ if(!panel||!data) return; load(panel.symbol,data.previous,panel.scenarios[selected] && panel.scenarios[selected].key); };
el('next').onclick=()=>{ if(!panel||!data) return; load(panel.symbol,data.next,panel.scenarios[selected] && panel.scenarios[selected].key); };
el('latest').onclick=()=>load(symbolNow());
el('date').onchange=()=>{
  el('date').blur();
  el('dayText').textContent=el('date').value ? dateRu(el('date').value) : 'Выбрать дату';
  load(symbolNow(),el('date').value);
};
el('levels').onchange=renderChart;
el('reset').onclick=()=>{Plotly.purge('chart');renderChart()};
const params = new URLSearchParams(location.search);
load(params.get('symbol')==='IMOEX'?'IMOEX':'SBER',params.get('as_of'));
fetch('/api/instruments').then(response=>{
  if(!response.ok) throw new Error('Список инструментов не загрузился.');
  return response.json();
}).then(payload=>{
  const box=document.getElementById('live');
  if(!box) return;
  const items=(payload.instruments||[]).filter(item=>item.loaded);
  box.replaceChildren();
  if(!items.length) return;
  const caption=document.createElement('p');
  caption.textContent='Полная история:';
  box.appendChild(caption);
  items.forEach((item, index)=>{
    if(index) box.appendChild(document.createTextNode(' · '));
    const link=document.createElement('a');
    link.href=item.chart || ('/chart/'+encodeURIComponent(item.symbol)+'/view');
    link.textContent=item.name || item.symbol || '';
    box.appendChild(link);
  });
}).catch(()=>{
  const box=document.getElementById('live');
  if(box) box.textContent='Список полной истории сейчас недоступен.';
});
