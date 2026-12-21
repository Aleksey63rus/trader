/*
 * Панель сценариев. Работает без сети и внешних библиотек.
 * Данные передаются свойством .data. Условия расчёта описаны в Задание.md.
 */
(() => {
'use strict';
if(typeof customElements!=='undefined' && customElements.get('wave-scenarios-ru')) return;
const fmt = (x,d=2)=>Number(x).toLocaleString('ru-RU',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct = x=> x===0?'0 %':x===1?'100 %':x<0.005?'< 1 %':x>=0.995?'> 99 %':fmt(x*100,0)+' %';
const validDate = s=>typeof s==='string' && /^\d{4}-\d{2}-\d{2}$/.test(s) &&
   Number.isFinite(Date.parse(s)) && new Date(s).toISOString().slice(0,10)===s;
const day = s=>s.split('-').reverse().join('.');
const esc = value => String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const price = x=>Number.isFinite(x) && x>0;
const units = {RUB:'₽',POINT:'п.'};
const ru = {
  unverified:'Проверка на новых данных ещё не завершена.',
  insufficient:'Недостаточно данных для оценки вероятности.',
  inactive:'Сценарий уже не действует.',
  no_target:'Нет подходящей цели для проверки.',
  unknown_history:'Для сценария без фиксированного срока проверенной оценки пока нет.',
  already_hit:'Цена уже достигала подходящих уровней внутри разметки.',
  missing_level:'Для этого сценария не задан уровень отмены.',
  pending:'Проверка ещё идёт.',
  uncertain:'Разброс результатов слишком велик для надёжной оценки.',
  archive:'Для этого разбора нет оценки, рассчитанной на указанную дату.',
  inconsistent:'Проверьте цены, дату расчёта и результаты проверки.',
  out_of_range:'В истории нет достаточно похожих условий.',
  diagnostic:'Условия или дата первого прогноза не подтверждены. Уровни показаны для ознакомления.',
  complex_rules:'Для этой модели нужны дополнительные условия отмены. Численная оценка пока недоступна.',
  completed_structure:'Предполагаемая разметка имеет завершённую форму; её внутреннее строение может быть не подтверждено. Прогноз по ней не выдавался.',
  target_first:'Цена достигла цели раньше отмены.',
  invalidated:'Сценарий отменён.',
  expired:'Срок прежней исследовательской проверки завершён.',
  ambiguous:'Цена достигла обоих уровней за один день. Порядок событий неизвестен.'
};
function validScenario(e,d) {
  const close = price(e?.initialClose) ? e.initialClose : d.close;
  return e && typeof e.key==='string' && /^[A-Za-z0-9_-]{1,100}$/.test(e.key) &&
         ['up','down'].includes(e.direction) && price(e.target) && price(e.cancel) &&
         (e.direction==='up'?e.target>close && e.cancel<=close :e.target<close && e.cancel>=close) &&
         ['strict','touch'].includes(e.boundary) && (e.boundary!=='touch'||e.cancel!==close);
}
function assessment(e,d) {
  const none=reason=>({reason:Object.hasOwn(ru,reason)?ru[reason]:ru.unverified});
  if(e.status!=='active') return none(e.status);
  if(!validScenario(e,d))return none('inconsistent');
  const a=e.estimate;
  if(!a) return none('unknown_history');
  if (a.eventKey!==e.key || a.asOf!==d.asOf || a.snapshot!==d.snapshot ||
      d.policy!=='level-until-event-v1' || a.policy!==d.policy || a.horizon!==null ||
      !validDate(a.knownThrough) || a.knownThrough>d.asOf ||
      a.target!==e.target || a.cancel!==e.cancel || a.boundary!==e.boundary ||
      a.direction!==e.direction || a.symbol!==d.symbol || a.demo!==d.demo)
      return none('inconsistent');
  if(!Number.isSafeInteger(a.n)||a.n<1||!Number.isSafeInteger(a.hits)||a.hits<0||a.hits>a.n)
      return none('insufficient');
  if(a.state==='frequency')return {history:a,reason:none(a.reason).reason};
  if(a.state!=='validated'||a.passed!==true) return none(a.reason||'unverified');
  if(!Number.isFinite(a.p)||a.p<=0||a.p>=1||!Number.isFinite(a.lo)||!Number.isFinite(a.hi)||
     !(0<=a.lo && a.lo<=a.p && a.p<=a.hi && a.hi<=1) || a.lo===a.hi ||
     !Number.isSafeInteger(a.testN)||a.testN<1)return none('inconsistent');
  return {estimate:a,history:a};
}
if(typeof module!=='undefined' && module.exports && typeof HTMLElement==='undefined'){
  module.exports = {assessment,validDate,pct,validScenario};return;
}
const lightStyle=`
:host{display:block;container-type:inline-size;font:15px/1.47 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;color:#192e3d;font-variant-numeric:tabular-nums;--faint:#526879;--blue:#0b5970;--line:#d9e2e6;--tint:#edf6f7;--green:#077366;--warm:#a94429;color-scheme:light}
*{box-sizing:border-box} h2,h3,p,ul{margin:0} b,strong,h3{font-weight:650} 
.frame{background:#fff;border:1px solid var(--line);border-radius:18px;overflow:hidden;box-shadow:0 4px 10px #223b4e04}
.cap{display:flex;justify-content:space-between;gap:12px;align-items:center;padding:22px 25px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.ticker{display:flex;align-items:center;gap:11px;flex-wrap:wrap} .symbol{font-size:20px;font-weight:700;letter-spacing:-.4px}
.tag{background:#edf1f5;color:#475d70;border-radius:7px;padding:4px 9px;font-weight:600;font-size:13px}
.stamp,.hint,.description{color:var(--faint);font-size:14px}.stamp b{color:#182e3d}
.demo{background:#fff0ce;color:#78420a;padding:11px 25px;font-size:14px;font-weight:600;border-bottom:1px solid #edd9b0}
.layout{display:grid;grid-template-columns:minmax(0,42%) minmax(0,1fr)}
.choices{padding:22px 22px 21px;border-right:1px solid var(--line);background:#fbfcfd}
h2{font-size:19px;font-weight:660;letter-spacing:-.3px;line-height:1.3}
.choices>.hint{margin:5px 0 16px}.list{display:grid;gap:9px}
button{font:inherit;border:1px solid var(--line);border-radius:12px;background:white;text-align:left;color:inherit;cursor:pointer;padding:14px 15px;width:100%;transition:background .12s,border-color .12s}
button:hover{border-color:#78a9b6}button[aria-pressed=true]{border-color:#16728a;background:var(--tint);box-shadow:inset 3px 0 #16728a}
button:focus-visible,summary:focus-visible{outline:3px solid #e39539;outline-offset:2px}
.head{font-size:13px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;color:var(--faint);margin-bottom:4px}
.chosen .head{color:var(--blue)}.head b{font-size:13px}
.main{display:flex;align-items:center;justify-content:space-between;gap:6px 8px;flex-wrap:wrap}
.what{font-size:18px;letter-spacing:-.38px;font-weight:650}.chance{font-size:20px;color:#07566b;line-height:1.2;font-weight:700}
.chance.empty{font-size:13px;color:var(--faint);font-weight:500}
.arrow{font-size:20px;margin-right:4px;color:var(--green)} .arrow.down{color:var(--warm)}
.choices>p.last{font-size:13px;margin:16px 1px 0;color:var(--faint)}
.detail{padding:23px 26px}.title{font-weight:600;color:var(--blue);font-size:14px}.answer{font-size:clamp(21px,2.7vw,29px);line-height:1.18;font-weight:650;letter-spacing:-.65px;margin:6px 0 10px}
.desc{line-height:1.5;margin:0 0 14px}.prob{font-size:34px;letter-spacing:-.9px;font-weight:700}
.data{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 12px;margin-bottom:7px}
.distance{color:var(--blue);font-weight:600;white-space:nowrap}.line{border-top:1px solid var(--line);margin:17px 0}
ul{padding-left:18px;margin-top:8px}li{margin:6px 0}li::marker{color:#197b8d} 
.levels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:17px 0}
.level{padding:10px 0 3px;border-top:3px solid var(--line)}.level.goal{border-color:#198470}.level.stop{border-color:#c36247}
.level span{display:block;font-size:13px;color:var(--faint)}.level b{font-size:18px;letter-spacing:-.3px;display:block;margin-top:2px}
.level.goal b{color:#076356}.level.stop b{color:#993f28}
details{border-top:1px solid var(--line);padding:15px 25px}summary{cursor:pointer;font-weight:600;color:var(--blue);font-size:14px}
details p{font-size:14px;margin:9px 0;color:#3e5667;max-width:94ch}
.past{font-size:14px;margin-top:12px;color:#385869;border-left:3px solid #aacea9;padding-left:10px}
.blank{padding:24px;background:#fff;border-radius:12px}
@container (max-width:840px){.layout{display:block}.choices{border-right:0;border-bottom:1px solid var(--line)}.detail,.cap,.choices,details{padding:14px 16px}.demo{padding:12px 16px}.choices>.hint{margin-bottom:12px}.choices>p.last{margin-top:12px}button{padding:12px 13px}.what{font-size:16px}.answer{font-size:22px}}
@media(max-width:840px){.layout{display:block}.choices{border-right:0;border-bottom:1px solid var(--line)}.detail,.cap,.choices,details{padding:18px}.demo{padding:12px 18px}.choices>.hint{margin-bottom:12px}.choices>p.last{margin-top:12px}button{padding:12px 13px}}
@media(max-width:490px){.levels{gap:8px}.level b{font-size:15px}.level span{font-size:12px}.detail,.choices,.cap,details{padding:15px}.what{font-size:16px}.answer{font-size:23px}.main{gap:3px 6px}.head{font-size:12px}.symbol{font-size:18px}.stamp{font-size:13px}.title{font-size:13px}.cap{gap:7px}.level b{overflow-wrap:anywhere}.hint,.desc{font-size:14px}}
`;
const darkStyle=lightStyle
  .replace('color:#192e3d','color:#e8edf5')
  .replace('color-scheme:light','color-scheme:dark')
  .replaceAll('#fff','#0d1626')
  .replace('--faint:#526879','--faint:#93a0b5')
  .replace('--line:#d9e2e6','--line:#243044')
  .replace('--tint:#edf6f7','--tint:#173049')
  .replace('background:#fbfcfd','background:#10192a')
  .replace('background:white','background:#10192a')
  .replace('color:#182e3d','color:#e8edf5')
  .replace('#edf1f5','#1b2c46')
  .replace('#475d70','#c5d0de')
  .replace('#3e5667','#c5d0de')
  .replace('#385869','#c5d0de')
  .replace('--blue:#0b5970','--blue:#9ec5ff')
  .replace('.chance{font-size:20px;color:#07566b','.chance{font-size:20px;color:#7dd3fc')
  .replace('.level.goal b{color:#076356}','.level.goal b{color:#26a69a}')
  .replace('.level.stop b{color:#993f28}','.level.stop b{color:#ef5350}');
class WaveScenariosRu extends HTMLElement{
  constructor(){super();this.attachShadow({mode:'open'});this._current=0;this._userPick=false}
  set data(data){
    const keys=value=>value&&Array.isArray(value.scenarios)?value.scenarios.map(item=>item&&item.key).join('|'):'';
    if(keys(this._data)!==keys(data))this._current=0;
    this._data=data;
    const count=data&&Array.isArray(data.scenarios)?data.scenarios.length:0;
    if(this._current>=count)this._current=0;
    this.draw();
  }
  connectedCallback(){if(this._data)this.draw()}
  draw(){
    const root=this.shadowRoot,d=this._data;
    const style=this.getAttribute('theme')==='dark'?darkStyle:lightStyle;
    root.innerHTML='<style>'+style+'</style>';
    const blank=s=>root.innerHTML+='<p class="blank">'+s+'</p>';
    if(!d||!Array.isArray(d.scenarios)||!d.scenarios.length)return blank('На эту дату подходящих сценариев нет.');
    if(d.policy!=='level-until-event-v1'||d.horizon!==null)return blank('Для новой логики сценариев перезапустите приложение.');
    if(typeof d.symbol!=='string'||!/^([A-Z0-9._-]{1,18})$/.test(d.symbol)||
       !validDate(d.asOf)||!price(d.close)||!Object.hasOwn(units,d.unit)||typeof d.unit!=='string'||
       typeof d.demo!=='boolean'||typeof d.snapshot!=='string'||!d.snapshot||
       d.scenarios.length>3||new Set(d.scenarios.map(e=>e?.key)).size!==d.scenarios.length||
       !d.scenarios.every(e=>e&&typeof e.key==='string'&&e.key&&['up','down'].includes(e.direction)))return blank('Не удалось проверить данные. Обновите расчёт.');
    const base=d.scenarios,ids=['Основной сценарий','Второй сценарий','Третий сценарий'];
    const name=d.demo?'Учебная акция':(d.name|| (d.symbol==='SBER'?'Сбербанк':d.symbol==='IMOEX'?'Индекс Мосбиржи':d.symbol));
    const digits=d.decimals===undefined?2:d.decimals;
    if(!Number.isInteger(digits)||digits<0||digits>12)return blank('Не удалось определить точность цены.');
    const money=x=>price(x)?fmt(x,digits)+' '+units[d.unit]:'Нет данных';
    const dir=e=>e.status==='completed_structure'
      ?(e.direction==='up'?'Разметка роста':'Разметка снижения')
      :(e.direction==='up'?'Рост':'Снижение');
    const scenarios=base.map(e=>assessment(e,d));
    const stateLabels={active:'В силе',target_first:'Цель достигнута',invalidated:'Отменён',expired:'Проверка завершена',ambiguous:'Порядок неизвестен',diagnostic:'Справочная разметка',completed_structure:'Завершённая разметка',no_target:'Нет цели',already_hit:'Цель достигалась',missing_level:'Нет границы отмены',complex_rules:'Нужны дополнительные условия'};
    const title=(e,i)=>`<button type="button" aria-pressed="${i===this._current}" data-idx="${i}" class="${i===this._current?'chosen':''}">
        <span class="head"><b>${ids[i]}</b><span>${esc(stateLabels[e.status]||'Сведения о сценарии')}</span></span>
        <span class="main"><span class="what"><span class="arrow ${e.direction}" aria-hidden="true">${e.direction==='up'?'↗':'↘'}</span>${dir(e)}${price(e.target)?' до '+money(e.target):''}</span>
        <span class="chance ${scenarios[i].estimate?'':'empty'}">${scenarios[i].estimate?pct(scenarios[i].estimate.p):(scenarios[i].history?scenarios[i].history.hits+' из '+scenarios[i].history.n:'Нет оценки')}</span></span></button>`;
    const wrapper=document.createElement('section');wrapper.className='frame';wrapper.lang='ru';
    wrapper.innerHTML=`
      ${d.demo?'<div class="demo">Учебный пример. Все цены, проценты и числа наблюдений вымышлены.</div>':''}
      <header class="cap"><div class="ticker"><span class="symbol">${esc(name)}</span>${d.demo||name===d.symbol?'':'<span class="tag">'+esc(d.symbol)+'</span>'}</div>
      <span class="stamp">${day(d.asOf)} · Цена закрытия <b>${money(d.close)}</b></span></header>
      ${d.bad_ohlc_bars?`<p class="demo">В данных есть некорректные свечи — ${fmt(d.bad_ohlc_bars,0)}. Они могут повлиять на разметку. История прогнозов не подтверждена.</p>`:''}
      <div class="layout">
       <div class="choices"><h2>Варианты движения цены</h2>
       <p class="hint">Выберите сценарий, чтобы увидеть условия.</p>
       <div class="list">${base.map(title).join('')}</div>
       <p class="last">Цена может достичь нескольких целей. Проценты для разных сценариев складывать нельзя.</p>
       </div>
       <div class="detail" aria-live="polite" aria-atomic="true"></div>
      </div>
      <details><summary>Как читать эти оценки</summary>
       <p><b>Основной сценарий</b> стоит первым по правилам программы. У другого сценария шанс достичь своей цели может быть выше.</p>
       <p><b>Цена закрытия</b> — последняя цена за день. Дневная свеча показывает, как менялась цена за этот день. Отсчёт начинается со следующей свечи.</p>
       <p><b>Уровень отмены</b> — граница, после которой сценарий перестаёт действовать. Даже если цена потом вернётся, прежний прогноз останется отменённым.</p>
       <p><b>Вероятность</b> относится к достижению указанной цели раньше отмены. Если оба события произошли за один день и порядок неизвестен, мы учитываем такой случай отдельно.</p>
       <p><b>Нет оценки</b> означает, что надёжной цифры пока нет. Событие всё ещё может произойти.</p>
      </details>`;
    root.append(wrapper);
    const show=i=>{
      this._current=i; const e=base[i],a=scenarios[i],p=a.estimate,up=e.direction==='up',h=a.history;
      const vals=[['goal','Цель',e.target],['','Закрытие',d.close],['stop','Отмена',e.cancel]];
      const desc=up?'вырастет до':'снизится до';
      const line=up?'опустится ниже':'поднимется выше';
      const cancelText=e.boundary==='touch'?'Цена коснётся уровня '+money(e.cancel)+' или пройдёт его.':'Цена '+line+' '+money(e.cancel)+'. Касание уровня допустимо.';
      const issued=validDate(e.issued)&&e.issued<=d.asOf&&Number.isInteger(e.elapsed)&&e.elapsed>=0;
      const active=validScenario(e,d)&&e.status==='active'&&issued;
      const closed=validScenario(e,d)&&issued&&['target_first','invalidated','ambiguous'].includes(e.status);
      const reference=validScenario(e,d)&&e.status==='diagnostic';
      wrapper.querySelectorAll('button').forEach((b,j)=>{b.classList.toggle('chosen',i===j);b.setAttribute('aria-pressed',String(i===j))});
      wrapper.querySelector('.detail').innerHTML=`
        <p class="title">${ids[i]} · ${issued?'Прогноз от '+day(e.issued):'Разметка на '+day(d.asOf)}</p>
        <p class="hint">Свеча выпуска: ${issued?day(e.issued):'не подтверждена'}. Последняя свеча расчёта: ${day(d.asOf)}.</p>
        ${active?`<h3 class="answer">Цена ${desc} ${money(e.target)} раньше, чем сценарий отменится?</h3>`:''}
        ${closed?`<h3 class="answer">${stateLabels[e.status]}</h3><p class="desc">${ru[e.status]} ${validDate(e.ended)?'Дата завершения — '+day(e.ended)+'.':''}</p>`:''}
        ${closed?'':p?`<div class="data"><span class="prob">${pct(p.p)}</span><b>Шанс достичь цели раньше отмены — около ${pct(p.p)}</b></div>
          <p class="description">Примерный диапазон — от ${fmt(p.lo*100,1)} до ${fmt(p.hi*100,1)} %. Отдельно проверено на новых данных. Число проверок — ${fmt(p.testN,0)}.</p>`:
        h?`<p class="desc"><b>В похожих случаях цена достигала цели раньше отмены ${fmt(h.hits,0)} раз из ${fmt(h.n,0)}.</b> Проверка оценки на новых данных ещё идёт.</p>`:
        `<p class="desc"><b>Проверенной оценки вероятности пока нет.</b> ${a.reason}</p>`}
        ${e.shared_markup?'<p class="hint">К этому же исходу ведут несколько вариантов разметки. Вероятности не складываются.</p>':''}
        ${d.weekly_available===false?'<p class="hint">Недельных данных пока недостаточно. Расчёт выполнен по дневному графику.</p>':''}
        ${active||closed||reference?`<div class="levels">${vals.map(([cls,n,v])=>`<div class="level ${cls}"><span>${n}</span><b>${money(v)}</b></div>`).join('')}</div>`:''}
        ${active?`<p class="desc"><b>Когда сценарий отменится?</b> ${cancelText}</p>`:''}
        ${h?`<p class="past">Похожих случаев в прошлом — ${fmt(h.n,0)}. Цена достигла цели раньше отмены в ${fmt(h.hits,0)} из них. Учтены результаты по ${day(h.knownThrough)}.</p>`:''}
        <details><summary>Подробности разметки</summary>
        <p>Основной вариант стоит первым по принятым правилам программы. Балл совпадения признаков и полнота анализа не являются вероятностью.</p>
        <p>Совпадение признаков: ${e.score==null?'нет данных':fmt(e.score,2)}. Полнота анализа: ${e.coverage==null?'нет данных':fmt(e.coverage*100,0)+' %'}.</p>
        <p>Касание цели считается достижением. Если цель и отмена попали в одну свечу, порядок неизвестен и успех не записывается.</p>
        </details>`;
      this.dispatchEvent(new CustomEvent('scenario-selection', {
        detail: {key:e.key, target:e.target, status:e.status, user:this._userPick}, bubbles:true, composed:true
      }));
    };
    show(this._current);
    wrapper.querySelectorAll('button').forEach((b,i)=>b.onclick=()=>{this._userPick=true;show(i);this._userPick=false;});
  }
}
customElements.define('wave-scenarios-ru',WaveScenariosRu);
})();
