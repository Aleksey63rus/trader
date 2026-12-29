(() => {
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("report").textContent), rows = data.results;
const val = id => $(id).value;
const format = new Intl.NumberFormat("ru-RU",{minimumFractionDigits:2,maximumFractionDigits:2});
const number = x => format.format(+x).replace("-","−");
const signed = x => (+x>0.000001?"+":"")+number(Math.abs(x)<.000001?0:x);
const pct = x => signed(x)+"%";
const pp = x => signed(x)+" п. п.";
const rub = x => number(x)+" ₽";
const date = s => s?s.split("-").reverse().join("."):"—";
const tone = x => x<-.000001?"bad":x>.000001?"good":"";
const value = (x,fn=pct) => `<b class="${tone(x)}">${fn(x)}</b>`;
const sides = ["long","short","both"];
const account = {long:"Только покупки",short:"Только шорты",both:"Вместе"};
const colors = {long:"#345eac",short:"#b46216",both:"#007369"};
const regimes = {step:"Ступенчатый вход",lock:"Пауза М4",wait20:"Через 20 сессий",wait60:"Через 60 сессий"};
const gates = {both:"Оба фильтра",bear:"Индекс снижается",weak:"Акция слабее",known:"Индекс доступен",open:"Без фильтров",mirror:"Зеркальный шорт"};
const dates = {all:"2017–2026",index:"С августа 2020",A:"А · 2017–2021",B:"Б · 2022–2026"};
const years = Array.from({length:10},(_,i)=>String(2017+i));
const main = ["all","index","A","B","2022"];
const terms = ["В день входа","Через 1 сессию","Через 2 сессии","Через 3 сессии","Через 4 сессии","Через 5 сессий"];
const tabs = Array.from(document.querySelectorAll("[data-tab]"));
const pattern = new Map(data.patterns.map(r=>[r.symbol+"/"+r.day,r]));
const card = (label,contents) => `<div class="panel"><h2>${label}</h2>${contents}</div>`;
const note = (label,warn=false) => `<p class="${warn?"warn":"note"}">${label}</p>`;
const link = (label,props) => `<button class="link" ${props}>${label}</button>`;
const grid = (heads,items,selected=-1) => `<div class="scroll" tabindex="0"><table><thead><tr>`+
  heads.map((h,i)=>`<th scope="col" class="${i?"num":""}">${h}</th>`).join("")+
  "</tr></thead><tbody>"+items.map((row,i)=>`<tr class="${i===selected?"here":""}">`+
    row.map((field,j)=>`<td class="${j?"num":""}">${field}</td>`).join("")+"</tr>").join("")+"</tbody></table></div>";

for(const p of ["all","index","A","B",...years]) $("period").add(new Option(dates[p]||p,p));
for(const [code,label] of Object.entries(gates)) $("gate").add(new Option(label,code));
for(const [code,label] of Object.entries(regimes)) $("guard").add(new Option(label,code));
terms.forEach((label,n)=>$("termChoice").add(new Option(label,String(n))));
$("termChoice").value="3";

function config(overrides={}){
  return {period:val("period"),fee:val("fee"),rule:val("gate"),guard:val("guard"),
    horizon:+val("termChoice"),level:+val("lev"),stress:"base",...overrides};
}
function run(side,o={}){
  const x=config(o), long=side==="long";
  const key=[x.period,x.fee,x.guard,long?"long":x.rule,long||x.rule==="mirror"?-1:x.horizon,
    side,long?1:x.level,x.stress].join("/");
  if(!rows[key]) throw Error("Неполная сетка "+key);
  return {...rows[key],key};
}
const trio = o=>sides.map(side=>run(side,o));
const effect = (b,l)=>b.net_pct-l.net_pct;
function selected(tab){
  if(!main.includes(val("period"))&&["term","pause"].includes(tab)) $("period").value="all";
  const annual = !main.includes(val("period"));
  const show = (id,visible)=>$(id).parentElement.hidden=!visible;
  $("settings").hidden=$("caption").hidden=tab==="files";
  const variant=["compare","term","deals","pause"].includes(tab);
  show("period",variant);
  show("lev",tab!=="checks");
  show("gate",variant||tab==="years");
  show("guard",["compare","deals"].includes(tab) && !annual);
  const lockStep=annual || tab==="term" || tab==="years" || tab==="pause";
  if(lockStep) $("guard").value="step";
  const sparse=annual||val("guard")!=="step"||tab==="pause"||tab==="years";
  const mirrorOK=tab==="compare"||tab==="deals";
  const options = (name,valid,fallback)=>{
    for(const op of $(name).options) op.disabled=!valid(op.value);
    if(!valid(val(name))) $(name).value=fallback;
  };
  options("gate",v=>v==="mirror"?mirrorOK:!sparse||["open","both"].includes(v),"both");
  options("termChoice",v=>!sparse||v==="0"||v==="3","3");
  show("termChoice",(variant||tab==="years") && val("gate")!=="mirror");
  for(const opt of $("period").options) opt.disabled=["term","pause"].includes(tab)&&!main.includes(opt.value);
  const fee=val("fee")==="investor"?"Продажа 0,30%, покупка без комиссии.":"Каждая сторона 0,06% и 299 ₽ за месяц со сделками.";
  const hint={
    compare: "Верхний предел применяется к сумме всех шортов. " + (annual?"В годовом расчёте действует ступенчатое возобновление.":""),
    term: "Показаны все сроки и фильтры при ступенчатом возобновлении.",
    pause: "Для сравнения пауз рассчитаны сроки 0 и 3, без фильтров и с обоими фильтрами.",
    deals: "Даты и время исполнений приведены по Москве.",
    years: "Ступенчатое возобновление. Для каждого года открывается новый счёт.",
    checks: "Заранее выбранный вариант · оба фильтра · 3 сессии · ступенчатое возобновление · 1×."
  };
  $("caption").textContent=fee+" Заём 14% годовых. Условия 01.12.2026 на всю историю. "+(hint[tab]||"");
  $("summary").hidden=!["compare","term","deals"].includes(tab);
}
function summary(){
  const [l,s,b]=trio(),delta=effect(b,l);
  const kpi=(name,y,fn,note)=>`<div class="stat"><span>${name}</span><b class="${y>0?"positive":y<0?"negative":""}">${fn(y)}</b><small>${note}</small></div>`;
  $("summary").innerHTML=`<div class="grid">`+
    [l,s,b].map(r=>kpi(account[r.side],r.net_pct,pct,rub(r.final))).join("")+
    kpi("Эффект шортов",delta,pp,rub(b.final-l.final))+"</div>"+
    `<div class="caption"><small>${date(b.first)} – ${date(b.last)} · ${regimes[b.guard]} · Шортов в общем портфеле ${b.opened} · Вклад самих шортов ${rub(b.short_net)}</small></div>`;
}
function chartMarkup(){
  const legend=sides.map(k=>`<span><i style="background:${colors[k]}"></i>${account[k]}</span>`).join("");
  return `<div class="panel"><div class="row"><h2>Капитал на конец месяца</h2><div class="legend">${legend}</div></div>
    <svg id="equity" role="img" aria-label="Динамика капитала трёх счетов по месяцам, в рублях"></svg>
    <div id="point" class="readout"></div><input id="month" aria-label="Месяц графика" type="range" min="0"></div>`;
}
function plot(){
  const svg=$("equity");
  if(!svg || !svg.clientWidth) return;
  const selected=trio(), curves=selected.map(s=>[100000,...data.curves[s.key]]);
  const labels=["Старт",...data.dates[val("period")].map(date)];
  const w=svg.clientWidth, h=svg.clientHeight, end=labels.length-1;
  const left=w<500?44:57,right=w-10,bottom=h-28,top=17;
  const all=curves.flat();
  const min=Math.min(...all),max=Math.max(...all);
  const step=Math.max(1000,Math.ceil((max-min)/5000)*1000);
  const lo=Math.floor(min/step)*step, hi=Math.max(lo+step*2,Math.ceil(max/step)*step);
  const x=i=>left+i*(right-left)/end, y=v=>top+(hi-v)*(bottom-top)/(hi-lo);
  svg.setAttribute("viewBox",`0 0 ${w} ${h}`);
  let inside="";
  for(let v=lo;v<=hi;v+=step){
    inside+=`<line x1="${left}" x2="${right}" y1="${y(v)}" y2="${y(v)}" stroke="#dce5ea"/><text x="${left-6}" y="${y(v)+4}" text-anchor="end">${v/1000} т.</text>`;
  }
  const ticks=w<580?3:6;
  for(let n=0;n<=ticks;n++){
    const i=Math.round(end*n/ticks);
    const label=i===0?"Старт":labels[i].slice(3);
    inside+=`<text x="${x(i)}" y="${h-6}" text-anchor="${i===0?"start":i===end?"end":"middle"}">${label}</text>`;
  }
  curves.forEach((series,k)=>{
    const points=series.map((v,i)=>x(i).toFixed(2)+","+y(v).toFixed(2)).join(" ");
    inside+=`<polyline points="${points}" fill="none" stroke="${colors[sides[k]]}" stroke-width="${k===2?2.8:1.9}" stroke-linecap="round" stroke-linejoin="round"/>`;
  });
  svg.innerHTML=inside+'<g id="marker"></g>';
  const slider=$("month");
  slider.max=end;
  function point(i){
    slider.value=i;
    slider.setAttribute("aria-valuetext",labels[i]);
    $("marker").innerHTML=`<line x1="${x(i)}" x2="${x(i)}" y1="${top}" y2="${bottom}" stroke="#7e92a1" stroke-dasharray="4 4"/>`+
      curves.map((a,j)=>`<circle cx="${x(i)}" cy="${y(a[i])}" r="4" stroke="white" fill="${colors[sides[j]]}"/>`).join("");
    $("point").innerHTML=`<b>${labels[i]}</b>`+curves.map((a,j)=>`<span style="color:${colors[sides[j]]}">${account[sides[j]]} <b>${rub(a[i])}</b></span>`).join("");
  }
  slider.oninput=()=>point(+slider.value);
  svg.onpointermove=svg.onpointerdown=e=>point(Math.min(end,Math.max(0,Math.round((e.clientX-svg.getBoundingClientRect().left-left)*end/(right-left)))));
  point(end);
}
function portfolio(){
  const [l,s,b]=trio(), moved=b.long_net-l.long_net, monthly=l.monthly-b.monthly;
  const tradeButton=r=>r.side==="long"?account.long:link(account[r.side],`data-account="${r.side}"`);
  const scenario=val("gate")==="mirror"?"Здесь шорты повторяют направленные правила средних и канала в обратную сторону. Ограничения срока нет.":
    "После отскока цена закрывается ниже вчерашнего минимума, сегодняшнего открытия и средней за 20 сессий. Вход возможен на следующий календарный день. Защита на 4% выше закрытия сигнала.";
  $("compare").innerHTML=chartMarkup()+
    card("Сравнение счетов",grid(["Счёт","Доходность","Просадка","Покупок","Шортов","Пик резерва","Пик на закрытии","Без позиций на паузе с"],
      [l,s,b].map(r=>[tradeButton(r),value(r.net_pct),number(r.drawdown_pct)+"%",r.buys,r.opened,
        r.opened?number(100*r.order_peak)+"%":"—",r.opened?number(100*r.actual_peak)+"%":"—",date(r.frozen)]))+
    `<p>${scenario}</p><p>При включении шортов меняются доступные места, размер покупок и даты защитных пауз. Просадка здесь рассчитана по закрытиям. Запрет входов учитывает и цену открытия.</p>`+
    note(data.checks.changed.length?"Влияние лимитов зависит от выбранного счёта.":`Во всех ${data.checks.compared.toLocaleString("ru-RU")} парных сравнениях итог и сделки шортов при 1× и 2× совпали. Размер входа ограничили правила риска.`))+
    card("Что изменилось при добавлении шортов",grid(["Составляющая","Изменение результата"],[
      [link("Шорты после прямых расходов",'data-account="both"'),value(b.short_net,rub)],
      ["Изменение результата покупок",value(moved,rub)],
      ["Разница в обслуживании",value(monthly,rub)],["Общая разница",value(b.final-l.final,rub)]])+
      note('Главная конфигурация не прошла проверку на двух участках истории. <a href="#checks">Проверить устойчивость</a>',true));
  plot();
}
function comparison(label,opts){
  const [long,s,b]=trio(opts);
  return [label,value(s.net_pct),value(b.net_pct),value(effect(b,long),pp),number(b.drawdown_pct)+"%",
    b.opened,value(b.short_net,rub),rub(b.borrow),b.delayed];
}
const headings=title=>[title,"Только шорты","Вместе","Эффект","Просадка вместе","Шортов вместе","Вклад шортов","Заём вместе","Задержек"];
function termsPanel(){
  const gatesList=["open","known","bear","weak","both"];
  const cnt=gatesList.map(rule=>{
    const x=run("both",{rule});
    return [gates[rule],x.opened,x.timed,x.closed-x.timed,x.end_short];
  });
  const noGate=run("both",{rule:"known"}), joint=run("both",{rule:"both"});
  const dif=effect(joint,noGate);
  $("term").innerHTML=card("Как срок влияет на результат",
    "<p>Плановое покрытие начинается за 15 минут до конца основной сессии. Каждая строка использует выбранные условия входа и сравнивается с покупками. Срок отсчитывается с первой продажи.</p>"+
    grid(headings("Срок выкупа"),terms.map((name,horizon)=>comparison(link(name,`data-horizon="${horizon}"`),{horizon})),+val("termChoice"))+
    "<p class='subtle'>Считаются основные сессии, плата за заём идёт по календарным дням. Задержка означает остаток после назначенной сессии из-за отсутствия подходящего исполнения. Нажмите на срок, чтобы увидеть сделки.</p>")+
    card("Условия рынка при одном сроке",
      `<p>Плановый выкуп · ${terms[+val("termChoice")].toLowerCase()}. Для чистого сравнения с фильтрами используйте строку «Индекс доступен». Она исключает только даты без полного окна индекса и бумаги.</p>`+
      grid(headings("Условие"),gatesList.map(rule=>comparison(link(gates[rule],`data-gate="${rule}"`),{rule})),gatesList.indexOf(val("gate")))+
      note(`Изменение доходности при включении двух фильтров относительно контроля доступности · ${pp(dif)}.`,dif<0)+
      "<p>Индекс должен быть ниже средней 20 закрытий и уровня пять сессий назад. Слабая акция отстала от IMOEX2 за последние 20 изменений. Для этих условий нужны 21 наблюдение подряд. До 22 июня 2020 года в снимке нет IMOEX2.</p>"+
      "<details><summary>Как закрывались шорты общего счёта</summary>"+grid(["Фильтр","Открыто","По сроку","Другие выходы","Остаток"],cnt)+"</details>");
}
function pauses(){
  const rules=["lock","wait20","wait60","step"];
  const test=rules.map(guard=>{
    const [l,s,b]=trio({guard});
    return [link(regimes[guard],`data-guard="${guard}"`),value(l.net_pct),value(s.net_pct),value(b.net_pct),value(effect(b,l),pp),
      number(b.drawdown_pct)+"%",b.opened,b.resumes,b.paused_flat,b.halted?"Стоп 20%":b.frozen?"Пауза":"—"];
  });
  const step=run("both",{guard:"step"});
  $("pause").innerHTML=card("Что происходит после просадки",
    "<p>Сравнение каждого совместного счёта с покупками при таком же правиле паузы. Последние шесть столбцов относятся к совместному счёту.</p>"+
    grid(["Режим","Покупки","Шорты","Вместе","Эффект","Просадка","Шортов","Возобновлений","Дней без позиций на паузе","На конец"],test,3)+
    note(`В ступенчатом режиме было ${step.resumes} возобновлений. Сессий с четвертью риска — ${step.quarter}, с половиной — ${step.reduced}.`)+
    "<p>Нажмите на режим для перехода к графику. При изменении режима заново рассчитываются оба направления торговли и объёмы сделок.</p>")+
    card("Как возвращается риск",
    grid(["Режим","Ожидание без позиций","Начальный риск сделки","Далее"],[
      ["М4","До восстановления","0%","Нет автоматического перезапуска"],
      ["Через 20 или 60","20 или 60 сессий","0,5%","До прежнего максимума"],
      ["Ступенчатый","10 сессий","0,25% на 10 сессий","Затем 0,5% до максимума"]])+
    "<p>При снижении от максимума на 10% новые входы блокируются. Простой счёт М4 может остаться пустым до конца расчёта. При возобновлении учитываются только свежие сигналы. Падение на 5% от нового локального максимума возвращает паузу. При восстановлении прежнего пика снова доступен 1% риска сделки.</p>"+
    note("Для трёх режимов с перезапуском действует окончательная блокировка новых входов при просадке 20%. Открытые позиции продолжают сопровождаться. Просадка может оказаться глубже порога.",true));
}
function annual(){
  const all=years.map(period=>trio({period,guard:"step"}));
  const deltas=all.map(([l,,b])=>effect(b,l));
  const wins=deltas.filter(v=>v>0).length, losses=deltas.filter(v=>v<0).length;
  $("years").innerHTML=card("Десять стартов со 100 000 ₽",
    `<p>Улучшение в ${wins} годах, ухудшение в ${losses}, без изменения в ${10-wins-losses}. В каждом году позиции и риск инициализированы заново. Нажмите на год для перехода к шортам этого счёта.</p>`+
    grid(["Год","Покупки","Шорты","Вместе","Эффект","Просадка вместе","Шортов вместе","Вклад шортов"],
      all.map(([l,s,b],i)=>[link(years[i],`data-year="${years[i]}"`),value(l.net_pct),value(s.net_pct),value(b.net_pct),
        value(deltas[i],pp),number(b.drawdown_pct)+"%",b.opened,value(b.short_net,rub)]))+
    note("Первый год начинается 1 февраля, последний заканчивается 26 декабря. До 22 июня 2020 года в снимке нет IMOEX2. При активных фильтрах в ранние годы не будет шортов. Сумма годовых доходностей не равна результату непрерывного счёта.",true))+
    card("Остановка торгов в 2022 году",
    "<p>Весь год сохранён. Открытие новых коротких позиций запрещено с 11:00 МСК 24 февраля до 1 июня. Между 25 февраля и возобновлением 24 марта сделки не моделируются. Ранее открытая позиция продолжает переоцениваться по последней известной цене с начислением стоимости займа.</p>");
}
function checks(){
  const fixed={rule:"both",level:1,horizon:3,guard:"step"};
  const section=["all","index","A","B","2022"];
  const comparisons=section.map(period=>{
    const [l,s,b]=trio({...fixed,period});
    return [link(dates[period]||period,`data-period="${period}"`),value(l.net_pct),value(s.net_pct),value(b.net_pct),
      value(effect(b,l),pp),value(b.short_net,rub),b.opened];
  });
  const evidence=data.evidence.filter(e=>e.tariff===val("fee"));
  const tests=evidence.filter(e=>e.contrast==="purchases");
  const pass=tests.length===2&&tests.every(x=>x.passed);
  const controls={purchases:"Покупки",known:"Даты с индексом",mirror:"Зеркальный шорт",cash:"Деньги без дохода"};
  const availability=["all","index","B","2022"].map(period=>{
    const pair=rule=>["base","block22"].map(stress=>value(run("both",{...fixed,rule,period,stress}).net_pct));
    return [dates[period]||period,...pair("both"),...pair("known")];
  });
  const ref=run("both",{...fixed,period:"all",rule:"known"});
  const crisis=data.by_run[ref.key].map(trade).filter(t=>t.closed==="2022-02-24" && t.opened==="2022-02-18");
  const contribution=crisis.reduce((a,t)=>a+Number(t.net),0);
  const other=evidence.filter(e=>e.contrast!=="purchases");
  const stress=["base","free","double",...data.symbols.map(s=>"no-"+s)];
  const stressLabel={base:"Базовый заём 14%",free:"Заём без платы",double:"Заём 28%"};
  $("checks").innerHTML=card(pass?"Пройден внутренний порог":"Устойчивое преимущество не подтверждено",
    "<p>Отдельные счета с одинаковым стартовым капиталом. Вариант с двумя фильтрами и сроком три сессии выбран до расчёта. Смена даты старта меняет занятые места и моменты защитных пауз.</p>"+
    grid(["Старт и период","Покупки","Только шорты","Вместе","Эффект","Вклад шортов","Шортов вместе"],comparisons)+
    "<p>Индекс доступен с июня 2020 года. Отдельный старт с августа позволяет накопить первое полное окно. А и Б открываются независимо в феврале 2017 и январе 2022 года.</p>")+
    card("Сравнение с покупками на двух участках",
    grid(["Участок","Прирост годового темпа","Нижняя граница","Изменение просадки","Положительных стрессов","Порог"],tests.map(e=>[
      dates[e.period],value(e.annual,pp),value(e.lower,pp),pp(e.dd_gap),e.positive+" из "+e.stresses,e.passed?"Пройден":"Не пройден"]))+
    note("Нужна нижняя граница выше +2 п. п. в год при отсутствии роста просадки и положительном эффекте во всех девяти стрессах на каждом участке. Эти даты уже изучались, независимой проверки пока нет.",!pass)+
    "<details><summary>Методика и другие ориентиры</summary><p>Сравниваются изменения капитала на одних датах. Миллион парных выборок строится блоками по 20 изменений с поправкой на 10 000 проверок. Нижняя граница соответствует пятому наименьшему значению. Оценка столь редкого исхода приближённая.</p>"+
    grid(["Участок","Ориентир","Прирост годового темпа","Нижняя граница"],other.map(e=>[dates[e.period],controls[e.contrast],value(e.annual,pp),value(e.lower,pp)]))+
    "<p>С деньгами без дохода сравнивается отдельный счёт шортов. Остальные строки сопоставляют два совместных счёта.</p></details>")+
    card("Если убрать одну бумагу или изменить заём",
    "<p>Эффект добавления шортов в процентных пунктах. Бумага исключается одновременно из покупок и шортов, весь портфель пересчитывается.</p>"+
    grid(["Допущение","Весь период","С августа 2020","Участок А","Участок Б"],stress.map(st=>[
      stressLabel[st]||"Без "+st.slice(3),...["all","index","A","B"].map(period=>{
        const [l,,b]=trio({...fixed,period,stress:st});
        return value(effect(b,l),pp);
      })]),0))+
    card("Насколько важен заём в 2022 году",
    `<p>В контроле по датам с индексом продажи NVTK и ROSN от 18 февраля дали вместе <b>${rub(contribution)}</b> при выкупе 24 февраля в 18:25 МСК. В основной конфигурации обе сделки пропущены из-за условия снижения индекса.</p>`+
    grid(["Старт и период","Оба фильтра","Без займа в 2022","Индекс доступен","Без займа в 2022"],availability)+
    note("После просмотра основных результатов отдельно пересчитаны 72 счёта. В столбцах без займа запрещено открывать шорты в 2022 году. Сохранены все сессии, покупки и сопровождение ранее открытых позиций. Это условный стресс.",true)+
    link("Открыть сделки контроля за весь период",'data-crisis="both"'));
}
function trade(id){return Object.fromEntries(data.fields.map((k,i)=>[k,data.positions[id][i]]));}
const fieldNames=["Бумага","Открыта","Закрыта","Акций","Продажа, ₽","Выкуп, ₽","Комиссия, ₽","Заём, ₽","Дивиденды, ₽","Результат, ₽","Причина","Остаток, шт.","Оценка остатка, ₽","Стратегия","Источник","Вход, МСК","Выход, МСК","План выкупа","Задержка"];
const owners={pullback:"Шорт после отскока",average:"Средние",channel:"Канал"};
function saveTrades(chosen,r){
  const quote=x=>'"'+String(x??"").replaceAll('"','""')+'"';
  const formatField=(field,v)=>{
    if(["proceeds","cover","fees","borrow","compensation","net","mark"].includes(field))
      return Number(v).toFixed(2).replace(".",",");
    if(["opened","closed","due_session"].includes(field)) return v?date(v):"";
    if(field==="late") return v?"Да":"Нет";
    if(field==="model") return owners[v];
    return v;
  };
  const lines=[[...fieldNames,"Вариант"],...chosen.map(t=>[...data.fields.map(k=>formatField(k,t[k])),r.key])];
  const csv=lines.map(a=>a.map(quote).join(";")).join("\r\n");
  const a=document.createElement("a");
  a.download=r.key.replaceAll("/","-")+"-"+(val("stock")||"all")+".csv";
  a.href=URL.createObjectURL(new Blob(["\ufeff",csv],{type:"text/csv;charset=utf-8"}));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
function deals(){
  const r=run(val("account"));
  const chosen=data.by_run[r.key].map(trade)
    .filter(x=>(!val("stock") || val("stock")===x.symbol) &&
      (!val("outcome")||(val("outcome")==="late"?x.late:x.reason===val("outcome"))));
  const total=k=>chosen.reduce((sum,x)=>sum+Number(x[k]),0);
  const gross=total("proceeds")-total("cover")-total("mark");
  $("save").disabled=!chosen.length;
  $("save").onclick=()=>saveTrades(chosen,r);
  const best=[...chosen].sort((a,b)=>Number(b.net)-Number(a.net)).slice(0,3);
  const top=best.reduce((x,t)=>x+Number(t.net),0);
  const shown=chosen.length>3?`<details><summary>Вклад трёх лучших сделок · ${rub(top)}</summary>`+
    grid(["Бумага","Открыта","Закрыта","Вклад"],best.map(t=>[t.symbol,date(t.opened),date(t.closed),value(t.net,rub)]))+
    `<p>Остальные сделки дают ${rub(total("net")-top)}. Это сумма по выбранным строкам без пересчёта портфеля.</p></details>`:"";
  $("money").innerHTML=grid(["Позиций","До расходов","Комиссии","Плата за заём","Возмещение дивидендов","Вклад шортов"],[
    [chosen.length,value(gross,rub),rub(total("fees")),rub(total("borrow")),rub(total("compensation")),value(total("net"),rub)]])+
    `<p>Обслуживание счёта ${rub(r.monthly)} уже вычтено в общем результате. Между сделками эта сумма не распределяется. Проскальзывание учтено в ценах.</p>`+
    `<p class="subtle">Все шорты счёта · Закрыто ${r.closed}, прибыльных ${r.winners}, открыто на конец ${r.end_short}.${r.model==="mirror"?"":` Задержек выкупа после плановой сессии — ${r.delayed}.`}</p>`+shown;
  function signal(x){
    const info=pattern.get(x.source);
    const detail=(info&&x.model==="pullback")?
      `Закрытие ${number(info.close)}, минимум накануне ${number(info.low_prev)}, средняя ${number(info.mean20)}. `+
      (info.known?`За 20 изменений акция ${pct(info.stock_pct)}, IMOEX2 ${pct(info.index_pct)}.`:"Нет полного окна IMOEX2."):"";
    return `<details><summary>${x.symbol}</summary><small>${owners[x.model]} · ${date(x.source.split("/")[1])} <br>${detail}</small></details>`;
  }
  const list=chosen.map(x=>[signal(x),`${date(x.opened)}<small>${x.first_fill}</small>`,
    `${date(x.due_session)}${x.late?'<small class="bad">Перенос</small>':""}`,
    `${date(x.closed)}<small>${x.last_cover||""} ${x.reason}</small>`,x.quantity,value(x.net,rub),
    number(x.proceeds),number(x.cover)+(x.residual?`<small>Остаток ${x.residual} шт. на ${rub(x.mark)}</small>`:""),
    number(x.fees),number(x.borrow),number(x.compensation)]);
  $("trades").innerHTML=`<h2>${account[r.side]} · ${val("stock")||"все акции"}</h2>`+
    (chosen.length?grid(["Сигнал","Вход","Срок","Выкуп","Шт.","Вклад","Продажа, ₽","Выкуп, ₽","Комиссия","Заём","Дивиденды"],list):
      "<p>Для выбранных условий коротких позиций нет.</p>")+
    "<small>Раскройте тикер, чтобы увидеть основание входа. Время первой продажи и последнего выкупа московское. Объёмы указаны за всю сделку. Прочерк в столбце срока означает выход за границу расчёта или отсутствие ограничения у зеркального шорта.</small>";
}
function render(){
  const tab=tabs.find(b=>b.dataset.tab===location.hash.slice(1))?.dataset.tab||"compare";
  for(const btn of tabs){
    const active=btn.dataset.tab===tab;
    btn.setAttribute("aria-pressed",String(active));
    $(btn.dataset.tab).hidden=!active;
  }
  selected(tab);
  if(!$("summary").hidden) summary();
  ({compare:portfolio,term:termsPanel,pause:pauses,deals,years:annual,checks}[tab])?.();
}
function show(tab){
  if(location.hash==="#"+tab) render();
  else location.hash=tab;
  window.scrollTo(0,0);
}
function clearTradeFilters(){
  $("stock").value="";
  $("outcome").value="";
}
document.addEventListener("change",e=>{
  if(e.target.tagName!=="SELECT") return;
  if(!["stock","outcome"].includes(e.target.id)) clearTradeFilters();
  render();
});
document.addEventListener("click",e=>{
  const button=e.target.closest("button");
  if(!button||button.id==="save") return;
  const d=button.dataset;
  clearTradeFilters();
  if(d.tab) return show(d.tab);
  if(d.guard){$("guard").value=d.guard; return show("compare");}
  if(d.crisis){
    $("period").value="all";
    $("guard").value="step";
    $("gate").value="known";
    $("termChoice").value="3";
    $("lev").value="1";
    $("account").value="both";
    return show("deals");
  }
  if(d.period){
    $("period").value=d.period;
    $("guard").value="step";
    $("gate").value="both";
    $("termChoice").value="3";
    $("lev").value="1";
    return show("compare");
  }
  if(d.year) $("period").value=d.year;
  if(d.horizon!==undefined) $("termChoice").value=d.horizon;
  if(d.gate) $("gate").value=d.gate;
  $("account").value=d.account||"both";
  show("deals");
});
window.addEventListener("hashchange",()=>{render();window.scrollTo(0,0);});
window.addEventListener("resize",()=>{if(!$("compare").hidden) plot();});
window.addEventListener("load",()=>window.scrollTo(0,0));
render();
})();
