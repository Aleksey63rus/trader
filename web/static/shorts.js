(() => {
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("report").textContent), results = data.results;
const models = {
  pair:"Средние и канал", filtered:"Средние и канал с фильтром корреляции",
  average:"Средние 50/200", channel:"Канал 20/10", momentum:"Инерция 126",
  mean:"Возврат к среднему", strength:"Относительная сила",
  average_both:"Средние, возврат и сила", pair_both:"Пара, возврат и сила", trend_both:"Все пять правил"
};
const years = Array.from({length:10}, (_,i) => String(i+2017));
for(const [id,name] of Object.entries(models)) $("model").add(new Option(name,id));
for(const year of years) $("period").add(new Option(year,year));
for(const s of ["GAZP","LKOH","MGNT","NLMK","NVTK","ROSN","SBER"]) $("ticker").add(new Option(s,s));
const val = id => $(id).value;
const fmt = new Intl.NumberFormat("ru-RU",{minimumFractionDigits:2,maximumFractionDigits:2});
const num = x => fmt.format(+x).replace("-","−");
const sign = x => (+x>0?"+":"")+num(x);
const pct = x => sign(x)+"%";
const pp = x => sign(x)+" п.п.";
const rub = x => num(x)+" ₽";
const date = s => s?s.split("-").reverse().join("."):"—";
const tone = x => x<0?"bad":x>0?"good":"";
const result = (x,fn=pct) => `<b class="${tone(x)}">${fn(x)}</b>`;
const table = (labels,rows) => `<div class="scroll" tabindex="0"><table><thead><tr>${labels.map((x,i)=>`<th class="${i?"num":""}">${x}</th>`).join("")}</tr></thead><tbody>`+
  rows.map(r=>`<tr>${r.map((x,i)=>`<td class="${i?"num":""}">${x}</td>`).join("")}</tr>`).join("")+"</tbody></table></div>";
const card = (title,content) => `<div class="panel"><h2>${title}</h2>${content}</div>`;
const note = (text,warn=false) => `<div class="${warn?"warn":"note"}">${text}</div>`;
const jump = (text,attrs) => `<button class="jump" ${attrs}>${text}</button>`;
const key = (side,size=val("size"),lev=val("lev"),p=val("period"),stress="base",model=val("model")) =>
  [p,model,val("fee"),side,...(side==="long"?(stress.startsWith("wait")?[stress]:[]):[size,lev,stress])].join("/");
const selected = side=>key(side,val("size"),val("lev"),val("period"),val("scenario"));
const get = (...args) => results[key(...args)];
const delta = (b,l) => b.net_pct-l.net_pct;
const labels = {long:"Только покупки",short:"Только шорты",both:"Покупки и шорты"};
const stat = (label,x,fn,sub) => `<div class="stat"><span>${label}</span><b class="${x<0?"down":x>0?"up":""}">${fn(x)}</b><small>${sub}</small></div>`;
const carry = {free:"Без платы за заём",base:"14% годовых",double:"28% годовых",block22:"Без новых шортов в 2022"};
const pauses = {wait20:"Возобновление через 20 сессий",wait60:"Возобновление через 60 сессий"};
const shock = {base:"Базовая модель",recall:"Выкуп 24 марта",block22:"Без новых шортов весь год"};
function choices(tab){
  const old=val("scenario");
  const options=tab==="deals" && val("model")==="pair"?
    (val("period")==="all"?{...carry,...pauses}:val("period")==="2022"?shock:null):null;
  $("scenarioLabel").hidden=!options;
  $("scenario").replaceChildren(new Option("Основной","base"));
  for(const [id,name] of Object.entries(options||{})) if(id!=="base") $("scenario").add(new Option(name,id));
  if(options && options[old]) $("scenario").value=old;
}
function headline(){
  const [l,s,b] = ["long","short","both"].map(x=>results[selected(x)]);
  $("headline").innerHTML = `<div class="grid">${[l,s,b].map(r=>stat(labels[r.side],r.net_pct,pct,rub(r.final))).join("")}
    ${stat("Эффект добавления шортов",delta(b,l),pp,rub(b.final-l.final))}</div>
    <div class="caption"><small>${date(l.first)} – ${date(l.last)} · ${val("size")==="rules"?"Ограничения М4":"Увеличенный размер вне М4"} · ${val("lev")}× на все шорты. ${b.frozen?"Совместный счёт стоит без позиций с "+date(b.frozen)+".":""}</small></div>`;
}
function comparison(){
  const l=get("long");
  const heading=["Счёт","Лимит","Доходность","Просадка","Шортов","Пик резерва","Пик на закрытии","Пуст на паузе с"];
  const portfolio = r=>[r.side==="long"?labels.long:jump(labels[r.side],`data-side="${r.side}" data-size="${r.sizing}" data-lev="${r.leverage}"`),
    r.side==="long"?"—":r.leverage+"×",result(r.net_pct),num(r.drawdown_pct)+"%",r.opened,
    num(r.order_peak*100)+"%",num(r.actual_peak*100)+"%",date(r.frozen)];
  const group = size=>["short","both"].flatMap(side=>[get(side,size,1),get(side,size,2)]);
  const a=group("rules"), c=group("capacity");
  const same=[0,2].every(i=>a[i].final===a[i+1].final && a[i].opened===a[i+1].opened);
  const b=get("both"), moved=b.long_net-l.long_net, service=b.monthly-l.monthly;
  const modelsTable = Object.entries(models).map(([id,name])=>{
    const scenario=side=>get(side,val("size"),val("lev"),val("period"),"base",id);
    const [long,short,both]=["long","short","both"].map(scenario);
    return [jump(name,`data-model="${id}"`),result(long.net_pct),result(short.net_pct),
      result(both.net_pct),result(delta(both,long),pp),result(both.short_net,rub)];
  });
  $("compare").innerHTML=card("При действующих ограничениях М4",
    `<p>У каждой сделки есть предел риска 1%, на весь портфель выделено 3%. Три места общие для обеих сторон. Название счёта открывает его шорты.</p>`+
    table(heading,[l,...a].map(portfolio))+
    note(same?"Итоги при 1× и 2× совпали. Объём входов ограничивают правила риска.":"При смене лимита изменились сделки или их результат.")+
    `<small>Просадка измерена на закрытиях. Блокировка новых входов при потере 10% учитывает также максимум на открытии. Пустой счёт на паузе сам восстановиться не может.</small>`)+
    card("Если увеличить размер шорта",
    `<p>До трети общего лимита на один шорт. Для коротких позиций сняты процентные лимиты М4 на риск, долю бумаги, отрасли и оборот. Сохранены ограничения по обеспечению, ликвидности, числу позиций и просадке.</p>`+
    table(heading,c.map(portfolio))+note("Это отдельный стресс-сценарий. Пик на закрытии может превысить лимит входа при движении цены. Смотрите также, когда прекратились сделки.",true))+
    card(`Из чего сложилась разница · ${val("lev")}× · ${val("size")==="rules"?"М4":"увеличенный размер"}`,
    table(["Вклад в совместный счёт","Изменение"],[
      ["Шорты после прямых расходов",result(b.short_net,rub)],["Изменение результата покупок",result(moved,rub)],
      ["Экономия или доплата за обслуживание",result(-service,rub)],["Общий эффект",result(b.final-l.final,rub)]])+
      "<p>Шорты занимают места и меняют доступное обеспечение. Покупки на общем счёте могут отличаться от покупок в отдельном расчёте.</p>")+
    card("Все десять стратегий при выбранных условиях",table(["Стратегия","Покупки","Шорты","Вместе","Изменение","Вклад шортов"],modelsTable));
}
function saveTrades(rows,side){
  const headings=["Бумага","Открыта","Закрыта","Акций","Продажа, ₽","Выкуп, ₽","Комиссия, ₽","Заём, ₽","Дивиденды, ₽","Итог, ₽","Состояние или выход","Остаток, шт.","Оценка остатка, ₽","Стратегия","Источник"];
  const escape=x=>'"'+String(x??"").replaceAll('"','""')+'"';
  const lines=[headings,...rows.map(r=>data.fields.map(k=>{
    if(k==="model") return models[r[k]];
    if(["opened","closed"].includes(k)) return r[k]?date(r[k]):"";
    if(["proceeds","cover","fees","borrow","compensation","net","mark"].includes(k))
      return Number(r[k]).toFixed(2).replace(".",",");
    return r[k];
  }))];
  const csv=lines.map(row=>row.map(escape).join(";")).join("\r\n");
  const a=document.createElement("a");
  a.download=[selected(side).replaceAll("/","-"),val("ticker")||"all"].join("-")+".csv";
  a.href=URL.createObjectURL(new Blob(["\ufeff",csv],{type:"text/csv;charset=utf-8"}));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
function deals(){
  const side=val("side"), s=results[selected(side)];
  const rows=data.positions[selected(side)].map(vals=>Object.fromEntries(data.fields.map((k,i)=>[k,vals[i]])))
    .filter(r=>!val("ticker")||r.symbol===val("ticker"));
  const sum=f=>rows.reduce((a,d)=>a+Number(d[f]),0);
  const gross=sum("proceeds")-sum("cover")-sum("mark");
  $("balance").innerHTML=table(["Позиций","До расходов","Комиссии","Перенос","Дивиденды к уплате","Вклад шортов"],[
    [rows.length,result(gross,rub),rub(sum("fees")),rub(sum("borrow")),rub(sum("compensation")),result(sum("net"),rub)]])+
    `<p>По всему счёту за обслуживание списано ${rub(s.monthly)}. Эта плата уже включена в итог счёта, отдельно по бумагам не распределяется. В ценах учтено проскальзывание.</p>`+
    note(`На всём счёте закрыто шортов ${s.closed}, прибыльных ${s.winners}, открыто на конец ${s.end_short}. Дней с превышением лимита на закрытии ${s.excess_days}, с дефицитом обеспечения ${s.margin_days}.`);
  $("positions").innerHTML=`<div class="row"><h2>${labels[side]} · ${val("ticker")||"все акции"}</h2>${rows.length?'<button class="main" id="save">Скачать выбранные сделки</button>':""}</div>`+
    (rows.length?table(["Акция и сигнал","Вход","Выкуп","Шт.","Результат","Продажа, ₽","Выкуп, ₽","Комиссия","Заём","Дивиденды"],rows.map(r=>[
      `${r.symbol}<small>${models[r.model]}</small>`,date(r.opened),`${date(r.closed)}<small>${r.reason}</small>`,
      r.quantity,result(r.net,rub),num(r.proceeds),num(r.cover)+(r.residual?`<small>Остаток ${r.residual} шт. на ${rub(r.mark)}</small>`:""),
      num(r.fees),num(r.borrow),num(r.compensation)])):"<p>Для этого фильтра коротких позиций нет.</p>")+
    "<small>Продажа и выкуп даны в рублях за весь объём. Остаток оценён на последнюю дату. Исполнения по минутам есть в fills.csv.</small>";
  if(rows.length) $("save").onclick=()=>saveTrades(rows,side);
}
function byYear(){
  const rows=years.map(y=>[y,...["long","short","both"].map(side=>get(side,val("size"),val("lev"),y))]);
  const diffs=rows.map(([,l,,b])=>delta(b,l)), max=Math.max(.01,...diffs.map(Math.abs));
  const chart=rows.map(([year],i)=>{
    const v=diffs[i], width=Math.abs(v)*50/max;
    return `${jump(year,`data-year="${year}"`)}<span class="lane"><i class="${v<0?"down":""}" style="left:${v<0?50-width:50}%;width:${width}%"></i></span><strong class="${tone(v)}">${pp(v)}</strong>`;
  }).join("");
  $("years").innerHTML=card(`Добавление шортов улучшило итог в ${diffs.filter(x=>x>0).length} из 10 лет`,
    "<p>Каждый год начинается со свободных 100 000 ₽. Первый год с 1 февраля, последний по 26 декабря. Нажмите на год, чтобы изучить сделки. Справа от центра показано улучшение, слева ухудшение.</p>"+
    `<div class="chart">${chart}</div>`)+card("Независимые старты",table(["Год","Покупки","Шорты","Вместе","Изменение","Просадка вместе","Шортов вместе"],
      rows.map(([y,l,s,b])=>[jump(y,`data-year="${y}"`),result(l.net_pct),result(s.net_pct),result(b.net_pct),
        result(delta(b,l),pp),num(b.drawdown_pct)+"%",b.opened]))+
      note("Это проверка чувствительности к дате начала. Сумма значений по годам не даёт доходность непрерывного портфеля.",true));
}
function stress(){
  const compare=(p,options)=>table(["Условия","Покупки","Только шорты","Вместе","Изменение","Шортов вместе"],
    Object.entries(options).map(([k,label])=>{
      const [l,s,b]=["long","short","both"].map(side=>get(side,val("size"),val("lev"),p,k,"pair"));
      return [label,result(l.net_pct),result(s.net_pct),result(b.net_pct),result(delta(b,l),pp),b.opened];
    }));
  $("stress").innerHTML=card("Средние и канал · стоимость переноса",
    "<p>Только для этой пары проверены дополнительные сценарии с 2017 по 2026 год. Каждый пересчёт заново определяет доступные входы и паузы.</p>"+
    compare("all",carry))+
    card("Если возобновлять торговлю после просадки",
      "<p>Счёт с февраля 2017 года. После паузы в 20 или 60 основных сессий без позиций риск новой сделки временно снижен вдвое. В варианте увеличенного размера вдвое снижается доля на один шорт. При просадке от 20% новые входы прекращаются.</p>"+
      table(["Правило","Покупки","Только шорты","Вместе","Изменение","Просадка вместе","Возобновлений","Шортов вместе"],
        Object.entries({base:"Пауза М4",...pauses}).map(([k,name])=>{
          const [l,s,b]=["long","short","both"].map(side=>get(side,val("size"),val("lev"),"all",k,"pair"));
          return [name,result(l.net_pct),result(s.net_pct),result(b.net_pct),result(delta(b,l),pp),num(b.drawdown_pct)+"%",b.resumes,b.opened];
        }))+
      jump("Посмотреть сделки пары и выбрать сценарий", 'data-year="all" data-model="pair"'))+
    card("Счёт с января 2022 года",compare("2022",shock)+
    note("24 февраля с 11:00 МСК новые шорты запрещены до 1 июня. Перерыв в торгах сохранён. На время остановки заём оплачивается. Отзыв позиции при возобновлении торгов и полное отсутствие займа в 2022 году моделируются отдельно.",true)+
    jump("Открыть шорты пары за 2022 год", 'data-year="2022" data-model="pair"'));
}
const tabs=Array.from(document.querySelectorAll("[data-tab]"));
function render(){
  const tab=tabs.find(b=>b.dataset.tab===location.hash.slice(1))?.dataset.tab||"compare";
  for(const b of tabs){
    const open=tab===b.dataset.tab;
    b.setAttribute("aria-pressed",String(open));
    $(b.dataset.tab).hidden=!open;
  }
  $("settings").hidden=$("feeNote").hidden=tab==="files";
  $("dateLabel").hidden=$("headline").hidden=!["compare","deals"].includes(tab);
  $("modelLabel").hidden=tab==="stress";
  $("feeNote").textContent=val("fee")==="investor"?"Покупка без комиссии, продажа 0,30%. Без абонентской платы.":"Покупка и продажа по 0,06%. Обслуживание 299 ₽ за каждый месяц со сделками.";
  choices(tab);
  if(!$("headline").hidden) headline();
  ({compare:comparison,deals,years:byYear,stress}[tab])?.();
}
function show(tab){
  if(location.hash==="#"+tab) render();
  else location.hash=tab;
  window.scrollTo(0,0);
}
document.addEventListener("change",e=>{
  if(e.target.id!=="ticker") $("ticker").value="";
  if(["model","period"].includes(e.target.id)) $("scenario").value="base";
  render();
});
document.addEventListener("click",e=>{
  const button=e.target.closest("button");
  if(!button) return;
  const d=button.dataset;
  if(button.id==="save") return;
  if(d.tab) return show(d.tab);
  if(d.model) $("model").value=d.model;
  if(d.year) $("period").value=d.year;
  if(d.side) { $("side").value=d.side; $("size").value=d.size; $("lev").value=d.lev; }
  else $("side").value="short";
  $("ticker").value="";
  show(d.year||d.side?"deals":"compare");
});
window.addEventListener("hashchange",()=>{render();window.scrollTo(0,0);});
render();
window.addEventListener("load",()=>window.scrollTo(0,0));
})();
