(() => {
"use strict";
const $ = id => document.getElementById(id);
const b = JSON.parse($("data").textContent);
const models = {
  pair:"Средние + канал",channel:"Канал",average:"Средние",average_both:"Прежний портфель",
  pair_mean:"Пара + возврат",pair_strength:"Пара + сила",pair_both:"Пара + возврат + сила",
  trend:"Три трендовых правила",trend_both:"Все пять правил",mean:"Возврат",strength:"Сила",
  momentum:"Инерция",other:"Возврат + сила",average_mean:"Средние + возврат",
  average_strength:"Средние + сила",channel_mean:"Канал + возврат",channel_strength:"Канал + сила",
  channel_both:"Канал + возврат + сила",trend_mean:"Три трендовых + возврат",
  trend_strength:"Три трендовых + сила",hold:"Удержание",cash:"Деньги",filtered:"Пара с фильтром корреляции"
};
const modes = {base:"Базовые лимиты",vol:"По волатильности",corr:"Фильтр корреляции",half:"Половина риска",
  primary:"IMOEX2 · основные сессии",regime:"IMOEX2 · все дни",confirm:"Второе подтверждение",
  reverse:"Обратный приоритет",pool:"Без долей семейств",weighted:"Доли 50/25/25",
  cost:"Двойные расходы",strict:"1% объёма",price:"Без прав в капитале",short:"Короткие окна",long:"Длинные окна"};
const f = (x,n=2) => x==null?"—":Number(x).toLocaleString("ru-RU",{maximumFractionDigits:n,minimumFractionDigits:n});
const signed = x => x==null?"—":(x>0?"+":"")+f(x);
const pct = x => x==null?"—":signed(x)+"%";
const date = d => d?d.split("-").reverse().join("."):"—";
const rub = x => f(x)+" ₽";
const add = (parent,tag,txt,cls="") => {
  const node=document.createElement(tag);
  if(txt!=null) node.textContent=txt;
  node.className=cls; parent.append(node); return node;
};
function options(id,values,preferred=$(id).value) {
  const el=$(id); el.replaceChildren();
  for(const [key,name] of values) el.add(new Option(name,key));
  if(values.some(v=>v[0]===preferred)) el.value=preferred;
}
function table(id,headers,rows,focus=-1) {
  const t=$(id); t.replaceChildren();
  const tr=add(add(t,"thead"),"tr"); headers.forEach(h=>add(tr,"th",h));
  const body=add(t,"tbody");
  for(const [i,row] of rows.entries()){
    const r=add(body,"tr",null,i===focus?"selected":"");
    for(const val of row) add(r,"td",val??"—");
  }
  if(!rows.length) add(add(body,"tr"),"td","Нет наблюдений").colSpan=headers.length;
}
function cards(id,values) {
  const target=$(id); target.replaceChildren();
  for(const [label,value] of values){
    const div=add(target,"div",null,"stat metricbox");
    add(div,"span",label); add(div,"b",value);
  }
}
const period=()=>$("period").value;
const run=(name,mode="base")=>period()+"/"+name+"/"+mode;
const label=key=>{
  const [,name,mode]=key.split("/");
  return models[name]+(mode==="base"?"":" · "+modes[mode]);
};
const variations=m=>["base",...(b.modes[m]?[...b.modes[m],...b.filters]:[])];
const newModel=()=>{
  options("variant",variations($("portfolio").value).map(k=>[k,modes[k]]));
  $("variant").disabled=$("variant").options.length<2;
};
options("portfolio",Object.keys(models).filter(k=>b.models[k]).map(k=>[k,models[k]]),"pair");
newModel();
const focusRuns=["pair/base","pair/corr","average_both/base","pair_both/base","pair_both/weighted"];
options("entryCase",focusRuns.map(k=>[k,label("all/"+k)]));
options("family",["pair","average","channel","trend"].map(k=>[k,models[k]]));
options("riskCase",["pair","average_both","pair_both"].map(k=>[k,models[k]]));
const contrasts=[...new Set(b.impact.map(x=>x.model+"/"+x.other))];
options("contrast",contrasts.map(k=>[k,k.split("/").map(m=>models[m]).join(" против ")]),"filtered/pair");
let chart,active;
const colors=["#006e66","#b05b20","#4668af","#726477"];
function chartData(key) {
  const days=b.paths[period()],dates=days.map(x=>Date.parse(x));
  const dd=$("metric").value==="dd";
  const keys=Array.from(new Set([key,run(key.split("/")[1]),run("channel"),run("average")]));
  const series=keys.map((k,i)=>{
    let peak=0;
    const values=b.paths[k].map(x=>{peak=Math.max(peak,x);return dd?(x/peak-1)*100:x;});
    return {key:k,values,color:colors[i]};
  });
  const lo=Math.min(...series.map(s=>Math.min(...s.values)));
  const hi=Math.max(...series.map(s=>Math.max(...s.values)));
  const step=nice((hi-lo||1)/4);
  chart={days,dates,dd,series,lo:Math.floor(lo/step)*step,hi:Math.ceil(hi/step)*step,step};
  $("cursor").max=days.length-1; $("cursor").value=days.length-1;
  paint();
}
function nice(x){
  const factor=10**Math.floor(Math.log10(x));
  return [1,2,2.5,5,10].find(v=>v*factor>=x)*factor;
}
function paint(){
  if(!chart||active!=="compare") return;
  const canvas=$("figure"),ctx=canvas.getContext("2d"),ratio=window.devicePixelRatio||1;
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!h) return;
  canvas.width=Math.round(w*ratio); canvas.height=Math.round(h*ratio);
  ctx.scale(ratio,ratio);
  const {dates,days,series,lo,hi,step,dd}=chart;
  const x0=w<540?49:69,x1=w-12,y0=15,y1=h-27;
  const X=t=>x0+(t-dates[0])/(dates.at(-1)-dates[0])*(x1-x0);
  const Y=v=>y1-(v-lo)/(hi-lo)*(y1-y0);
  const index=Number($("cursor").value);
  chart.at=px=>dates[0]+(px-x0)/(x1-x0)*(dates.at(-1)-dates[0]);
  function line(x,y,u,v,color,width=1){
    ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke();
  }
  ctx.fillStyle="#52697b";ctx.font='12px "Segoe UI", sans-serif';ctx.textAlign="right";
  for(let j=0;j<=Math.round((hi-lo)/step);j++){
    const v=lo+step*j;
    line(x0,Y(v),x1,Y(v),v===(dd?0:100000)?"#9bb6bd":"#e0e9ed");
    ctx.fillText(dd?f(v,Number.isInteger(step)?0:1)+"%":(w<540?f(v/1000,step<1000?1:0)+" т.":f(v,0)),x0-7,Y(v)+4);
  }
  const gapA=Date.parse("2022-02-25"),gapB=Date.parse("2022-03-24");
  if(gapA>=dates[0]&&gapB<=dates.at(-1)){
    ctx.fillStyle="#fce7bd";ctx.fillRect(X(gapA),y0,X(gapB)-X(gapA),y1-y0);
  }
  ctx.fillStyle="#52697b";ctx.textAlign="left";
  const yearSpan=Number(days.at(-1).slice(0,4))-Number(days[1].slice(0,4));
  const ticks=period()==="2022"?(w<530?3:6):Math.max(1,Math.min(yearSpan,w<530?3:Math.floor((x1-x0)/80)));
  for(let i=0;i<=ticks;i++){
    const yr=Number(days[1].slice(0,4))+Math.round(i/ticks*yearSpan);
    const ix=period()==="2022"?Math.max(1,Math.round(i/ticks*(days.length-1))):
      dates.findIndex((v,k)=>k>0&&days[k].startsWith(String(yr)));
    const text=period()==="2022"?date(days[ix]).slice(0,5):days[ix].slice(0,4);
    ctx.textAlign=i===0?"left":period()==="2022"&&i===ticks?"right":"center";
    ctx.fillText(text,X(dates[ix]),h-6);
  }
  for(const s of [...series].reverse()){
    ctx.beginPath();ctx.lineJoin="round";ctx.strokeStyle=s.color;ctx.lineWidth=s===series[0]?2.3:1.45;
    s.values.forEach((v,i)=>{
      if(!i||dates[i]===gapB)ctx.moveTo(X(dates[i]),Y(v)); else ctx.lineTo(X(dates[i]),Y(v));
    });
    ctx.stroke();
  }
  const marker=X(dates[index]);
  line(marker,y0,marker,y1,"#779099");
  const legend=$("legend");legend.replaceChildren();
  add(legend,"strong",date(days[index]));
  for(const s of series){
    ctx.beginPath();ctx.arc(marker,Y(s.values[index]),3.7,0,Math.PI*2);
    ctx.fillStyle=s.color;ctx.fill();ctx.strokeStyle="white";ctx.lineWidth=1;ctx.stroke();
    const row=add(legend,"span");
    add(row,"i").style.borderColor=s.color;
    add(row,"span",label(s.key));add(row,"b",dd?f(s.values[index])+"%":rub(s.values[index]));
  }
  $("cursor").setAttribute("aria-valuetext",legend.innerText);
}
function seek(e){
  if(!chart?.at) return;
  const {dates}=chart;
  const x=chart.at(e.clientX-$("figure").getBoundingClientRect().left);
  let lo=0,hi=dates.length-1;
  while(lo<hi){ const mid=Math.floor((lo+hi)/2); if(dates[mid]<x)lo=mid+1; else hi=mid; }
  $("cursor").value=lo>0&&x-dates[lo-1]<dates[lo]-x?lo-1:lo;
  paint();
}
function compare(){
  const name=$("portfolio").value,mode=$("variant").value,key=run(name,mode),r=b.results[key];
  cards("headline",[["Доходность",pct(r.net_pct)],["Макс. просадка",f(r.drawdown_pct)+"%"],["Итог",rub(r.final)],["Дней с позицией",f(r.exposure_pct,1)+"%"]]);
  chartData(key);
  const diff=r.net_pct-b.results[run("channel")].net_pct;
  $("finding").textContent=(key===run("channel")?"":("Разница с отдельным каналом "+signed(diff)+" п. п. "))+
    (r.frozen?"С "+date(r.frozen)+" до конца периода нет позиций и действовал запрет покупок. ":
      r.first_pause?"Первая пауза на закрытии "+date(r.first_pause)+". ":"")+
    (r.matched?"Ежедневные остатки сверены с М5. ":"")+
    (name==="cash"||name==="hold"?"":"Закрытых позиций "+r.closed+", защитных выходов "+r.protected+", открытых на конец "+r.open+".");
  const keys=Object.keys(models).filter(m=>b.models[m]).map(m=>run(m));
  if(mode!=="base")keys.unshift(key);
  table("base",["Стратегия","Итог","Просадка","Покупок","В рынке","Расходы, ₽","Начислено, ₽","Без входов, дн."],keys.map(k=>{
    const z=b.results[k];
    return [label(k),pct(z.net_pct),f(z.drawdown_pct)+"%",z.buys,f(z.exposure_pct,1)+"%",f(z.fees+z.friction),f(z.income),["hold","cash"].includes(k.split("/")[1])?"—":z.no_entry];
  }),keys.indexOf(key));
  table("years",["Год","На начало, ₽","На конец, ₽","Доходность","Просадка","Дней с позицией"],
    b.years.filter(x=>x.run===key).map(x=>[x.year,f(x.initial),f(x.final),pct(x.net),f(x.dd)+"%",x.invested+" / "+x.days]));
}
const chosen=()=>period()+"/"+$("entryCase").value;
function entries(reset=false){
  const key=chosen(),r=b.results[key],cases=b.causes.filter(x=>x.run===key);
  options("author",cases.map(x=>[x.model,models[x.model]]),$("author").value||"channel");
  const data=cases.find(x=>x.model===$("author").value);
  if(!data){$("entryCards").textContent="Нет самостоятельных покупок.";return;}
  cards("entryCards",[["Входы отдельно",data.solo],["Тот же владелец",data.matched],["Из них меньшим объёмом",data.smaller],["Не совпали",data.missed]]);
  $("reasons").replaceChildren();
  const flags=Object.entries(data.why).sort((a,b)=>b[1]-a[1]);
  for(const [k,n] of flags){
    const block=add($("reasons"),"span",k+" ");add(block,"strong",n);
  }
  options("reason",[["miss","Несовпавшие входы"],["all","Все покупки"],["same","Совпавшие входы"],...flags.map(([k])=>[k,k])],reset?"miss":$("reason").value);
  options("symbol",[["","Все бумаги"],...["GAZP","LKOH","MGNT","NLMK","NVTK","ROSN","SBER"].map(s=>[s,s])],reset?"":$("symbol").value);
  const reason=$("reason").value;
  const rows=b.breakdown.filter(x=>x.run===key&&x.model===data.model&&(!$("symbol").value||x.symbol===$("symbol").value)&&
   (reason==="all"||(reason==="miss"&&x.joint_result==null)||(reason==="same"&&x.joint_result!=null)||reason===x.reason));
  $("entryNote").textContent="Показано "+rows.length+" из "+data.solo+". Результат выбранных покупок на отдельном счёте "+rub(rows.reduce((s,x)=>s+x.solo_result,0))+".";
  table("caseRows",["Сигнал","Покупка отдельно","Акция","Причина","Лоты отдельно","Лоты в портфеле","Владелец","Отдельно, ₽","Совпало, ₽"],
    rows.map(x=>[date(x.source.split("/")[1]),date(x.opening),x.symbol,x.reason,x.solo_lots,x.actual_lots,models[x.owner]||"—",f(x.solo_result),f(x.joint_result)]));
  $("entryTotals").textContent="Конфликтов "+r.conflicts+", истекло сигналов "+r.expired+", уменьшено заявок "+r.reduced+", покупок "+r.buys+".";
  table("blocks",["Причина нулевого объёма","Случаи"],Object.entries(r.filters).sort((a,b)=>b[1]-a[1]));
}
function value(){
  const key=run($("family").value+"_both"),selected=b.value.filter(x=>x.run===key);
  table("contributions",["Семейство","Отдельно, ₽","По сделкам, ₽","Добавлено последним, ₽","Средний вклад, ₽"],
    selected.map(x=>[x.family==="trend"?"Тренд":models[x.family],f(x.solo),f(x.actual),f(x.last),f(x.shapley)]));
  $("sumCheck").textContent="Итог портфеля "+rub(b.results[key].final)+". Вклад по сделкам "+rub(selected.reduce((s,x)=>s+x.actual,0))+
    ". Сумма средних вкладов "+rub(selected.reduce((s,x)=>s+x.shapley,0))+".";
  table("overlap",["Правила","Корреляция","Оба в рынке","Общие бумаги","Общий сектор","Вместе в минусе","Из них в стресс"],
      b.overlap.filter(x=>x.period===period()).map(x=>[models[x.left]+" / "+models[x.right],f(x.corr,3),x.both,x.same,x.sector,x.losses,x.stressed_losses+" из "+x.stress]));
  const [from,to]=b.periods[period()];
  const all=b.rank.filter(x=>x.day>=from&&x.until<=to),complete=all.filter(x=>x.leaders!=null);
  $("ranking").textContent="После оценки расходов три лидера опередили равные доли в "+complete.filter(x=>x.after_leaders>x.after_uniform).length+
    " из "+complete.length+" полных интервалов. Неполных интервалов "+(all.length-complete.length)+".";
  table("ranks",["Отбор","До","Три лидера","Лидеры","Равные доли","Разница, п. п."],
    [...all].reverse().map(x=>[date(x.day),date(x.until),x.selected.join(" · "),pct(x.after_leaders),pct(x.after_uniform),
      x.leaders==null?"—":signed(x.after_leaders-x.after_uniform)]));
}
function risk(){
  const portfolio=$("riskCase").value,r=b.results[run(portfolio)],ctx=b.contexts[period()];
  table("changes",["Режим","Итог","Разница, п. п.","Просадка","Разница, п. п.","Покупок","Отказов при паузе","Гэпы ниже защиты"],
   variations(portfolio).map(m=>{
     const x=b.results[run(portfolio,m)];
     return [modes[m],pct(x.net_pct),signed(x.net_pct-r.net_pct),f(x.drawdown_pct)+"%",signed(x.drawdown_pct-r.drawdown_pct),x.buys,x.pause_blocks,x.gaps];
   }),0);
  $("stopInfo").textContent=(r.first_pause?"База впервые закрыла день с запретом покупок "+date(r.first_pause)+". ":"В базе не было запрета покупок на закрытии. ")+
    (r.frozen?"С "+date(r.frozen)+" и до конца периода счёт оставался без позиций под запретом. ":"")+
    "В базовом варианте без позиций при действующем запрете прошло "+r.flat_paused+" дней наблюдений.";
  table("regime",["Окно индекса","Дат счёта","Контекст известен","Неизвестен","Снижение риска","Лимит определил размер"],
   [["Все даты",ctx.days,ctx.days-ctx.direction,ctx.direction,ctx.reduce,b.results[run(portfolio,"regime")].binding],
    ["Основные сессии",ctx.days,ctx.days-ctx.main_direction,ctx.main_direction,ctx.main_reduce,b.results[run(portfolio,"primary")].binding]]);
}
function evidence(){
  const left=b.tests.filter(x=>x.period==="A"),right=b.tests.filter(x=>x.period==="B");
  const passed=left.filter((x,i)=>x.passed&&right[i].passed).length;
  $("testResult").textContent="Оба участка прошли "+passed+" из "+left.length+" сравнений. Независимая история остаётся закрытой.";
  table("tests",["Вариант","Ориентир","A · прирост","A · граница","B · прирост","B · граница","Пройдено"],
    left.map((x,i)=>[label(x.run),label(x.reference),signed(x.annual),signed(x.lower),signed(right[i].annual),
       signed(right[i].lower),Number(x.passed)+Number(right[i].passed)+" / 2"]));
  const rows=b.impact.filter(x=>x.period===$("sample").value&&x.model+"/"+x.other===$("contrast").value);
  $("effect").textContent="Доходность выше при не большей просадке в "+rows.filter(x=>x.dominates).length+" из "+rows.length+
   " проверок. Разницы указаны в процентных пунктах за весь выбранный участок.";
  table("stress",["Условие","Вариант","Ориентир","Разница","Просадка","Просадка базы","Разница"],
   rows.map(x=>{
     const a=b.results[x.run],r=b.results[x.reference];
     return [modes[x.mode]||"Без "+x.mode.slice(3),pct(a.net_pct),pct(r.net_pct),signed(x.delta),f(a.drawdown_pct)+"%",f(r.drawdown_pct)+"%",signed(x.change)];
   }));
}
function files(){
  const {counts:c}=b;
  cards("checked",[["Состояний счёта",f(c.days,0)],["Исполнений",f(c.slices,0)],["Из них с остатком",f(c.partial,0)],["Начислений",f(c.right,0)]]);
}
const pages={compare,entries,value,risk,evidence,files};
function show(name){
  active=Object.hasOwn(pages,name)?name:"compare";
  for(const tab of document.querySelectorAll("button[data-tab]")){
    const on=tab.dataset.tab===active;
    tab.setAttribute("aria-pressed",String(on));$(tab.dataset.tab).hidden=!on;
  }
  $("rangeLabel").hidden=["evidence","files"].includes(active);
  pages[active]();
}
for(const tab of document.querySelectorAll("button[data-tab]")){
  tab.onclick=()=>{history.replaceState(null,"","#"+tab.dataset.tab);show(tab.dataset.tab);};
}
$("period").onchange=()=>show(active);
$("portfolio").onchange=()=>{newModel();compare();};
$("variant").onchange=$("metric").onchange=compare;
$("entryCase").onchange=$("author").onchange=()=>entries(true);
$("symbol").onchange=$("reason").onchange=()=>entries();
$("family").onchange=value;
$("riskCase").onchange=risk;
$("sample").onchange=$("contrast").onchange=evidence;
$("cursor").oninput=paint;
$("figure").onpointermove=seek;$("figure").onpointerdown=seek;
window.addEventListener("resize",paint);
window.addEventListener("hashchange",()=>show(location.hash.slice(1)));
show(location.hash.slice(1));
})();
