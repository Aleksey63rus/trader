(() => {
"use strict";
const el = id => document.getElementById(id), val = id => el(id).value;
const d = JSON.parse(el("data").textContent), ex = d.example;
const n = (x,k=2) => x==null?"—":x.toLocaleString("ru-RU",{minimumFractionDigits:k,maximumFractionDigits:k});
const sig = (x,k=2) => x==null?"—":(x>0?"+":"")+n(x,k);
const rate = x => x==null?"—":sig(x)+"%";
const tone = x => '<span class="'+(x==null||x===0?"quiet":x>0?"good":"bad")+'">'+rate(x)+'</span>';
const rub = x => x==null?"—":n(x)+" ₽";
const dt = t => t?t.slice(0,10).split("-").reverse().join(".")+t.slice(10,16):"—";
const side = q => q.side===1?"Покупка":"Шорт";
const tag = x => dt(x).slice(0,5);
const periods = {all:"2017–2026",A:"2017–2020",B:"2021–2023","2022":"2022",C:"2024–2026"};
function options(id,rows,preferred){
  const box=el(id),sel=preferred??box.value;
  box.replaceChildren(...rows.map(([key,title])=>new Option(title,key)));
  if(rows.some(([key])=>key===sel))box.value=sel;
}
function table(id,head,rows,index=-1){
  el(id).innerHTML="<table><thead><tr>"+head.map(k=>"<th>"+k+"</th>").join("")+"</tr></thead><tbody>"+
    rows.map((row,i)=>'<tr class="'+(i===index?"active":"")+'">'+row.map(k=>"<td>"+k+"</td>").join("")+"</tr>").join("")+"</tbody></table>";
}
function stats(id,rows){
  el(id).innerHTML=rows.map(([a,b])=>"<span>"+a+"<b>"+b+"</b></span>").join("");
}
const teal="#006d60",red="#b24039",orange="#b85f0a",navy="#345675",muted="#dfe8ea";
const line=(x,y,u,v,c,w=1,dash="")=>'<line x1="'+x+'" x2="'+u+'" y1="'+y+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>';
const label=(x,y,t,anchor="start")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+t+'</text>';
const poly=(a,c,w=2)=>'<polyline points="'+a.join(" ")+'" fill="none" stroke="'+c+'" stroke-linejoin="round" stroke-width="'+w+'"/>';
function axes(svg,dates,bottom,top,k){
  const w=svg.clientWidth,h=svg.clientHeight,l=w<500?46:58,r=w-14,base=h-26;
  const x=i=>l+(r-l)*(i+.5)/dates.length,y=p=>base-(base-18)*(p-bottom)/(top-bottom);
  let html="";
  for(let i=0;i<=4;i++){
    const p=bottom+i*(top-bottom)/4;
    html+=line(l,y(p),r,y(p),muted)+label(l-6,y(p)+4,n(p,k),"end");
  }
  const ticks=Math.min(dates.length-1,Math.max(2,Math.floor(w/135)));
  for(let i=0;i<=ticks;i++){
    const j=Math.round(i*(dates.length-1)/ticks);
    html+=label(x(j),h-5,dates.length>200?dates[j].slice(5,7)+"."+dates[j].slice(2,4):tag(dates[j]),i===0?"start":i===ticks?"end":"middle");
  }
  return {x,y,l,r,html,dx:(r-l)/dates.length};
}
const days=d.candles,entryDay=ex.manual.entry.slice(0,10),slider=el("until");
const at=day=>days.findIndex(q=>q.day===day.slice(0,10));
slider.min=at("2026-08-24"); slider.max=days.length-1; slider.value=slider.max;
let stops=[];
function price(){
  const source=val("initial"),tf=val("trail"),name=tf.startsWith("h")?(source==="manual"?"manual_":"raw_")+tf:(source==="manual"?tf+"_follow":"raw_"+tf);
  const trade=ex[source],p=ex[name],cut=+slider.value,rows=days.slice(0,cut+1),last=rows.at(-1),day=last.day;
  const open=day>=entryDay,closed=p.exit&&day>=p.exit.slice(0,10),done=closed||cut===+slider.max;
  const moves=p.stops.filter(t=>t.active.slice(0,10)<=day),sl=last[name]??(closed?p.last:null);
  const eventDays=[...new Set(p.stops.map(t=>at(t.active)))].filter(i=>!p.exit||i!==at(p.exit));
  stops=[at(trade.day),at(entryDay),...eventDays,...(p.exit?[at(p.exit)]:[]),+slider.max];
  el("stamp").textContent=dt(day);
  el("prev").disabled=cut<=+slider.min;el("next").disabled=cut>=+slider.max;
  el("track").textContent=closed?"Закрыта по SL":open?"Позиция открыта":"Ждём пробой";
  stats("gazstats",[
    [open?"Цена входа":"Порог",rub(open?trade.price:trade.trigger)],
    [closed?"Последний SL":open?"Действующий SL":"Первый SL",rub(sl??trade.sl)],
    [closed?"Цена выхода":"Закрытие дня",rub(closed?p.exit_px:last.close)],
    [closed?"Итог после расходов":"Переносов SL",closed?rub(p.net):moves.length]
  ]);
  const svg=el("candles");
  const low=Math.floor(Math.min(...rows.map(t=>t.low),trade.sl))-1,high=Math.ceil(Math.max(...rows.map(t=>t.high)))+1;
  const {x,y,l,r,html,dx}=axes(svg,rows.map(t=>t.day),low,high,0);
  let body=html;
  const candles=[],active=[];
  for(const [i,t] of rows.entries()){
    const color=t.close>=t.open?teal:red;
    candles.push('<g><title>'+dt(t.day)+' · '+[t.open,t.high,t.low,t.close].map(v=>n(v)).join(" / ")+'</title>'+
      line(x(i),y(t.high),x(i),y(t.low),color,Math.min(1.2,dx*.52))+
      line(x(i),y(t.open),x(i),y(t.close)+.15,color,Math.max(1,dx*.71))+"</g>");
    if(t[name]!=null)active.push([x(i)-dx/2,y(t[name])],[x(i)+dx/2,y(t[name])]);
  }
  if(open)body+=line(x(at(entryDay)),y(trade.price),r,y(trade.price),navy,1.2,"4 4");
  body+=line(x(at(trade.prior_day)),y(trade.prior),x(at(trade.day)),y(trade.prior),orange,2);
  body+=candles.join("")+poly(active,orange,2.35);
  for(const m of moves.filter(t=>days[at(t.active)][name]===t.level))body+='<circle cx="'+x(at(m.active))+'" cy="'+y(m.level)+'" r="3" fill="'+orange+'"><title>'+dt(m.active)+' · SL '+n(m.level)+'</title></circle>';
  function pin(day,px,text,offset){
    const a=x(at(day)),b=y(px),t=Math.max(19,Math.min(svg.clientHeight-33,b+offset));
    const end=Math.max(l+5,Math.min(r-5,a));
    return line(a,b,a,t,navy,1.3)+'<circle cx="'+a+'" cy="'+b+'" r="4" fill="'+navy+'" stroke="white"/>'+
      '<g class="pin">'+label(end,t-4,text,a>(l+r)/2?"end":"start")+"</g>";
  }
  if(open)body+=pin(entryDay,trade.price,svg.clientWidth<520?"Вход":"Вход 84,05",-39);
  if(closed)body+=pin(p.exit.slice(0,10),p.exit_px,svg.clientWidth<520?"Выход":"Выход "+n(p.exit_px),48);
  svg.innerHTML=body;
  function read(t){
    el("read").textContent=dt(t.day)+"  ·  Откр. "+n(t.open)+"  ·  Макс. "+n(t.high)+"  ·  Мин. "+n(t.low)+"  ·  Закр. "+n(t.close)+"  ·  SL "+n(t[name])+(t.primary?"":"  ·  вне основного календаря");
  }
  read(last);
  svg.onpointermove=e=>read(rows[Math.max(0,Math.min(cut,Math.floor((e.clientX-svg.getBoundingClientRect().left-l)/dx)))]);
  svg.onpointerleave=()=>read(last);
  const move=p.high-trade.price,held=p.exit_px-trade.price;
  el("path").textContent=closed?
    tag(p.touched)+" в "+p.touched.slice(11)+" цена коснулась SL "+rub(p.last)+". В "+p.exit.slice(11)+" продажа по "+rub(p.exit_px)+". Удержано "+rub(held)+" из "+rub(move)+" на акцию ("+n(100*held/move,1)+"% до комиссии). Максимум в окне исполнения "+rub(p.high)+". Комиссия "+rub(p.fee)+". Итог "+n(p.r)+"R.":
    !open?"Свеча опустилась ниже 82 ₽ и закрылась выше уровня. Покупка возможна при проходе 84 ₽ следующей сессией.":
    (done?"На дату среза позиция открыта. ":"")+"С "+dt(trade.entry)+" в позиции "+trade.qty+" акций. "+(moves.length?"Последний перенос по экстремуму от "+dt(moves.at(-1).pivot)+".":"Подтверждённой опоры для повышения стопа пока нет.");
  const names=["Сигнал","Вход",...eventDays.map(i=>"SL "+(1+p.stops.filter(t=>at(t.active)<=i).length)),...(p.exit?["Выход"]:[]),"Срез"];
  el("moves").replaceChildren(...stops.map((v,i)=>{
    const b=document.createElement("button");b.textContent=names[i]+" · "+tag(days[v].day);b.className=cut===v?"active":"";b.onclick=()=>seek(v);return b;
  }));
  table("changes",["Событие","Экстремум","Уровень известен","Начало действия","SL, ₽"],
    [["SL 1",dt(trade.day),"Закрытие дня",open?dt(trade.entry):"Ожидание",n(trade.sl)],...moves.map((q,i)=>["SL "+(i+2),dt(q.pivot),dt(q.known),dt(q.active),n(q.level)])]);
}
function seek(i){slider.value=i;price();}
el("prev").onclick=()=>seek(stops.filter(i=>i<+slider.value).at(-1)??slider.min);
el("next").onclick=()=>seek(stops.find(i=>i>+slider.value)??slider.max);
slider.oninput=price;el("initial").onchange=el("trail").onchange=price;
const tickets=new Map(d.signals.map(q=>[q.id,q]));
function ticket(){
  const q=tickets.get(val("ticket"));
  if(!q){el("idea").textContent="По этому набору условий сигналов нет.";el("ticketPath").textContent="Измените фильтры.";return;}
  el("idea").textContent=side(q)+" · "+q.symbol+" · "+dt(q.day)+". Уровень "+rub(q.prior)+" от "+dt(q.prior_day)+
    ". Минимум "+n(q.low)+", максимум "+n(q.high)+", закрытие "+n(q.close)+". Порог "+rub(q.trigger)+", SL "+rub(q.sl)+". "+
    (q.wave?"Точки 0–4 по порядку "+q.points.map(t=>n(t[1])).join(" → ")+".":"Строгого совпадения с 5 / 3 нет.");
  const steps=d.stops.filter(t=>t.id===q.id);
  el("ticketPath").textContent=!q.entry?"Без входа · "+q.status+".":
    "Вход "+dt(q.entry)+" по "+rub(q.price)+" × "+q.qty+". "+(steps.length?"SL "+steps.map(t=>tag(t.active)+" → "+n(t.level)).join(", ")+". ":"Без переносов. ")+
    (q.exit?"Выход "+dt(q.exit)+" по "+rub(q.exit_px)+" · "+q.reason+". Итого "+rub(q.net)+" ("+rate(q.pct)+").":"На срезе позиция открыта.")+
    (q.complete?" При первом SL 4% итог "+rub(q.pct_net)+". Со своим SL и сопровождением 4Ч итог "+rub(q.h4_net)+", на 8Ч "+rub(q.h8_net)+".":" Неполное окно исключено из средних.");
}
function sample(preferred){
  const frame=val("frame"),s=+val("direction"),subset=val("subset"),period=val("sample");
  const a=d.comparison.find(q=>q.frame===frame&&q.side===s&&q.subset===subset&&q.period===period);
  stats("sampleStats",[["Сигналов",a.signals],["Входов",a.filled],["Полных пар",a.paired],["Прибыльных",a.wins]]);
  table("paired",["Начальный стоп и сопровождение","Среднее","Медиана","Худший исход","Среднее в R"],[
    ["За свечой + фракталы "+(frame==="D"?"1Д":"1Н"),tone(a.mean_pct),tone(a.median),tone(a.worst),n(a.mean_r,3)],
    ["За свечой + фракталы 4Ч",tone(a.h4_pct),tone(a.h4_median),tone(a.h4_worst),n(a.h4_r,3)],
    ["За свечой + фракталы 8Ч",tone(a.h8_pct),tone(a.h8_median),tone(a.h8_worst),n(a.h8_r,3)],
    ["4% + фракталы "+(frame==="D"?"1Д":"1Н"),tone(a.start4),tone(a.median4),tone(a.worst4),"другой риск"],
    ["За свечой без переносов",tone(a.fixed_pct),"—","—",n(a.fixed_r,3)]
  ],0);
  el("impact").textContent=a.paired?
    "Против 4% структурный SL улучшил "+a.own_better+" исходов, ухудшил "+a.own_worse+", совпало "+(a.paired-a.own_better-a.own_worse)+". "+
    (a.without_min!=null?"При исключении по одному году разница средних от "+sig(a.without_min)+" до "+sig(a.without_max)+" п. п. ":"")+
    (a.paired<30?"Мало наблюдений для устойчивого вывода.":"Медиана показывает результат в середине выборки."):
    "Нет пар с полным сроком наблюдения.";
  const rows=d.signals.filter(q=>q.frame===frame&&(!s||q.side===s)&&(subset==="all"||q.wave===(subset==="wave"))&&
    (period==="all"||(period==="2022"?q.day.startsWith("2022"):q.day>="2024-01-01"))).sort((a,b)=>b.day.localeCompare(a.day));
  options("ticket",rows.map(q=>[q.id,dt(q.day)+" · "+q.symbol+" · "+side(q)+" · "+q.status]),preferred);
  ticket();
}
for(const id of ["frame","direction","subset","sample"])el(id).onchange=()=>sample();
el("ticket").onchange=ticket;
function show(id,subset){
  for(const [k,v] of Object.entries({frame:"D",direction:"0",subset,sample:"all"}))el(k).value=v;
  sample(id);
}
el("waveExample").onclick=()=>show("GAZP/D/2024-06-20/1/fractal","wave");
el("lossExample").onclick=()=>show("NLMK/D/2022-09-30/1/fractal","all");
function pairText(){
  const t=d.pairs.find(q=>q.id===val("pairId"));
  el("pairText").textContent=t?t.symbol+" · "+side(t)+" · "+dt(t.entry)+" по "+rub(t.price)+" × "+t.qty+
    ". Контрольный SL "+n(t.old_sl)+", выход "+dt(t.old_exit)+" по "+n(t.old_price)+" ("+t.old_reason+"), итог "+rub(t.old_net)+
    ". Свой SL "+n(t.new_sl)+", выход "+dt(t.new_exit)+" по "+n(t.new_price)+" ("+t.new_reason+"), итог "+rub(t.new_net)+
    ". Разница "+sig(t.diff)+" ₽.":"Нет общих входов.";
}
function pairs(){
  const p=val("pairWindow"),dates=d.dates[p],groups=d.groups.filter(q=>q.period===p);
  options("owner",groups.map(q=>[q.owner,d.owners[q.owner]]));
  table("rules",["Стратегия","Первый SL","Пар","При 4%","Свой SL","Разница, п. п.","Выходы по SL · 4% / свой"],
    groups.map(q=>[d.owners[q.owner],d.rules[q.owner],q.n,tone(q.old),tone(q.new),sig(q.new-q.old,3),q.oldSL+" / "+q.newSL]),groups.findIndex(q=>q.owner===val("owner")));
  const cases=d.pairs.filter(q=>q.owner===val("owner")&&q.day>=dates[0]&&q.end<=dates.at(-1));
  options("pairId",cases.sort((a,b)=>Math.abs(b.diff)-Math.abs(a.diff)).map(q=>[q.id,dt(q.day)+" · "+q.symbol+" · Δ "+sig(q.diff)+" ₽"]));
  pairText();
}
el("pairId").onchange=pairText;el("pairWindow").onchange=el("owner").onchange=pairs;
function portfolio(){
  const p=val("period"),fee=val("fee"),ref=val("bench"),sideBox=el("side");
  sideBox.disabled=!["C","all"].includes(p);
  if(sideBox.disabled)sideBox.value="both";
  const base=p+"/"+fee+"/",prefix=base+val("side")+"/";
  const methods=d.results.filter(q=>d.accounts[prefix+q.key]);
  options("method",methods.map(q=>[q.key,q.title]));
  const m=val("method"),q=methods.find(t=>t.key===m),a=d.accounts[prefix+m];
  const cmp=q.carry&&d.accounts[prefix+"controlCash"]?"controlCash":"control";
  const control=d.accounts[prefix+cmp];
  stats("stats",[["Доходность",rate(a.pct)],["Макс. просадка",n(a.dd)+"%"],["Капитал",rub(a.nav)],["Сделок / SL",a.n+" / "+a.sl]]);
  const lines=[[d.curves[prefix+m],teal,q.title],[d.curves[prefix+cmp],navy,cmp==="control"?"H7":"H7 с остатком"],[d.passive[base+ref],orange,d.benchmarks[ref]]];
  if(m===cmp)lines.splice(1,1);
  el("legend").innerHTML=lines.map(([_,c,t])=>'<span style="color:'+c+'">━ '+t+"</span>").join("");
  const navs=lines.flatMap(v=>v[0]),min=Math.min(...navs)/1000,max=Math.max(...navs)/1000;
  const svg=el("equity"),axis=axes(svg,d.dates[p],Math.floor(min)-1,Math.ceil(max)+1,0);
  svg.innerHTML=axis.html+line(axis.l,axis.y(100),axis.r,axis.y(100),navy,.8,"3 4")+
    lines.reverse().map(([seq,c])=>poly(seq.map((v,i)=>axis.x(i).toFixed(2)+","+axis.y(v/1000).toFixed(2)),c,c===teal?2.25:1.5)).join("");
  el("balances").textContent="Капитал в тыс. ₽. Разница с контролем "+sig(a.pct-control.pct)+" п. п. по доходности и "+sig(a.dd-control.dd)+" п. п. по просадке. "+
    "Отдельно начислено на свободные средства "+rub(a.interest)+". "+(q.carry&&cmp==="control"?"Для этой стороны доступен контроль без начислений.":"");
  el("load").textContent="Средняя загрузка покупок "+n(a.long)+"%, шортов "+n(a.short)+"%. Свободно "+n(a.free_pct)+"%. Сигналов "+a.signals+", заявок "+a.sent+
    ", повторов исполнено "+a.repeats+" из "+a.retries+" предложенных. Отказы по риску и SL "+a.filtered+". Комиссии "+rub(a.fee)+", плата за месяцы "+rub(a.monthly)+", заём "+rub(a.borrow)+".";
  table("compare",["Модель","Доходность","Просадка","Сделок","Покупки, ₽","Шорты, ₽","Начислено, ₽","Повторы"],
    methods.map(t=>{const r=d.accounts[prefix+t.key];return ['<button data-method="'+t.key+'">'+t.title+'</button>',tone(r.pct),n(r.dd)+"%",r.n,sig(r.long_net),sig(r.short_net),n(r.interest),r.repeats];}),
    methods.findIndex(t=>t.key===m));
  for(const btn of el("compare").querySelectorAll("button"))btn.onclick=()=>{el("method").value=btn.dataset.method;portfolio();el("portfolio").scrollIntoView();};
  const refs=Object.keys(d.benchmarks);
  table("references",["Ориентир","Доходность","Просадка","Капитал, ₽","Разница модели, п. п."],
    refs.map(k=>{const r=d.bench[base+k];return [d.benchmarks[k],tone(r.pct),n(r.dd)+"%",n(r.nav),sig(a.pct-r.pct)];}),refs.indexOf(ref));
}
options("period",Object.entries(periods),"C");
options("pairWindow",Object.entries(periods),"all");
options("bench",Object.entries(d.benchmarks),"mcftr");
options("method",d.results.map(t=>[t.key,t.title]),"core");
for(const id of ["period","method","fee","side","bench"])el(id).onchange=portfolio;
price();sample("GAZP/D/2026-08-24/1/fractal");pairs();portfolio();
let timer;
window.addEventListener("resize",()=>{clearTimeout(timer);timer=setTimeout(()=>{price();portfolio();},90);});
})();
