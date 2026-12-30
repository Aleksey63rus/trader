"use strict";
(() => {
 const $=id=>document.getElementById(id);
 const meta=JSON.parse($("meta").textContent), names=Object.fromEntries(meta.labels);
 const embedded=$("embedded") && JSON.parse($("embedded").textContent);
 const edition=document.querySelector("footer").textContent.split(" · ").pop().trim();
 const cache=new Map(), params=new URLSearchParams(location.search);
 const num=(n,d=2)=>n==null?"—":Number(n).toLocaleString("ru-RU",{maximumFractionDigits:d});
 const rub=n=>num(n)+" ₽", pct=n=>n==null?"—":num(n)+"%";
 const date=t=>t?t.slice(0,10).split("-").reverse().join(".")+t.slice(10,16):"—";
 const put=(id,v)=>{$(id).textContent=v;};
 const node=(t,x)=>Object.assign(document.createElement(t),{textContent:x});
 const dir=x=>x.side===1?"Покупка":"Шорт";
 const key=(m,f,p="all",s="both")=>[p,f,m,s,1,"base"].join("/");
 const marketNames={average:"пересечение средних 50 и 200",channel:"пробой канала 20 дней",pullback:"срыв отскока слабой акции",pa_turn:"разворот PA в кластере Фибоначчи"};
 const stamp=e=>e.day+" "+(e.time||"23:59");
 const frameName=n=>Number(n)===24?"1Д":n+"Ч";
 const fx=x=>x.reason==="Защита"||x.reason==="SL"?"Стоп-лосс":x.reason;
 function table(id,headers,rows) {
   const t=document.createElement("table"),head=t.createTHead().insertRow(),body=t.createTBody();
   for(const name of headers)head.append(node("th",name));
   for(const values of rows){
     const row=body.insertRow();
     for(const v of values){
       const cell=row.insertCell();
       cell.append(v==null?"—":v);
       if(typeof v==="string" && v.startsWith("-") && /%|₽/.test(v))cell.className="bad";
     }
   }
   $(id).replaceChildren(t);
   $(id).scrollTop=0;
 }
 function button(label,action){const b=node("button",label);b.onclick=action;return b;}
 async function get(file) {
   if(!Object.hasOwn(meta.assets,file))throw Error("Нет данных в выпуске");
   if(embedded)return embedded[file];
   if(!cache.has(file)){
     cache.set(file,fetch("/targets/data/"+file+"?edition="+edition).then(r=>{
       if(!r.ok)throw Error("Выпуск недоступен. Обновите страницу.");
       return r.json();
     }).catch(e=>{cache.delete(file);throw e;}));
   }
   return cache.get(file);
 }
 let current,market,book,visible=[],seq=0,frame="24",candles=[],offset=0,count=0,mark=null;
 const rule=$("rule"),fee=$("fee"),ticker=$("ticker"),trade=$("trade"),variant=$("variant"),focus=$("focus");
 function msg(text) {
   current=null;
   $("card").hidden=$("timeline").hidden=true;
   $("message").hidden=false;
   put("message",text);
 }
 function filter(x) {
   return x.symbol===ticker.value && (!x.source.startsWith("T")||x.source.startsWith(variant.value+"-")) &&
      ({"":true,up:x.net>0,loss:x.net<0,sl:!!x.touch,short:x.side<0,part:x.partial,
       hit:x.fills.some(f=>f.reason==="Тейк-профит"||f.reason==="Часть"),child:!!x.parent})[focus.value];
 }
 async function select(prefer,strict=false) {
   const token=++seq, old=rule.value==="legacy";
   msg("Загружаем сделки и подтверждённые свечи…");
   trade.replaceChildren();
   $("variantWrap").hidden=!old;
   fee.disabled=ticker.disabled=old;
   if(old)ticker.value="SBER";
   $("post").hidden=old;
   $("cost").value=fee.value;
   compare();
   try {
     const [data,tape]=await Promise.all([get(old?"legacy.json":fee.value+"-"+rule.value+".json"),get(ticker.value+".json")]);
     if(seq!==token)return;
     if(old){
       const id=prefer?.slice(0,4)||variant.value||"T001";
       variant.replaceChildren(...data.groups.map(g=>new Option(g.id+" · "+g.family+" · "+g.label,g.id)));
       variant.value=id;
     }
     market=tape;
     book=old?data.rows:data;
     visible=book.filter(filter);
     trade.replaceChildren(...visible.map(x=>new Option(date(x.start.slice(0,10))+" · "+dir(x)+" · "+rub(x.net),x.source)));
     if(!old)post();
     if(!visible.length)return msg("Нет закрытой сделки по этому фильтру. Смените отбор или акцию.");
     if(visible.some(x=>x.source===prefer))trade.value=prefer;
     else if(strict){
       trade.selectedIndex=-1;
       return msg("В этом расчёте нет указанной сделки. Выберите другую дату входа.");
     }else trade.selectedIndex=visible.length-1;
     show();
   }catch(e){if(seq===token)msg(e.message);}
 }
 function show(){
   const x=current=visible.find(v=>v.source===trade.value);
   if(!x)return msg("Нет выбранной сделки");
   const old=rule.value==="legacy";
   const plan=x.log.filter(e=>e.kind==="plan").at(-1);
   $("card").hidden=$("timeline").hidden=false;
   $("message").hidden=true;
   put("heading",x.symbol+" · "+dir(x)+" · "+x.quantity+" шт. · "+date(x.start.slice(0,10))+" — "+date(x.end.slice(0,10)));
   put("pnl",rub(x.net)); $("pnl").className=x.net>0?"good":"bad";
   const stats=[["Вход → средний выход",num(x.entry,4)+" → "+num(x.exit,4)],
      [x.side>0?"Максимум в позиции":"Минимум в позиции",rub(x.best)],
      ["Взято из хода по объёму",num(x.move)+" из "+num(x.mfe)+" ₽"],["Доля движения",pct(x.capture)]];
   $("numbers").replaceChildren(...stats.map(([label,value])=>{const n=node("span",label);n.append(node("b",value));return n;}));
   const entry=x.parent?"повтор после закрытия выше максимума дня стопа":marketNames[x.model];
   const targets=plan?(plan.skip?"Цели пропущены. "+plan.skip+".":plan.levels.map(([price,q],i)=>"TP"+(i+1)+" "+rub(price)+" на "+q+" шт.").join(" ")+"."):"";
   const leave=fx(x)==="Сигнал"?({channel:"противоположная граница канала 10 дней",average:"обратное пересечение средних",pa_turn:"истекли пять сессий",pullback:"отмена срыва отскока"})[x.model]:fx(x);
   put("why",old?x.entryWhy+" "+x.why+(x.extra?" Пример отдельного счёта с 2022 года.":""):
     "Вход по сигналу от "+date(x.source.split("/")[1])+" — "+entry+". "+targets+" Последний выход — "+leave+".");
   const best=x.side*(x.best-x.entry);
   const extra=x.partial?" От входа до лучшей цены "+rub(best)+" на акцию. К этому моменту часть позиции могла быть закрыта. Для каждой части ход измерен до её выхода.":"";
   put("money","Результат по цене "+rub(x.gross)+" · комиссии "+rub(x.fees)+" · заём "+rub(x.borrow)+
      " · выплаты со знаком "+rub(x.rights)+". До налогов и ежемесячного обслуживания."+extra);
   const links=$("route");links.replaceChildren();
   const related=[book.find(y=>y.source===x.parent),book.find(y=>y.parent===x.source)];
   related.forEach((r,i)=>{if(r)links.append(button(i?"Повторная покупка":"Предыдущий стоп",()=>{focus.value="";select(r.source,true);}));});
   links.hidden=!links.childElementCount;
   if(!embedded){
     const url=new URL(location.href);
     url.search=old?new URLSearchParams({archive:x.source}):new URLSearchParams({rule:rule.value,fee:fee.value,trade:x.source});
     history.replaceState(null,"",url);
   }
   timeline(x,plan);
   bounds();
 }
 function timeline(x,plan){
   const rows=[];
   const event=(t,title,px,qty,info,priority=1)=>rows.push([t,priority,title,px,qty,info]);
   for(const f of x.fills){
     const title=f.kind==="entry"?"Вход":f.reason==="Защита"?"Стоп-лосс":f.reason;
     event(stamp(f),title,f.price,f.quantity,"SL "+rub(f.stop)+", комиссия "+rub(f.fee),0);
   }
   event(x.start,"SL1",x.fills[0].stop,null,"Первоначальная защита");
   if(plan)plan.levels.forEach(([p,n],i)=>event(stamp(plan),"План TP"+(i+1),p,n,
     plan.leg?"Импульс "+date(plan.leg[0])+" → "+date(plan.leg[1])+" от "+num(plan.leg[2])+" до "+rub(plan.leg[3]):"1R = "+rub(plan.risk)));
   let sl=1;
   for(const e of x.log){
     if(e.kind==="move"){
       const desc=e.center?(e.frame?frameName(e.frame):e.trigger)+" · центр "+date(e.center)+", подтверждение "+date(e.known):e.trigger||"Перенос после 1R";
       event(stamp(e),"SL"+(++sl),e.stop,null,desc);
     }else if(e.kind==="target")event(stamp(e),"Касание TP"+e.number,e.price,e.qty,"Исполнение допускается со следующей минуты");
     else if(e.kind==="switch")event(stamp(e),"Смена интервала",null,null,frameName(e.old)+" → "+frameName(e.new)+
       " со следующей сессии. Ход "+num(e.r)+"R, без обновления "+e.stale+" д."+(e.pa?" Встречный PA.":""));
     else if(e.kind==="retry")event(stamp(e),e.reason,e.edge,null,"Через "+e.elapsed+" сесс. после стопа. "+(e.outcome||""));
   }
   if(x.touch)event(x.touch,"Касание SL",x.fills.at(-1).stop,null,"Цена исполнения может отличаться");
   event(x.best_at,x.side>0?"Максимум":"Минимум",x.best,null,"Лучший уровень во время владения");
   rows.sort((a,b)=>a[0].localeCompare(b[0])||a[1]-b[1]);
   table("events",["Время, МСК","Событие","Цена, ₽","Акций","Основание"],rows.map(([t,_,title,price,qty,info])=>[
      button(t.endsWith("23:59")?date(t.slice(0,10))+" · итог дня":date(t),()=>locate(t)),title,num(price,5),qty,info]));
   $("following").hidden=!x.after.length;
   if(x.after.length)table("futureTable",["Сессий","Дата","Закрытие","Изменение","Лучший ход","Против нас","Новый экстремум","Выплата"],
     x.after.map(a=>a.state==="ok"?[a.n,date(a.day),rub(a.close),pct(a.pct),pct(a.favorable),pct(a.adverse),a.new_peak?"Да":"Нет",a.action?"Да":"—"]:
     [a.n,a.state==="pending"?"Окно не завершено":"Нет котировок","—","—","—","—","—","—"]));
 }
 function post(){
   if(rule.value==="legacy")return;
   const s=meta.stats[key(rule.value,fee.value)],t=s.targets;
   const symbol=$("subset").value;
   const data=(symbol?s.by_symbol[symbol]:s.after)[$("direction").value];
   put("postTitle",names[rule.value]+" · "+fee.selectedOptions[0].text+" · "+(symbol||"семь акций")+" за весь срок. Выходов по защите "+(data[0].count+data[0].pending)+".");
   table("postStats",["Сессий","Полных окон","В нашу сторону","Среднее","Медиана","Новый экстремум","Выплаты","Неполных"],
    data.map(a=>[a.n,a.count,a.count?a.positive+" / "+pct(100*a.positive/a.count):"—",
     pct(a.average),pct(a.median),a.new_peak,a.actions,a.pending]));
   put("retryInfo",t.requests?"За весь срок по семи акциям повторных сигналов "+t.requests+", исполнено "+t.returns+", прибыльных "+t.won+
    ". Результат повторных позиций "+rub(t.retry_net)+". Принимаются только покупки по каналу и средним.":
    t.planned?"За весь срок по семи акциям цель назначена в "+t.planned+" из "+s.n+" позиций. Первую цель достигли "+(t.one||0)+
    (t.partial?", вторую "+(t.two||0):"")+". Исполнение по цели было в "+(t.executed||0)+" позициях.":
    "После стопа следим за ценой отдельно. Эти наблюдения не доступны при принятии решения о входе.");
 }
 function compare(){
   const f=$("cost").value,p=$("period").value;
   $("side").disabled=p!=="all";
   if(p!=="all")$("side").value="both";
   const side=$("side").value;
   const choices=meta.labels.map(([m,label])=>{
     const r=meta.results[key(m,f,p,side)];
     const action=button(label,()=>{rule.value=m;fee.value=f;focus.value="";select(current?.source);$("plot").scrollIntoView();});
     return [action,pct(r.net_pct),pct(r.drawdown_pct),rub(r.final),r.completed,m==="add"?"—":num(r.delta)+" п. п.",
       m==="add"?"—":num(r.ci_low)+" … "+num(r.ci_high),rub(r.fees),rub(r.borrow)];
   });
   table("accounts",["Правило","Итог","Просадка","Капитал","Закрыто","Разница","Интервал 95%","Комиссии","Заём"],choices);
   const i=meta.labels.findIndex(x=>x[0]===rule.value);
   if(i>=0)$("accounts").querySelectorAll("tbody tr")[i].classList.add("active");
   table("fixed",["Правило","Позиций","Лучше","Хуже","Без изменения","Разница"],
     meta.labels.flatMap(([m,label])=>{const d=meta.direct[f+"-"+m];return d?[[label,d.count,d.up,d.down,d.count-d.up-d.down,rub(d.delta)]]:[];}));
 }
 const svg=$("graph"),pan=$("pan");
 function at(rows,t){
   const stamp=frame==="24"?t.slice(0,10):t.slice(0,16);
   let a=0,b=rows.length;
   while(a<b){const i=(a+b)>>1;if(rows[i][0]<=stamp)a=i+1;else b=i;}
   return a-1;
 }
 function bounds(){
   if(!current)return;
   const x=current,rows=market[frame],i=at(rows,x.start),j=at(rows,x.end);
   const last=market["24"][Math.min(market["24"].length-1,atDaily(x.end)+20)][0];
   const end=$("future").checked?at(rows,last+" 23:59"):j;
   candles=rows.slice(Math.max(0,i-10),end+1);
   count=candles.length;offset=0;mark=null;
   draw();
 }
 function atDaily(t){return market["24"].findIndex(r=>r[0]===t.slice(0,10));}
 function resize(n,center){
   count=Math.min(candles.length,Math.max(9,Math.round(n)));
   offset=Math.max(0,Math.min(candles.length-count,Math.round(center-count/2)));
   mark=null;draw();
 }
 function locate(t){
   if(t>current.end&&!$("future").checked){$("future").checked=true;bounds();}
   const index=at(candles,t);
   resize(Math.min(35,candles.length),index);
   highlight(index);
   $("readout").scrollIntoView({block:"center"});
 }
 let geo;
 function highlight(i){
   if(!geo||!candles.length)return;
   mark=Math.max(offset,Math.min(offset+count-1,i));
   const [time,o,h,l,c,short]=candles[mark];
   put("readout",date(time)+"   ·   O "+num(o,4)+"    H "+num(h,4)+"    L "+num(l,4)+"    C "+num(c,4)+
     (short?"    ·   укороченная свеча":""));
   const line=$("cursor");
   if(line){const x=geo.x(mark);line.setAttribute("x1",x);line.setAttribute("x2",x);}
 }
 function draw(){
   if(!current||!candles.length)return;
   const x=current,rows=candles.slice(offset,offset+count);
   pan.max=candles.length-count;pan.value=offset;pan.hidden=count===candles.length;
   $("less").disabled=pan.hidden;$("more").disabled=count<=9;
   const W=Math.max(256,svg.clientWidth),H=svg.clientHeight,L=7,R=W-(W<470?57:78),T=21,B=H-28;
   svg.setAttribute("viewBox","0 0 "+W+" "+H);
   const step=(R-L)/count, X=i=>L+(i-offset+.5)*step;
   const pos=t=>X(at(candles,t));
   const plan=x.log.filter(e=>e.kind==="plan").at(-1);
   const moves=x.log.filter(e=>e.kind==="move");
   const stops=[{day:x.start.slice(0,10),time:x.start.slice(11),stop:x.fills[0].stop},...moves];
   const levels=plan?.levels||[],prices=rows.flatMap(r=>[r[2],r[3]]);
   const a=pos(x.start),z=pos(x.end);
   if(a<=R&&z>=L){
     prices.push(x.entry,...levels.map(v=>+v[0]));
     stops.forEach((e,i)=>{if(pos(stamp(e))<=R&&(i+1===stops.length||pos(stamp(stops[i+1]))>=L))prices.push(+e.stop);});
     for(const f of x.fills)if(pos(stamp(f))>=L&&pos(stamp(f))<=R)prices.push(+f.price);
   }
   let low=Math.min(...prices),high=Math.max(...prices);
   const pad=(high-low)*.09||1;
   high+=pad;low-=pad;
   const Y=v=>T+(high-v)*(B-T)/(high-low);
   geo={x:X,left:L,step};
   const items=[],add=s=>items.push(s);
   const line=(x1,y1,x2,y2,c,w=1,dash="")=>add(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="${w}" stroke-dasharray="${dash}"/>`);
   const rect=(x,y,w,h,fill,r=0)=>add(`<rect x="${x}" y="${y}" width="${Math.max(0,w)}" height="${h}" rx="${r}" fill="${fill}"/>`);
   const text=(x,y,label,align="start")=>add(`<text x="${x}" y="${y}" text-anchor="${align}">${label}</text>`);
   const tags=[];
   function label(px,py,word,color,above=true){
     if(px<L||px>R||py<T||py>B)return;
     const w=word.length*(W<470?6.2:7)+13, xx=Math.min(R-w,Math.max(L,px-w/2));
     let yy;
     for(let k=0;k<9;k++){
       yy=py+((k%2===0)===above?-1:1)*(19+Math.floor(k/2)*20);
       if(yy<11||yy>B-6||tags.some(b=>xx<b.x+b.w+2&&xx+w>b.x-2&&Math.abs(yy-b.y)<20))continue;
       tags.push({x:xx,y:yy,w});
       line(px,py,xx+w/2,yy,color,1);
       rect(xx,yy-9,w,18,color,4);
       add(`<text class="tag" x="${xx+w/2}" y="${yy+4}" text-anchor="middle" style="fill:white">${word}</text>`);
       return;
     }
   }
   const after=z+step/2;
   rect(L,T,Math.min(R,a-step/2)-L,B-T,"#f5f8f9");
   if(after<R)rect(Math.max(L,after),T,R-Math.max(L,after),B-T,"#f1f5f9");
   for(let i=0;i<=6;i++){
     const px=high-(high-low)*i/6,y=Y(px);
     line(L,y,R,y,"#e1e9eb");
     text(R+6,y+4,num(px,px>1000?1:2));
   }
   const skip=Math.max(1,Math.ceil((frame==="24"?96:127)/step));
   for(let i=0;i<count;i+=skip){
     const t=rows[i][0],xx=X(offset+i);
     if(xx+37>R&&i>0)continue;
     text(i?xx:L,B+20,frame==="24"?date(t):date(t).slice(0,5)+t.slice(10),i?"middle":"start");
   }
   add(`<defs><clipPath id="view"><rect x="${L}" y="${T}" width="${R-L}" height="${B-T}"/></clipPath></defs><g clip-path="url(#view)">`);
   if(z>=L&&a<=R)line(a,Y(x.entry),z,Y(x.entry),"#308678",1,"4 4");
   for(const [i,v] of levels.entries()){
     const hit=x.log.find(e=>e.kind==="target"&&e.number===i+1);
     const end=hit?pos(stamp(hit)):z;
     line(a,Y(v[0]),end,Y(v[0]),"#b67817",1.6,"7 4");
   }
   rows.forEach(([t,o,h,l,c,short],i)=>{
     const px=X(i+offset),w=Math.max(.65,Math.min(19,step*.65));
     const color=short?"#93a3a9":c>=o?"#16877b":"#d16b59";
     line(px,Y(h),px,Y(l),color,Math.min(1.4,step));
     rect(px-w/2,Y(Math.max(o,c)),w,Math.max(1.25,Math.abs(Y(o)-Y(c))),color);
   });
   const purple="#875396",red="#bd4236",gold="#995414",blue="#1265a6",green="#006a5d",violet="#4c42a1";
   stops.forEach((e,i)=>{
     const p=pos(stamp(e)),q=i+1<stops.length?pos(stamp(stops[i+1])):z;
     const y=Y(e.stop);
     line(p,y,q,y,red,1.9);
     if(i)line(p,Y(stops[i-1].stop),p,y,red,1.6);
     for(const [t,v] of [[e.center,e.level],[e.prior,e.previous]]){
       if(t&&v!=null&&pos(t)>=L&&pos(t)<=R&&t>=candles[0][0]){
         const cx=pos(t),cy=Y(v);
         add(`<path d="M ${cx} ${cy-4} l4 4 -4 4 -4 -4 Z" stroke="${purple}" fill="white" stroke-width="1.6"/>`);
       }
     }
   });
   if(x.touch)line(pos(x.touch),T,pos(x.touch),B,"#c77d70",1,"3 5");
   add("</g>");
   const bx=pos(x.best_at),by=Y(x.best);
   for(const f of x.fills){
     const xx=pos(stamp(f)),yy=Y(f.price);
     if(xx<L||xx>R)continue;
     const entering=f.kind==="entry",part=f.reason==="Часть",color=entering?green:part?gold:violet;
     const sign=entering=== (x.side>0)?1:-1;
     add(`<path d="M ${xx} ${yy} l-6 ${10*sign} h12 Z" fill="${color}" stroke="white"/>`);
     label(xx,yy,(entering?"Вход ":part?"Часть ":"Выход ")+num(f.price,3),color,sign===-1);
   }
   if(bx>=L&&bx<=R){
     add(`<circle cx="${bx}" cy="${by}" r="4" fill="${blue}" stroke="white"/>`);
     label(bx,by,(x.side>0?"Макс. ":"Мин. ")+num(x.best,3),blue,x.side>0);
   }
   for(const [i,v] of levels.entries()){
     const hit=x.log.find(e=>e.kind==="target"&&e.number===i+1);
     const xx=hit?pos(stamp(hit)):z,y=Y(+v[0]);
     if(hit&&xx>=L&&xx<=R)add(`<path d="M ${xx} ${y-4} l4 4 -4 4 -4 -4 Z" fill="${gold}"/>`);
     if(xx>=L&&a<=R)label(Math.min(R,Math.max(a,L)+25),y,"TP"+(i+1)+" "+num(v[0],3),gold,true);
   }
   const stride=stops.length>12?Math.ceil(stops.length/6):1;
   stops.forEach((e,i)=>{
     if((i%stride===0||i===stops.length-1)&&pos(stamp(e))>=L)label(pos(stamp(e)),Y(e.stop),"SL"+(i+1),red,x.side<0);
   });
   add(`<line id="cursor" y1="${T}" y2="${B}" stroke="#78929d" stroke-dasharray="3 5"/>`);
   svg.innerHTML=items.join("");
   highlight(mark??at(candles,x.end));
   put("context",frameName(frame)+" · "+count+" из "+candles.length+" свечей. "+
    (frame==="24"?"Время внутри дня см. в таблице. ":"Серым показаны укороченные свечи. Они не входят в расчёт фрактала. ")+
    "Ромбы отмечают опорные точки переноса. Подтверждение позже центра. "+
    ($("future").checked?"Справа от выхода затенены следующие сессии, до 20. ":"")+
    "Цена внутри свечи выхода могла измениться уже после сделки.");
 }
 svg.onpointermove=e=>{if(geo)highlight(offset+Math.floor((e.clientX-svg.getBoundingClientRect().left-geo.left)/geo.step));};
 svg.onkeydown=e=>{if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();highlight(mark+(e.key==="ArrowLeft"?-1:1));}};
 pan.oninput=()=>{offset=Number(pan.value);mark=null;draw();};
 $("less").onclick=()=>resize(count*1.6,offset+count/2);
 $("more").onclick=()=>resize(count/1.6,mark??offset+count/2);
 $("all").onclick=bounds;
 $("future").onchange=bounds;
 for(const b of $("frames").children)b.onclick=()=>{
   frame=b.value;for(const c of $("frames").children)c.setAttribute("aria-pressed",String(c===b));bounds();
 };
 window.addEventListener("resize",draw);
 for(const b of $("samples").children)b.onclick=()=>{
   rule.value=b.dataset.rule;fee.value="investor";ticker.value="SBER";focus.value="";
   select(b.dataset.source,true);
 };
 trade.onchange=show;
 for(const field of [rule,fee,ticker,focus,variant])field.onchange=()=>select(field===rule||field===fee?current?.source:null);
 $("subset").onchange=$("direction").onchange=post;
 for(const field of ["cost","period","side"])$(field).onchange=compare;
 const archive=params.get("archive"),source=archive||params.get("trade")||"SBER/2019-01-09";
 rule.value=archive?"legacy":params.get("rule")||"pieces";
 fee.value=params.get("fee")==="trader"?"trader":"investor";
 ticker.value=archive?"SBER":source.split("/")[0];
 if(!ticker.value||!rule.value)msg("Неизвестный инструмент или правило. Выберите параметры.");
 else select(source,!!archive||params.has("trade"));
})();
