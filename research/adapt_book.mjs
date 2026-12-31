// Сборка книги H9 из проверенного по контрольной сумме локального выпуска.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder,outdir]=process.argv.slice(2);
const hash=(await fs.readFile(path.join(folder,"published"),"utf8")).trim();
if(!/^[0-9a-f]{64}$/.test(hash)) throw Error("Неизвестный выпуск H9");
async function read(file,proof){
  const bytes=await fs.readFile(path.join(folder,hash,file));
  if(createHash("sha256").update(bytes).digest("hex")!==proof)throw Error(file);
  return JSON.parse(bytes);
}
const meta=await read("report.json",hash);
if(meta.version!=="adapt-1"||meta.cards.length!==5858||meta.sizes['accounts.csv']!==422)throw Error("Другая версия");
const font="Helvetica Neue",book=Workbook.create({defaultFont:font});
const date="dd.mm.yyyy",stamp="dd.mm.yyyy hh:mm",money="#,##0.00",px="#,##0.00##",pct="0.00%";
const serial=t=>t?Date.parse(t.replace(" ","T")+"Z")/86400000+25569:null;
const tables=[];
const col=i=>i>26?col(Math.floor((i-1)/26))+String.fromCharCode(65+(i-1)%26):String.fromCharCode(64+i);
function table(name,headers,body,widths,formats={},wrap=[],height=21,locked=1){
  const n=body.length+1,w=headers.length;
  if(n<2||widths.length!==w||body.some(x=>x.length!==w))throw Error(name);
  const sh=book.worksheets.add(name),top=sh.getRangeByIndexes(0,0,1,w),block=sh.getRangeByIndexes(0,0,n,w);
  top.values=[headers];
  for(let i=0;i<body.length;i+=500){
    const chunk=body.slice(i,i+500);
    sh.getRangeByIndexes(i+1,0,chunk.length,w).values=chunk;
  }
  const t=sh.tables.add("A1:"+col(w)+n,true,"ExitModel"+(tables.length+1));
  t.style="TableStyleLight9";
  t.showFilterButton=true;
  block.format.font={name:font,size:10,color:"#173945"};
  block.format.rowHeight=height;
  block.format.verticalAlignment="center";
  for(let i=0;i<w;i++){
    const r=sh.getRangeByIndexes(1,i,n-1,1);
    r.format.columnWidthPx=widths[i];
    if(wrap.includes(i))r.format.wrapText=true;
    if(formats[i]){r.setNumberFormat(formats[i]);r.format.horizontalAlignment="right";}
  }
  top.format.fill="#D8EAE8";
  top.format.font={name:font,bold:true,size:10,color:"#103D41"};
  top.format.horizontalAlignment="center";
  top.format.wrapText=true;
  top.format.rowHeight=38;
  sh.freezePanes.freezeRows(1);sh.freezePanes.freezeColumns(locked);
  tables.push({name,n,first:body[0][0],last:body.at(-1)[0]});
  console.log(name,n-1);
  return sh;
}
function highlight(range){
  range.conditionalFormats.add("cellIs",{operator:"lessThan",formula:0,format:{fill:"#FBE5DE",font:{color:"#992D26"}}});
  range.conditionalFormats.add("cellIs",{operator:"greaterThan",formula:0,format:{fill:"#DCF2EA",font:{color:"#146552"}}});
}

function formula(sh,k,rows,fn){
 sh.getRange(k+"2:"+k+(rows.length+1)).formulas=rows.map((_,i)=>[fn(i+2)]);
}
const title=meta.results,tf=meta.periods,sl=meta.stops;
const owners={...meta.owners,four:"Четыре исходные"};
const side=s=>s===1?"Покупка":s===-1?"Шорт":"Обе";
const periods={C:"2024–2026",B:"2021–2023",A:"2017–2020",all:"2017–2026","2022":"2022"};
const fee={investor:"Инвестор",trader:"Трейдер"},ds={long:"Покупки",short:"Шорты",both:"Обе"};
const pc=x=>x==null?null:x/100,dec="0.000",precise="#,##0.00####";
const account=(m,p="C",t="investor")=>meta.accounts[p+"/"+t+"/both/"+m];
const keys=["main","control","core","rule","static","rolling","learnSL","learnTime","blend","focused","after","afterFocus"];
const names=keys.concat(meta.models.filter(m=>!keys.includes(m)));
const main=names.map(k=>{
 const c=account(k),a=account(k,"all");
 return [title[k],c.n,c.nav,null,pc(c.dd),pc(c.gross),pc(c.free_pct),c.risk_over,pc(a.pct),pc(a.dd),pc(account(k,"2022").pct),pc(account(k,"C","trader").pct)];
});
const first=table("Итоги H9",["Инвестор · обе стороны","Сделки 2024–26","Капитал 2024–26, ₽","Доход 2024–26","Просадка 2024–26","Загрузка 2024–26","Свободно 2024–26","Потеря > 1R, шт.","Доход 2017–26","Просадка 2017–26","Доход 2022","Трейдер 2024–26"],main,
 [284,94,128,110,110,107,110,103,112,112,95,111],{2:money,3:pct,4:pct,5:pct,6:pct,8:pct,9:pct,10:pct,11:pct},[0],29);
const notes=[
 ["База доходности, ₽",100000],
 ["Результат","H9 повысил доходность относительно H8. Контроль H7 зарабатывал больше при более высокой просадке. Первичный критерий замены не пройден. Реальные заявки не отправляются."],
 ["Периоды","История с 01.02.2017 по 25.12.2026. 2022 выделен отдельно и входит в 2021–2023. Окна запускаются заново, доходности не суммируются. Изменение базы не меняет размеры сделок симулятора."],
 ["Правило выбора","Только полные горизонты до года сигнала. С 2024 года основная модель зафиксирована на конце 2023. Сначала выбор SL при одинаковом сопровождении, затем фракталы или удержание. Для изменения решения требуется перевес по полезности."],
 ["Равные входы","В листе Парные сделки полные одинаковые исполнения. Проценты относятся к позиции. Для каждой пары количество ограничено по самой широкой защите. Итог портфеля учитывает также конкуренцию заявок."],
 ["Минутный опыт","Семь бумаг. День 1 означает возврат в день прокола. День 2 или 3 означает возврат позже. Вход за свечой возврата, защита за экстремумом попытки. Горизонт 40 сессий. R равен риску до расходов."],
 ["Лимиты","До пяти мест по 18%, два в отрасли. До 1% начального риска на сделку и 3% на портфель при подаче. Проскальзывание и разрыв цены могут увеличить убыток."],
 ["Затраты","Учебные условия. Инвестор — 0% при покупке, 0,30% при продаже. Трейдер — 0,06% в обе стороны и 299 ₽ в активный месяц. Заём 14% годовых, без налогообложения."],
 ["Источники","Срезы Investor H1–H8, ISS Мосбиржи и индекс RUONIA Банка России. Для MCFTR 24.03.2022 в сравнительной кривой сохранён предыдущий уровень."],
 ["Дополнительная проверка","Три варианта «Пробой последним» исследованы после разбора вытеснения. Исключение эмитента меняет очередь, обучение сохраняется."],
 ["Версия",hash]];
const guide=table("Методика",["Параметр","Описание"],notes,[223,738],{},[0,1],53);
guide.getRange("B2").setNumberFormat(money);
formula(first,"D",main,i=>"=C"+i+"/'Методика'!$B$2-1");
highlight(first.getRange("D2:D"+(main.length+1)));
const tests=meta.tests.map(t=>[periods[t.period],fee[t.fee],title[t.versus],pc(t.gain),pc(t.draw),t.passed?"Да":"Нет"]);
table("Критерий замены",["Период","Тариф","H9 против варианта","Δ доходности","Δ просадки","Условие пройдено"],tests,
 [138,143,270,143,143,156],{3:pct,4:pct});
const active=meta.portfolio.main;
const trades=active.trades.map(t=>[t.symbol,owners[t.owner],side(t.side),serial(t.entry),t.price,t.qty,t.sl,t.last,tf[t.frame],t.risk,serial(t.exit),t.exit_price,t.reason,t.fee,t.borrow,t.rights,null,t.net,null,t.moves,t.mfe,t.r]);
const close=table("Сделки H9",["Бумага","Стратегия","Сторона","Вход, МСК","Цена, ₽","Акций","SL 1","Итог SL","Период","Риск, ₽","Выход, МСК","Выход, ₽","Причина","Комиссии, ₽","Заём, ₽","Права, ₽","Расчёт, ₽","Модель, ₽","Сверка, ₽","Переносов","Ход, ₽","Итог R"],trades,
 [103,136,107,164,107,84,108,108,133,106,164,112,123,108,108,110,109,110,109,107,99,105],
 {3:stamp,4:precise,6:precise,7:precise,9:money,10:stamp,11:precise,13:money,14:money,15:money,16:money,17:money,18:money,20:precise,21:dec});
formula(close,"Q",trades,i=>'=IF(C'+i+'="Покупка",1,-1)*(L'+i+'-E'+i+')*F'+i+'-N'+i+'-O'+i+'+P'+i);
formula(close,"S",trades,i=>"=Q"+i+"-R"+i);
highlight(close.getRange("Q2:Q"+(trades.length+1)));
const moves=active.changes.map(r=>[r.id,serial(r.active),r.level,r.center==="Вход"?"Первый SL":"Перенос",r.center==="Вход"?null:serial(r.center),serial(r.known)]);
table("История SL",["Сигнал","Активен, МСК","Уровень, ₽","Событие","Центр фрактала","Уровень известен"],moves,[209,165,125,140,175,175],{1:stamp,2:precise,4:stamp,5:stamp});
const orders=active.decisions.map(t=>[t.id,owners[t.owner],serial(t.day),t.rank,t.mode,t.budget,t.booked,sl[t.initial],t.sl,tf[t.frame],t.requested,t.qty,t.action,t.rule]);
table("Очередь H9",["Сигнал","Стратегия","Дата","Место","Режим","Лимит, ₽","Риск до, ₽","Защита","Первый SL","Сопровождение","Заявлено","Вошло","Решение","Уровень"],orders,
 [218,144,119,77,118,110,110,193,109,142,95,90,206,273],{2:date,5:money,6:money,8:precise},[7,13],30);
const accounts=Object.entries(meta.accounts).map(([key,t])=>{
 const [p,f,s,m]=key.split("/");
 return [title[m],periods[p],fee[f],ds[s],t.n,t.nav,null,pc(t.dd),pc(t.gross),pc(t.free_pct),t.sl,t.sweep,t.risk_over,t.long_net,t.short_net,t.fee,t.monthly,t.borrow,t.rights,t.interest];
});
const all=table("Счета",["Модель","Период","Тариф","Стороны","Сделки","Капитал, ₽","Доход","Просадка","Загрузка","Свободно","Выход SL","Пробой","Потеря > 1R","Покупки, ₽","Шорты, ₽","Комиссии, ₽","Абонплата, ₽","Заём, ₽","Права, ₽","Проценты, ₽"],accounts,
 [285,118,110,102,83,128,95,95,101,95,86,86,105,113,109,108,111,105,109,106],
 {5:money,6:pct,7:pct,8:pct,9:pct,13:money,14:money,15:money,16:money,17:money,18:money,19:money},[0],28);
formula(all,"G",accounts,i=>"=F"+i+"/'Методика'!$B$2-1");
highlight(all.getRange("G2:G"+(accounts.length+1)));
const refs=Object.entries(meta.bench).map(([key,t])=>{
 const [p,f,m]=key.split("/");
 return [meta.benchmarks[m],periods[p],fee[f],t.nav,null,pc(t.dd),t.rights,t.fee,t.monthly];
});
const bench=table("Ориентиры",["Вариант","Период","Тариф","Капитал, ₽","Доход","Просадка","Права, ₽","Комиссия, ₽","Абонплата, ₽"],refs,
 [268,131,113,132,99,107,113,114,113],{3:money,4:pct,5:pct,6:money,7:money,8:money});
formula(bench,"E",refs,i=>"=D"+i+"/'Методика'!$B$2-1");
const plans=meta.cards.map(c=>{
 const f=c.fixed,l=c.levels;
 return [c.id,owners[c.owner],side(c.side),serial(c.day),c.signal,c.atrp,c.adx,c.relative,l.own,l.pad,l.zone,sl[f.stop],l[f.stop],tf[f.rule],tf[f.frame],f.n,serial(f.last),f.stop_margin,f.frame_margin,f.reason,meta.info[c.id]?"Да":"Нет"];
});
table("Планы до входа",["Сигнал","Стратегия","Сторона","Известно","Цена, ₽","ATR","ADX","Объём, ×","SL H8","SL с запасом","SL опора 2","Выбор SL","Первый SL","Правило","Выбор периода","Дат","Последний горизонт","Перевес SL","Перевес периода","Основание","Полная пара"],plans,
 [222,138,101,119,115,91,85,90,113,119,112,183,116,128,126,72,133,99,111,337,101],
 {3:date,4:precise,5:pct,6:dec,7:dec,8:precise,9:precise,10:precise,12:precise,16:date,17:dec,18:dec},[11,19],33);
const pairs=meta.cards.filter(c=>meta.info[c.id]).map(c=>{
 const x=meta.info[c.id],r=x.results,f=c.fixed,k=r[x.selected];
 const rule=r[meta.labels.indexOf("own/"+f.rule)];
 return [c.id,owners[c.owner],side(c.side),serial(x.entry),x.price,x.qty,sl[f.stop],tf[f.frame],tf[f.rule],pc(r[15][0]),pc(r[0][0]),pc(rule[0]),pc(k[0]),null,k[1],serial(k[2]),k[3],k[4],k[5]];
});
const diff=table("Парные сделки",["Сигнал","Стратегия","Сторона","Вход, МСК","Цена, ₽","Акций","Стоп","Период H9","Правило","Стоп 4%","Без переноса H8","Итог правила","Итог H9","H9 минус правило","Итог R","Выход, МСК","Выход, ₽","Причина","Переносы"],pairs,
 [225,133,112,169,107,85,199,126,125,94,108,104,100,121,99,165,106,130,100],{3:stamp,4:precise,9:pct,10:pct,11:pct,12:pct,13:pct,14:dec,15:stamp,16:precise});
formula(diff,"N",pairs,i=>"=M"+i+"-L"+i);
highlight(diff.getRange("N2:N"+(pairs.length+1)));
const groups=meta.groups.map(x=>[owners[x.owner],periods[x.period],title[x.method],x.n,pc(x.mean),pc(x.median),pc(x.worst),x.mean_r,x.wins,x.sl,x.moves,x.changed]);
table("Стратегии",["Стратегия","Период","Вариант","Пар","Среднее","Медиана","Худшая","Среднее R","Прибыльных","Выход SL","Переносы","Изменено"],groups,
 [159,119,263,82,100,104,104,95,112,97,97,102],{4:pct,5:pct,6:pct,7:dec},[2],28);
const yn=b=>b==null?null:b?"Да":"Нет";
const signals=meta.signals.map(x=>{
 const r=x.results;
 return [x.symbol,side(x.side),serial(x.prior_day),x.prior,serial(x.breached),x.lag+1,serial(x.day),x.extreme,x.trigger,x.sl,x.depth,x.volume,yn(x.divergence),yn(x.wave),x.wave_ratio,x.status,serial(x.entry),x.price,x.qty,yn(x.complete),tf[x.selected],...["base","h4","h8","day","week","rule"].map(k=>pc(r[k][0]))];
});
table("Ложные пробои",["Бумага","Сторона","Опора","Уровень","Прокол","День возврата","Сигнал","Экстремум","Порог входа","Защита","Глубина, ATR","Объём, ×","RSI расходится","Волны 5 / 3","Длина 5 / 1","Статус","Вход, МСК","Цена, ₽","Акций","Полная пара","Правило","Без переноса","4Ч","8Ч","1Д","1Н","Итог правила"],signals,
 [102,106,119,112,117,90,119,113,121,109,98,98,100,93,97,181,165,110,82,89,120,99,90,90,90,90,105],
 {2:date,3:precise,4:date,6:date,7:precise,8:precise,9:precise,10:dec,11:dec,14:dec,16:stamp,17:precise,21:pct,22:pct,23:pct,24:pct,25:pct,26:pct});
const methods={base:tf[0],h4:tf[4],h8:tf[8],day:tf[24],week:tf[168],rule:"Правило"};
const filters=meta.filters.map(x=>[periods[x.window],side(x.side),x.lag+1,x.group,methods[x.method],x.n,x.filled,x.pairs,pc(x.mean),pc(x.median),pc(x.worst),x.mean_r,x.wins]);
table("Фильтры пробоя",["Период","Сторона","День возврата","Признак","Метод","Сигналы","Входы","Полных пар","Среднее","Медиана","Худшая","Среднее R","Прибыльных"],filters,
 [124,106,107,184,138,91,89,101,105,105,105,104,119],{8:pct,9:pct,10:pct,11:dec});
const bridge=meta.bridge.map(x=>[x.id,periods[x.period],x.group,x.old_qty,x.new_qty,x.old,x.new,null,x.diff]);
const impact=table("Вытеснение",["Сигнал","Период","Изменение при добавлении пробоя","Акций до","Акций после","До, ₽","После, ₽","Разница, ₽","Модель, ₽"],bridge,
 [224,125,237,108,111,119,119,119,119],{5:money,6:money,7:money,8:money});
formula(impact,"H",bridge,i=>"=G"+i+"-F"+i);
highlight(impact.getRange("H2:H"+(bridge.length+1)));
const tracks=["main","control","core","rule","static","rolling","blend","focused","after","afterFocus"];
const pathRows=meta.dates.C.map((d,i)=>[serial(d),...tracks.map(m=>meta.curves["C/investor/both/"+m][i])]);
table("Капитал по дням",["Торги",...tracks.map(k=>title[k])],pathRows,
 [122,...tracks.map(()=>170)],Object.fromEntries(tracks.map((_,i)=>[i+1,money]).concat([[0,date]])));
book.recalculate();
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H9.xlsx");
await (await SpreadsheetFile.exportXlsx(book)).save(output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
for(const [i,v] of tables.entries()){
 const sh=saved.worksheets.getItemAt(i);
 if(sh.name!==v.name||sh.getCell(1,0).values[0][0]!==v.first||sh.getCell(v.n-1,0).values[0][0]!==v.last)throw Error(v.name);
}


const check=saved.worksheets.getItem("Сделки H9");
const before=check.getRange("Q2").values[0][0],orig=check.getRange("N2").values[0][0];
check.getRange("N2").values=[[orig+5]];
saved.recalculate();
if(Math.abs(check.getRange("Q2").values[0][0]-before+5)>.0001)throw Error("Неверный пересчёт");
console.log("Verified",tables.length,accounts.length,trades.length);
