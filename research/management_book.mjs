// Сборка книги H6 из проверенного по контрольной сумме локального выпуска.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder,outdir]=process.argv.slice(2);
const hash=(await fs.readFile(path.join(folder,"published"),"utf8")).trim();
if(!/^[0-9a-f]{64}$/.test(hash)) throw Error("Неизвестный выпуск H5");
async function read(file,proof){
  const bytes=await fs.readFile(path.join(folder,hash,file));
  if(createHash("sha256").update(bytes).digest("hex")!==proof)throw Error(file);
  return JSON.parse(bytes);
}
const meta=await read("report.json",hash);
if(meta.version!=="management-1"||meta.picks.length!==592)throw Error("Другая версия");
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
  const t=sh.tables.add("A1:"+col(w)+n,true,"Position"+(tables.length+1));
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

const keys=["even","regime","guard","switch","combo","trained","give30","relay","skip05","skip1","skip2","skip3"];
const label=k=>meta.labels[k];
const stages={C:"2024–2026",B:"2021–2023",A:"2017–2020",all:"2017–2026",2022:"2022"};
const tariffs={investor:"Инвестор",trader:"Трейдер"}, directions={long:"Покупки",short:"Шорты",both:"Все"};
const instrument={average:"Средние",channel:"Канал",pa_turn:"Разворот PA",pullback:"Срыв отскока"};
const decimal="0.0000", sign="+0.0000;-0.0000;0.0000", net="+#,##0.00;-#,##0.00;0.00";
const main=keys.map(k=>{
  const q=meta.results[k],port=meta.accounts["C/investor/both/"+k],p=meta.checks[k];
  return [label(k),q.mean,q.median,q.win/100,q.pf,q.capture/100,port.closed,port.nav,null,port.dd/100,
    p?.lo??null,p?.hi??null,p?.holm??null,p?.u_holm??null];
});
const first=table("Итоги H6",["Управление · 2024–2026","Среднее R","Медиана R","Выигрыши","Фактор прибыли",
  "Доля хода","Позиций на счёте","Капитал, ₽","Доходность","Просадка","Низ ΔR","Верх ΔR","p Холма R","p Холма U"],
  main,[245,98,98,107,98,90,102,121,112,105,94,94,92,92],
  {1:sign,2:sign,3:pct,4:decimal,5:pct,7:money,8:pct,9:pct,10:sign,11:sign,12:decimal,13:decimal},[0],32);
function formulas(sheet,column,rows,fn){
  const range=sheet.getRange(column+"2:"+column+(rows.length+1));
  range.formulas=rows.map((_,i)=>[fn(i+2)]);
  highlight(range);
}
formulas(first,"I",main,i=>"=H"+i+"/100000-1");
const notes=[
 ["Задача","H6 · Сопровождение позиции. Первый стоп для всех вариантов равен 4% от исполнения с округлением. Новый алгоритм не допущен к торговле."],
 ["Итоги H6","Столбцы B–F относятся к 592 одинаковым входам. G–J показывают отдельный счёт на 100 000 ₽ с повторным вложением денег после расчётов."],
 ["Контроль","Перенос к входу после движения на размер начального риска. 1R в рублях равен расстоянию от первоначального стопа до входа, умноженному на объём."],
 ["Интервалы","K–L показывают 95% интервал изменения среднего R к контролю. M–N учитывают сравнение 11 вариантов. U штрафует отрицательные исходы."],
 ["Одинаковые входы","Сравните разницу в рублях и R. Суммировать перекрывающиеся позиции как финансовый результат счёта нельзя."],
 ["Расходы","Модель «Инвестор» берёт 0,30% на продаже. «Трейдер» берёт 0,06% за сторону и 299 ₽ в месяце исполнений. Заём 14% годовых. Без налогов."],
 ["Особые даты","2022 год сохранён. При паузе используются последние оценки без фиктивного исполнения. Доступность займа не проверена по каждому дню."],
 ["Ступени","Решение после завершения часа или дня. Уровень — предложение после округления. В журнале стопов указано время начала действия."],
 ["Данные","Investor · локальный архив ISS, исторические составы IMOEX и входы H5-A. Время МСК. Даты 01.02.2017–26.12.2026. Изученная история."],
 ["Версия",hash],
 ["Полное описание","docs/MANAGEMENT_2026-12-30.md · Сайт Investor, раздел H6. Для независимой оценки используются только новые записи после регистрации."]
];
table("Как читать",["Раздел","Что проверить"],notes,[203,737],{},[0,1],41);
const accounts=Object.entries(meta.accounts).map(([key,q])=>{
 const [p,t,s,m]=key.split("/");
 return [stages[p],tariffs[t],directions[s],label(m),q.accepted,q.rejected,q.nav,null,q.dd/100,q.monthly,key];
});
const port=table("Счета",["Старт","Тариф","Сторона","Выход","Входы","Отказы","Капитал, ₽","Доходность","Просадка","Месяцы, ₽","Код счёта"],
 accounts,[120,110,108,250,81,81,138,123,112,105,236],{6:money,7:pct,8:pct,9:money},[3],33,2);
formulas(port,"H",accounts,i=>"=G"+i+"/100000-1");
const signals=[],sber=[],moves=[],stops=[];
for(const c of meta.picks){
 const v=c.options,q=v.combo;
 signals.push([c.id,serial(c.start),c.side===1?"Покупка":"Шорт",instrument[c.owner],c.px,c.quantity,q.sl,null,
   v.even.net,v.regime.net,v.guard.net,v.switch.net,q.net,null,null,serial(q.exit),q.reason]);
 if(c.symbol==="SBER")for(const k of keys){
   const x=v[k];sber.push([c.id,label(k),serial(c.start),c.side===1?"Покупка":"Шорт",c.quantity,c.px,x.sl,x.last,
    serial(x.exit),x.price,x.reason,x.mfe,x.mae,x.net,x.r]);
 }
 for(const k of meta.live){
   const x=v[k];
   for(const [time,level] of x.stops)stops.push([c.id,label(k),serial(time),level,c.px,c.side===1?"Покупка":"Шорт"]);
   for(const e of x.events)moves.push([c.id,label(k),e.stamp.replace("EOD","закрытие"),e.action,meta.states[e.state],
     e.stage,e.best,e.market,e.rs,e.before,e.rounded]);
 }
}
const compare=table("Одинаковые входы",["Сигнал","Вход 11 МСК","Сторона","Стратегия","Цена входа","Акций","Стоп при входе","Риск, ₽",
 "Контроль, ₽","Индекс, ₽","Индекс и RS, ₽","Ступени, ₽","Вместе, ₽","Δ к контролю, ₽","Δ к контролю, R","Выход вместе","Причина"],
 signals,[202,115,99,121,115,76,109,104,107,107,120,105,108,119,112,166,114],
 {1:date,4:px,6:px,7:money,8:net,9:net,10:net,11:net,12:net,13:net,14:sign,15:stamp},[],23,1);
compare.getRange("H2:H593").formulas=signals.map((_,i)=>["=ABS(E"+(i+2)+"-G"+(i+2)+")*F"+(i+2)]);
formulas(compare,"N",signals,i=>"=M"+i+"-I"+i);
formulas(compare,"O",signals,i=>"=N"+i+"/H"+i);
table("Сделки SBER",["Сигнал","Управление","Вход в 11 МСК","Сторона","Акций","Вход, ₽","Исх. SL","Последний SL","Выход МСК",
 "Выход, ₽","Причина","Лучший ход R","Против позиции R","Чистыми, ₽","Итог R"],
 sber,[188,242,122,96,80,90,97,106,168,105,118,100,120,115,102],
 {2:date,5:px,6:px,7:px,8:stamp,9:px,11:decimal,12:decimal,13:net,14:sign},[1],34,1);
table("Решения",["Сигнал","Правило","Момент МСК","Событие","Состояние","Ступень R","Ход R","Индекс","Сила","До","Предложено"],
 moves,[192,238,173,210,178,84,100,101,96,120,125],{5:"0.0",6:decimal,7:pct,8:pct,9:px,10:px},[1,3],34);
table("Стопы",["Сигнал","Правило","Действует с МСК","Уровень","Вход","Сторона"],
 stops,[197,269,177,139,134,129],{2:stamp,3:px,4:px},[1],32);
const phases=meta.progress.map(q=>[meta.states[q.state],q.gate,q.n,q.hits,null]);
const ph=table("Продолжение",["Состояние при достижении","Ступень R","Наблюдений","Ещё +1R","Частота"],
 phases,[252,118,139,117,132],{1:"0.0",4:pct});
ph.getRange("E2:E17").formulas=phases.map((_,j)=>['=IF(C'+(j+2)+'=0,"",D'+(j+2)+'/C'+(j+2)+')']);
const dates=meta.dates.C.map((d,i)=>[serial(d),...meta.live.map(m=>meta.curves["C/investor/both/"+m][i])]);
table("Капитал",["Сессия","Контроль, ₽","IMOEX, ₽","IMOEX и RS, ₽","Ступени, ₽","Вместе, ₽"],
 dates,[132,164,160,170,160,160],{0:date,1:money,2:money,3:money,4:money,5:money});
book.recalculate();
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H6.xlsx");
await (await SpreadsheetFile.exportXlsx(book)).save(output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
for(const [i,v] of tables.entries()){
 const sh=saved.worksheets.getItemAt(i);
 if(sh.name!==v.name||sh.getCell(1,0).values[0][0]!==v.first||sh.getCell(v.n-1,0).values[0][0]!==v.last)throw Error(v.name);
}
const check=saved.worksheets.getItem("Одинаковые входы");
const before=check.getRange("N2").values[0][0],orig=check.getRange("M2").values[0][0];
check.getRange("M2").values=[[orig-5]];
saved.recalculate();
if(Math.abs(check.getRange("N2").values[0][0]-before+5)>.0001)throw Error("Неверная проверка разницы");
console.log("Verified",tables.length,signals.length,sber.length);
