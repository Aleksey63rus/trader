// Сборка книги H11 из проверенного по контрольной сумме локального выпуска.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder,outdir,work]=process.argv.slice(2);
const hash=(await fs.readFile(path.join(folder,"published"),"utf8")).trim();
if(!/^[0-9a-f]{64}$/.test(hash)) throw Error("Неизвестный выпуск H11");
async function read(file,proof){
  const bytes=await fs.readFile(path.join(folder,hash,file));
  if(createHash("sha256").update(bytes).digest("hex")!==proof)throw Error(file);
  return JSON.parse(bytes);
}
const meta=await read("report.json",hash);
if(meta.version!=="transition-1"||meta.verified.length!==96||meta.sizes["accounts.csv"]!==1300)throw Error("Другой выпуск");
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
  const t=sh.tables.add("A1:"+col(w)+n,true,"TrendView"+(tables.length+1));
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
  tables.push({name,n,w,first:body[0][0],last:body.at(-1)[0]});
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
const pc=n=>n==null?null:n/100;
const periods={C:"2024–2026",all:"2017–2026",A:"2017–2020",B:"2021–2023","2022":"2022"};
const titles={both:"Общий",long:"Long",short:"Short",channel:"Канал",average:"Средние",pa_turn:"Price Action",pullback:"Отбой вниз"};
const fees={investor:"Инвестор",trader:"Трейдер"};
const movement=n=>n===null?"Нет данных":n>0?"Рост":n<0?"Снижение":"Смешанный";
const headline=book.worksheets.add("Проверка H11");
const setup=book.worksheets.add("Условия");
const settings=[
 ["Старт каждого счёта, ₽",100000,"Отдельный старт для каждой стороны, каждого периода и тарифа."],
 ["Период","01.02.2017 – 25.12.2026","Периоды пересекаются. Доход за весь выбранный отрезок, без пересчёта на год."],
 ["Инвестор","0% и 0,30%","Покупка и продажа соответственно. Заём 14% годовых в модели."],
 ["Трейдер","0,06% за сторону","Абонплата 299 ₽ за месяц со сделкой. Тарифы условные."],
 ["Риск H9 и H11","1% на вход","До пяти позиций, суммарный начальный риск до 3%, до 18% на бумагу."],
 ["Общий счёт H11","Состав H9","Очередность по четырём интервалам и запасу до уровня. Перенос защиты после обновления экстремума по 8Ч."],
 ["Одинаковые входы","Рубли, до абонплаты","Меняется только правило выхода. Денежная разница с H9 при той же дате, цене, защите и количестве."],
 ["Ход цены","В рублях на акцию","MFE по методу H9 исключает часы с неизвестным порядком. Взятую долю считаем до расходов, со знаком."],
 ["Сделки и стопы","Весь период","Общий счёт H11, тариф «Инвестор». Начало отсчёта и первое ограничение риска указаны до перемещений."],
 ["OZON","Свечи 2026 года","Знак + перед паттерном означает рост. Неделя доступна после воскресенья, часовые интервалы включают только полные бары."],
 ["Источники","Investor H1, H3, H8–H10","Проверенный выпуск H11, снимки TQBR и уточнённые минуты ISS. Методика в docs/TRANSITION_PROTOCOL.md."],
 ["Сверка с архивом",meta.verified.length,"Контролей H9 и H10, воспроизведённых без расхождений. Использованы изученные данные."],
 ["Версия",hash.slice(0,16),"Начало контрольной суммы отчёта. Полные записи и причины отказа доступны в 21 таблице H11_CSV.zip."]
];
function title(sh,range,s){
 sh.mergeCells(range);const r=sh.getRange(range);
 r.values=[[s]];r.format.fill="#112F44";r.format.font={name:font,color:"#FFFFFF",size:14,bold:true};
 r.format.rowHeight=32;r.format.verticalAlignment="center";
}
setup.getRange("A1:C14").format.font={name:font,size:10,color:"#183E50"};
title(setup,"A1:C1","Investor H11   /   Параметры расчёта и источники");
setup.getRange("A2:C14").values=settings;
setup.getRange("A2:C14").format.rowHeight=35;
setup.getRange("A2:C14").format.verticalAlignment="center";
setup.getRange("A2:A14").format.columnWidthPx=210;
setup.getRange("B2:B14").format.columnWidthPx=203;
setup.getRange("C2:C14").format.columnWidthPx=665;
setup.getRange("C2:C14").format.wrapText=true;
setup.getRange("B2").setNumberFormat(money);
setup.getRange("A2:A14").format.fill="#E4F4F0";
const ordered=["control","base","main","soft","aligned","hard","fixed","trail8","gate8","gate24","early","pa","heldPA","testPA"];
const scoreids=Object.keys(meta.scores).sort((a,b)=>{
 const rank=id=>{const [p,t,s,k]=id.split("/");return 10000*["C","all","2022","A","B"].indexOf(p)+1000*Object.keys(fees).indexOf(t)+100*["both","long","short"].indexOf(s)+(ordered.includes(k)?ordered.indexOf(k):50)};
 return rank(a)-rank(b);
});
const accounts=scoreids.map(id=>{
 const [p,t,s,k]=id.split("/"),a=meta.scores[id];
 return [meta.results[k],periods[p],fees[t],titles[s],a.n,a.nav,null,pc(a.dd),a.avg_r,pc(a.capture),
         a.long_net,a.short_net,a.monthly,a.fee,a.borrow,a.rights,id];
});
const sc=table("Счета",["Вариант","Период","Тариф","Счёт","Сделки","Капитал, ₽","Доход","Просадка","Среднее R","Взято хода","Long, ₽","Short, ₽","Абонплата, ₽","Комиссии, ₽","Заём, ₽","Права, ₽","Ключ"],
 accounts,[295,124,118,91,75,120,100,102,93,96,108,108,110,107,96,101,262],
 {5:money,6:pct,7:pct,8:money,9:pct,10:money,11:money,12:money,13:money,14:money,15:money},[0],27);
formula(sc,"G",accounts,i=>"=F"+i+"/'Условия'!$B$2-1");
highlight(sc.getRange("G2:G1301"));
const hd=headline;
hd.getRange("A1:I17").format.font={name:font,size:10,color:"#163945"};
hd.getRange("A1:I17").format.rowHeight=26;
hd.getRange("A1:I17").format.verticalAlignment="center";
[127,115,127,107,107,109,110,112,115].forEach((v,i)=>hd.getCell(0,i).format.columnWidthPx=v);
title(hd,"A1:I1","Investor H11   /   Сравнение доходности и просадки");
hd.mergeCells("A2:I2");hd.getRange("A2").values=[["Условие замены требует большего дохода без роста просадки во всех восьми сравнениях общего счёта."]];
hd.getRange("A4:I4").values=[["Период","Тариф","Сравнение","Доход H11","Доход базы","Просадка H11","Просадка базы","Δ дохода, п.п.","Пройдено"]];
hd.getRange("A4:I4").format.fill="#CEEAE5";hd.getRange("A4:I4").format.font={name:font,bold:true,size:10,color:"#114441"};
hd.getRange("A4:I4").format.horizontalAlignment="center";hd.getRange("A4:I4").format.wrapText=true;hd.getRange("A4:I4").format.rowHeight=35;
hd.getRange("A5:C12").values=meta.verdict.map(v=>[periods[v.period],fees[v.fee],v.reference==="base"?"С H9":"С H7"]);
const links=meta.verdict.map((v,i)=>{
 const key=k=>[v.period,v.fee,"both",k].join("/");
 const get=(col,k)=>"=INDEX('Счета'!"+col+"$2:"+col+"$1301,MATCH(\""+key(k)+"\",'Счета'!$Q$2:$Q$1301,0))";
 const j=i+5;
 return [get("G","main"),get("G",v.reference),get("H","main"),get("H",v.reference),
    "=100*(D"+j+"-E"+j+")",'=IF(AND(D'+j+'>E'+j+',F'+j+'<=G'+j+'),"Да","Нет")'];
});
hd.getRange("D5:I12").formulas=links;
hd.getRange("D5:G12").setNumberFormat(pct);hd.getRange("H5:H12").setNumberFormat("0.000");
hd.getRange("I5:I12").format.horizontalAlignment="center";highlight(hd.getRange("H5:H12"));
hd.mergeCells("A14:I14");
hd.getRange("A14").formulas=[['=IF(COUNT(D5:G12)<>32,"Не хватает данных",IF(COUNTIF(I5:I12,"Да")=8,"Все сравнения пройдены","Сохранить рабочие правила H7"))']];
hd.getRange("A14:I14").format.fill="#D9EFE8";hd.getRange("A14:I14").format.horizontalAlignment="center";
hd.getRange("A14:I14").format.font={name:font,bold:true,size:11,color:"#07574A"};
for(const [i,s] of [[15,"На каждом счёте 100 000 ₽ при старте. На листе «Счета» доступны полные результаты с раздельными Long и Short."],
 [16,"На листе «Выходы» структура входов сохранена. В портфеле свободные деньги могут перейти к другим сделкам."],
 [17,"Дневные сигналы учитываются по дате подтверждения. Данные уже изучались. Автоматического перехода на новые правила нет."]]){
 hd.mergeCells("A"+i+":I"+i);hd.getRange("A"+i).values=[[s]];
}
const matched=meta.matched.map(r=>[meta.results[r.model],periods[r.period],fees[r.fee],titles[r.group],r.n,r.changed,r.better,r.worse,r.net,r.delta,r.avg_r,pc(r.capture),r.moves]);
table("Выходы",["Вариант","Период","Тариф","Срез","Входов","Изменён итог","Лучше","Хуже","Итог, ₽","Δ к H9, ₽","Среднее R","Взято хода","Переносы"],matched,
 [273,125,110,131,77,93,79,79,116,116,99,105,98],{8:money,9:money,10:money,11:pct},[0],25);
const t=meta.trades.map(r=>[r.symbol,serial(r.entry),titles[r.owner],r.side===1?"Long":"Short",r.qty,r.price,r.sl,r.last,r.peak,r.mfe,r.exit_price,null,r.net,r.r,serial(r.exit),r.reason,r.moves,r.id]);
const trade=table("Сделки",["Акция","Вход МСК","Стратегия","Сторона","Акций","Вход, ₽","Первый SL","Последний SL","Лучшая цена","Ход MFE","Выход, ₽","Взято, ₽ на акцию","Итог, ₽","Итог R","Выход МСК","Причина","Переносы","Ключ сделки"],t,
 [96,154,134,87,86,104,102,112,110,102,102,115,108,85,161,120,95,302],
 {1:stamp,5:px,6:px,7:px,8:px,9:px,10:px,11:px,12:money,13:money,14:stamp});
formula(trade,"L",t,i=>'=IF(D'+i+'="Long",K'+i+'-F'+i+',F'+i+'-K'+i+')');
highlight(trade.getRange("M2:M750"));
const ids=Object.fromEntries(meta.trades.map(t=>[t.id,t]));
const steps={};
const stops=meta.moves.map(r=>[ids[r.id].symbol,"SL"+(steps[r.id]=(steps[r.id]||0)+1),r.level,serial(r.active),
 r.center==="Вход"?null:serial(r.center),serial(r.known),serial(r.extension),r.id]);
table("Стопы",["Бумага","Номер","Защита, ₽","Действует с","Центр фрактала","Опора известна","Час обновления","Ключ сделки"],stops,
 [105,85,105,159,161,164,164,290],{2:px,3:stamp,4:stamp,5:stamp,6:stamp});
const oz=meta.charts.OZON.map(a=>[serial(a[0]),a[1],a[2],a[3],a[4],a[5],...a.slice(6,10).map(movement),a[10],a[11],a[14],serial(a[15]),a[16]]);
table("Дни OZON",["Дата","Открытие","Максимум","Минимум","Закрытие","RVOL20","Неделя","День","8 часов","4 часа","Вершина","Впадина","PA","Дата узла","Цена узла"],oz,
 [115,97,97,97,97,93,121,121,121,121,99,99,184,115,103],{0:date,1:px,2:px,3:px,4:px,5:money,10:px,11:px,13:date,14:px});
const minutes=meta.minutes.map(r=>[serial(r.day+" "+r.time),r.phase==="morning"?"Утренняя":"Основная",r.level,r.offset,r.open,r.high,r.low,r.close,r.volume,r.mean,null,r.n]);
const one=table("Минуты OZON",["Минута МСК","Сессия","Уровень","От касания, мин.","Открытие","Максимум","Минимум","Закрытие","Объём, шт.","Среднее, шт.","Кратность","Дней в базе"],minutes,
 [158,117,96,110,98,98,98,98,110,111,94,88],{0:stamp,2:px,4:px,5:px,6:px,7:px,8:"#,##0",9:money,10:money});
formula(one,"K",minutes,i=>'=IF(J'+i+'>0,I'+i+'/J'+i+',"н/д")');
book.recalculate();
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H11.xlsx");
await (await SpreadsheetFile.exportXlsx(book)).save(output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
const check=saved.worksheets.getItemAt(0);
if(check.name!=="Проверка H11"||saved.worksheets.getItemAt(1).name!=="Условия")throw Error("Порядок");
for(const [i,v] of tables.entries()){
 const sh=saved.worksheets.getItemAt(i+2);
 if(sh.name!==v.name||sh.getCell(1,0).values[0][0]!==v.first||sh.getCell(v.n-1,0).values[0][0]!==v.last)throw Error(v.name);
}
const values=check.getRange("D5:I12").values;
console.log("Сравнения",JSON.stringify(values),check.getRange("A14").values);
for(const [j,q] of values.entries()){
 if(Math.abs(q[4]-meta.verdict[j].profit)>.0001||q[5]!==(meta.verdict[j].passed?"Да":"Нет"))throw Error("Сверка "+j);
}
const reports=await saved.inspect({kind:"table",range:"'Проверка H11'!A4:I14",include:"values,formulas",tableMaxRows:11,tableMaxCols:9});
const errors=await saved.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:100},summary:"errors"});
console.log(errors.ndjson.slice(0,250));
await fs.writeFile(path.join(work,"audit.log"),reports.ndjson+"\n"+errors.ndjson);
const mi=saved.worksheets.getItem("Минуты OZON");
const orig=mi.getRange("K2").values[0][0];
mi.getRange("I2").values=[[mi.getRange("I2").values[0][0]*2]];
saved.recalculate();
if(Math.abs(mi.getRange("K2").values[0][0]-2*orig)>.0001)throw Error("Пересчёт минут");
console.log("Проверено",tables.length+2,scoreids.length,meta.trades.length);
// На системах без поддержки нативной отрисовки используется проверка в Excel.
if(process.argv.includes("--preview")){
for(const [i,range] of ["A1:I17","A1:C14","A1:I6","A1:K6","A1:J6","A1:G6","A1:J6","A1:L6"].entries()){
 const preview=await book.render({sheetName:book.worksheets.getItemAt(i).name,range,scale:1,format:"png"}).catch(e=>{console.error("Preview",i,e.message,e.stack?.slice(-450));throw e});
 await fs.writeFile(path.join(work,"sheet"+i+".png"),new Uint8Array(await preview.arrayBuffer()));
}
}
