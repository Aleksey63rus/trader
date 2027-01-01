// Сборка книги H12 из проверенного по контрольной сумме локального выпуска.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder,outdir,work]=process.argv.slice(2);
const hash=(await fs.readFile(path.join(folder,"published"),"utf8")).trim();
if(!/^[0-9a-f]{64}$/.test(hash)) throw Error("Неизвестный выпуск H12");
async function read(file,proof){
  const bytes=await fs.readFile(path.join(folder,hash,file));
  if(createHash("sha256").update(bytes).digest("hex")!==proof)throw Error(file);
  return JSON.parse(bytes);
}
const meta=await read("report.json",hash);
if(meta.version!=="pulse-1"||meta.checks.length!==510||meta.sizes["accounts.csv"]!==1410)throw Error("Другой выпуск");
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
  const t=sh.tables.add("A1:"+col(w)+n,true,"PulseView"+(tables.length+1));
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
const headline=book.worksheets.add("Проверка H12");
const setup=book.worksheets.add("Условия");
const settings=[
 ["Старт каждого счёта, ₽",100000,"Отдельный старт для каждой стороны, каждого периода и тарифа."],
 ["Период","01.02.2017 – 25.12.2026","Периоды пересекаются. Доход за весь выбранный отрезок, без пересчёта на год."],
 ["Инвестор","0% и 0,30%","Покупка и продажа соответственно. Заём 14% годовых в модели."],
 ["Трейдер","0,06% за сторону","Абонплата 299 ₽ за месяц со сделкой. Тарифы условные."],
 ["Риск H9 и H12","1% на вход","До пяти позиций, суммарный начальный риск до 3%, до 18% на бумагу."],
 ["Общий счёт H12","Состав H9","Приоритет ниже при запасе меньше 3 R. Выход с переносом по 4Ч, 8Ч или с исходной защитой."],
 ["Одинаковые входы","Рубли, до абонплаты","Меняется только правило выхода. Денежная разница с H9 при той же дате, цене, защите и количестве."],
 ["Ход цены","В рублях на акцию","MFE по методу H9 исключает часы с неизвестным порядком. Взятую долю считаем до расходов, со знаком."],
 ["Сделки и стопы","2024–2026","Общий счёт H12, тариф «Инвестор». Начало отсчёта и первое ограничение риска указаны до перемещений."],
 ["Объём у уровня","10:00–18:00 МСК","Одинаковый интервал 20 предшествующих сессий, без дня события. Пропуски оставлены пустыми."],
 ["Источники","Investor H1, H3, H8–H11","Проверенный выпуск H12, снимки TQBR и уточнённые минуты ISS. Методика в docs/PULSE_PROTOCOL.md."],
 ["Сверка с архивом",meta.checks.length,"Контролей H11, воспроизведённых без расхождений. Использованы изученные данные."],
 ["Версия",hash.slice(0,16),"Начало контрольной суммы отчёта. Полные записи и причины отказа доступны в 26 таблицах H12_CSV.zip."]
];
function title(sh,range,s){
 sh.mergeCells(range);const r=sh.getRange(range);
 r.values=[[s]];r.format.fill="#112F44";r.format.font={name:font,color:"#FFFFFF",size:14,bold:true};
 r.format.rowHeight=32;r.format.verticalAlignment="center";
}
setup.getRange("A1:C14").format.font={name:font,size:10,color:"#183E50"};
title(setup,"A1:C1","Investor H12   /   Параметры расчёта и источники");
setup.getRange("A2:C14").values=settings;
setup.getRange("A2:C14").format.rowHeight=35;
setup.getRange("A2:C14").format.verticalAlignment="center";
setup.getRange("A2:A14").format.columnWidthPx=210;
setup.getRange("B2:B14").format.columnWidthPx=203;
setup.getRange("C2:C14").format.columnWidthPx=665;
setup.getRange("C2:C14").format.wrapText=true;
setup.getRange("B2").setNumberFormat(money);
setup.getRange("A2:A14").format.fill="#E4F4F0";
const ordered=["control","base","main","pulse","noPL","annual","annualExit","core","cap","exit","late","fixed","reserveTwo","two"];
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
highlight(sc.getRange("G2:G1411"));
const hd=headline;
hd.getRange("A1:I21").format.font={name:font,size:10,color:"#163945"};
hd.getRange("A1:I21").format.rowHeight=26;
hd.getRange("A1:I21").format.verticalAlignment="center";
[127,115,127,107,107,109,110,112,115].forEach((v,i)=>hd.getCell(0,i).format.columnWidthPx=v);
title(hd,"A1:I1","Investor H12   /   Сравнение доходности и просадки");
hd.mergeCells("A2:I2");hd.getRange("A2").values=[["Условие замены требует большего дохода без роста просадки во всех двенадцати сравнениях общего счёта."]];
hd.getRange("A4:I4").values=[["Период","Тариф","Сравнение","Доход H12","Доход базы","Просадка H12","Просадка базы","Δ дохода, п.п.","Пройдено"]];
hd.getRange("A4:I4").format.fill="#CEEAE5";hd.getRange("A4:I4").format.font={name:font,bold:true,size:10,color:"#114441"};
hd.getRange("A4:I4").format.horizontalAlignment="center";hd.getRange("A4:I4").format.wrapText=true;hd.getRange("A4:I4").format.rowHeight=35;
hd.getRange("A5:C16").values=meta.verdict.map(v=>[periods[v.period],fees[v.tariff],({base:"С H9",main:"С H11",control:"С H7"})[v.reference]]);
const links=meta.verdict.map((v,i)=>{
 const key=k=>[v.period,v.tariff,"both",k].join("/");
 const get=(col,k)=>"=INDEX('Счета'!"+col+"$2:"+col+"$1411,MATCH(\""+key(k)+"\",'Счета'!$Q$2:$Q$1411,0))";
 const j=i+5;
 return [get("G","pulse"),get("G",v.reference),get("H","pulse"),get("H",v.reference),
    "=100*(D"+j+"-E"+j+")",'=IF(AND(D'+j+'>E'+j+',F'+j+'<=G'+j+'),"Да","Нет")'];
});
hd.getRange("D5:I16").formulas=links;
hd.getRange("D5:G16").setNumberFormat(pct);hd.getRange("H5:H16").setNumberFormat("0.000");
hd.getRange("I5:I16").format.horizontalAlignment="center";highlight(hd.getRange("H5:H16"));
hd.mergeCells("A18:I18");
hd.getRange("A18").formulas=[['=IF(COUNT(D5:G16)<>48,"Не хватает данных",IF(COUNTIF(I5:I16,"Да")=12,"Все сравнения пройдены","Сохранить рабочие правила H7"))']];
hd.getRange("A18:I18").format.fill="#D9EFE8";hd.getRange("A18:I18").format.horizontalAlignment="center";
hd.getRange("A18:I18").format.font={name:font,bold:true,size:11,color:"#07574A"};
for(const [i,s] of [[19,"На каждом счёте 100 000 ₽ при старте. На листе «Счета» доступны полные результаты с раздельными Long и Short."],
 [20,"На листе «Выходы» структура входов сохранена. В портфеле свободные деньги могут перейти к другим сделкам."],
 [21,"Дневные сигналы учитываются по дате подтверждения. Данные уже изучались. Автоматического перехода на новые правила нет."]]){
 hd.mergeCells("A"+i+":I"+i);hd.getRange("A"+i).values=[[s]];
}
const matched=meta.paired.map(r=>[meta.pairNames[r.model],periods[r.period],fees[r.tariff],titles[r.group]||meta.parts[r.group],r.n,r.better,r.worse,r.net,r.delta,r.avg_r,pc(r.capture)]);
table("Выходы",["Вариант","Период","Тариф","Срез","Входов","Лучше","Хуже","Итог, ₽","Δ к H9, ₽","Среднее R","Взято хода"],matched,
 [233,122,112,175,77,79,79,116,116,99,105],{7:money,8:money,9:money,10:pct},[0],24);
const t=meta.trades.map(r=>[r.symbol,serial(r.entry),titles[r.owner],r.side===1?"Long":"Short",r.qty,r.price,r.sl,r.last,r.peak,r.mfe,r.exit_price,null,r.net,r.r,serial(r.exit),r.reason,r.moves,r.id]);
const trade=table("Сделки",["Акция","Вход МСК","Стратегия","Сторона","Акций","Вход, ₽","Первый SL","Последний SL","Лучшая цена","Ход MFE","Выход, ₽","Взято, ₽ на акцию","Итог, ₽","Итог R","Выход МСК","Причина","Переносы","Ключ сделки"],t,
 [96,154,134,87,86,104,102,112,110,102,102,115,108,85,161,120,95,302],
 {1:stamp,5:px,6:px,7:px,8:px,9:px,10:px,11:px,12:money,13:money,14:stamp});
formula(trade,"L",t,i=>'=IF(D'+i+'="Long",K'+i+'-F'+i+',F'+i+'-K'+i+')');
highlight(trade.getRange("M2:M309"));
const ids=Object.fromEntries(meta.trades.map(t=>[t.id,t]));
const steps={};
const stops=meta.moves.map(r=>[ids[r.id].symbol,"SL"+(steps[r.id]=(steps[r.id]||0)+1),r.level,serial(r.active),
 r.center==="Вход"?null:serial(r.center),serial(r.known),serial(r.extension),r.id]);
table("Стопы",["Бумага","Номер","Защита, ₽","Действует с","Центр фрактала","Опора известна","Час обновления","Ключ сделки"],stops,
 [105,85,105,159,161,164,164,290],{2:px,3:stamp,4:stamp,5:stamp,6:stamp});

const yes=v=>v==null?"":v?"Да":"Нет";
const stage={return:"Возврат",breach:"Прокол",test:"Тест",local:"Локальный"};
const examples=[];
for(const [id,r] of Object.entries(meta.cards)){
 if((r.symbol!=="SBER"&&r.symbol!=="OZON")||r.day<"2024"||r.phase==="local")continue;
 for(const [n,q] of Object.entries(r.bars)){
   examples.push([r.symbol,serial(r.day),stage[r.phase],r.level,+n,q[1],q[2],q[10],q[3],q[4],null,yes(q[6]),q[0],yes(q[7]),yes(q[8]),id]);
 }
}
examples.sort((a,b)=>Number(!a[9])-Number(!b[9])||b[1]-a[1]||a[4]-b[4]);
const ex=table("Уровни",["Акция","Дата","Фаза","Уровень","Минут","Начало","Известно","Закрытие","Акций","Среднее","Кратность","Реакция","Статус","Обе границы","Гэп","Событие"],examples,
 [94,113,105,106,80,90,92,100,127,115,98,97,210,118,68,316],{1:date,3:px,7:px,8:"#,##0",9:money,10:money});
formula(ex,"K",examples,i=>'=IF(J'+i+'>0,I'+i+'/J'+i+',"н/д")');
const volume=meta.summary.map(r=>[stage[r.phase],r.size,r.requested,r.n,r.stocks,r.spike,r.extreme,r.response,r.ambiguous,r.gap,null]);
const vl=table("Объём",["Событие","Минут","Всего","Проверено","Кодов","От 2×","От 5×","От 2× и реакция","Один бар","Гэп","Доля от 2×"],volume,
 [142,96,100,122,89,104,104,115,98,87,118],{10:pct});
formula(vl,"K",volume,i=>"=F"+i+"/D"+i);
const warn=meta.warnings.map(q=>[q.stage==="t"?"Возврат":"Два дня",({cut:"Год",group:"Группа",side:"Сторона",all:"Все"})[q.key],q.key==="cut"?q.label.slice(0,4):q.key==="side"?(q.label==="1"?"Вверх":"Вниз"):q.key==="group"?["Нижняя","Средняя","Верхняя"][q.label]:q.label,q.n,q.hits,q.miss,q.mixed,null,q.brier,q.baseline,q.delay]);
const qa=table("Смена тренда",["Этап","Разрез","Значение","Случаев","Смена","Не подтверждено","Из них смешанных","Частота смен","Brier","Ошибка базы","Задержка, дней"],warn,
 [112,100,116,87,88,120,116,120,101,103,117],{7:pct,8:"0.00000",9:"0.00000",10:"0.0"});
formula(qa,"H",warn,i=>"=E"+i+"/D"+i);
const effects=meta.effects.map(v=>[periods[v.period],fees[v.fee],v.title,v.mean_pct,v.remove_pct,v.mean_dd,v.remove_dd]);
const ef=table("Вклад",["Период","Тариф","Компонент","Доход Шепли, п. п.","Доход с ним минус без, п. п.","Просадка Шепли, п. п.","Просадка с ним минус без, п. п."],effects,
 [120,120,201,136,179,156,188],{3:money,4:money,5:money,6:money});
highlight(ef.getRange("D2:E21"));
const fills=meta.execution.map(v=>[v.symbol,serial(v.day),serial(v.start),v.side>0?"Long":"Short",v.trigger,v.sl,v.budget,v.minute||v.why,v.hour||v.why,v.minute_time,v.hour_time,v.minute_price,v.hour_price,v.id]);
table("Исполнение",["Бумага","Сигнал","Сессия","Сторона","Порог","Первый SL","Акций по плану","1М","1Ч","Вход 1М","Вход 1Ч","Цена 1М","Цена 1Ч","Событие"],fills,
 [92,115,115,94,100,105,96,193,193,88,88,105,105,281],{1:date,2:date,4:px,5:px,11:px,12:px},[7,8],30);
book.recalculate();
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H12.xlsx");
await (await SpreadsheetFile.exportXlsx(book)).save(output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
const check=saved.worksheets.getItemAt(0);
if(check.name!=="Проверка H12"||saved.worksheets.getItemAt(1).name!=="Условия")throw Error("Порядок");
for(const [i,v] of tables.entries()){
 const sh=saved.worksheets.getItemAt(i+2);
 if(sh.name!==v.name||sh.getCell(1,0).values[0][0]!==v.first||sh.getCell(v.n-1,0).values[0][0]!==v.last)throw Error(v.name);
}
const values=check.getRange("D5:I16").values;
console.log("Сравнения",JSON.stringify(values),check.getRange("A18").values);
for(const [j,q] of values.entries()){
 if(Math.abs(q[4]-meta.verdict[j].gain)>.0001||q[5]!==(meta.verdict[j].passed?"Да":"Нет"))throw Error("Сверка "+j);
}
const reports=await saved.inspect({kind:"table",range:"'Проверка H12'!A4:I18",include:"values,formulas",tableMaxRows:15,tableMaxCols:9});
const errors=await saved.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:100},summary:"errors"});
console.log(errors.ndjson.slice(0,250));
await fs.writeFile(path.join(work,"audit.log"),reports.ndjson+"\n"+errors.ndjson);
const mi=saved.worksheets.getItem("Уровни");
const orig=mi.getRange("K2").values[0][0];
mi.getRange("I2").values=[[mi.getRange("I2").values[0][0]*2]];
saved.recalculate();
if(Math.abs(mi.getRange("K2").values[0][0]-2*orig)>.0001)throw Error("Пересчёт минут");
console.log("Проверено",tables.length+2,scoreids.length,meta.trades.length);
