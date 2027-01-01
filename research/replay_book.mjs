// Сборка книги H13 из проверенного по контрольной сумме локального выпуска.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder,outdir,work]=process.argv.slice(2);
const hash=(await fs.readFile(path.join(folder,"published"),"utf8")).trim();
if(!/^[0-9a-f]{64}$/.test(hash)) throw Error("Неизвестный выпуск H13");
async function read(file,proof){
  const bytes=await fs.readFile(path.join(folder,hash,file));
  if(createHash("sha256").update(bytes).digest("hex")!==proof)throw Error(file);
  return JSON.parse(bytes);
}
const meta=await read("report.json",hash);
if(meta.version!=="replay-1"||meta.sizes["controls.csv"]!==54||meta.sizes["accounts.csv"]!==564)throw Error("Другой выпуск");
const font="Helvetica Neue",book=Workbook.create({defaultFont:font});
const date="dd.mm.yyyy",stamp="dd.mm.yyyy hh:mm",money="#,##0.00",px="#,##0.00######",pct="0.00%";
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
  const t=sh.tables.add("A1:"+col(w)+n,true,"ReplayView"+(tables.length+1));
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
const headline=book.worksheets.add("Проверка H13");
const setup=book.worksheets.add("Условия");
const settings=[
 ["Старт каждого счёта, ₽",100000,"Отдельный старт для каждой стороны, каждого периода и тарифа."],
 ["Период","01.02.2017 – 25.12.2026","Периоды пересекаются. Доход за весь выбранный отрезок, без пересчёта на год."],
 ["Инвестор","0% и 0,30%","Покупка и продажа соответственно. Заём 14% годовых в модели."],
 ["Трейдер","0,06% за сторону","Абонплата 299 ₽ за месяц со сделкой. Тарифы условные."],
 ["Состав","H9 и без PA Long","Без покупок Price Action. Продажи PA и прочие стратегии остаются в очереди."],
 ["Основная серия","11:00 МСК","Однократный вход. При срабатывании SL выход со следующего доступного бара. Цены включают проскальзывание."],
 ["Ожидание","До 5 и 15 минут","Дополнительная серия после проверки 11:00. До первой допустимой цены и объёма в исходном коридоре."],
 ["Резерв 15М","От двух средних","Возврат за уровень ZigZag, объём и реакция на 15М. Резерв получает свободное место после основной очереди."],
 ["Риск","Первый стоп H9","1 R равно расстоянию от входа до первого SL. Превышение этого риска и превышение бюджета заявки учтены отдельно."],
 ["Сделки и стопы","H9 · 2024–2026","Тариф «Инвестор», общий счёт, исполнение 1М. Ход в рублях на акцию приведён до расходов."],
 ["Источники","TQBR · IMOEX","Срезы Investor H9–H12 и архив ISS H13. Прямые ссылки, даты и отпечатки в requests.csv внутри H13_CSV.zip."],
 ["Новые даты","28–30.12.2026","Наблюдения вне расчёта доходности. Выводы по старой истории нуждаются в проверке на новых датах."],
 ["Версия",hash.slice(0,16),"Начало контрольной суммы выпуска. Правила в docs/REPLAY_PROTOCOL.md. Налоги и доход на остаток не включены."]
];
function title(sh,range,s){
 sh.mergeCells(range);const r=sh.getRange(range);
 r.values=[[s]];r.format.fill="#112F44";r.format.font={name:font,color:"#FFFFFF",size:14,bold:true};
 r.format.rowHeight=32;r.format.verticalAlignment="center";
}
setup.getRange("A1:C14").format.font={name:font,size:10,color:"#183E50"};
title(setup,"A1:C1","Investor H13   /   Параметры расчёта и источники");
setup.getRange("A2:C14").values=settings;
setup.getRange("A2:C14").format.rowHeight=35;
setup.getRange("A2:C14").format.verticalAlignment="center";
setup.getRange("A2:A14").format.columnWidthPx=210;
setup.getRange("B2:B14").format.columnWidthPx=203;
setup.getRange("C2:C14").format.columnWidthPx=665;
setup.getRange("C2:C14").format.wrapText=true;
setup.getRange("B2").setNumberFormat(money);
setup.getRange("A2:A14").format.fill="#E4F4F0";
const label=(k)=>meta.results[k]||({noPL15:"Без PA Long и резерв 15М"})[k];
const order=["base","noPL","add15","addPA","fixed","cost","half"];
const rank=s=>{
 const [p,f,g,m,k]=s.split("/");
 const index=order.indexOf(k);
 return (({C:0,all:1,"2022":2})[p]??3)*10000+Object.keys(fees).indexOf(f)*1000+["both","long","short"].indexOf(g)*100+["mm","hh","hm","mh"].indexOf(m)*20+(index<0?15:index);
};
const ids=Object.keys(meta.scores).sort((a,b)=>rank(a)-rank(b));
const accounts=ids.map(id=>{
 const [p,f,g,m,k]=id.split("/"),r=meta.scores[id];
 return [label(k),periods[p]||p,fees[f],titles[g],meta.modes[m],r.n,r.nav,null,pc(r.dd),pc(r.capture),r.fee,r.borrow,r.monthly,r.rights,r.over,r.closed_turns,r.flips,id];
});
const sc=table("Счета",["Вариант","Период","Тариф","Счёт","Вход → выход","Сделок","Капитал, ₽","Доход","Просадка","Доля хода","Комиссии, ₽","Заём, ₽","Абонплата, ₽","Права, ₽","Сверх бюджета","Закрытия по развороту","Перевороты","Ключ"],
 accounts,[240,112,112,94,113,80,123,100,105,105,118,110,119,102,103,118,110,314],
 {6:money,7:pct,8:pct,9:pct,10:money,11:money,12:money,13:money},[0],29);
formula(sc,"H",accounts,i=>"=G"+i+"/'Условия'!$B$2-1");
highlight(sc.getRange("H2:H565"));
const hd=headline;
hd.getRange("A1:I19").format.font={name:font,size:10,color:"#163945"};
hd.getRange("A1:I19").format.rowHeight=26;
hd.getRange("A1:I19").format.verticalAlignment="center";
[121,115,121,105,125,124,129,95,116].forEach((v,i)=>hd.getCell(0,i).format.columnWidthPx=v);
title(hd,"A1:I1","Investor H13   /   Исключение покупок Price Action");
hd.mergeCells("A2:I2");hd.getRange("A2").values=[["Изменение проходит сравнение, если доход вырос без увеличения максимальной просадки. Все строки относятся к общему счёту."]];
hd.getRange("A4:I4").values=[["Период","Тариф","Вход → выход","Доход H9","Без PA Long","Просадка H9","Просадка без PA Long","Разница, п. п.","Пройдено"]];
hd.getRange("A4:I4").format.fill="#CEEAE5";hd.getRange("A4:I4").format.font={name:font,bold:true,size:10,color:"#114441"};
hd.getRange("A4:I4").format.horizontalAlignment="center";hd.getRange("A4:I4").format.wrapText=true;hd.getRange("A4:I4").format.rowHeight=38;
hd.getRange("A5:C12").values=meta.decision.map(v=>[periods[v.period],fees[v.fee],meta.modes[v.mode]]);
hd.getRange("D5:I12").formulas=meta.decision.map((r,i)=>{
 const link=(col,k)=>"=INDEX('Счета'!"+col+"$2:"+col+"$565,MATCH(\""+[r.period,r.fee,"both",r.mode,k].join("/")+"\",'Счета'!$R$2:$R$565,0))";
 const j=i+5;
 return [link("H","base"),link("H","noPL"),link("I","base"),link("I","noPL"),"=100*(E"+j+"-D"+j+")",
   '=IF(AND(E'+j+'>D'+j+',G'+j+'<=F'+j+'),"Да","Нет")'];
});
hd.getRange("D5:G12").setNumberFormat(pct);hd.getRange("H5:H12").setNumberFormat("0.00");hd.getRange("I5:I12").format.horizontalAlignment="center";
highlight(hd.getRange("H5:H12"));
hd.mergeCells("A14:I14");
hd.getRange("A14").formulas=[['=IF(COUNT(D5:G12)<>32,"Не хватает данных",IF(COUNTIF(I5:I12,"Да")=8,"Нужна проверка на новых датах","Сохранить покупки Price Action в исследовании"))']];
hd.getRange("A14:I14").format.fill="#D9EFE8";hd.getRange("A14:I14").format.horizontalAlignment="center";
hd.getRange("A14:I14").format.font={name:font,bold:true,size:11,color:"#07574A"};
for(const [i,s] of [[15,"В основной серии на 1М доступна одна попытка в 11:00. На листе «Ожидание» приведены дополнительные расчёты срока действия заявки."],
 [16,"На листе «Сделки» можно сравнить лучший ход с фактически полученным. На листе «Выходы» меняется только сопровождение."],
 [17,"На листе «Счета» есть расчёты за 2022 год, Long и Short по отдельности. Доходности отдельных счетов не складываются."],
 [18,"Итоги относятся к модельным расходам и уже изученной истории. Условия займа и доступность шортов у БКС требуют подтверждения."],
 [19,"Первоначальный капитал каждого счёта указан на листе «Условия». Перехода на новые правила в рабочем сканере нет."]]){
 hd.mergeCells("A"+i+":I"+i);hd.getRange("A"+i).values=[[s]];
}
const wait=meta.waiting.map(r=>[label(r.model),periods[r.period],fees[r.tariff],r.window,r.n,r.late,r.nav,null,pc(r.dd),r.over,r.sweep]);
const wd=table("Ожидание",["Состав","Период","Тариф","Окно, мин","Сделки","Входы позже 11:00¹","Итог, ₽","Доход","Просадка","Сверх бюджета","Пробои"],wait,
 [235,109,116,92,86,122,123,102,105,106,88],{6:money,7:pct,8:pct},[0],25);
formula(wd,"H",wait,i=>"=G"+i+"/'Условия'!$B$2-1");
wd.mergeCells("A75:F75");wd.getRange("A75").values=[["¹ Из поздних входов исключены условные заявки на ложный пробой."]];
highlight(wd.getRange("H2:H73"));
const t=meta.trades.map(r=>[r.symbol,serial(r.entry),titles[r.owner],r.side===1?"Long":"Short",r.qty,r.price,r.sl,r.last,r.peak,r.mfe,r.exit_price,null,r.net,r.r,serial(r.exit),r.reason,r.moves,r.id,r.budget,r.risk,r.over_budget,serial(r.touch),r.parts]);
const trade=table("Сделки",["Акция","Вход МСК","Стратегия","Сторона","Акций","Вход, ₽","Первый SL","Последний SL","Лучшая цена","Ход MFE","Выход, ₽","Взято, ₽ на акцию","Итог, ₽","Итог R","Выход МСК","Причина","Переносы","Ключ сделки","Бюджет, ₽","Риск до SL, ₽","Сверх бюджета, ₽","Касание SL","Части"],t,
 [96,154,134,87,86,104,102,112,110,102,102,115,108,85,161,120,95,265,110,114,120,161,84],
 {1:stamp,5:px,6:px,7:px,8:px,9:px,10:px,11:px,12:money,13:money,14:stamp});
formula(trade,"L",t,i=>'=IF(D'+i+'="Long",K'+i+'-F'+i+',F'+i+'-K'+i+')');
highlight(trade.getRange("M2:M208"));
const tradeById=Object.fromEntries(meta.trades.map(t=>[t.id,t]));
const steps={};
const stops=meta.moves.map(r=>[tradeById[r.id].symbol,"SL"+(steps[r.id]=(steps[r.id]||0)+1),r.level,serial(r.active),r.center==="Вход"?null:serial(r.center),serial(r.known),r.id]);
table("Стопы",["Бумага","Номер","Защита, ₽","Действует с","Центр фрактала","Опора известна","Ключ сделки"],stops,
 [105,85,105,159,161,164,265],{2:px,3:stamp,4:stamp,5:stamp});
const pairs=meta.pairs.map(r=>[r.symbol,serial(r.entry),label(r.method),r.sl,r.last,r.steps,serial(r.exit),r.exit_price,r.reason,r.net,r.delta,r.r,r.id]);
table("Выходы",["Бумага","Вход","Правило","Первый SL","Конечный SL","Сдвиги","Выход","Цена, ₽","Причина","Чистыми, ₽","К H9, ₽","Итог R","Ключ сделки"],
 pairs,[96,153,230,97,108,76,153,103,108,101,103,84,260],{1:stamp,3:px,4:px,6:stamp,7:px,9:money,10:money,11:money},[2],27);
const entries=meta.orders.map(r=>[r.symbol,serial(r.day),r.side>0?"Long":"Short",r.requested,r.hour,r.hour_qty,r.hour_px,r.minute,r.minute_qty,r.minute_px,null,r.id]);
const en=table("Заявки",["Бумага","Сессия","Сторона","План, шт.","Исход 1Ч","Акций 1Ч","Цена 1Ч","Исход 1М","Акций 1М","Цена 1М","Вход различен","Сигнал"],
 entries,[92,112,87,83,167,91,103,189,92,102,102,240],{1:date,6:px,9:px},[4,7],27);
formula(en,"K",entries,i=>'=IF((F'+i+'>0)<>(I'+i+'>0),"Да","Нет")');
const yes=x=>x?"Да":"Нет";
const levels=meta.patterns.map(r=>[r.symbol,serial(r.day),r.side>0?"Long":"Short",r.price,serial(r.known),serial(r.breach),r.bar,r.ready,r.relative,
     r.close,yes(r.reaction),yes(r.volume),yes(r.pa),yes(r.together),yes(r.clean),r.id]);
table("Пробои",["Бумага","Возврат","Сторона","Уровень","Известен","Прокол","Начало 15М","Закрытие 15М","Объём к норме, раз","Цена закрытия","Реакция","Фильтр 15М","PA","Оба","Без спорных","Сигнал"],levels,
 [100,112,97,104,111,112,87,102,100,100,100,85,81,77,108,260],{1:date,3:px,4:date,5:date,8:money,9:px});
const turns=meta.turns.map(r=>{const [p,f,,,k]=r.account.split("/");return [r.symbol,periods[p],fees[f],label(k),serial(r.warning),serial(r.exit),r.net,r.reason,serial(r.entry),r.reverse_net,r.id]});
table("Разворот",["Бумага","Период","Тариф","Правило","Сигнал","Закрытие","Итог, ₽","Решение","Встречный вход","Новая сделка, ₽","Сигнал позиции"],
 turns,[94,110,112,203,111,152,102,244,156,112,260],{4:date,5:stamp,6:money,8:stamp,9:money},[3,7],31);
const fresh=meta.fresh.map(r=>[r.symbol,serial(r.day),r.open,r.high,r.low,r.close,r.volume,r.imoex,titles[r.owner]||"—",r.side===1?"Long":r.side===-1?"Short":"—",yes(r.base),yes(r.noPL),r.sessions]);
table("Новые даты",["Бумага","Дата","Открытие","Максимум","Минимум","Закрытие","Акций","IMOEX","Кандидат","Сторона","H9","Без PA Long","Сессий после"],fresh,
 [102,112,110,110,110,110,135,106,126,92,85,92,95],{1:date,2:px,3:px,4:px,5:px,6:"#,##0",7:money});
const parts=meta.fills.map(r=>[tradeById[r.id].symbol,serial(r.stamp),r.qty,r.price,null,r.reason,r.id]);
const executions=table("Исполнение",["Бумага","Время выхода","Акций","Цена, ₽","Оборот, ₽","Причина","Ключ сделки"],parts,
 [98,160,84,117,121,144,260],{1:stamp,3:px,4:money});
formula(executions,"E",parts,i=>"=C"+i+"*D"+i);
const after=meta.after.map(r=>[r.symbol,serial(r.exit),r.reason,r.qty,r.mfe,r.taken,null,r.status,r.first||"—",serial(r.known),r.at5??null,r.id]);
const later=table("После выхода",["Бумага","Выход","Причина","Акций","Лучший ход, ₽","Получено на акцию, ₽","Отдано, ₽","Окно 5 дней","Первый ход на 1 R","Дата закрытия","На 5-й день, R","Сигнал"],
 after,[93,155,112,79,108,127,104,207,123,119,104,252],{1:stamp,4:px,5:px,6:money,9:date,10:money},[7],30);
formula(later,"G",after,i=>"=MAX(0,E"+i+"-MAX(0,F"+i+"))*D"+i);
book.recalculate();
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H13.xlsx");
await (await SpreadsheetFile.exportXlsx(book)).save(output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
const check=saved.worksheets.getItemAt(0);
if(check.name!=="Проверка H13"||saved.worksheets.getItemAt(1).name!=="Условия")throw Error("Порядок");
for(const [i,v] of tables.entries()){
 const sh=saved.worksheets.getItemAt(i+2);
 if(sh.name!==v.name||sh.getCell(1,0).values[0][0]!==v.first||sh.getCell(v.n-1,0).values[0][0]!==v.last)throw Error(v.name);
}
const values=check.getRange("D5:I12").values;
for(const [i,r] of values.entries()){
  if(Math.abs(r[4]-meta.decision[i].gain)>.0001||r[5]!==(meta.decision[i].passed?"Да":"Нет"))throw Error("Проверка "+i);
}
const report=await saved.inspect({kind:"table",range:"'Проверка H13'!A4:I14",include:"values,formulas",tableMaxRows:12,tableMaxCols:9});
const errors=await saved.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:100},summary:"errors"});
await fs.writeFile(path.join(work,"audit.log"),report.ndjson+"\n"+errors.ndjson);
const test=saved.worksheets.getItem("Исполнение");
const before=test.getRange("E2").values[0][0];
test.getRange("C2").values=[[test.getRange("C2").values[0][0]*2]];
saved.recalculate();
if(Math.abs(test.getRange("E2").values[0][0]-before*2)>.0001)throw Error("Пересчёт");
console.log(check.getRange("A14").values,values[0],tables.length+2,errors.ndjson.slice(0,140));
