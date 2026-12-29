// Экспорт уже сверенного журнала сделок. Запуск не выполняет операций на рынке.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder, outdir] = process.argv.slice(2);
const hash = (await fs.readFile(path.join(folder, "published"),"utf8")).trim();
const bytes = await fs.readFile(path.join(folder,hash,"review.json"));
if (createHash("sha256").update(bytes).digest("hex")!==hash) throw Error("Журнал изменился");
const db = JSON.parse(bytes), rows=db.rows;
const lookup = new Map(rows.map(x=>[x.id,x]));
const samples = db.samples.map(id=>lookup.get(id));
const groups = new Map(db.groups.map(g=>[g.id,g]));
const font="Helvetica Neue", book=Workbook.create({defaultFont:font});
const prices="#,##0.00##", money="#,##0.00", date="dd.mm.yyyy", stamp="dd.mm.yyyy hh:mm";
const tables=[];
const dt=s=>s?Date.parse(s.replace(" ","T")+"Z")/86400000+25569:null;
const sign=x=>x.side===1?"Лонг":"Шорт";
const reason=x=>x.code==="SL"?"Стоп-лосс":x.code;
const name=g=>g.label.replaceAll(" · ",", ");
const owner=x=>groups.get(x.id.slice(0,4));
const source=x=>x.extra?(x.extra.includes("capacity")?"С 2022, лимит объёма":"Старт в 2022"):"Основной";
const tag=x=>x.extra?"Доп. "+x.id.slice(0,4):x.id.slice(0,4);
const col=i=>i>26?col(Math.floor((i-1)/26))+String.fromCharCode(65+(i-1)%26):String.fromCharCode(64+i);
function records(title,head,body,widths,formats={},wrap=[],height=20,locked=1) {
  const sh=book.worksheets.add(title), n=body.length+1, w=head.length;
  if (w!==widths.length || body.some(r=>r.length!==w)) throw Error(title);
  const data=sh.getRangeByIndexes(0,0,n,w);
  const top=sh.getRangeByIndexes(0,0,1,w);
  top.values=[head];
  for(let i=0;i<body.length;i+=500) {
    const part=body.slice(i,i+500);
    sh.getRangeByIndexes(i+1,0,part.length,w).values=part;
  }
  const tbl=sh.tables.add("A1:"+col(w)+n,true,"Investor"+(tables.length+1));
  tbl.style="TableStyleLight9";
  tbl.showFilterButton=true;
  data.format.font={name:font,size:10,color:"#173945"};
  data.format.verticalAlignment="center";
  data.format.rowHeight=height;
  for(let i=0;i<w;i++) {
    const range=sh.getRangeByIndexes(1,i,n-1,1);
    range.format.columnWidthPx=widths[i];
    if(wrap.includes(i)) range.format.wrapText=true;
    if(formats[i]) {
      range.setNumberFormat(formats[i]);
      range.format.horizontalAlignment="right";
    }
  }
  top.format.fill="#D8EAE8";
  top.format.font={name:font,bold:true,size:10,color:"#103D41"};
  top.format.wrapText=true;
  top.format.horizontalAlignment="center";
  top.format.rowHeight=36;
  sh.freezePanes.freezeRows(1);
  sh.freezePanes.freezeColumns(locked);
  tables.push({title,n,w,first:body[0][0],last:body.at(-1)[0]});
  console.log(title,n-1);
  return sh;
}
function highlight(range) {
  range.conditionalFormats.add("cellIs",{operator:"lessThan",formula:0,format:{fill:"#FBE5DE",font:{color:"#992D26",bold:true}}});
  range.conditionalFormats.add("cellIs",{operator:"greaterThan",formula:0,format:{fill:"#DCF2EA",font:{color:"#146552",bold:true}}});
}
const examples=[];
for (const g of db.groups) for(const [i,id] of g.sample.entries()){
  const x=lookup.get(id);
  const side=i?"Убыток":"Прибыль";
  const explanation=g.id==="T050"?"Первый сигнал истёк за выходные. Второй отклонил лимит оборота.":g.id==="T008"?
      "Все исполненные шорты этой модели на SBER убыточны.":"В этой комбинации по SBER не совпали условия входа.";
  if(x) examples.push([g.id,name(g),side,x.net,sign(x),dt(x.entry),x.open,dt(x.exit),x.close,reason(x),
    x.firstSL,x.lastSL,x.entryWhy,x.why,x.id,g.family,source(x),g.cost,g.resolution]);
  else examples.push([g.id,name(g),side,null,"Нет примера",null,null,null,null,"Нет сделки",null,null,explanation,
    "Нет закрытой сделки нужного знака.",null,g.family,"Основной",g.cost,g.resolution]);
}
const show=records("Примеры",["Код","Стратегия или вариант","Пример","Итог, ₽","Сторона","Вход, МСК","Open, ₽","Выход, МСК","Close, ₽","Выход","SL1, ₽","Посл. SL, ₽","Почему открыли","Почему закрыли","Код сделки","Группа","Счёт","Тариф","Свеча исполнения"],
  examples,[77,240,100,110,120,155,92,155,92,112,98,103,335,342,220,190,162,120,120],
  {3:money,5:stamp,6:prices,7:stamp,8:prices,10:prices,11:prices},[1,12,13,15,16],58,2);
highlight(show.getRange("D2:D"+(examples.length+1)));
const info = db.groups.map(g=>[g.id,g.family,name(g),...g.counts,g.sample[0]??"Нет",g.sample[1]??"Нет",
    g.cost,g.resolution,g.key,g.proof]);
records("Варианты",["Код","Группа","Правило","Плюс в основном счёте","Минус в основном счёте","Положительный пример","Отрицательный пример","Тариф","Исполнение","Ключ расчёта","Отпечаток дней"],
    info,[85,184,330,135,135,223,223,110,120,335,488],{3:"0",4:"0"},[1,2,9,10],45);
const head=["Код сделки","Код","Сторона","Сигнал 1Д","Вход, МСК","Open, ₽","Выход, МСК","Close, ₽","Акций","По цене, ₽","Комиссии, ₽","Заём, ₽","Выплаты со знаком, ₽","Итог архива, ₽","Проверка итога, ₽","Разница, ₽","Выход","Частично, шт.","Касание SL, МСК","SL1, ₽","SL2, ₽","SL3, ₽","SL4, ₽","SL5, ₽","Последний SL, ₽","Число уровней","Счёт","Цена сигнала, ₽","Ключ расчёта"];
const history=rows.map(x=>[x.id,tag(x),sign(x),dt(x.signal),dt(x.entry),x.open,dt(x.exit),x.close,x.qty,x.gross,x.fees,x.borrow,
  x.income,x.net,null,null,reason(x),x.partial,dt(x.touch),...[0,1,2,3,4].map(i=>x.stops[i]?.price??null),x.lastSL,x.stops.length,
  source(x),x.triggerPrice,x.extra??owner(x).key]);
const ledger=records("Сделки SBER",head,history,[220,94,92,112,158,96,158,96,85,119,103,110,115,116,126,98,116,100,158,96,96,96,96,96,109,94,175,114,365],
  {3:date,4:stamp,5:prices,6:stamp,7:prices,8:"0",9:money,10:money,11:money,12:money,13:money,14:money,15:money,17:"0",18:stamp,
  19:prices,20:prices,21:prices,22:prices,23:prices,24:prices,25:"0",27:prices},[28],29,1);
const n=history.length+1;
ledger.getRange("O2:P"+n).formulas=rows.map((x,i)=>{
  const r=i+2;
  return ['=ROUND((H'+r+'-F'+r+')*I'+r+'*IF(C'+r+'="Лонг",1,-1)-K'+r+'-L'+r+'+M'+r+',2)',
    '=ROUND(O'+r+'-N'+r+',2)'];
});
highlight(ledger.getRange("N2:N"+n));
ledger.getRange("P2:P"+n).conditionalFormats.add("cellIs",{operator:"notEqual",formula:0,format:{fill:"#FEE2E2"}});
const stops=rows.flatMap(x=>x.stops.map((s,i)=>[x.id,i+1,dt(s.at),s.price,s.trigger,dt(s.center),dt(s.known),i===0?"С открытия":s.known?"С указанного времени":"После закрытия свечи"]));
records("Стопы",["Код сделки","Номер SL","Время, МСК","Стоп, ₽","Основание","Центр фрактала","Подтверждение","Когда действует"],
  stops,[221,95,160,112,188,162,162,219],{1:"0",2:stamp,3:prices,5:stamp,6:stamp});
const fills=rows.flatMap(x=>x.fills.map((z,i)=>[x.id,i+1,dt(z.time),z.action,z.quantity,z.price,z.fee,z.stop,sign(x)]));
records("Исполнения",["Код сделки","Номер","Время, МСК","Причина","Акций","Цена, ₽","Комиссия, ₽","Активный SL, ₽","Сторона"],
  fills,[221,85,160,136,94,112,112,128,110],{1:"0",2:stamp,4:"0",5:prices,6:money,7:prices});
const levels=Math.max(...samples.map(x=>x.stops.length));
const sl=Array.from({length:levels},(_,i)=>"SL"+(i+1));
const formats={1:stamp,2:prices,3:stamp,4:prices};
sl.forEach((_,i)=>{formats[i+5]=prices;});
records("SL примеров",["Код сделки","Дата входа","Open, ₽","Дата выхода","Close, ₽",...sl],
  samples.map(x=>[x.id,dt(x.entry),x.open,dt(x.exit),x.close,...sl.map((_,i)=>x.stops[i]?.price??null)]),
  [222,160,105,160,105,...sl.map(()=>90)],formats,[],20,1);
const pair=samples.map(x=>[x.id,dt(x.entry),...x.entryDay,dt(x.exit),...x.exitDay]);
records("Дни сделок",["Код сделки","Вход, МСК","Open входа","High входа","Low входа","Close входа","Выход, МСК","Open выхода","High выхода","Low выхода","Close выхода"],
  pair,[222,158,111,111,111,111,158,111,111,111,111],{1:stamp,2:prices,3:prices,4:prices,5:prices,6:stamp,7:prices,8:prices,9:prices,10:prices});
records("Свечи SBER",["Дата, МСК","Open, ₽","High, ₽","Low, ₽","Close, ₽"],Object.entries(db.daily).map(([d,q])=>[dt(d),...q]),
   [145,124,124,124,124],{0:date,1:prices,2:prices,3:prices,4:prices});
const guide=[
 ["Выборка","Investor. Исторические портфели с 01.02.2017 по 26.12.2026. Указан итог закрытой позиции до налога. Разные счета могут открывать одну и ту же сделку. Суммировать их результаты нельзя."],
 ["Случайный выбор","На каждый код взяты отдельно положительный и отрицательный результаты. Число для повтора выбора "+db.seed+". Если нет подходящей сделки, причина указана в «Примерах»."],
 ["Дополнительные примеры","Код с X относится к отдельному счёту со стартом в 2022 году. Для T010 использован вариант ограничений по объёму. В «Вариантах» числа сделок относятся только к основному счёту."],
 ["Open и Close","В сделке это средние цены исполнения, взвешенные по числу акций. Для шорта Open означает продажу, Close означает выкуп. Фактические свечи Мосбиржи даны на листах «Дни сделок» и «Свечи SBER»."],
 ["Стоп-лосс","SL1 действует с открытия. SL2 и следующие номера обозначают переносы. Время и основание каждого изменения приведены на листе «Стопы». Касание и фактический выход могут быть в разных свечах."],
 ["Тейк-профит","Отдельного фиксированного тейк-профита для всей позиции нет. «Часть» в T089 означает частичную фиксацию после хода в один начальный риск. Указанная причина закрытия относится к последнему исполнению."],
 ["Другие выходы","Сигнал означает отмену условия стратегии. Срок означает плановое закрытие. PA означает встречный Price Action. Разворот связан с окончанием сильного движения. Стоп может сработать с прибылью."],
 ["Проверка суммы","Итог по цене учитывает направление. Из него вычтены комиссии и заём, добавлены дивиденды или вычтена компенсация по шорту. Проскальзывание уже в ценах. Колонка P на листе «Сделки SBER» должна дать ноль."],
 ["Тарифы","Основной расчёт использует условные расходы БКС «Инвестор». Для ранних комбинаций М7 сохранены исходные расходы М4. Короткие позиции ограничены 1× в сумме, ставка займа 14% годовых."],
 ["Источник","Архивы расчётов Investor М6–М8, PA, H1, H2 и H3. Котировки SBER, режим TQBR. Даты и время указаны по Москве. Шаг исполнения в топ-30 H3 составляет час. В остальных случаях используется минута."],
 ["Проверка по коду","Найдите код сделки на листе «Примеры» и задайте его в фильтре первого столбца на листах «Сделки SBER», «Стопы» и «Исполнения». Полные параметры расчёта приведены на листе «Варианты»."],
];
records("Пояснения",["Тема","Как читать данные"],guide,[245,790],{},[0,1],56);
book.recalculate();
const formulas=ledger.getRange("P2:P"+n).values;
if(formulas.some(r=>r[0]!==0)) throw Error("Не совпадают суммы "+JSON.stringify(formulas.find(x=>x[0]!==0)));
console.log((await book.inspect({kind:"table",range:"'Сделки SBER'!N1:P3",include:"values,formulas",tableMaxRows:3,tableMaxCols:3,maxChars:420})).ndjson);
const err=await book.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME[?]|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:5},maxChars:240});
console.log(err.ndjson);
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_SBER.xlsx");
const xlsx=await SpreadsheetFile.exportXlsx(book);
await xlsx.save(output);
console.log("Saved",output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
for(const [i,v] of tables.entries()) {
  const page=saved.worksheets.getItemAt(i);
  if(page.name!==v.title || page.getCell(1,0).values[0][0]!==v.first || page.getCell(v.n-1,0).values[0][0]!==v.last)
    throw Error(v.title);
}
const checked=saved.worksheets.getItem("Сделки SBER");
if(checked.getRange("P2:P"+n).values.some(r=>r[0]!==0)) throw Error("Неверный итог в файле");
const before=checked.getRange("K2").values[0][0];
checked.getRange("K2").values=[[before+5]];
saved.recalculate();
if(checked.getRange("P2").values[0][0]!==-5) throw Error("Сверка изменения комиссии");
console.log("Verified",tables.length,rows.length);
const published=await fs.readFile(output);
await fs.writeFile(path.join(folder,hash,"Investor_SBER.xlsx"),published);
await fs.writeFile(path.join(folder,hash,"excel.json"),JSON.stringify({
  report:hash,sha256:createHash("sha256").update(published).digest("hex")
}));
