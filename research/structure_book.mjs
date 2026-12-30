// Сборка книги H8 из проверенного по контрольной сумме локального выпуска.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder,outdir]=process.argv.slice(2);
const hash=(await fs.readFile(path.join(folder,"published"),"utf8")).trim();
if(!/^[0-9a-f]{64}$/.test(hash)) throw Error("Неизвестный выпуск H8");
async function read(file,proof){
  const bytes=await fs.readFile(path.join(folder,hash,file));
  if(createHash("sha256").update(bytes).digest("hex")!==proof)throw Error(file);
  return JSON.parse(bytes);
}
const meta=await read("report.json",hash);
if(meta.version!=="structure-1"||meta.pairs.length!==1223)throw Error("Другая версия");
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

function formulas(sheet,column,rows,fn){
  sheet.getRange(column+"2:"+column+(rows.length+1)).formulas=rows.map((_,i)=>[fn(i+2)]);
}
const labels=Object.fromEntries(meta.results.map(q=>[q.key,q.title]));
const periods={all:"2017–2026",A:"2017–2020",B:"2021–2023",C:"2024–2026","2022":"2022"};
const tariff={investor:"Инвестор",trader:"Трейдер"},side=s=>s===1?"Покупка":s===-1?"Шорт":"Обе";
const direction={both:"Обе",long:"Покупки",short:"Шорты"},pc=x=>x==null?null:x/100;
const ref=(m,p="C")=>meta.accounts[p+"/investor/both/"+m];
const front=["control","own","core","five","fb4","fb8","fbDay","controlCash","coreCash","fiveCash"];
const names=front.concat(Object.keys(labels).filter(k=>!front.includes(k)));
const overview=names.map(k=>{
  const c=ref(k),a=ref(k,"all");
  return [labels[k],c.n,c.nav,null,pc(c.dd),c.sl,pc(a.pct),pc(a.dd),pc(ref(k,"2022").pct),c.interest,pc(c.free_pct),c.repeats];
});
const first=table("Итоги H8",["Модель · Инвестор · обе стороны","Сделки 2024–26","Капитал 2024–26, ₽","Доход 2024–26","Просадка 2024–26","Выходы SL 2024–26","Доход 2017–26","Просадка 2017–26","Доход 2022","Начислено 2024–26, ₽","Остаток в среднем 2024–26","Повторы 2024–26"],overview,
 [276,95,128,113,116,97,110,110,110,129,123,96],{2:money,3:pct,4:pct,6:pct,7:pct,8:pct,9:money,10:pct},[0],31);
const notes=[
 ["Начальный капитал, ₽",100000],
 ["Статус","Исследование на истории с 01.02.2017 по 25.12.2026. Реальных заявок нет. Начальный капитал служит базой формул доходности. Изменение базы не пересчитывает симуляцию."],
 ["Решение","Общая замена стопов не прошла проверку против H7. По общим входам канал и отбой вниз требуют дальнейшей проверки. Строгую геометрию 5 / 3 пока применять только как признак."],
 ["Как читать итоги","Каждое окно начинается заново. Просадка положительным числом. Строки с начислением на остаток сравнивать между собой. 2022 входит в 2021–2023."],
 ["График GAZP","Первый стоп по рисунку 81,36 ₽, по архиву 81,51 ₽. Для дневного входа показаны четыре варианта сопровождения без ограничения срока. Дни вне основной сессии видны, исполнения в них не моделируются."],
 ["Ложные пробои","Семь бумаг. Сигнал на закрытии, затем подтверждение ценой. Исполнение со следующей минуты. Сопровождение того же масштаба или 4Ч и 8Ч. Сравнение по полным окнам 40 или 200 сессий с одинаковым количеством акций в паре."],
 ["Пары стратегий","Часовая модель. У 1 223 общих входов одинаковые цена и размер. Доходность на позицию. Динамика очереди и конкуренция за места оцениваются отдельно на листе Счета."],
 ["Расходы","Учебные тарифы. Инвестор 0% на покупку и 0,30% на продажу. Трейдер 0,06% в каждую сторону плюс 299 ₽ за активный месяц. Заём условно 14% годовых. Без налогов."],
 ["Ориентиры","Архив Investor и ISS Мосбиржи. MCFTR включает дивиденды до налогов. Для 24.03.2022 в ряду нет наблюдения, только на кривой сохранён предыдущий уровень. Индекс RUONIA взят у Банка России."],
 ["Дополнительные варианты","Повтор по максимуму предыдущего дня, фракталы 1Д в портфеле, только ложные пробои вверх, мгновенное исполнение и парные сравнения уточняют основной опыт."],
 ["Выпуск",hash]
];
const guide=table("Методика",["Параметр","Значение или пояснение"],notes,[226,748],{},[0,1],50);
guide.getRange("B2").setNumberFormat(money);
formulas(first,"D",overview,i=>"=C"+i+"/'Методика'!$B$2-1");
highlight(first.getRange("D2:D"+(overview.length+1)));
const ex=meta.example;
const candles=meta.candles.map(q=>{
 const step=ex.daily_follow.stops.find(t=>t.active===q.day);
 const event=q.day==="2026-08-24"?"Ложный пробой":q.day==="2026-08-25"?"Покупка 84,05":
    q.day==="2026-11-20"?"Выход 110,28":step?"Перенос":"";
 return [serial(q.day),q.open,q.high,q.low,q.close,q.daily_follow,q.raw_daily,q.weekly_follow,q.raw_weekly,
   event,step?serial(step.pivot):null,q.primary?"Да":"Нет",q.volume,q.manual_h4,q.manual_h8,q.raw_h4,q.raw_h8];
});
table("GAZP по дням",["Дата","Открытие","Максимум","Минимум","Закрытие","Рисунок SL 1Д","Архив SL 1Д","Рисунок SL 1Н","Архив SL 1Н","Событие 1Д","Дата опоры","Основная сессия","Объём, акций","Рисунок SL 4Ч","Рисунок SL 8Ч","Архив SL 4Ч","Архив SL 8Ч"],candles,
 [118,102,104,101,103,105,105,105,105,159,122,107,146,108,108,108,108],{0:date,1:px,2:px,3:px,4:px,5:px,6:px,7:px,8:px,10:date,12:"#,##0",13:px,14:px,15:px,16:px});
const groups=meta.groups.map(q=>[periods[q.period],meta.owners[q.owner],meta.rules[q.owner],q.n,pc(q.old),pc(q.new),null,q.up,q.down,q.oldSL,q.newSL]);
const sl=table("Стратегии",["Окно","Стратегия","Первый стоп","Пар","При 4%","Свой SL","Разница","Лучше","Хуже","SL при 4%","SL свой"],groups,
 [122,147,262,74,100,99,108,89,82,99,99],{4:pct,5:pct,6:pct},[2],30);
formulas(sl,"G",groups,i=>"=F"+i+"-E"+i);
highlight(sl.getRange("G2:G"+(groups.length+1)));
const pairs=meta.pairs.map(t=>[t.symbol,meta.owners[t.owner],side(t.side),serial(t.entry),t.price,t.qty,t.old_sl,t.new_sl,serial(t.old_exit),serial(t.new_exit),t.old_net,t.new_net,null,t.old_reason,t.new_reason,t.old_price,t.new_price]);
const diff=table("Общие входы",["Бумага","Стратегия","Сторона","Вход, МСК","Цена, ₽","Акций","SL 4%","Свой SL","Выход 4%","Выход свой","Итог 4%, ₽","Итог свой, ₽","Разница, ₽","Причина 4%","Причина своя","Цена выхода 4%","Цена выхода своя"],pairs,
 [107,148,98,164,96,82,94,94,164,164,116,116,120,127,128,115,115],{3:stamp,4:px,6:px,7:px,8:stamp,9:stamp,10:money,11:money,12:money,15:px,16:px});
formulas(diff,"M",pairs,i=>"=L"+i+"-K"+i);
highlight(diff.getRange("M2:M"+(pairs.length+1)));

const tf=f=>f==="D"?"1Д":"1Н",sub={all:"Все",wave:"Волны 5 / 3",other:"Без 5 / 3"};
const summary=meta.comparison.map(q=>[tf(q.frame),periods[q.period],side(q.side),sub[q.subset],q.signals,q.filled,q.paired,q.wins,
 pc(q.mean_pct),pc(q.start4),pc(q.fixed_pct),pc(q.median),pc(q.worst),q.mean_r,q.own_better,q.own_worse,pc(q.without_min),pc(q.without_max),pc(q.h4_pct),pc(q.h8_pct)]);
table("Сравнение пробоев",["Период","Даты сигнала","Сторона","Фильтр","Сигналы","Входы","Пар","Плюсов","Свеча + фрактал","4% + фрактал","Свеча без переносов","Медиана свой SL","Худший свой SL","Среднее R","Лучше 4%","Хуже 4%","Мин. Δ без года","Макс. Δ без года","Свеча + 4Ч","Свеча + 8Ч"],summary,
 [85,122,109,124,91,81,70,82,109,108,118,107,110,102,98,98,110,115,110,110],{8:pct,9:pct,10:pct,11:pct,12:pct,13:"0.000",16:pct,17:pct,18:pct,19:pct});
const signals=meta.signals.map(t=>[t.symbol,tf(t.frame),serial(t.day),side(t.side),t.wave?"Да":"Нет",serial(t.prior_day),t.prior,t.high,t.low,t.close,
 t.trigger,t.sl,t.status,serial(t.entry),t.price,t.qty,t.last,serial(t.exit),t.exit_px,t.reason,t.net,pc(t.pct),t.r,t.pct_sl,pc(t.pct_result),pc(t.fixed_pct),t.complete?"Да":"Нет",pc(t.h4_pct),pc(t.h8_pct),serial(t.h4_exit),serial(t.h8_exit)]);
table("Ложные пробои",["Бумага","Масштаб","Сигнал","Сторона","5 / 3","Опора","Уровень","Максимум","Минимум","Закрытие","Порог","SL 1","Статус","Вход, МСК","Цена, ₽","Акций","Итог SL","Выход, МСК","Выход, ₽","Причина","Итог, ₽","Итог, %","Итог R","SL 4%","При 4%","Без переносов","Полная пара","Итог 4Ч","Итог 8Ч","Выход 4Ч","Выход 8Ч"],signals,
 [100,100,122,106,78,122,96,109,107,107,95,94,188,162,104,78,106,164,105,115,108,103,96,101,108,110,95,108,108,164,164],
 {2:date,5:date,6:px,7:px,8:px,9:px,10:px,11:px,13:stamp,14:px,16:px,17:stamp,18:px,20:money,21:pct,22:"0.000",23:px,24:pct,25:pct,27:pct,28:pct,29:stamp,30:stamp});
const tracks=meta.stops.concat(meta.intraday).map(q=>{const [s,f,day,sign]=q.id.split("/");return [s,tf(f),serial(day),side(Number(sign)),serial(q.pivot),serial(q.known),serial(q.active),q.level,q.frame==="h4"?"4Ч":q.frame==="h8"?"8Ч":tf(f)];});
table("Переносы",["Бумага","Масштаб","Сигнал","Сторона","Центр фрактала","Подтверждение, МСК","Активен с","Новый SL, ₽","Фракталы"],tracks,
 [105,112,135,112,172,181,172,122,102],{2:date,4:stamp,5:stamp,6:stamp,7:px});
const accounts=Object.entries(meta.accounts).map(([key,q])=>{
 const [p,f,s,m]=key.split("/");
 return [labels[m],periods[p],tariff[f],direction[s],q.n,q.nav,null,pc(q.dd),q.sl,q.monthly,q.fee,q.borrow,q.rights,q.interest,q.long_net,q.short_net,q.repeats,q.repeat_net,pc(q.free_pct)];
});
const ac=table("Счета",["Модель","Окно","Тариф","Стороны","Сделки","Капитал, ₽","Доходность","Просадка","По SL","За месяцы, ₽","Комиссии, ₽","Заём, ₽","Выплаты, ₽","На остаток, ₽","Покупки, ₽","Шорты, ₽","Повторы","Итог повторов, ₽","Доля денег"],accounts,
 [289,124,112,109,86,122,111,107,82,102,111,102,110,122,124,125,103,128,112],{5:money,6:pct,7:pct,9:money,10:money,11:money,12:money,13:money,14:money,15:money,17:money,18:pct},[0],29);
formulas(ac,"G",accounts,i=>"=F"+i+"/'Методика'!$B$2-1");
highlight(ac.getRange("G2:G"+(accounts.length+1)));
const bench=Object.entries(meta.bench).map(([key,q])=>{
 const [p,f,m]=key.split("/");
 return [meta.benchmarks[m],periods[p],tariff[f],q.nav,null,pc(q.dd),q.n,q.monthly,q.fee,q.rights];
});
const bn=table("Ориентиры",["Ориентир","Окно","Тариф","Капитал, ₽","Доходность","Просадка","Сделки","За месяцы, ₽","Комиссии, ₽","Права, ₽"],bench,
 [257,120,111,135,128,116,84,114,117,114],{3:money,4:pct,5:pct,7:money,8:money,9:money});
formulas(bn,"E",bench,i=>"=D"+i+"/'Методика'!$B$2-1");
const chosen=["control","own","core","five"];
const positions=chosen.flatMap(k=>meta.positions[k].map(t=>[labels[k],t.symbol,meta.owners[t.owner],side(t.side),serial(t.entry),t.price,t.qty,t.sl,t.last,t.risk,serial(t.exit),t.exit_price,t.reason,t.fee,t.borrow,t.rights,null,t.net,null,t.mfe]));
const checkPos=table("Сделки 2024–26",["Инвестор · обе стороны","Бумага","Стратегия","Сторона","Вход, МСК","Цена, ₽","Акций","SL 1","Итог SL","Риск, ₽","Выход, МСК","Выход, ₽","Причина","Комиссии, ₽","Заём, ₽","Выплаты, ₽","Расчёт, ₽","Модель, ₽","Сверка, ₽","Ход, ₽"],positions,
 [222,98,135,105,165,104,81,98,101,114,166,106,117,114,106,115,113,110,109,104],
 {4:stamp,5:px,7:px,8:px,9:money,10:stamp,11:px,13:money,14:money,15:money,16:money,17:money,18:money,19:px},[0],27);
formulas(checkPos,"Q",positions,i=>'=IF(D'+i+'="Покупка",1,-1)*(L'+i+'-F'+i+')*G'+i+'-N'+i+'-O'+i+'+P'+i);
formulas(checkPos,"S",positions,i=>"=Q"+i+"-R"+i);
const capital=meta.dates.C.map((day,i)=>[serial(day),...chosen.map(k=>meta.curves["C/investor/both/"+k][i]),
 ...["basket","imoex","mcftr","ruonia"].map(k=>meta.passive["C/investor/"+k][i])]);
table("Капитал 2024–26",["Дата","H7 контроль, ₽","Свой SL, ₽","H8, ₽","H8 с пробоями, ₽","Корзина, ₽","IMOEX, ₽","MCFTR, ₽","RUONIA, ₽"],capital,
 [128,137,136,136,151,136,136,136,136],{0:date,1:money,2:money,3:money,4:money,5:money,6:money,7:money,8:money});
book.recalculate();
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H8.xlsx");
await (await SpreadsheetFile.exportXlsx(book)).save(output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
for(const [i,v] of tables.entries()){
 const sh=saved.worksheets.getItemAt(i);
 if(sh.name!==v.name||sh.getCell(1,0).values[0][0]!==v.first||sh.getCell(v.n-1,0).values[0][0]!==v.last)throw Error(v.name);
}


const check=saved.worksheets.getItem("Общие входы");
const before=check.getRange("M2").values[0][0],orig=check.getRange("K2").values[0][0];
check.getRange("K2").values=[[orig+5]];
saved.recalculate();
if(Math.abs(check.getRange("M2").values[0][0]-before+5)>.0001)throw Error("Неверный пересчёт");
console.log("Verified",tables.length,accounts.length,positions.length);
