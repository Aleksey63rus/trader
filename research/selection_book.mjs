// Сборка книги H7 из проверенного по контрольной сумме локального выпуска.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder,outdir]=process.argv.slice(2);
const hash=(await fs.readFile(path.join(folder,"published"),"utf8")).trim();
if(!/^[0-9a-f]{64}$/.test(hash)) throw Error("Неизвестный выпуск H7");
async function read(file,proof){
  const bytes=await fs.readFile(path.join(folder,hash,file));
  if(createHash("sha256").update(bytes).digest("hex")!==proof)throw Error(file);
  return JSON.parse(bytes);
}
const meta=await read("report.json",hash);
if(meta.version!=="selection-1"||meta.picks.length!==730)throw Error("Другая версия");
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

const dec="0.000", side=s=>s===1?"Long":"Short";
const periods={all:"2017–2026",A:"2017–2020",B:"2021–2023",C:"2024–2026","2022":"2022"};
const dir={both:"Обе",long:"Long",short:"Short"};
const plan=m=>meta.results[m].extra?"Дополнительно":"Основной план";
const acc=(m,p="C")=>meta.accounts[p+"/investor/both/"+m];
const names=["total","regime","qualityIndex","even",...Object.keys(meta.labels).filter(m=>!["total","regime","qualityIndex","even"].includes(m))];
const sheets=names.map(m=>{
 const c=acc(m),a=acc(m,"all"),x=meta.results[m];
 return [meta.labels[m],plan(m),x.slots,x.weight/100,x.sector,c.n,c.nav,null,c.dd/100,c.buyers,c.sellers,
    a.pct/100,a.dd/100,acc(m,"2022").pct/100];
});
const overview=table("Итоги H7",["Правило · Инвестор · обе стороны","Проверка","Мест","На вход","Лимит отрасли, шт.",
 "Сделок 2024–26","Итог 2024–26, ₽","Доход 2024–26","Просадка 2024–26","Long, ₽","Short, ₽","Доход 2017–26","Просадка 2017–26","Доход 2022"],
 sheets,[276,148,70,98,110,98,127,111,111,129,129,111,111,111],
 {3:pct,6:money,7:pct,8:pct,9:money,10:money,11:pct,12:pct,13:pct},[0],32);
function formulas(sh,letter,rows,f){
  sh.getRange(letter+"2:"+letter+(rows.length+1)).formulas=rows.map((_,j)=>[f(j+2)]);
}
formulas(overview,"H",sheets,i=>"=G"+i+"/100000-1");
highlight(overview.getRange("H2:H41"));
const notes=[
 ["Сравнение","Каждое окно начинается заново со 100 000 ₽. Показана суммарная доходность. Отдельный 2022 год входит в 2021–2023."],
 ["Главный вывод","Сборка H7 прошла 2 из 20 проверок. Рабочие правила без изменений. Сочетание баллов с IMOEX изучено после просмотра результатов."],
 ["Счета","Все 480 счетов. Обе стороны делят один бюджет. Отдельные Long и Short имеют собственный капитал. Не складывать проценты."],
 ["Очередь","730 предложений за 2024–2026. В 10 часов резервируется место. Отказ в 11 часов оставляет его пустым. Здесь и на листе «Сделки» показан дополнительный вариант с баллами и IMOEX."],
 ["Сделки","Чистый результат сверяйте с движением цены за вычетом комиссии и займа с учётом прав. Начальный стоп 4% от цены сделки. Досрочный выход по индексу возможен до стопа."],
 ["Конкуренция","61 день с выбором на фиксированных местах H6. Закрытые исходы нужны только для оценки. R равен начальному ценовому риску."],
 ["Откаты","Все 454 первых предупреждения на входах H6. Входы совпадают. Положительная разница в R означает выгоду от ожидания."],
 ["Режимы","Средний итог в R на общих входах H6. Малые группы ненадёжны. Стресс имеет приоритет перед направлением."],
 ["Устойчивость","Каждая строка исключает одну бумагу из обеих очередей. Приоритет по баллам сопоставлен с алфавитом. Оба варианта выходят по IMOEX."],
 ["Затраты","Учебные тарифы, заём 14% годовых, права до налогов. Доступность займа и индивидуальные условия БКС не подтверждены."],
 ["Версия",hash]
];
table("Как читать",["Раздел","Условия проверки"],notes,[188,760],{},[1],46);
const all=Object.entries(meta.accounts).map(([k,q])=>{
 const [p,t,s,m]=k.split("/");
 return [meta.labels[m],periods[p],t==="investor"?"Инвестор":"Трейдер",dir[s],q.candidates,q.sent,q.n,q.nav,null,
  q.dd/100,q.used/100,q.peak_sector/100,q.fee,q.monthly,q.borrow,q.rights,plan(m)];
});
const bank=table("Счета",["Правило","Период","Тариф","Стороны","Сигналы","Заявки","Входы","Капитал, ₽","Доход","Просадка","В работе в среднем","Пик отрасли","Комиссии, ₽","Тариф, ₽","Заём, ₽","Права, ₽","Проверка"],
 all,[270,119,114,92,89,84,81,126,107,102,113,106,110,110,117,118,152],
 {7:money,8:pct,9:pct,10:pct,11:pct,12:money,13:money,14:money,15:money},[0],32);
formulas(bank,"I",all,i=>"=H"+i+"/100000-1");
const picks=new Map(meta.picks.map(q=>[q.id,q]));
const orders=meta.focus.orders.map(d=>{
 const q=picks.get(d.id);
 return [q.id,serial(d.day),d.rank,meta.owners[q.owner],side(q.side),meta.regimes[q.state],q.rs,q.trend,q.market,q.impulse,
  q.gaps,null,d.opening,d.requested,d.qty,d.action];
});
const queue=table("Очередь",["Сигнал","Сессия","Место","Стратегия","Сторона","Рынок","Сила","Структура","Рынок, баллы","Импульс","Разрывы","Сумма","Цена 10Ч","Заказано","Получено","Решение"],
 orders,[192,116,77,120,85,112,83,100,96,99,90,91,110,95,97,187],
 {1:date,6:dec,7:dec,8:dec,9:dec,10:dec,11:dec,12:px});
formulas(queue,"L",orders,i=>"=SUM(G"+i+":K"+i+")");
const trades=meta.focus.trades.map(t=>[t.id,side(t.side),serial(t.entry),t.price,t.qty,t.sl,serial(t.exit),t.end,t.reason,t.fee,
 t.borrow,t.rights,null,t.net,null,t.r,meta.owners[t.owner]]);
const closed=table("Сделки",["Сигнал","Сторона","Вход 11Ч","Цена входа","Кол-во","Стоп","Выход МСК","Цена выхода","Основание","Комиссия, ₽","Заём, ₽","Права, ₽","Расчёт, ₽","Модель, ₽","Ошибка, ₽","Итог R","Стратегия"],
 trades,[192,85,116,117,98,109,164,112,115,101,97,92,124,122,95,92,115],
 {2:date,3:px,5:px,6:stamp,7:px,9:money,10:money,11:money,12:money,13:money,14:money,15:dec});
formulas(closed,"M",trades,i=>'=IF(B'+i+'="Long",1,-1)*(H'+i+'-D'+i+')*E'+i+'-J'+i+'-K'+i+'+L'+i);
formulas(closed,"O",trades,i=>"=M"+i+"-N"+i);
highlight(closed.getRange("N2:N"+(trades.length+1)));
const contests=meta.competition.C;
const choices=contests.days.flatMap((q,i)=>Object.entries(q.chosen).map(([m,ids])=>[
 serial(q.day),meta.ranks[m],q.slots,q.ids.length,q.held.join(", ")||"—",ids.map(id=>picks.get(id).symbol).join(", "),
 contests.values[i][m],contests.values[i].alpha,null]));
const vs=table("Конкуренция",["Сессия","Приоритет","Мест","Кандидатов","Заняты","Выбраны","Среднее R","Контроль R","Разница R"],choices,
 [125,179,82,110,184,221,110,111,110],{0:date,6:dec,7:dec,8:dec});
formulas(vs,"I",choices,i=>"=G"+i+"-H"+i);
const warnings=meta.alerts.map(q=>[q.id,side(q.side),q.px,serial(q.alert),q.peak,q.close,q.action,serial(q.fast_exit),
 q.fast_px,serial(q.wait_exit),q.wait_px,q.fast,q.wait,null,q.new_peak?"Да":"Нет",q.rub]);
const pullback=table("Откаты",["Сигнал","Сторона","Вход","Откат","Экстремум","Закрытие","Первое решение","Сразу · выход","Сразу · цена","Позже · выход","Позже · цена","Сразу R","Ждать R","Разница R","Новый экстремум","Эффект, ₽"],
 warnings,[192,88,103,123,119,101,125,162,109,162,105,98,91,101,109,118],
 {2:px,3:date,4:px,5:px,7:stamp,8:px,9:stamp,10:px,11:dec,12:dec,13:dec,15:money});
formulas(pullback,"N",warnings,i=>"=M"+i+"-L"+i);
highlight(pullback.getRange("N2:N"+(warnings.length+1)));
table("Режимы",["Период","Рынок","Стратегия","Сторона","Входы","Перенос 1R","IMOEX, R","Раздельно, R"],
 meta.states.map(q=>[periods[q.period],meta.regimes[q.state],meta.owners[q.owner],side(q.side),q.n,q.even,q.regime,q.sides]),
 [130,134,160,110,95,120,118,122],{5:dec,6:dec,7:dec});
const capital=meta.dates.C.map((d,i)=>[serial(d),...names.slice(0,4).map(m=>meta.curves["C/investor/both/"+m][i])]);
table("Капитал",["Сессия","Сборка H7, ₽","IMOEX, ₽","Баллы и IMOEX, ₽","Перенос 1R, ₽"],capital,
 [128,162,158,180,165],{0:date,1:money,2:money,3:money,4:money});
const raw=await fs.readFile(path.join(folder,hash,"removed.csv"));
if(createHash("sha256").update(raw).digest("hex")!==meta.files["removed.csv"])throw Error("Таблица устойчивости");
const [head,...rows]=raw.toString("utf8").trim().split(/\r?\n/).map(row=>row.split(","));
const drops=rows.map(row=>{const q=Object.fromEntries(head.map((k,i)=>[k,row[i]]));return [
 periods[q.period],q.removed,Number(q.quality)/100,Number(q.control)/100,null,Number(q.quality_dd)/100,Number(q.control_dd)/100];});
const stable=table("Устойчивость",["Период","Без тикера","Баллы","Контроль","Разница","Просадка баллов","Просадка контроля"],drops,
 [135,138,120,120,120,150,148],{2:pct,3:pct,4:pct,5:pct,6:pct});
formulas(stable,"E",drops,i=>"=C"+i+"-D"+i);
book.recalculate();
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H7.xlsx");
await (await SpreadsheetFile.exportXlsx(book)).save(output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
for(const [i,v] of tables.entries()){
 const sh=saved.worksheets.getItemAt(i);
 if(sh.name!==v.name||sh.getCell(1,0).values[0][0]!==v.first||sh.getCell(v.n-1,0).values[0][0]!==v.last)throw Error(v.name);
}

const check=saved.worksheets.getItem("Сделки");
const before=check.getRange("M2").values[0][0],orig=check.getRange("J2").values[0][0];
check.getRange("J2").values=[[orig+5]];
saved.recalculate();
if(Math.abs(check.getRange("M2").values[0][0]-before+5)>.0001)throw Error("Неверное изменение комиссии");
console.log("Verified",tables.length,orders.length,trades.length);
