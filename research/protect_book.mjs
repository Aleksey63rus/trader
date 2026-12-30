// Сборка проверочной книги H5 из проверенного по контрольной сумме локального выпуска.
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
if(meta.version!=="protect-1"||meta.labels.length!==18)throw Error("Другая версия");
const font="Helvetica Neue",book=Workbook.create({defaultFont:font});
const date="dd.mm.yyyy",stamp="dd.mm.yyyy hh:mm",money="#,##0.00",px="#,##0.00##",pct="0.00%";
const num=v=>v==null?null:+v;
const serial=t=>t?Date.parse(t.replace(" ","T")+"Z")/86400000+25569:null;
const dt=e=>serial(e.day+(e.time?" "+e.time:""));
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
  const t=sh.tables.add("A1:"+col(w)+n,true,"Protect"+(tables.length+1));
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
const comparison=[],same=[],samples=[],all=[],checks=[],retries=[],sber=[],fills=[],stops=[],targets=[];
const labels=Object.fromEntries(meta.labels);
const modes={minute:"7 · минуты",bridge:"7 · часы",wide:"Топ-30 · часы"};
const fees={investor:"Инвестор",trader:"Трейдер"};
const policies={average:"Средние 50 и 200",channel:"Пробой канала",pullback:"Срыв отскока",pa_turn:"PA и Фибоначчи"};
for(const [f,fee] of Object.entries(fees)){
  for(const [m,name] of meta.labels){
    const acc=(a,p="all",c="base")=>[a,p,f,m,"both",1,c].join("/");
    const returns=a=>[meta.results[acc(a)].net_pct/100,meta.results[acc(a)].drawdown_pct/100];
    comparison.push([name,fee,...returns("minute"),...returns("bridge"),...returns("wide"),
      meta.results[acc("wide","B")].net_pct/100,meta.results[acc("wide","all","matched")].net_pct/100,m]);
    const fix=meta.direct[f+"-"+m];
    if(fix)same.push([name,fee,fix.delta,fix.count,fix.better,fix.worse,fix.count-fix.better-fix.worse]);
    for(const [a,mode] of Object.entries(modes)){
      const t=meta.results[acc(a)],st=meta.stats[acc(a)];
      all.push([name,fee,mode,t.net_pct/100,t.drawdown_pct/100,t.final,t.completed,t.open_positions,t.profitable,
        ...["A","2022","B"].map(p=>meta.results[acc(a,p)].net_pct/100),labels[meta.references[m]],t.delta/100,t.change_dd/100,
        st.reached,st.fractals,st.revisions,st.target_exits,st.requests,st.returned,st.positive_retries,st.retry_net]);
      const file=[a,f,m].join("-")+".json";
      const {rows}=await read(file,meta.assets[file]);
      const lookup=new Map(rows.map(x=>[x.source,x]));
      for(const x of rows){
        for(const e of x.log.filter(e=>e.kind==="retry"&&e.candidate)){
          const child=lookup.get(e.candidate);
          retries.push([name,fee,mode,x.symbol,serial(x.end),num(e.edge),serial(e.pa),serial(e.fractal),serial(e.day),
             e.elapsed,!child?"Нет исполнения":child.end?"Закрыта":"Открыта",serial(child?.start),serial(child?.end),e.result,x.source,e.candidate]);
        }
        if(x.symbol!=="SBER"||a!=="minute")continue;
        const id=(f==="investor"?"И":"Т")+"-"+m+"-"+x.source.split("/")[1];
        const side=x.side>0?"Лонг":"Шорт",why=x.reason==="Защита"?"Стоп-лосс":x.reason;
        const first=x.fills[0],last=x.fills.at(-1);
        if(f==="investor"&&x.source==="SBER/2017-07-10"&&x.quantity===120&&x.entry===155.95){
          samples.push([name,serial(x.start),x.entry,x.quantity,serial(x.end),x.exit,why,x.net,x.best,x.mfe,x.move,x.capture/100,id]);
        }
        sber.push([id,name,fee,side,serial(x.start),x.entry,serial(x.end),x.exit,x.quantity,x.net,null,null,
          x.fees,x.borrow,x.rights,num(first.stop),num(last.stop),why,x.best,x.mfe,x.move,x.capture==null?null:x.capture/100,
          serial(x.touch),policies[x.model],x.parent]);
        fills.push(...x.fills.map(q=>[id,dt(q),q.reason,q.quantity,num(q.price),num(q.stop),num(q.fee),name,fee]));
        let k=1;
        stops.push([id,k,serial(x.start),num(first.stop),"Вход",null,null,null,null,null]);
        for(const e of x.log){
          if(e.kind==="move")stops.push([id,++k,dt(e),num(e.stop),e.frame?"Пара 8Ч":m.startsWith("give")||["combo","union"].includes(m)?"Защита прибыли":"К входу",
            num(e.best),serial(e.center),serial(e.known),num(e.level),num(e.previous)]);
          if(e.kind==="plan"||e.kind==="target")targets.push([id,dt(e),e.kind==="target"?"Касание":e.time?"При входе":"После дня",
             num(e.price??e.levels?.[0]?.[0]),serial(e.asof),num(e.atr),e.multiple??null,num(e.cap),num(e.close),num(e.risk),e.skip||null]);
        }
      }
    }
  }
}
for(const [a,mode] of Object.entries(modes))for(const [m,g] of Object.entries(meta.gates[a])){
  checks.push([labels[m],mode,labels[meta.references[m]],g.gain,g.risk,g.interval,g.stress,g.total,g.passed?"Пройден":"Не пройден"]);
}
const percentages=indices=>Object.fromEntries(indices.map(i=>[i,pct]));
const sum=table("Сравнение",["Правило","Расходы","7 мин · итог","7 мин · просадка","7 час · итог","7 час · просадка","30 час · итог","30 час · просадка","30 с 2022","30 с проверкой выплат","Ключ"],
 comparison,[294,106,98,102,98,102,102,112,100,131,104],percentages([2,3,4,5,6,7,8,9]),[0],31);
for(const c of ["C","E","G","I","J"])highlight(sum.getRange(c+"2:"+c+"37"));
table("Один вход SBER",["Правило","Вход","Open, ₽","Акций","Выход","Close, ₽","Причина","Итог, ₽","Макс. цена, ₽","Макс. ход, ₽","Взято, ₽","Доля хода","Код позиции"],
 samples,[285,153,93,75,152,98,119,103,102,100,91,98,211],{1:stamp,2:px,4:stamp,5:px,7:money,8:px,9:px,10:px,11:pct},[0],32);
table("Портфели",["Правило","Расходы","Выборка","Итог","Просадка","Капитал, ₽","Закрыто","Открыто","Выиграно","До 2022","2022 год","С 2022","Ориентир","Разница доходности","Разница просадки","Активации H5","Переносы 8Ч","Новые TP","По TP","Сигналов повтора","Повторы закрыты","Из них в плюсе","Повторы, ₽"],
 all,[290,108,130,110,104,112,85,85,94,96,96,96,289,126,120,99,98,92,85,107,104,90,112],{...percentages([3,4,9,10,11,13,14]),5:money,22:money},[0,12],32);
table("Устойчивость",["Метод","Выборка","Ориентир","Прирост из 4","Риск из 4","Интервал из 4","Стресс пройден","Стресс всего","Критерий"],
 checks,[291,129,293,99,94,100,97,99,122],{},[0,2],32);
table("Одинаковые входы",["Метод","Расходы","Разница, ₽","Всего","Лучше","Хуже","Без изменения"],same,[296,112,125,94,86,86,132],{2:money},[0],32);
const sh=table("Сделки SBER",["Код позиции","Правило","Расходы","Сторона","Дата входа","Open, ₽","Дата выхода","Close, ₽","Акций","Итог, ₽","Расчёт, ₽","Разница, ₽","Комиссии, ₽","Заём, ₽","Выплаты, ₽","SL1, ₽","SL итог, ₽","Причина","Лучшая цена, ₽","Ход, ₽","Взято, ₽","Доля хода","Касание SL","Вход по правилу","Предыдущая сделка"],
 sber,[196,293,105,88,156,100,156,100,82,112,112,104,108,96,97,97,100,130,114,95,99,96,154,153,178],
 {4:stamp,5:px,6:stamp,7:px,9:money,10:money,11:money,12:money,13:money,14:money,15:px,16:px,18:px,19:px,20:px,21:pct,22:stamp},[1],32);
const n=sber.length+1;
sh.getRange("K2:L"+n).formulas=sber.map((_,i)=>{
  const r=i+2;
  return ['=ROUND((H'+r+'-F'+r+')*I'+r+'*IF(D'+r+'="Лонг",1,-1)-M'+r+'-N'+r+'+O'+r+',2)','=ROUND(K'+r+'-J'+r+',2)'];
});
highlight(sh.getRange("J2:J"+n));
table("Исполнения",["Код позиции","Время, МСК","Причина","Акций","Цена, ₽","Стоп, ₽","Комиссия, ₽","Правило","Расходы"],fills,
 [194,160,134,87,102,104,127,300,106],{1:stamp,4:px,5:px,6:money},[7],31);
table("Переносы SL",["Код позиции","Номер SL","Время, МСК","Цена, ₽","Основание","Край, ₽","Центр 8Ч","Известен","Уровень, ₽","Предыдущий, ₽"],stops,
 [202,85,156,99,147,98,154,154,97,134],{2:stamp,3:px,5:px,6:stamp,7:stamp,8:px,9:px});
table("Цели TP",["Код позиции","Дата, МСК","Событие","Цель, ₽","День расчёта","ATR","Множитель","Преграда, ₽","Закрытие, ₽","Риск, ₽","Пояснение"],targets,
 [202,159,130,99,115,92,100,111,110,102,183],{1:stamp,3:px,4:date,5:px,7:px,8:px,9:px});
table("Повторные покупки",["Правило","Расходы","Выборка","Акция","Первый выход","Граница, ₽","PA","Фрактал","Сигнал","Сессий","Статус","Вход","Выход","Итог, ₽","Источник","Повтор"],retries,
 [284,107,128,89,158,99,112,156,114,79,146,158,158,113,166,166],{4:stamp,5:px,6:date,7:stamp,8:date,11:stamp,12:stamp,13:money},[0],32);
table("Пояснения",["Раздел","Как читать данные"],[
 ["Счета","01.02.2017–26.12.2026. Накопленный итог до налогов. В начале каждого периода 100 000 ₽. Просадка по закрытиям дня. Результаты разных счетов нельзя суммировать."],
 ["Сравнение","7 мин означает семь акций с минутным исполнением, 7 час — те же тикеры с часовым исполнением H3, 30 час — 119 исторических составов топ-30. Вход по сигналам 1Д. Котировки из локальных архивов М5 и H3."],
 ["Расходы","Инвестор — 0,30% при продаже. Трейдер — 0,06% за сторону и 299 ₽ за месяц с исполнениями. Месячная плата относится к счёту. Заём условный, 14% годовых. Общий лимит шортов 1×."],
 ["Выплаты","Последняя колонка перед ключом в сравнении использует выплаты М5, данные эмитента и совпавшие источники. В H5 устранено расхождение написания М5 в этом сценарии H3."],
 ["Устойчивость","По два тарифа до и с 2022 года дают четыре проверки. Требуются прирост, отсутствие увеличения просадки и положительная нижняя граница интервала. Стресс означает исключение каждой из семи акций либо проверку выплат на тридцатке."],
 ["Защита","R равен расстоянию до первого стопа. После 1R → пара 8Ч означает перенос к входу, затем защиту по двум нижним или верхним фракталам. Отдача 30% сохраняет 70% лучшего хода до затрат и возможного разрыва цены."],
 ["Один вход","Примеры одной покупки SBER по 155,95 ₽, 120 акций. Доля хода учитывает только время до своего выхода. Неизменные исходные входы дневного контроля для всех семи акций отдельно на листе «Одинаковые входы»."],
 ["Проверка SBER","Сделки SBER и их исполнения, SL и TP относятся к семи акциям с минутным исполнением. В столбце L ожидается ноль. Меняйте комиссию в копии книги. Отрицательная доля хода допускается при убытке."],
 ["Время","Если цель меняется после дня, время 00:00 обозначает дату расчёта. Новый TP действует со следующей основной сессии. Касание уровня и исполнение разделены. На листе повторов собраны сигналы трёх выборок."],
 ["Источник","Историческое исследование Investor H5, docs/PROTECT_2026-12-30.md. Рабочий сканер не менялся. Архивные результаты не гарантируют доходности."]
],[195,824],{},[0,1],57);
book.recalculate();
function check(sheet){
  if(sheet.getRange("L2:L"+n).values.some(x=>x[0]!==0))throw Error("Расхождение с журналом");
}
check(sh);
console.log((await book.inspect({kind:"table",range:"'Сделки SBER'!J1:L3",include:"values,formulas",tableMaxRows:3,tableMaxCols:3,maxChars:360})).ndjson);
console.log((await book.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME[?]|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:3},maxChars:215})).ndjson);
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H5.xlsx");
await (await SpreadsheetFile.exportXlsx(book)).save(output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
for(const [i,v] of tables.entries()){
  const sheet=saved.worksheets.getItemAt(i);
  if(sheet.name!==v.name||sheet.getCell(1,0).values[0][0]!==v.first||sheet.getCell(v.n-1,0).values[0][0]!==v.last)throw Error(v.name);
}
const checkSheet=saved.worksheets.getItem("Сделки SBER");
check(checkSheet);
const before=checkSheet.getRange("M2").values[0][0];
checkSheet.getRange("M2").values=[[before+5]];
saved.recalculate();
if(checkSheet.getRange("L2").values[0][0]!==-5)throw Error("Формула не реагирует");
console.log("Verified",tables.length,sber.length);
