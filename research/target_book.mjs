// Сборка проверочной книги H4 из подписанного контрольной суммой локального выпуска.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder,outdir]=process.argv.slice(2);
const hash=(await fs.readFile(path.join(folder,"published"),"utf8")).trim();
if(!/^[0-9a-f]{64}$/.test(hash)) throw Error("Неизвестный выпуск H4");
async function read(file,proof){
  const bytes=await fs.readFile(path.join(folder,hash,file));
  if(createHash("sha256").update(bytes).digest("hex")!==proof)throw Error(file);
  return JSON.parse(bytes);
}
const meta=await read("report.json",hash);
if(meta.version!=="target-1"||meta.labels.length!==16)throw Error("Другая версия");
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
  const t=sh.tables.add("A1:"+col(w)+n,true,"Target"+(tables.length+1));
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
const summary=[],same=[],sber=[],fills=[],stops=[],post=[],retry=[],detail=[];
for(const fee of ["investor","trader"]){
  const title=fee==="investor"?"Инвестор":"Трейдер";
  for(const [m,name] of meta.labels){
    const key=p=>[p,fee,m,"both",1,"base"].join("/");
    const t=meta.results[key("all")],s=meta.stats[key("all")],f=meta.direct[fee+"-"+m];
    summary.push([name,title,t.net_pct/100,t.drawdown_pct/100,t.final,s.n,s.stops,s.capture/100,
      ...["A","2022","B"].map(p=>meta.results[key(p)].net_pct/100),s.targets.partial,s.targets.returns,m]);
    if(f)same.push([name,title,f.delta,f.count,f.up,f.down,f.count-f.up-f.down]);
    const file=fee+"-"+m+".json",rows=await read(file,meta.assets[file]);
    const lookup=new Map(rows.map(x=>[x.source,x]));
    for(const x of rows){
      for(const e of x.log.filter(e=>e.kind==="retry"&&e.candidate)){
        const child=lookup.get(e.candidate);
        retry.push([name,title,x.symbol,serial(x.end),num(e.edge),serial(e.day),e.elapsed,e.outcome,
           serial(child?.start),serial(child?.end),child?.net??null,x.source,e.candidate]);
      }
      if(x.symbol!=="SBER")continue;
      const id=(fee==="investor"?"И":"Т")+"-"+m+"-"+x.source.split("/")[1];
      const plan=x.log.filter(e=>e.kind==="plan").at(-1);
      const parts=x.fills.filter(f=>f.reason==="Часть").reduce((n,f)=>n+f.quantity,0);
      const side=x.side>0?"Лонг":"Шорт",why=x.reason==="Защита"?"Стоп-лосс":x.reason;
      const first=x.fills[0],last=x.fills.at(-1);
      sber.push([id,name,title,side,serial(x.start),x.entry,serial(x.end),x.exit,x.quantity,x.net,
        null,null,x.fees,x.borrow,x.rights,num(first.stop),num(last.stop),num(plan?.levels[0]?.[0]),num(plan?.levels[1]?.[0]),
        parts,why,x.best,x.move,x.mfe,x.capture==null?null:x.capture/100,serial(x.touch),plan?.skip||null,x.parent]);
      fills.push(...x.fills.map(f=>[id,dt(f),f.reason,f.quantity,num(f.price),num(f.stop),num(f.fee),name,title]));
      let k=1;
      stops.push([id,k,serial(x.start),num(first.stop),"Вход",null,null,null,null]);
      for(const e of x.log){
        if(e.kind==="move")stops.push([id,++k,dt(e),num(e.stop),e.frame?(e.frame===24?"1Д":e.frame+"Ч"):"После 1R",
              serial(e.center),serial(e.known),num(e.level),num(e.previous)]);
      }
      for(const e of x.after)post.push([id,serial(x.end),num(last.price),e.n,serial(e.day),e.close??null,
       e.state==="ok"?e.pct/100:null,e.state==="ok"?e.favorable/100:null,e.state==="ok"?e.adverse/100:null,
       e.state==="ok"?(e.new_peak?"Да":"Нет"):"Нет окна",e.action?"Да":"—",side]);
      if(m==="pieces"&&fee==="investor"&&x.source==="SBER/2019-01-09"){
        const events=[...x.fills,...x.log.filter(e=>["target","move"].includes(e.kind)),
          {kind:"touch",day:x.touch.slice(0,10),time:x.touch.slice(11),stop:last.stop}];
        for(const e of events.sort((a,b)=>dt(a)-dt(b))){
          const label=e.kind==="move"?"Перенос SL":e.kind==="touch"?"Касание SL":e.kind==="target"?"Касание TP"+e.number:e.reason;
          detail.push([label,dt(e),num(e.price??e.stop),e.quantity??null,num(e.fee),num(e.stop),serial(e.center),serial(e.known)]);
        }
      }
    }
  }
}
const sum=table("Сравнение",["Правило на семи акциях","Расходы","Доходность","Просадка","Капитал, ₽","Сделок","По SL","Доля хода","До 2022","Только 2022","С 2022","Частичных","Повторов","Ключ"],
 summary,[305,120,113,108,130,85,75,98,105,106,103,102,95,133],{2:pct,3:pct,4:money,7:pct,8:pct,9:pct,10:pct},[0],30);
highlight(sum.getRange("C2:C33"));
table("Пример SBER",["Событие","Время, МСК","Цена, ₽","Акций","Комиссия, ₽","SL, ₽","Центр фрактала","Подтверждён"],
 detail,[175,174,116,92,116,114,173,173],{1:stamp,2:px,4:money,5:px,6:stamp,7:stamp});
const sh=table("Сделки SBER",["Код позиции","Правило","Расходы","Сторона","Дата входа","Open, ₽","Дата выхода","Close, ₽","Акций","Итог, ₽","Проверка, ₽","Разница, ₽","Комиссии, ₽","Заём, ₽","Выплаты, ₽","SL1","Последний SL","TP1","TP2","Частично, шт.","Выход","Лучшая цена","Взято, ₽","Ход по частям, ₽","Доля хода","Касание SL","Почему нет цели","После стопа"],
 sber,[194,292,101,90,156,105,156,105,80,115,110,108,110,110,110,96,102,98,98,114,128,107,98,115,97,161,225,175],
 {4:stamp,5:px,6:stamp,7:px,9:money,10:money,11:money,12:money,13:money,14:money,15:px,16:px,17:px,18:px,21:px,22:px,23:px,24:pct,25:stamp},[1,26],32);
const n=sber.length+1;
sh.getRange("K2:L"+n).formulas=sber.map((_,i)=>{
  const r=i+2;
  return ['=ROUND((H'+r+'-F'+r+')*I'+r+'*IF(D'+r+'="Лонг",1,-1)-M'+r+'-N'+r+'+O'+r+',2)','=ROUND(K'+r+'-J'+r+',2)'];
});
highlight(sh.getRange("J2:J"+n));
table("Исполнения",["Код позиции","Время, МСК","Причина","Акций","Цена, ₽","Стоп, ₽","Комиссия, ₽","Правило","Расходы"],fills,
 [194,160,134,87,102,104,127,300,106],{1:stamp,4:px,5:px,6:money},[7],31);
table("Переносы SL",["Код позиции","Номер SL","Время, МСК","Цена, ₽","Основание","Центр","Подтверждён","Уровень, ₽","Предыдущий, ₽"],
 stops,[194,94,165,102,114,165,165,109,125],{2:stamp,3:px,5:stamp,6:stamp,7:px,8:px});
table("После стопа",["Код позиции","Выход","Цена выхода","Сессий","Дата","Закрытие","Изменение","В нашу пользу","Против нас","Новый экстремум","Выплаты","Сторона"],
 post,[194,154,112,85,110,116,105,111,106,118,98,90],{1:stamp,2:px,4:date,5:px,6:pct,7:pct,8:pct});
table("Повторные покупки",["Правило","Расходы","Акция","Первый выход","Граница","Повторный сигнал","Сессий","Статус","Вход","Выход","Результат, ₽","Родитель","Сигнал"],
 retry,[290,114,87,155,100,127,84,220,153,153,122,164,164],{3:stamp,4:px,5:date,8:stamp,9:stamp,10:money},[0,7],34);
table("Одинаковые входы",["Правило","Расходы","Разница, ₽","Сделок","Лучше","Хуже","Без изменения"],
 same,[305,110,145,98,100,100,135],{2:money},[0],30);
table("Пояснения",["Тема","Как проверить результат"],[
 ["Период","Семь акций Мосбиржи с 01.02.2017 по 26.12.2026. Для каждого периода старт 100 000 ₽. Итог накопленный до налога. Календарь и первичные расчёты Investor H4."],
 ["Проверка примера","На листе «Пример SBER» показана покупка 100 акций 10.01.2019 с двумя частичными выходами и стопом 8Ч. Код И-pieces-2019-01-09. Итог после комиссий 999,93 ₽."],
 ["Связь таблиц","Код позиции связывает строки SBER с исполнениями, переносами SL и наблюдениями после стопа. Буква И означает модель «Инвестор», Т означает «Трейдер». Результаты разных правил нельзя складывать."],
 ["Сумма","Open и Close взвешены по количеству акций. Из результата по цене вычтены комиссия и заём, добавлены выплаты с учётом направления. Для проверки колонки J смотрите разницу в L. Ожидается ноль."],
 ["Ход","Лучшая цена относится ко всей позиции. Взвешенный ход учитывает фактическое время владения каждой частью. В колонках «Взято» и «Ход по частям» приведены рубли на акцию."],
 ["Защита и цели","Стоп SL ограничивает риск. TP обозначает цель. R равен расстоянию от входа до первоначального стопа. Цена исполнения после касания может отличаться от уровня. Срабатывание стопа бывает прибыльным."],
 ["После выхода","Движение отсчитывается со следующей основной сессии от цены последней части. Для шорта снижение благоприятно. Будущие котировки показаны только для проверки. Влияние дивидендов на движение цены не устранялось."],
 ["Повторные покупки","Лист охватывает семь бумаг. Повтор возможен только для покупок по средним или каналу после пробоя максимума дня выхода в следующие пять основных сессий. Повторять такую попытку дважды нельзя."],
 ["Одинаковые входы","Сохранены входы и размеры позиций дневного контроля. Показана разница в рублях без реинвестирования и перераспределения месячной платы. В портфельном расчёте меняются и следующие сделки."],
 ["Расходы","Модель «Инвестор» учитывает 0,30% при продаже. Модель «Трейдер» учитывает 0,06% с каждой стороны и 299 ₽ за месяцы с исполнением. Месячная плата относится к счёту. Заём условный, 14% годовых. Параметры не подтверждают личный тариф."],
 ["Источник","Локальный архив выпуска Investor H4. Сведения для воспроизведения в docs/TARGET_2026-12-30.md. Торгового допуска нет."]
],[224,810],{},[0,1],57);
book.recalculate();
function check(sheet){
  if(sheet.getRange("L2:L"+n).values.some(x=>x[0]!==0))throw Error("Расхождение с журналом");
}
check(sh);
console.log((await book.inspect({kind:"table",range:"'Сделки SBER'!J1:L3",include:"values,formulas",tableMaxRows:3,tableMaxCols:3,maxChars:360})).ndjson);
console.log((await book.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME[?]|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:3},maxChars:215})).ndjson);
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H4.xlsx");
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
