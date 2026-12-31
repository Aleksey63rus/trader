// Сборка книги H10 из проверенного по контрольной сумме локального выпуска.
import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [folder,outdir]=process.argv.slice(2);
const hash=(await fs.readFile(path.join(folder,"published"),"utf8")).trim();
if(!/^[0-9a-f]{64}$/.test(hash)) throw Error("Неизвестный выпуск H10");
async function read(file,proof){
  const bytes=await fs.readFile(path.join(folder,hash,file));
  if(createHash("sha256").update(bytes).digest("hex")!==proof)throw Error(file);
  return JSON.parse(bytes);
}
const meta=await read("report.json",hash);
if(meta.version!=="rotation-1"||meta.turns.length!==3198||meta.sizes["mix.csv"]!==384)throw Error("Другая версия");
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
const version={H7:"H7",H9:"H9"};
const windows={C:"2024–2026",all:"2017–2026",AB:"2017–2023",A:"2017–2020",B:"2021–2023","2022":"2022"};
const fees={investor:"Инвестор",trader:"Трейдер"};
const tariffs=Object.keys(fees);
const codes=code=>[...code].map(k=>meta.names[k]).join(" + ");
const get=(b,p,t,c="MKPS")=>meta.mix[[b,p,t,c].join("/")];
const pc=x=>x==null?null:x/100;
const core="MKPS",versions=["H9","H7"];
const notes=[
 ["Вывод","Основные кандидаты — «Канал» и «Средние». «Отбой вниз» помогает в 2024–26. Price Action проверяется отдельно как отбор локальных пробоев. Переворот остаётся экспериментальным."],
 ["База капитала, ₽",100000],
 ["Окна","Периоды перекрываются, доходности не надо складывать. Для каждого счёта условия заданы отдельно, открытие с нуля. Показаны проценты за срок до 25.12.2026."],
 ["Вклад","На листе «Роль стратегий» четыре вклада Шепли в доходность, усреднённые по 24 порядкам. Пустой счёт даёт ноль. Формулы ссылаются на все подмножества. Вклад измеряется в процентных пунктах."],
 ["Без участника","На листе «Изъятие» сравниваются счета при полном пересчёте очереди. Для локального пробоя сравниваются пять и четыре стратегии. У остальных сравниваются четыре и три."],
 ["Тарифы","Сценарии. Инвестор 0% на покупку и 0,3% на продажу. Трейдер по 0,06% и 299 ₽ за активный месяц. Заём условно 14% в год. Налоги и доход на остаток исключены."],
 ["Смена стороны","Сначала выход. Попытка обратного входа со следующей сессии после полного закрытия. Чистый результат обратной сделки до общей абонплаты. Варианты ±1% проверены дополнительно."],
 ["ZigZag","3% и три свечи с каждой стороны. Столбец «Центр» показывает дату экстремума, строка — когда он стал известен. Для входа используется только известная структура."],
 ["Ограничения","2022 включён. Отдельный пересчёт без AGRO и FIVE и восемь неполных окон в CSV. Выборка уже исследовалась. Исходные стратегии, реальные заявки и виртуальный журнал не изменены."],
 ["Ключ",hash]];
const mixes=Object.entries(meta.mix);
const lines=new Map(mixes.map(([key],i)=>[key,i+2]));
const roles=[],formulas=[];
for(const b of versions)for(const p of ["C","all","AB","A","B","2022"])for(const t of tariffs){
 const k=[b,p,t].join("/")+"/";
 const ref=c=>c?"'Составы'!H"+lines.get(k+c):"0";
 const row=[version[b],windows[p],fees[t],pc(get(b,p,t).pct),null,null,null,null,null];
 const contributions=[];
 for(const owner of core){
   const subsets=mixes.map(([id])=>id).filter(id=>id.startsWith(k)&&id.endsWith("F")===false&&id.slice(k.length).includes(owner));
   if(subsets.length!==8)throw Error("Неверный состав");
   const terms=subsets.map(id=>{
    const c=id.slice(k.length),prior=c.replace(owner,"");
    return "("+ref(c)+"-"+ref(prior)+")/"+[4,12,12,4][prior.length];
   });
   contributions.push("=100*("+terms.join("+")+")");
 }
 roles.push(row);formulas.push(contributions);
}
const intro=table("Роль стратегий",["Правила","Период","Тариф","Общий доход","Средние, п.п.","Канал, п.п.","Price Action, п.п.","Отбой вниз, п.п.","Сверка, п.п."],roles,
 [99,127,119,125,121,118,132,134,109],{3:pct,4:money,5:money,6:money,7:money,8:"0.0000"},[],27);
const method=table("Методика",["Показатель","Условия и пояснения"],notes,[177,759],{},[0,1],54);
method.getRange("B3").setNumberFormat(money);
const mix=mixes.map(([id,a])=>{
 const [b,p,t,c]=id.split("/");
 return [b,windows[p],fees[t],codes(c),c===meta.chosen[b]?"Да":"",a.n,a.nav,null,pc(a.dd),a.long_net,a.short_net,a.fee,a.monthly,a.borrow,a.rights];
});
const set=table("Составы",["Правила","Период","Тариф","Стратегии","Отобран до 2024","Сделки","Капитал, ₽","Доход","Просадка","Покупки, ₽","Шорты, ₽","Комиссии, ₽","Абонплата, ₽","Заём, ₽","Права, ₽"],mix,
 [86,120,107,317,102,79,115,101,99,113,112,110,115,100,110],
 {6:money,7:pct,8:pct,9:money,10:money,11:money,12:money,13:money,14:money},[3],32);
formula(set,"H",mix,i=>"=G"+i+"/'Методика'!$B$3-1");
intro.getRange("E2:H"+(roles.length+1)).formulas=formulas;
formula(intro,"I",roles,i=>"=SUM(E"+i+":H"+i+")-100*D"+i);
highlight(intro.getRange("E2:H"+(roles.length+1)));
const omissions=meta.delta.map(x=>[x.version,windows[x.period],fees[x.tariff],x.strategy,pc(x.with_pct),pc(x.without_pct),null,pc(x.with_dd),pc(x.without_dd),x.omit?"Да":"Нет"]);
const out=table("Изъятие",["Правила","Период","Тариф","Участник","Доход с ним","Доход без","Вклад, п.п.","Просадка с ним","Просадка без","Изъятие лучше"],omissions,
 [90,117,109,172,102,105,106,112,112,119],{4:pct,5:pct,6:money,7:pct,8:pct});
formula(out,"G",omissions,i=>"=100*(E"+i+"-F"+i+")");
highlight(out.getRange("G2:G"+(omissions.length+1)));
const scores=Object.entries(meta.scores).map(([id,r])=>{
 const [p,t,k]=id.split("/");
 return [meta.results[k],windows[p],fees[t],r.n,r.nav,null,pc(r.dd),r.turned,r.requested,r.flipped,r.flip_net,r.long_net,r.short_net,r.monthly,r.fee,r.borrow,r.rights];
});
const accounts=table("Сценарии",["Метод","Период","Тариф","Сделки","Капитал, ₽","Доход","Просадка","Смена тенденции","Заявок на разворот","Обратных сделок","Итог обратных, ₽","Покупки, ₽","Шорты, ₽","Абонплата, ₽","Комиссии, ₽","Заём, ₽","Права, ₽"],scores,
 [270,121,110,83,119,102,99,118,107,99,120,116,116,113,109,103,111],
 {4:money,5:pct,6:pct,10:money,11:money,12:money,13:money,14:money,15:money,16:money},[0],28);
formula(accounts,"F",scores,i=>"=E"+i+"/'Методика'!$B$3-1");
const flips=meta.turns.map(x=>{
 const [p,t,k]=x.account.split("/");
 return [x.symbol,meta.results[k],windows[p],fees[t],x.side===1?"Покупка":"Шорт",serial(x.exit),x.net,serial(x.signal),x.reason,serial(x.entry),x.price??null,x.sl??null,serial(x.end),x.reverse_px??null,x.reverse_net??null,x.id,x.reverse];
});
table("Развороты",["Акция","Метод","Период","Тариф","Закрыто","Выход","Итог, ₽","Сигнал","Действие","Обратный вход","Цена, ₽","Стоп, ₽","Закрытие","Выход, ₽","Итог обратной, ₽","Исходная сделка","Обратная сделка"],flips,
 [98,248,124,113,112,161,101,118,214,163,104,103,164,102,123,255,258],
 {5:stamp,6:money,7:date,9:stamp,10:px,11:px,12:stamp,13:px,14:money},[1,8],30);
const label=n=>n>0?"Рост":n<0?"Снижение":"Смешанная";
const ozon=meta.ozon.map(q=>[q.day.slice(0,4),serial(q.day),q.open,q.high,q.low,q.close,label(q.trend),label(q.highs),label(q.lows),serial(q.center),q.pivot,q.up.join(", "),q.down.join(", ")]);
table("OZON по дням",["Год","Дата","Открытие","Максимум","Минимум","Закрытие","Тренд","Вершины","Впадины","Центр","Точка известна","PA вверх","PA вниз"],ozon,
 [74,120,102,105,105,103,116,116,116,117,108,145,145],{1:date,2:money,3:money,4:money,5:money,9:date,10:money});
const ex=meta.examples[1].symmetric;
const trial=[[ex.entry,ex.price,ex.qty,ex.changes[0][1],ex.changes[1][1],ex.changes[2][1],ex.changes[3][1],serial(ex.exit),ex.exit_price,ex.fee,ex.rights,null,ex.net]];
const trialSheet=table("OZON 14 сентября",["14.09.26 ±1%","Покупка","Акций","SL 1","SL 2","SL 3","SL 4","Выход по сроку","Цена","Комиссии","Права","Итог, ₽","Модель, ₽"],trial,
 [114,105,84,92,92,92,92,170,100,100,91,101,104],
 {1:money,3:money,4:money,5:money,6:money,7:stamp,8:money,9:money,10:money,11:money,12:money});
trialSheet.getRange("L2").formulas=[["=(I2-B2)*C2-J2+K2"]];
const gap=meta.gaps.map(q=>[windows[q.period],q.lo,q.hi,({all:"Все",yes:"Есть PA",no:"Нет PA"})[q.pa],q.n,q.filled,pc(q.mean),pc(q.median)]);
table("Возврат",["Период","С дня","По день","Условие","Сигналы","Входы","Среднее","Медиана"],gap,
 [140,96,107,144,121,113,117,122],{6:pct,7:pct});
book.recalculate();
await fs.mkdir(outdir,{recursive:true});
const output=path.join(outdir,"Investor_H10.xlsx");
await (await SpreadsheetFile.exportXlsx(book)).save(output);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(output));
for(const [i,v] of tables.entries()){
 const sh=saved.worksheets.getItemAt(i);
 if(sh.name!==v.name||sh.getCell(1,0).values[0][0]!==v.first||sh.getCell(v.n-1,0).values[0][0]!==v.last)throw Error(v.name);
}


const check=saved.worksheets.getItem("OZON 14 сентября");
const before=check.getRange("L2").values[0][0],orig=check.getRange("J2").values[0][0];
check.getRange("J2").values=[[orig+5]];
saved.recalculate();
if(Math.abs(check.getRange("L2").values[0][0]-before+5)>.0001)throw Error("Неверный пересчёт");
console.log("Verified",tables.length,mixes.length,flips.length);
