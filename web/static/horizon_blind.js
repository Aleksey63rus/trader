(() => {
  "use strict";
  const $=s=>document.getElementById(s),buttons=[...document.querySelectorAll("[data-choice]")];
  const choice=v=>v===1?"покупка":v===-1?"шорт":"пропуск";
  const fmt=v=>v.toLocaleString("ru-RU",{maximumFractionDigits:2,minimumFractionDigits:2});
  const pct=v=>v===null?"—":(v>0?"+":"")+fmt(v)+"%";
  const ru=d=>d.split("-").reverse().join(".");
  const metric=(title,value)=>"<span>"+title+"<b>"+value+"</b></span>";
  let state=null,reveal=false;
  function draw(){
    if(!state)return;
    const card=reveal?state.last:state.current;
    if(!card)return;
    const bars=card.history.concat(reveal?card.future:[]),svg=$("candles");
    const w=Math.max(262,svg.clientWidth),h=svg.clientHeight,left=w<500?44:61;
    const upper=Math.max(...bars.map(v=>v[1])),lower=Math.min(...bars.map(v=>v[2]));
    const range=(upper-lower)||1,step=(w-left-5)/bars.length,bw=Math.max(step*.62,1.6);
    const x=i=>left+(i+.5)*step,y=v=>13+(upper-v)/range*(h*.71);
    const topVolume=Math.max(...bars.map(v=>v[4]),1);
    let html="";
    if(reveal)html+='<rect x="'+(left+60*step)+'" y="0" width="'+(5*step)+'" height="'+h+'" fill="#fff4db"/>';
    for(let j=0;j<=4;j++){
      const v=upper-j*range/4;
      html+='<path d="M'+left+' '+y(v)+'H'+w+'" stroke="#e1e9eb"/><text x="'+(left-4)+'" y="'+(y(v)+4)+'" text-anchor="end">'+fmt(v)+'</text>';
    }
    html+='<path d="M'+left+' '+y(100)+'H'+w+'" stroke="#61768b" stroke-dasharray="4 4"/>';
    bars.forEach(([o,hi,lo,c,v],i)=>{
      const color=c>=o?"#007866":"#bf483c",l=x(i)-bw/2,vol=v/topVolume*h*.16;
      html+='<path d="M'+x(i)+' '+y(hi)+'V'+y(lo)+'" stroke="'+color+'"/>'+
        '<rect x="'+l+'" width="'+bw+'" y="'+Math.min(y(c),y(o))+'" height="'+Math.max(1,Math.abs(y(c)-y(o)))+'" fill="'+color+'"/>'+
        '<rect x="'+l+'" width="'+bw+'" y="'+(h-vol-6)+'" height="'+vol+'" fill="'+color+'" opacity=".46"/>';
    });
    svg.innerHTML=html;
    const info=i=>{
      const [o,hi,lo,c]=bars[i];
      $("read").textContent=(i<60?"Свеча "+(i+1):"После решения +"+(i-59))+" · О "+fmt(o)+"  В "+fmt(hi)+"  Н "+fmt(lo)+"  З "+fmt(c);
    };
    svg.onpointermove=e=>info(Math.max(0,Math.min(bars.length-1,Math.floor((e.clientX-svg.getBoundingClientRect().left-left)/step))));
    svg.onpointerleave=()=>info(bars.length-1);info(bars.length-1);
  }
  function show(){
    $("export").hidden=!state.done;
    $("counter").textContent="Решено "+state.done+" из "+state.total;
    $("progress").max=state.total;$("progress").value=state.done;
    $("board").hidden=false;$("controls").hidden=reveal;$("answer").hidden=!reveal;
    $("next").hidden=!state.current;
    if(reveal){
      const a=state.last;
      const label={vcp:"VCP",avwap:"AVWAP",retest:"повторный тест"};
      const models=Object.entries(a.signals).filter(([,v])=>v).map(([k,v])=>label[k]+" · "+choice(v)).join(", ");
      $("title").textContent=a.symbol+" · "+ru(a.date)+" — "+ru(a.until);
      $("legend").textContent="Справа выделены пять сессий после решения. Масштаб цен сохранён относительно прежнего закрытия.";
      $("result").textContent="Ваш выбор — "+choice(a.choice)+". Алгоритм — "+choice(a.algorithm)+".";
      $("explain").textContent=(a.move===null?"Нет полного окна.":"Изменение цены "+pct(a.move)+". Ваш результат "+pct(a.choice*a.move)+", алгоритма "+pct(a.algorithm*a.move)+".")+
        " Сигналы — "+(models||"нет")+". "+(!state.current?"Практика завершена. История доступна в CSV.":"");
    }else{
      $("title").textContent="Задание "+(state.done+1)+" из "+state.total;
      $("legend").textContent="Последнее известное закрытие = 100. Внизу относительный объём.";
      $("result").textContent=$("explain").textContent="";
    }
    $("score").innerHTML=metric("Ваше среднее",pct(state.person))+metric("Алгоритм",pct(state.model))+
      metric("Совпадений",state.matches)+metric("Пропусков",state.skips);
    draw();
  }
  async function send(value){
    buttons.forEach(b=>b.disabled=true);$("retry").hidden=true;$("error").textContent="";
    try{
      let response;
      if(value===undefined)response=await fetch("/horizon/blind/state",{cache:"no-store"});
      else response=await fetch("/horizon/blind/answer",{method:"POST",headers:{"Content-Type":"application/json","X-Investor-Blind":"h1"},
        body:JSON.stringify({token:state.current.token,choice:value})});
      if(!response.ok)throw new Error(response.status===409?"Решение уже записано. Обновите состояние.":"Не удалось сверить задание. Обновите состояние перед следующей попыткой.");
      state=await response.json();reveal=!!state.last;show();
      buttons.forEach(b=>b.disabled=false);
    }catch(err){$("error").textContent=err.message;$("retry").hidden=false;}
  }
  buttons.forEach(b=>b.onclick=()=>send(Number(b.dataset.choice)));
  $("next").onclick=()=>{reveal=false;show();$("title").scrollIntoView({block:"start"});};
  $("retry").onclick=()=>send();window.addEventListener("resize",draw);send();
})();
