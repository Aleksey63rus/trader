"""H10. Отдельное правило после объявлений об остановке торгов FIVE и AGRO."""
import sys
from research.fractal_hours import inputs as panel
from research.management_data import inputs as indices
from research.rotation_mix import inputs,store,FEES
from research.rotation_data import segments,order,single
from research.rotation_study import read,PIVOTS,variants,simulate
from research.rotation_tape import tapes
from research.rotation_config import STUDY
from trend_models.price_action import candles
from trend_models.rotation import scan

# Дата публичного сообщения, а не день последней цены в архиве.
NOTICES = {"FIVE":("2024-04-01","https://www.moex.com/n68669?nt=0"),
           "AGRO":("2024-11-28","https://www.moex.com/n75276?nt=108")}


def recover(m,missing):
    raw,index = panel(),indices()["index"]
    log,restored = [],[]
    wanted = {r["id"] for r in missing}
    for symbol,(notice,source) in NOTICES.items():
        tape = m.tape[symbol]
        close = m.calendar[m.number[notice]+1]
        for group in segments(tape,m.calendar,raw["segments"][symbol]):
            rows = candles((d,*(tape[d][k] for k in ("open","high","low","close"))) for d in group)
            for i,state in enumerate(scan(rows)):
                d = state["day"]
                for q in state["signals"]:
                    ident = "/".join((symbol,d,q["kind"]))
                    if ident not in wanted:
                        continue
                    row = dict(id=ident,notice=notice,source=source,liquidate=close,day=d,side=q["side"])
                    if d>=notice:
                        row["status"] = "Новые позиции запрещены после сообщения"
                    else:
                        c = order(m,raw,index,symbol,group[i-60:i+1],q)
                        # Никакой смены цены или уровня заявки. Дата затрагивает только выход.
                        c.update(end=close,through=close,against=state["trend"]*c["side"]<0)
                        restored.append(c)
                        row.update(single(m,c))
                    log.append(row)
    if len(log)!=len(wanted) or {r["id"] for r in log}!=wanted:
        raise ValueError("Не все остановки разобраны")
    return log,restored


def run(verify=False):
    x = read("pivots",PIVOTS)
    study = read("study",STUDY)
    b,m,items = inputs()
    tapes(m)
    log,more = recover(m,x["missing"])
    for c,r in zip(x["items"],x["records"],strict=True):
        c["against"] = r["trend"]*c["side"]<0
    diff = []
    for p in ("C","all"):
        ds = b["dates"][p]
        pool = [c for c in items if ds[0]<=c["day"] and c["end"]<=ds[-1]]
        news = [c for c in x["items"]+more if ds[0]<=c["day"] and c["through"]<=ds[-1]]
        for t in FEES:
            for name,cases,events,flip,residual in variants(pool,news,x["tags"]):
                old = study["scores"]["/".join((p,t,name))]
                result = simulate(m,ds,t,name,cases,events,flip,residual)[0]
                diff.append(dict(period=p,tariff=t,model=name,old=old["pct"],new=result["pct"],
                                 old_dd=old["dd"],new_dd=result["dd"],n=result["n"]))
    store("halts",dict(study=STUDY,log=log,accounts=diff),verify)


if __name__=="__main__":
    run("--verify" in sys.argv)
