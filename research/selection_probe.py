"""Дополнительная проверка после основного результата. Отдельный файл и выводы."""
import sys
from market_data.snapshots import digest, encode
from backtesting.selection import Simulation, account, FeeShortfall
from research.m1 import save
from research.management_data import inputs
from research.selection_data import candidates, HOME
from research.selection_report import load, STUDY
from research.selection_study import annotate, summarize, WINDOWS
from trend_models.selection import PLANS, Plan

EXTRA = {
    "volumeIndex":("Оборот и IMOEX",Plan("volume","regime")),
    "qualityIndex":("Баллы и IMOEX",Plan("quality","regime")),
    "blendIndex":("Балл с историей и IMOEX",Plan("blend","regime")),
    "sectorIndex":("Баллы и IMOEX · одна на отрасль",Plan("quality","regime",sector=1)),
    "fourIndex":("Баллы и IMOEX · 4 × 15%",Plan("quality","regime",4,15,2)),
    "fourBase":("IMOEX · 4 × 15% · две на отрасль",Plan("alpha","regime",4,15,2)),
}


def run(verify):
    d = load()
    tape = candidates()
    cases = annotate(tape["cases"],d["prior"])
    sim = Simulation(tape["days"],tape["streams"],inputs()["index"])
    results = []
    for period,(lo,hi) in WINDOWS.items():
        days = d["dates"][period]
        group = [c for c in cases if lo<=c["day"] and c["end"]<=hi]
        for fee in ("investor","trader"):
            for m,(_,plan) in EXTRA.items():
                a = account(sim,group,days,plan,fee)
                results.append(dict(period=period,method=m,tariff=fee,test="post",**summarize(a)))
    # Влияние отдельного сигнала и отсутствие займов. Не исключаем год.
    for period in ("all","2022"):
        lo,hi = WINDOWS[period]
        days = d["dates"][period]
        group = [c for c in cases if lo<=c["day"] and c["end"]<=hi]
        for m in ("even","regime","total","quality","volume","qualityIndex","volumeIndex"):
            plan = (EXTRA if m in EXTRA else PLANS)[m][1]
            for test in ("no_vtbr_signal","no_2022_short"):
                window = [c for c in group if (c["id"]!="VTBR/2022-02-17" if test=="no_vtbr_signal"
                          else not (c["side"]<0 and c["start"][:4]=="2022"))]
                a = account(sim,window,days,plan)
                results.append(dict(period=period,method=m,tariff="investor",test=test,**summarize(a)))
    replay = []
    for period in ("all","B","2022"):
        lo,hi = WINDOWS[period]
        group = [c for c in cases if lo<=c["day"] and c["end"]<=hi]
        for m in ("even","regime","total","fast"):
            for fee in ("investor","trader"):
                key = "/".join([period,fee,"both",m])
                info = dict(account=key,current=d["accounts"][key]["pct"])
                try:
                    a = account(sim,group,d["dates"][period],PLANS[m][1],fee,legacy_dates=True)
                    replay.append(dict(info,pending=a["ledger"][-1]["due"],old=a["pct"],error="",missing=0))
                except FeeShortfall as exc:
                    if exc.overdue<=0:
                        raise
                    replay.append(dict(info,pending=exc.overdue,old=None,error=exc.day,missing=exc.shortage))
    out = dict(study=STUDY,rows=results,settlement=replay)
    path = HOME/"probe.json"
    if not verify:
        save(path,encode(out))
    if path.read_bytes()!=encode(out):
        raise ValueError("Не повторены дополнительные расчёты")
    print(digest(out),len(results),len(replay))


if __name__=="__main__":
    run("--verify" in sys.argv)
