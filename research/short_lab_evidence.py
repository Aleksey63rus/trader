"""Назначенные заранее сравнения по блокам одинаковых дат."""
from dataclasses import replace

from market_data.snapshots import digest
from research.blend_metrics import bootstrap
from research.short_lab import saved
from research.short_lab_plan import DRAWS, FEES, STRESS, TESTS, Trial


def comparisons(period, fee):
    primary = Trial(period, fee)
    return {
        "purchases": (primary, primary.purchases()),
        "mirror": (primary, replace(primary, name="mirror", horizon=-1)),
        "known": (primary, replace(primary, name="known")),
        "cash": (replace(primary, side="short"), None),
    }


def sensitivity(results, t):
    diffs = {}
    for case in STRESS:
        stress = replace(t,case=case)
        diffs[case] = round(results[stress.key]["net_pct"]-results[stress.reference]["net_pct"],6)
    return diffs


def compare(study, *, draws=DRAWS, tests=TESTS):
    """Два непересекающихся периода, одни блоки для всех счетов внутри периода."""
    results = study["results"]
    rows = []
    for period in ("A", "B"):
        curves, pairs = {}, []
        cash = period + "/cash"
        for fee in FEES:
            for name, (t, base) in comparisons(period,fee).items():
                for case in (t,base):
                    if case and case.key not in curves:
                        days = saved(study["registration"],case)["days"]
                        if digest(days) != results[case.key]["daily_proof"]:
                            raise ValueError("Повреждён дневной архив для сравнения")
                        curves[case.key] = days
                pairs.append((fee, name, t, base.key if base else cash))
        curves[cash] = [dict(day=x["day"], equity=100000) for x in next(iter(curves.values()))]
        stats = bootstrap(curves,[(t.key,ref) for _,_,t,ref in pairs],draws=draws,tests=tests)
        for (fee,name,t,ref), metrics in zip(pairs,stats,strict=True):
            dd = results[t.key]["drawdown_pct"] - (0 if ref == cash else results[ref]["drawdown_pct"])
            changes = sensitivity(results,t) if name == "purchases" else {}
            robust = all(v>0 for v in changes.values()) if changes else None
            rows.append(dict(period=period,tariff=fee,contrast=name,run=t.key,reference=ref,
                             **metrics,dd_gap=round(dd,6),positive=sum(v>0 for v in changes.values()),
                             stresses=len(changes),robust=robust,
                             passed=bool(metrics["lower"]>2 and dd<=0 and robust) if changes else None))
    return rows
