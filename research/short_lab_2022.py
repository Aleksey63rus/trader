"""Чувствительность к доступности заёмных акций при сохранении всех дат 2022 года."""
from dataclasses import replace
import json
import sys

from market_data.snapshots import ROOT, digest
from research.short_lab import run_series
from research.short_lab_plan import FEES, HOME, SOURCE, Trial, ledger, register_series, spec

BOOK = ROOT/"data/journals/m678/short_lab_2022.sqlite"
DOC = ROOT/"docs/M678_SHORT_LAB_2022.md"


def grid():
    for p in ("all","index","B","2022"):
        for fee in FEES:
            first = Trial(p,fee,case="block22")
            yield first.purchases()
            for rule in ("both","known"):
                for side in ("both","short"):
                    for level in (1,2):
                        yield replace(first,name=rule,side=side,leverage=level)


def design():
    return dict(base=digest(spec()),protocol=digest(DOC.read_text(encoding="utf8")),
                after_review=True,trials=[t.key for t in grid()])


def load():
    data = design()
    key = digest(data)
    study = json.loads((HOME/key/"study.json").read_bytes())
    if (study["registration"]!=key or study["ledger"]!=ledger.audit(BOOK)
            or study["source"]!=SOURCE or study["admission"] is not False
            or set(study["results"])!=set(data["trials"]) or study["failed"]):
        raise ValueError("Нарушение проверки займа 2022")
    return study


if __name__=="__main__":
    key, streams = register_series(design(),grid(),BOOK,"Проверка недоступности займа в 2022 году")
    run_series(key,streams,grid(),BOOK,load,"--verify" in sys.argv)
