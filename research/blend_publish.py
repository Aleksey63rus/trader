"""Локальное издание М6–М8, HTML и проверенные CSV."""
import json
import re
import sys

from market_data.snapshots import checksum,digest
from research.blend import load as study
from research.blend_extra import read_extra
from research.blend_plan import HOME,BOOK,ledger
from research.m678_publish import write_edition
from web.routers.blend import FILES,load,render


def publish(verify=False):
    release=(HOME/"checked").read_text(encoding="ascii")
    if not re.fullmatch("[0-9a-f]{64}",release):
        raise ValueError("Некорректный номер проверки")
    folder=HOME/release
    data=json.loads((folder/"report.json").read_bytes())
    base=study()
    extra=read_extra(base)
    if (release!=digest(data) or set(data["files"])!=set(FILES) or data["admission"] or
            data["registration"]!=base["registration"] or data["ledger"]!=ledger.audit(BOOK) or
            data["secondary"]["ledger"]!=extra["ledger"] or data["secondary"]["registration"]!=extra["registration"]
            or data["results"]!={**base["results"],**extra["results"]} or
            any(checksum(folder/n)!=h for n,h in data["files"].items())):
        raise ValueError("Не подтверждён выпуск")
    files={name:(folder/name).read_bytes() for name in FILES}
    write_edition(data,files,HOME,render,load,verify)


if __name__=="__main__":
    publish("--verify" in sys.argv)
