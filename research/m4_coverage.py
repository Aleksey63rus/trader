"""Локальная ведомость покрытия исходных данных М4, без запуска симулятора."""
from market_data.portfolio_coverage import inspect
from market_data.snapshots import HOME, ROOT, checksum, digest, encode
from research.m1 import save, table
from web.routers.portfolio import render_coverage

OUTPUT = ROOT / "data" / "research" / "m4_coverage_20261228"


def build(home=HOME, output=OUTPUT):
    report = inspect(home)
    html = render_coverage(report, offline=True)
    dest = output / digest([report["proof"], html])
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "index.html", html.encode("utf8"))
    save(dest / "coverage.json", encode(report))
    names = ["index.html", "coverage.json"]
    if report["rows"]:
        table(dest / "dates.csv", report["rows"])
        names.append("dates.csv")
    save(dest / "checksums.json", encode({name: checksum(dest / name) for name in names}))
    print(dest / "index.html")
    return dest


if __name__ == "__main__":
    build()
