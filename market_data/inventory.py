"""Инвентаризация всех сохранённых рядов. Открытые свечи подсчитываются отдельно."""
from __future__ import annotations

from contextlib import closing
from datetime import timedelta

from .snapshots import SYMBOLS, local, metadata, readonly, verify

MINUTES = {"1M": 1, "10M": 10, "1H": 60, "2H": 120, "4H": 240, "D": 1440}
COLUMNS = {
    "timeframe": ("код", "1M означает минуту. Месяц рассчитывается отдельно", "отклонить ряд"),
    "ts": ("МСК", "начало календарного интервала", "отклонить свечу"),
    "open": ("цена", "открытие исходной свечи", "запрет расчёта OHLC"),
    "high": ("цена", "максимум исходной свечи", "запрет расчёта OHLC"),
    "low": ("цена", "минимум исходной свечи", "запрет расчёта OHLC"),
    "close": ("цена", "закрытие исходной свечи", "запрет расчёта доходности"),
    "volume": ("шт.", "количество бумаг, отдельное поле", "нет фильтра объёма"),
    "value": ("руб.", "оборот, отдельное поле", "нет фильтра оборота"),
    "source": ("текст", "происхождение, включая восстановленные группы", "только наблюдение"),
}
BAD_PRICE = """(min(open,high,low,close)<=0 OR high<max(open,close,low)
 OR low>min(open,close,high) OR max(open,high,low,close)>1.7976931348623157e308
 OR open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL)"""


def inventory(conn, symbol, observed):
    meta = metadata(conn, symbol)
    frames = [r[0] for r in conn.execute("SELECT DISTINCT timeframe FROM candles ORDER BY timeframe")]
    if set(frames) - MINUTES.keys():
        raise ValueError("Неизвестный код свечи в источнике")
    result = {}
    counts = ", ".join(f"count({field})" for field in COLUMNS)
    for tf in frames:
        length = MINUTES[tf]
        last_allowed = (local(observed) - timedelta(minutes=length)).isoformat(" ", timespec="seconds")
        query = f"""SELECT count(*),min(ts),max(ts),count(DISTINCT ts),sum({BAD_PRICE}),
            sum(volume=0),sum(volume<0),sum(value=0),sum(value<0),
            sum(ts>?),max(CASE WHEN ts<=? THEN ts END),sum(strftime('%Y-%m-%d %H:%M:%S',ts) IS NOT ts),
            {counts} FROM candles WHERE timeframe=?"""
        (n, first, last, uniq, invalid, zero, neg, no_turn, neg_turn, forming,
         closed, malformed, *coverage) = conn.execute(query, (last_allowed, last_allowed, tf)).fetchone()
        sources = [dict(name=s, count=k, first=a, last=b) for s, k, a, b in conn.execute(
            "SELECT source,count(*),min(ts),max(ts) FROM candles WHERE timeframe=? GROUP BY source", (tf,))]
        fields = {}
        for (field, (unit, use, missing)), present in zip(COLUMNS.items(), coverage, strict=True):
            a, b = first, last
            if present != n:
                a, b = conn.execute(f"SELECT min(ts),max(ts) FROM candles WHERE timeframe=? AND {field} IS NOT NULL",
                                    (tf,)).fetchone()
            if unit == "цена":
                unit = "пункты" if symbol == "IMOEX2" else "руб."
            if symbol == "IMOEX2" and field in {"volume", "value"}:
                unit, use, missing = "поле ISS", "сохранить как есть, без фильтра ликвидности", "не подставлять другое поле"
            derived = tf in ("2H", "4H")
            fields[field] = dict(
                unit=unit, use=use, missing=missing, first=a, last=b, present=present,
                provider="Investor по ISS, архив" if derived else "Московская биржа, ISS и локальная копия",
                available=("после окончания календарного дня по Москве" if tf == "D"
                           else f"не ранее конца интервала {length} мин по Москве")
                          + " и фиксации снимка. Первичная доставка неизвестна",
                conditions=("архив для сверки, пересобрать по 1H" if derived else
                            "локальная проверка после контроля источника и качества. Перепубликация не предусмотрена"))
        intraday = None
        if tf != "D":
            # Паузы торгов тоже попадают сюда. Это кандидаты для сверки, а не потерянные сделки.
            intraday = conn.execute("""SELECT count(*) FROM (
                SELECT ts,lag(ts) OVER(ORDER BY ts) AS prev FROM candles WHERE timeframe=?
            ) WHERE substr(prev,1,10)=substr(ts,1,10) AND
               (strftime('%s',ts)-strftime('%s',prev))>?""", (tf, length * 60)).fetchone()[0]
        result[tf] = dict(rows=n, first=first, last=last, duplicates=n-uniq, invalid=invalid, malformed=malformed,
                          zero_volume=zero, negative_volume=neg, zero_value=no_turn, negative_value=neg_turn,
                          open_rows=forming, last_closed=closed, intraday_pauses=intraday, fields=fields,
                          source=sources, minutes=length, observed=observed, derived=tf in ("2H", "4H"),
                          age_minutes=None if not closed else int((local(observed) - local(closed)).total_seconds()/60)-length)
    return {"frames": result, "identity": {k: meta.get(k) for k in ("ticker", "engine", "market", "board", "retrieved")},
            "absent": sorted(set(MINUTES) - set(frames))}


def audit(folder):
    info = verify(folder)
    result = {}
    for symbol in SYMBOLS:
        with closing(readonly(folder / (symbol + ".sqlite"))) as conn:
            result[symbol] = inventory(conn, symbol, info["started"])
    return {"snapshot": folder.name, "observed": info["observed"], "inventory": result}
