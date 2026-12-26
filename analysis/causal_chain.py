"""Экспериментальный расчёт счёта и цепочки на одном доступном срезе."""
from analysis.count_engine import prepare_search, publish_from_search
from analysis.wave_chain import _available_history, prior_chain
from analysis.market_periods import calendar_weeks
import pandas as pd


def analyze_asof(history, *, available_through, symbol, timeframe, degree, extra_limit=1, weekly_context=False, observed_at=None):
    """Метка относится к последней свече, которую вызывающий код считает закрытой.

    Недельный контекст поддерживается только для дневного ряда. Срез должен
    начинаться с того же места при повторных расчётах.
    """
    if not isinstance(extra_limit, int) or isinstance(extra_limit, bool) or extra_limit < 0 or extra_limit > 1:
        raise ValueError("Допустим не более одного дополнительного поиска")
    if not isinstance(weekly_context, bool) or (weekly_context and timeframe != "D"):
        raise ValueError("Недельный контекст доступен только для дневного ряда")
    if observed_at is not None and not weekly_context:
        raise ValueError("Момент наблюдения поддерживается только с недельным контекстом")
    prefix = _available_history(history, available_through).copy()
    moment = None
    if observed_at is not None:
        moment = pd.Timestamp(observed_at)
        if pd.isna(moment) or moment.tzinfo is not None or prefix.index.tz is not None:
            raise ValueError("Укажите местное московское время без часового пояса")
        if moment < prefix.index[-1].normalize() + pd.Timedelta(days=1):
            raise ValueError("Последняя дневная свеча ещё не закрыта к моменту наблюдения")
        remaining = history.iloc[len(prefix):]
        if len(remaining) and remaining.index[0].normalize() + pd.Timedelta(days=1) <= moment:
            raise ValueError("В истории есть более поздняя доступная закрытая свеча")
    weekly = calendar_weeks(prefix, cutoff=moment) if weekly_context else None
    prepared = prepare_search(prefix, symbol=symbol, timeframe=timeframe, degree=degree,
                              htf_df=weekly, htf_timeframe="W", htf_degree="primary", htf_asof=moment, use_cache=False)
    if prepared is None:
        return [], []
    counts = publish_from_search(prepared)
    if not counts or counts[0].status == "unlabeled":
        return counts, []
    chain = prior_chain(counts[0], [], history=prefix, symbol=symbol, timeframe=timeframe,
                        degree=degree, extra_limit=extra_limit, available_through=available_through)
    return counts, chain
