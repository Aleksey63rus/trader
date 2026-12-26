"""Экспериментальный расчёт счёта и цепочки на одном доступном срезе."""
from analysis.count_engine import prepare_search, publish_from_search
from analysis.wave_chain import _available_history, prior_chain


def analyze_asof(history, *, available_through, symbol, timeframe, degree, extra_limit=1):
    """Метка относится к последней свече, которую вызывающий код считает закрытой.

    Старший контекст здесь не рассчитывается; входной срез должен быть полным
    и начинаться с того же места при повторных расчётах.
    """
    if not isinstance(extra_limit, int) or isinstance(extra_limit, bool) or extra_limit < 0 or extra_limit > 1:
        raise ValueError("Допустим не более одного дополнительного поиска")
    prefix = _available_history(history, available_through).copy()
    prepared = prepare_search(prefix, symbol=symbol, timeframe=timeframe, degree=degree, use_cache=False)
    if prepared is None:
        return [], []
    counts = publish_from_search(prepared)
    if not counts or counts[0].status == "unlabeled":
        return counts, []
    chain = prior_chain(counts[0], [], history=prefix, symbol=symbol, timeframe=timeframe,
                        degree=degree, extra_limit=extra_limit, available_through=available_through)
    return counts, chain
