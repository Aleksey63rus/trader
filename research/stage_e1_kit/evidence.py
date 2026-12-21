"""Расчёт сводки для экрана. На входе нормализованные эпизоды, не свечи.
Решение о публикации проверенной вероятности принимает отдельный валидатор.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Iterable, Optional

@dataclass(frozen=True)
class Group:
    """Ключ сопоставимости, вычисляемый по данным на дату прогноза."""
    symbol: str
    experiment: str
    rules: str
    policy: str
    timeframe: str
    role: str
    pattern: str
    wave: str
    direction: str
    target_band: str
    cancel_band: str
    boundary: str
    horizon: int = 20

    def __post_init__(self):
        if self.horizon != 20 or self.timeframe != 'D':
            raise ValueError('Эта версия рассчитана на 20 дневных свечей.')
        if self.direction not in ('up','down') or self.boundary not in ('strict','touch'):
            raise ValueError('Проверьте направление и условие отмены.')
        if any(not isinstance(x,str) or not x.strip() for k,x in vars(self).items() if k!='horizon'):
            raise ValueError('Заполните признаки группы.')

@dataclass(frozen=True)
class Episode:
    key: str  # Одна запись на первый выпуск прогноза с одной ближайшей целью
    group: Group
    issued: date
    # Дата 20-й следующей свечи в истории этого инструмента. До неё даже
    # быстрые успехи не берём, иначе недавно созданные прогнозы сместят частоту.
    horizon_end: Optional[date]
    # Когда последний факт для расчёта исхода стал известен
    known_at: Optional[date]
    outcome: str

RESULTS = ('target_first', 'invalidated', 'ambiguous', 'expired')

def historical_counts(rows: Iterable[Episode], group: Group, as_of: date) -> dict:
    """Числа для частоты, включая неоднозначные случаи в знаменателе.
    При повторе ключа с разными данными не выбирает удобную запись.
    """
    used = {}
    cnt = Counter()
    for row in rows:
        if row.group != group or row.issued >= as_of:
            continue
        if not row.key:
            raise ValueError('Нет ключа эпизода.')
        if row.horizon_end is None or row.horizon_end > as_of or row.known_at is None or row.known_at > as_of:
            continue
        if row.outcome in ('no_target','pending'):
            continue
        if row.outcome not in RESULTS:
            raise ValueError('Незнакомый исход.')
        if min(row.horizon_end, row.known_at) <= row.issued:
            raise ValueError('Проверьте порядок дат.')
        if row.outcome == 'expired' and row.known_at < row.horizon_end:
            raise ValueError('Срок не мог истечь до 20-й свечи.')
        if row.key in used:
            if used[row.key] != row:
                raise ValueError('Для одного эпизода переданы противоречивые записи.')
            continue
        used[row.key] = row
        cnt[row.outcome] += 1
    n = len(used)
    k, a = cnt['target_first'], cnt['ambiguous']
    return dict(n=n, hits=k, ambiguous=a, expired=cnt['expired'], invalidated=cnt['invalidated'],
                frequency=(k/n if n else None),
                # Верхняя граница чувствительности к неизвестному порядку событий.
                # Не является статистическим доверительным интервалом.
                if_all_ambiguous_hit=((k+a)/n if n else None),
                knownThrough=max((max(r.known_at, r.horizon_end).isoformat() for r in used.values()),default=None))

def frequency_for_screen(rows, group: Group, panel: dict, scenario: dict):
    """Передаёт только количество прошлых случаев. Поля p и passed не создаёт."""
    if panel.get('demo') is not False or panel.get('symbol') != group.symbol or panel.get('horizon')!=20:
        raise ValueError('Проверьте инструмент, период и режим панели.')
    if scenario.get('direction') != group.direction or scenario.get('boundary') != group.boundary:
        raise ValueError('Группа и условия сценария различаются.')
    if scenario.get('status')!='active':
        return None
    row = historical_counts(rows,group,date.fromisoformat(panel['asOf']))
    if not row['n']:
        return None
    return dict(symbol=group.symbol, horizon=20, demo=False, eventKey=scenario['key'],
                snapshot=panel['snapshot'], asOf=panel['asOf'], state='frequency',
                direction=group.direction, boundary=group.boundary, target=scenario['target'],
                cancel=scenario['cancel'], n=row['n'], hits=row['hits'],
                knownThrough=row['knownThrough'], reason='unverified')

def validation_summary(records: Iterable[tuple], bands: int = 5):
    """Для ОТЛОЖЕННЫХ прогнозов (ключ, вероятность, базовая вероятность, исход).
    Базовую вероятность тоже нужно зафиксировать до наступления исхода.
    Оценивается событие «подтверждено достижение цели первым».
    Обе оценки заданы для одних и тех же случаев. Не заменяет проверку по времени.
    """
    if not isinstance(bands,int) or bands < 1:
        raise ValueError('Нужно хотя бы одно деление.')
    predictions = {}
    sums = [[0,0.,0] for _ in range(bands)]
    loss = reference = 0.
    for key,p,base,outcome in records:
        if not key or key in predictions:
            raise ValueError('Ожидается один прогноз на ключ.')
        if outcome not in RESULTS:
            raise ValueError('Используйте только эпизоды с полным сроком наблюдения и целью.')
        if any(type(x) not in (float,int) or not isfinite(x) or not 0 <= x <= 1 for x in (p,base)):
            raise ValueError('Вероятности должны лежать от 0 до 1.')
        predictions[key]=1
        y = int(outcome=='target_first')
        loss += (p-y)**2
        reference += (base-y)**2
        cell=sums[min(bands-1,int(p*bands))]
        cell[0]+=1
        cell[1]+=p
        cell[2]+=y
    n=len(predictions)
    if not n:
        return dict(n=0,brier=None,base_brier=None,calibration=[])
    return dict(n=n,brier=loss/n,base_brier=reference/n,calibration=[
        dict(band=i,n=count,mean_prediction=total/count,observed=success/count)
        for i,(count,total,success) in enumerate(sums) if count])

def compare_decisions(first, second):
    """Словари с ключом (инструмент, дата) по ВСЕМ датам. Значение — пара
    (ключ выбранной модели или None, ключ события или None).
    Идентификаторы не должны включать имя эксперимента или величину оценки.
    """
    left, right = set(first), set(second)
    shared = left & right
    return dict(common_dates=len(shared), left_only=sorted(left-right), right_only=sorted(right-left),
                changed_models=sorted(k for k in shared if first[k][0]!=second[k][0]),
                changed_events=sorted(k for k in shared if first[k][1]!=second[k][1]))
