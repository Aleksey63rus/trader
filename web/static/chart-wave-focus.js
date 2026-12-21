/* Выбирает фактически существующие свечи, на которых лежат точки счёта. */
(function (root) {
  'use strict';

  function stamp(value) {
    if (typeof value !== 'string') return NaN;
    return Date.parse(value.trim().replace(' ', 'T'));
  }

  function waveFocusWindow(candles, points, minimumBars) {
    if (!Array.isArray(candles) || !candles.length || !Array.isArray(points) || !points.length) return null;
    const indexes = new Map();
    let previous = -Infinity;
    for (let i = 0; i < candles.length; i += 1) {
      const time = stamp(candles[i]);
      if (!Number.isFinite(time) || time <= previous) return null;
      indexes.set(time, i);
      previous = time;
    }
    const times = points.map(point => stamp(point && point.extremum_at));
    if (times.some(time => !Number.isFinite(time))) return null;
    const matched = times.filter(time => indexes.has(time)).map(time => indexes.get(time));
    if (!matched.length) return {outside: true};
    const first = Math.min(...matched);
    const last = Math.max(...matched);
    const padding = Math.max(2, Math.ceil((last - first + 1) * 0.08));
    const minimum = Number.isFinite(minimumBars) ? Math.max(1, Math.floor(minimumBars)) : 1;
    const count = Math.min(candles.length, Math.max(last - first + 1 + padding * 2, minimum));
    const start = Math.max(0, Math.min(candles.length - count, Math.floor((first + last + 1 - count) / 2)));
    return {start, count, complete: matched.length === times.length, outside: false};
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {waveFocusWindow};
  else root.waveFocusWindow = waveFocusWindow;
})(globalThis);
