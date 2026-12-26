(function (root) {
  'use strict';
  function read(text) {
    if (typeof text !== 'string' || text.length > 2 * 1024 * 1024) throw Error('Файл слишком большой.');
    let raw;
    try { raw = JSON.parse(text); } catch (_) { throw Error('Не удалось прочитать JSON.'); }
    const code = (s, re) => typeof s === 'string' && re.test(s);
    const id = s => code(s, /^[a-f0-9]{64}$/);
    const stamp = s => code(s, /^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$/);
    if (!raw || raw.format !== 'investor-checked-alternatives-v1' ||
        !code(raw.symbol, /^[A-Z0-9._-]{1,20}$/) || !code(raw.timeframe, /^(?:[1248]H|D|W|M)$/) ||
        !id(raw.analysis_id) || !id(raw.data_slice_id) || !stamp(raw.analysis_end) ||
        !Array.isArray(raw.alternatives) || raw.alternatives.length > 100) throw Error('Формат снимка или его реквизиты не распознаны.');
    const alternatives = raw.alternatives.map(a => {
      if (!a || !code(a.pattern, /^[a-z0-9_]{1,80}$/) || !['UP', 'DOWN'].includes(a.direction) ||
          !['complete', 'developing'].includes(a.status) || typeof a.structure_confirmed !== 'boolean' ||
          !Array.isArray(a.points) || a.points.length > 32 || !Array.isArray(a.rule_results) || a.rule_results.length > 100) throw Error('Некорректный вариант в файле.');
      const points = a.points.map(p => {
        if (!p || !stamp(p.timestamp) || !Number.isFinite(p.price) || !['HIGH', 'LOW'].includes(p.kind)) throw Error('Некорректная точка в файле.');
        return {timestamp: p.timestamp, price: p.price, kind: p.kind};
      });
      const rules = a.rule_results.map(r => {
        if (!r || !code(r.rule, /^[a-z0-9_]{1,80}$/) || !['PASS', 'FAIL', 'UNKNOWN', 'NOT_APPLICABLE'].includes(r.result)) throw Error('Некорректный результат правила.');
        return {rule: r.rule, result: r.result};
      });
      return {pattern: a.pattern, direction: a.direction, status: a.status, structure_confirmed: a.structure_confirmed, points, rules};
    });
    return {symbol: raw.symbol, timeframe: raw.timeframe, analysis_end: raw.analysis_end,
      analysis_id: raw.analysis_id, data_slice_id: raw.data_slice_id, alternatives};
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {read};
  else root.CheckedSnapshot = {read};
})(typeof globalThis !== 'undefined' ? globalThis : this);
