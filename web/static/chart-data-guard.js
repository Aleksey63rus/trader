/* Свечи, старший период и предупреждения должны относиться к одному разбору. */
(function (root) {
  'use strict';
  function sameChartAnalysis(figure, analysis) {
    const meta = figure && figure.layout && figure.layout.meta;
    return Boolean(meta && analysis && meta.data_slice_id && analysis.data_slice_id &&
      meta.analysis_id && analysis.analysis_id &&
      meta.data_slice_id === analysis.data_slice_id && meta.analysis_id === analysis.analysis_id);
  }
  function sameChartPage(first, second) {
    const a = first && first.layout && first.layout.meta;
    const b = second && second.layout && second.layout.meta;
    const ap = a && a.window_page, bp = b && b.window_page;
    return Boolean(a && b && a.data_slice_id && a.data_slice_id === b.data_slice_id && ap && bp &&
      a.display_snapshot_id === b.display_snapshot_id &&
      ap.page === bp.page && ap.pages === bp.pages && ap.bars === bp.bars &&
      ap.start === bp.start && ap.end === bp.end);
  }
  function chartPageProblem(first, analysis) {
    const a = first && first.layout && first.layout.meta;
    const b = analysis && analysis.figure && analysis.figure.layout && analysis.figure.layout.meta;
    if (!analysis || !Object.prototype.hasOwnProperty.call(analysis, 'analysis_id') ||
        !a || !a.window_page || !b || !b.window_page) return 'incomplete';
    return !analysis.analysis_id || !sameChartPage(first, analysis.figure) ? 'changed' : null;
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {sameChartAnalysis, sameChartPage, chartPageProblem};
  else { root.sameChartAnalysis = sameChartAnalysis; root.sameChartPage = sameChartPage; root.chartPageProblem = chartPageProblem; }
})(globalThis);
