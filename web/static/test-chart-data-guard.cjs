const assert = require('node:assert/strict');
const {sameChartAnalysis, sameChartPage, chartPageProblem} = require('./chart-data-guard.js');
const saved = {data_slice_id: 'hourly-a', analysis_id: 'hourly-a-weekly-a'};
const figure = (slice, id) => ({layout: {meta: {data_slice_id: slice, analysis_id: id}}});
assert.equal(sameChartAnalysis(figure('hourly-a', 'hourly-a-weekly-a'), saved), true);
assert.equal(sameChartAnalysis(figure('hourly-b', 'hourly-b-weekly-a'), saved), false);
assert.equal(sameChartAnalysis(figure('hourly-a', 'hourly-a-weekly-b'), saved), false);
assert.equal(sameChartAnalysis(figure('hourly-a', null), saved), false);
assert.equal(sameChartAnalysis({}, saved), false);
const page = (number, slice = 'hourly-a') => ({layout: {meta: {
  data_slice_id: slice,
  window_page: {page: number, pages: 3, bars: 2000, start: '2026-01-01', end: '2026-02-01'},
}}});
assert.equal(sameChartPage(page(0), page(0)), true);
assert.equal(sameChartPage(page(0), page(1)), false);
assert.equal(sameChartPage(page(0), page(0, 'changed')), false);
const openMonthChanged = page(0);
openMonthChanged.layout.meta.display_snapshot_id = 'changed-open-month';
assert.equal(sameChartPage(page(0), openMonthChanged), false);
assert.equal(sameChartPage(page(0), figure('hourly-a', 'id')), false);
const analysis = (fig, id = 'calculation-a') => ({analysis_id: id, figure: fig});
assert.equal(chartPageProblem(page(0), analysis(page(0))), null);
assert.equal(chartPageProblem(page(0), analysis(page(0), null)), 'changed');
assert.equal(chartPageProblem(page(0), analysis(page(1))), 'changed');
assert.equal(chartPageProblem(page(0), analysis(page(0, 'changed'))), 'changed');
assert.equal(chartPageProblem(figure('hourly-a', 'id'), analysis(page(0))), 'incomplete');
assert.equal(chartPageProblem(page(0), analysis(figure('hourly-a', 'id'))), 'incomplete');
assert.equal(chartPageProblem(page(0), {figure: page(0)}), 'incomplete');
assert.equal(chartPageProblem(page(0), null), 'incomplete');
console.log('График не соединяет новый срез или старший период с прежней панелью.');
