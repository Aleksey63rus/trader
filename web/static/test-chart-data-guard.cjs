const assert = require('node:assert/strict');
const {sameChartAnalysis, sameChartPage} = require('./chart-data-guard.js');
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
assert.equal(sameChartPage(page(0), figure('hourly-a', 'id')), false);
console.log('График не соединяет новый срез или старший период с прежней панелью.');
