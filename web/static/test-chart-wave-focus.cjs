'use strict';
const assert = require('node:assert/strict');
const {waveFocusWindow} = require('./chart-wave-focus.js');

// There is a weekend session on 7 March, then a long gap. The function uses
// only supplied candles and does not invent weekdays or weekend bars.
const bars = [
  '2026-03-06T06:00:00.000000', '2026-03-06T14:00:00.000000',
  '2026-03-07T09:00:00.000000', '2026-03-10T06:00:00.000000',
  '2026-03-10T14:00:00.000000', '2026-03-11T06:00:00.000000',
  '2026-03-11T14:00:00.000000', '2026-03-12T06:00:00.000000',
  '2026-03-12T14:00:00.000000', '2026-03-13T06:00:00.000000',
];
const point = extremum_at => ({extremum_at});
const complete = waveFocusWindow(bars, [point('2026-03-07 09:00:00'), point('2026-03-12 06:00:00')], 3);
assert.equal(complete.complete, true);
assert.ok(complete.start <= 2);
assert.ok(complete.start + complete.count > 7);
assert.ok(complete.start >= 0 && complete.start + complete.count <= bars.length);

const partial = waveFocusWindow(bars, [point('2026-03-05 06:00:00'), point('2026-03-07 09:00:00')], 4);
assert.equal(partial.complete, false);
assert.ok(partial.start <= 2 && partial.start + partial.count > 2);
assert.ok(partial.count >= 4);
assert.deepEqual(waveFocusWindow(bars, [point('2026-03-05 06:00:00')], 4), {outside:true});
assert.equal(waveFocusWindow(bars, [point('bad date')], 4), null);
assert.equal(waveFocusWindow([bars[1], bars[0]], [point('2026-03-06 06:00:00')], 4), null);
assert.equal(waveFocusWindow([bars[0], bars[0]], [point('2026-03-06 06:00:00')], 4), null);
assert.equal(waveFocusWindow([], [point('2026-03-06 06:00:00')], 4), null);
assert.equal(waveFocusWindow(bars, [], 4), null);
console.log('chart-wave-focus: OK');
