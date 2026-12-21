const assert = require('node:assert/strict');
const {HistoryRequestGate} = require('./history-request.js');

function deferred() {
  let resolve, reject;
  const promise = new Promise((ok, fail) => { resolve = ok; reject = fail; });
  return {promise, resolve, reject};
}

(async () => {
  const gate = new HistoryRequestGate();
  const visible = [];
  const first = gate.begin();
  const second = gate.begin();
  await gate.render(first, () => visible.push('устаревший ответ'));
  await gate.render(second, () => visible.push('выбранный ответ'));
  assert.deepEqual(visible, ['выбранный ответ']);

  const drawing = deferred();
  const started = deferred();
  const older = gate.begin();
  const oldRender = gate.render(older, async () => { started.resolve(); await drawing.promise; visible.push('старый график'); });
  await started.promise;
  const newer = gate.begin();
  const newRender = gate.render(newer, () => visible.push('новый график'));
  drawing.resolve();
  await Promise.all([oldRender, newRender]);
  assert.equal(visible.at(-1), 'новый график');
  assert.equal(gate.isCurrent(older), false);

  const failed = gate.begin();
  await assert.rejects(gate.render(failed, () => { throw Error('ошибка графика'); }));
  const recovered = gate.begin();
  await gate.render(recovered, () => visible.push('после ошибки'));
  assert.equal(visible.at(-1), 'после ошибки');
  console.log('Исторический режим отклоняет устаревшие ответы и последовательно обновляет график.');
})().catch(error => { console.error(error); process.exitCode = 1; });
