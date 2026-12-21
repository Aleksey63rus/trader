/* Последний выбранный срез важнее медленного ответа на предыдущий запрос. */
(function (root) {
  'use strict';
  class HistoryRequestGate {
    constructor() { this.version = 0; this.renderQueue = Promise.resolve(); }
    begin() { this.version += 1; return this.version; }
    isCurrent(token) { return token === this.version; }
    render(token, operation) {
      const result = this.renderQueue.catch(() => {}).then(() => {
        if (this.isCurrent(token)) return operation();
      });
      this.renderQueue = result;
      return result;
    }
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {HistoryRequestGate};
  else root.HistoryRequestGate = HistoryRequestGate;
})(globalThis);
