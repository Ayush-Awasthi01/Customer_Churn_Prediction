'use strict';
// Cloud summaries are read-only here. Imports stay on this device.
const reportBackup = (() => {
  const key = 'churnwise.reports.v1';
  const validInt = (v, min, max) => Number.isInteger(v) && v >= min && v <= max;
  function validate(input) {
    if (input?.format !== key || !Array.isArray(input.reports) || input.reports.length > 1000) {
      throw Error('Select a Churnwise JSON backup with up to 1,000 summaries.');
    }
    return input.reports.map((item) => {
      const { id, created_at, kind, version, customers, flagged, threshold, mean_risk } = item || {};
      if (
        typeof id !== 'string' ||
        !/^[0-9a-f]{32}$/.test(id) ||
        typeof created_at !== 'string' ||
        !/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?(Z|\+00:00)$/.test(created_at) ||
        !Number.isFinite(Date.parse(created_at)) ||
        !['single', 'batch'].includes(kind) ||
        typeof version !== 'string' ||
        !/^LR-\d{1,4}\.\d{1,4}$/.test(version) ||
        !validInt(customers, 1, kind === 'single' ? 1 : 2000) ||
        !validInt(flagged, 0, customers) ||
        !validInt(threshold, 1, 99) ||
        !Number.isFinite(mean_risk) ||
        mean_risk < 0 ||
        mean_risk > 1
      ) {
        throw Error('Invalid summary in backup. No changes were made.');
      }
      return { id, created_at, kind, version, customers, flagged, threshold, mean_risk };
    });
  }

  let active = [];
  function read() {
    return active;
  }
  function clear() {
    active = [];
  }
  function forget(id) {
    active = active.filter((r) => r.id !== id);
  }
  function combine(...lists) {
    const unique = new Map(lists.flat().map((r) => [r.id, r]));
    return Array.from(unique.values()).sort(
      (a, b) => Date.parse(b.created_at) - Date.parse(a.created_at),
    );
  }
  function encode(reports) {
    return JSON.stringify({ format: key, reports }, null, 2);
  }
  function downloadFile(reports) {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([encode(reports)], { type: 'application/json' }));
    link.download = 'churnwise-' + new Date().toISOString().slice(0, 10) + '.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1500);
  }
  async function restore(file) {
    if (!file || file.size > 500000) throw Error('Choose a backup file smaller than 500 KB.');
    const csrf = accountUI.token();
    const restored = validate(JSON.parse(await file.text()));
    if (!csrf || csrf !== accountUI.token()) throw Error('Sign in again.');
    const merged = combine(read(), restored);
    if (merged.length > 1000)
      throw Error(
        'The local archive can hold 1,000 summaries. Download it before clearing local copies.',
      );
    active = merged;
    return restored.length;
  }
  return { read, combine, restore, downloadFile, clear, forget };
})();
