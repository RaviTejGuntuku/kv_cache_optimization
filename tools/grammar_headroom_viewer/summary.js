'use strict';
// Pure aggregation: infrastructure failures and missing runs are not task failures.
function summarizeHeadroom(tasks, grid) {
  const outcomes = ['generation_cut_off', 'output_contract_failure', 'syntactic_failure', 'wrong_result', 'pass'];
  const groups = new Map();
  const seen = new Set();
  const configurations = new Set(tasks.flatMap(t => (t.runs || []).filter(r => r.parameters).map(r =>
    JSON.stringify([r.parameters.model_revision, r.parameters.decoding_settings_sha256]))));
  if (configurations.size > 1) throw new Error('Load one model revision and decoding configuration at a time');
  const keyOf = (benchmark, policy, context, preservation, mode) => JSON.stringify([benchmark, policy, context, preservation, mode]);
  function cell(benchmark, policy, context, preservation, mode) {
    const key = keyOf(benchmark, policy, context, preservation, mode);
    if (!groups.has(key)) groups.set(key, {benchmark, policy, context_limit: context, preservation_fraction: preservation,
      decoding_mode: mode, n: 0, unscorable: 0, pending: 0, paired_n: 0, pass_to_fail: 0, fail_to_pass: 0,
      outcomes: Object.fromEntries(outcomes.map(o => [o, 0])), accuracy: null});
    return groups.get(key);
  }
  for (const benchmark of grid.benchmarks) for (const mode of grid.decoding_modes) for (const context of grid.context_limits) {
    cell(benchmark, 'full_kv', context, 1, mode);
    for (const policy of grid.policies.filter(p => p !== 'full_kv')) for (const preservation of grid.preservation_fractions) {
      cell(benchmark, policy, context, preservation, mode);
    }
  }
  const comparable = (a, b) => ['context_limit', 'decoding_mode', 'model_revision', 'evaluation_revision', 'seed', 'prompt_sha256', 'decoding_settings_sha256']
    .every(k => a[k] !== undefined && a[k] === b[k]);
  for (const task of tasks) for (const run of task.runs || []) {
    const p = run.parameters;
    if (!p || !Number.isInteger(p.context_limit) || p.context_limit <= 0 ||
        !(p.preservation_fraction > 0 && p.preservation_fraction <= 1) || !p.decoding_mode) continue;
    if (run.policy === 'full_kv' && p.preservation_fraction !== 1) throw new Error('Full KV must have preservation_fraction=1');
    const identity = JSON.stringify([task.benchmark, task.task_id, run.run_id]);
    if (!run.run_id || seen.has(identity)) throw new Error('Missing or duplicate run_id: ' + identity);
    seen.add(identity);
    const c = cell(task.benchmark, run.policy, p.context_limit, p.preservation_fraction, p.decoding_mode);
    if (!outcomes.includes(run.outcome)) {
      if (run.outcome === 'infrastructure_failure') c.unscorable++;
      else c.pending++;
      continue;
    }
    c.n++; c.outcomes[run.outcome]++;
    if (run.policy !== 'full_kv') {
      const baselines = task.runs.filter(b => b.policy === 'full_kv' && b.parameters && comparable(p, b.parameters) && outcomes.includes(b.outcome));
      if (baselines.length === 1) {
        c.paired_n++;
        c.pass_to_fail += Number(baselines[0].outcome === 'pass' && run.outcome !== 'pass');
        c.fail_to_pass += Number(baselines[0].outcome !== 'pass' && run.outcome === 'pass');
      }
    }
  }
  for (const c of groups.values()) {
    c.accuracy = c.n ? c.outcomes.pass / c.n : null;
    c.grammar_violations = c.outcomes.syntactic_failure + c.outcomes.wrong_result;
    c.grammar_violation_rate = c.n ? c.grammar_violations / c.n : null;
  }
  return [...groups.values()];
}
if (typeof module !== 'undefined') module.exports = {summarizeHeadroom};
