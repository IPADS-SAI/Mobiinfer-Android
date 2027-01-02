#!/usr/bin/env python3
"""Summarize or compare serial MiniCPM-o duplex logcat captures (stdlib only)."""

import argparse
from collections import Counter, defaultdict
import json
import math
import re
import statistics
import sys

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
PAIR = re.compile(r"\b([A-Za-z_]\w*)=(" + NUMBER + r")(?=\s|,|}|$)")


def numeric_pairs(text):
    result = {}
    for key, token in PAIR.findall(text):
        value = float(token) if any(c in token for c in '.eE') else int(token)
        if math.isfinite(value):
            result[key] = value
    return result


def stats(values):
    """p90 uses nearest rank, including for small samples."""
    values = sorted(values)
    return dict(n=len(values), median=statistics.median(values),
                p90=values[math.ceil(0.9 * len(values)) - 1], mean=statistics.mean(values))


def summarize(lines):
    metrics, begins, restores = defaultdict(list), defaultdict(list), defaultdict(list)
    snapshots, begin_ok = Counter(), Counter()
    pending = None
    result = {}
    turns = 0
    for line in lines:
        if 'OmniPerf' in line and re.search(r'\bturn_id=', line):
            fields = numeric_pairs(line[line.index('turn_id='):])
            if 'turn_id' in fields:
                turns += 1
                fields.pop('turn_id')  # Identifier, not a performance metric.
                if 'decode_tok' in fields:
                    fields['tokens_per_turn'] = fields['decode_tok']
                if fields.get('decode_ms', 0) > 0:
                    for key, value in list(fields.items()):
                        if key == 'b1_ms' or (key.startswith('b1_') and key.endswith('_ms')):
                            fields[key[:-3] + '_share'] = value / fields['decode_ms']
                for key, value in fields.items():
                    metrics[key].append(value)
        snapshot = re.search(r'omni: prefix snapshot (hit|miss)\b', line)
        if snapshot:
            pending = snapshot[1]
            snapshots[pending] += 1
            if pending == 'hit':
                for key, value in numeric_pairs(line[snapshot.end():]).items():
                    restores[key].append(value)
        saved = re.search(r'omni: prefix snapshot save=(ok|failed)\b', line)
        if saved:
            snapshots['save_' + saved[1]] += 1
        if 'nativeDuplexBegin:' in line:
            fields = numeric_pairs(line.split('nativeDuplexBegin:', 1)[1])
            if 'elapsed_ms' in fields:
                begins[pending or 'unknown'].append(fields['elapsed_ms'])
                if 'ok' in fields:
                    begin_ok[str(fields['ok'])] += 1
            pending = None  # Never carry a hit/miss across another begin, even an error.
        if 'stage2-attrib:' in line:
            payload = line.split('stage2-attrib:', 1)[1]
            stage = numeric_pairs(payload.split('fail{', 1)[0])
            engaged = re.search(r'\bengaged=(\d+)/(\d+)\b', payload)
            if engaged:
                stage['engaged'], stage['total'] = map(int, engaged.groups())
            failures = re.search(r'fail\{([^}]*)}', payload)
            if failures:
                stage['fail'] = numeric_pairs(failures[1])
            result['stage2'] = stage
        if 'Duplex video speech budget plan:' in line:
            result['speech_budget'] = numeric_pairs(line.split('speech budget plan:', 1)[1])
    result.update(turns=turns, metrics={k: stats(v) for k, v in sorted(metrics.items())},
                  begin_ms={k: stats(v) for k, v in sorted(begins.items())})
    if restores:
        result['snapshot_hit'] = {k: stats(v) for k, v in sorted(restores.items())}
    if snapshots:
        result['snapshot'] = dict(snapshots)
    if begin_ok:
        result['begin_ok_counts'] = dict(begin_ok)
    return result


def compare(a, b, metrics=None):
    rows = {}
    names = sorted(set(a['metrics']) | set(b['metrics'])) if metrics is None else metrics
    for name in names:
        row = {label: source['metrics'][name] for label, source in [('A', a), ('B', b)]
               if name in source['metrics']}
        if not row:
            continue
        if 'A' in row and 'B' in row:
            baseline = row['A']['median']
            row['delta'] = row['B']['median'] - baseline
            if baseline != 0:
                row['delta_pct'] = 100 * row['delta'] / baseline
        rows[name] = row
    return dict(A=a, B=b, comparison=rows)


def table(headers, rows):
    def cell(value):
        return f'{value:.6g}' if isinstance(value, float) else str(value)
    return '\n'.join('| ' + ' | '.join(map(cell, row)) + ' |'
                     for row in [headers, ['---'] * len(headers)] + rows)


def summary_tables(summary, include_metrics=True):
    parts = [f"Turns: {summary['turns']}"]
    for key, title in [('metrics', 'Per-turn metrics'), ('begin_ms', 'Begin elapsed_ms by snapshot'),
                       ('snapshot_hit', 'Snapshot hit metrics')]:
        if summary.get(key) and (key != 'metrics' or include_metrics):
            parts.extend([title, table(['Metric / group', 'n', 'median', 'p90', 'mean'],
                         [[name] + list(values.values()) for name, values in summary[key].items()])])
    for key in ('snapshot', 'begin_ok_counts', 'stage2', 'speech_budget'):
        if key in summary:
            parts.append(f'{key}: `{json.dumps(summary[key], sort_keys=True)}`')
    return '\n\n'.join(parts)


def markdown(result):
    if 'comparison' not in result:
        return summary_tables(result)
    rows = []
    for name, values in result['comparison'].items():
        row = [name]
        for label in ('A', 'B'):
            row.extend(values.get(label, {}).get(stat, '—') for stat in ('n', 'median', 'p90', 'mean'))
        rows.append(row + [values.get('delta', '—'), values.get('delta_pct', '—')])
    return '\n\n'.join([
        'Median deltas: B − A; delta% relative to A. p90: nearest rank.',
        table(['Metric', 'A n', 'A median', 'A p90', 'A mean', 'B n', 'B median',
               'B p90', 'B mean', 'Delta', 'Delta%'], rows),
        'A\n\n' + summary_tables(result['A'], False),
        'B\n\n' + summary_tables(result['B'], False)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    summary = commands.add_parser('summarize')
    summary.add_argument('logs', nargs=1)
    comparison = commands.add_parser('compare')
    comparison.add_argument('logs', nargs=2, metavar='LOG')
    comparison.add_argument('--metrics', help='comma-separated per-turn metrics')
    for command in (summary, comparison):
        command.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    captures = []
    try:
        for path in args.logs:
            with open(path, encoding='utf-8') as log:
                captures.append(summarize(log))
    except (OSError, UnicodeError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    if args.command == 'compare':
        selected = [m.strip() for m in args.metrics.split(',') if m.strip()] if args.metrics else None
        result = compare(*captures, metrics=selected)
    else:
        result = captures[0]
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else markdown(result))
    return 0


if __name__ == '__main__':
    sys.exit(main())
