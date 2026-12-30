"""Show the frozen search's outcomes, including tests outside the matrix."""

import json
import os
from collections import defaultdict
from html import escape
from pathlib import Path


def summarise(outcomes, retired=None):
    groups = defaultdict(list)
    for node, status in sorted(outcomes.items()):
        groups[status].append(node)
    totals = ' · '.join(f'{len(groups[key])} {key}' for key in (
        'failed', 'unsettled', 'skipped', 'xfailed', 'xpassed', 'passed'))
    print(totals)
    lines = ['## Property tests', '', totals, '']
    remaining = 1000000  # Leave room for headings below GitHub's 1 MiB limit.
    for status, label, colour in (
            ('failed', 'Unexpected failure', '🔴'),
            ('unsettled', 'Unfinished', '🔴'),
            ('skipped', 'Skipped planned test', '🔴'),
            ('xfailed', 'Expected failure', '🟠'),
            ('xpassed', 'Unexpected pass', '🔵')):
        if not (nodes := groups[status]):
            continue
        title = f'{colour} {label} ({len(nodes)})'
        folded = status in ('xfailed', 'xpassed')
        if folded:
            print(f'::group::{title}')
        entries = []
        for node in nodes:
            print(f'{colour} {label}: {node}')
            if remaining < 0:
                continue
            line = f'- {colour} {label}: <code>{escape(node)}</code>'
            remaining -= len(line.encode()) + 1
            if remaining >= 0:
                entries.append(line)
        if folded:
            print('::endgroup::')
        if folded and entries:
            lines.extend([f'<details><summary>{title}</summary>', '',
                          *entries, '', '</details>', ''])
        else:
            lines.extend([f'### {title}', '', *entries, ''])
    if retired:
        title = f'🟡 Retired replay blob ({sum(map(len, retired.values()))})'
        lines.extend([f'### {title}', '', 'These counterexamples no longer '
                      'decode and were searched for anew: check that a '
                      'strategy change meant it.', ''])
        for node, saved in sorted(retired.items()):
            print(f'🟡 Retired: {node} {" ".join(saved)}')
            line = f'- 🟡 Retired: <code>{escape(node)}</code>'
            remaining -= len(line.encode()) + 1
            if remaining >= 0:
                lines.append(line)
        lines.append('')
    if remaining < 0:
        lines.extend(['See the step log for the full list.', ''])
    lines.append('See **Run property tests** for tracebacks and '
                 '`search-result-*/result.json` → `failures` for replay data. '
                 'Download `search-plan` into `search/` and replay '
                 '`search/plan.json` as in CONTRIBUTING.md.')
    return '\n'.join(lines)


if __name__ == '__main__':
    try:
        result = json.loads(Path('search/result.json').read_text())
    except (OSError, ValueError):
        summary = '🔴 Property test results unavailable. Check the run log.'
        print(summary)
    else:
        summary = summarise(
            result['outcomes'], result.get('retired'))
    with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as file:
        print(summary, file=file)
